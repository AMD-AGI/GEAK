"""vLLM part of the MKHAND1 model-build recipes (``vllm_v0_*/model_build.py``; protocol: ``model_build_lib``).

Order (the deployment's): CPU patches (this process) -> the hand-back's declared bind (as the overlay installs it at
interpreter start) -> the engine config from the frozen serve flags (``EngineArgs.add_cli_args``; the checkpoint's
own MTP as ``speculative_config`` method ``mtp`` when it has one) -> gloo world 1 + model parallel 1 (shapes are
single-rank; the class choice is not) -> ``get_model_architecture`` + ``initialize_model`` on meta, then the draft the
way the speculative worker builds it. Sources: the mkhand1 probes ($P/hand1/probe/vllm034, vllm032).
"""
from __future__ import annotations

import json
import os
import socket
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import model_build_lib as L  # noqa: E402

MTP_KEYS = ("num_nextn_predict_layers", "mtp_num_hidden_layers", "num_mtp_layers", "num_mtp_modules")


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _parser():
    from vllm.engine.arg_utils import EngineArgs
    try:
        from vllm.utils.argparse_utils import FlexibleArgumentParser
    except ImportError:
        from vllm.utils import FlexibleArgumentParser
    return EngineArgs, EngineArgs.add_cli_args(FlexibleArgumentParser())


def _has_mtp(model):
    try:
        cfg = json.load(open(os.path.join(model, "config.json")))
    except (OSError, ValueError):
        return False
    for c in (cfg.get("text_config"), cfg):
        if isinstance(c, dict) and any(int(c.get(k) or 0) > 0 for k in MTP_KEYS):
            return True
    return False


def engine_config(a, draft):
    EngineArgs, p = _parser()
    flags = [str(x) for x in json.loads(a.serve_flags)]
    ns, _unknown = p.parse_known_args(["--model", a.model] + flags)
    ea = EngineArgs.from_cli_args(ns)
    ea.load_format = "dummy"
    ea.trust_remote_code = True
    if draft:
        ea.speculative_config = {"method": "mtp", "num_speculative_tokens": 1}
    if a.num_layers:
        ea.hf_overrides = {"num_hidden_layers": a.num_layers}
    return ea.create_engine_config(), _unknown


def build(patches, a, out):
    import torch
    stock, impl = L.install_bind(a.ks, a.target, a.impl, out)
    draft = bool(a.draft and _has_mtp(a.model))
    try:
        vc, unknown = engine_config(a, draft)
    except Exception as e:  # noqa: BLE001 -- e.g. a checkpoint whose MTP vLLM does not build: target only
        if not draft:
            raise
        out["draft"] = {"error": f"engine config with speculative mtp: {type(e).__name__}: {str(e)[:300]}"}
        draft = False
        vc, unknown = engine_config(a, False)
    if unknown:
        out["notes"].append(f"serve flags not engine args (ignored): {unknown}")
    if a.draft and not draft and "draft" not in out:
        out["draft"] = {"skipped": "the checkpoint config declares no MTP layers"}
    mc = vc.model_config
    out["num_hidden_layers"] = getattr(mc.hf_text_config, "num_hidden_layers", None)
    out["max_model_len"] = mc.max_model_len
    out["deploy_max"] = mc.max_model_len          # what every Mk instance's _mk_deploy_max must be
    from vllm.config import set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    with set_current_vllm_config(vc):
        init_distributed_environment(world_size=1, rank=0, local_rank=0,
                                     distributed_init_method=f"tcp://127.0.0.1:{_free_port()}", backend="gloo")
        initialize_model_parallel(1, 1)
    patches.before_build()
    from vllm.model_executor.model_loader.utils import get_model_architecture, initialize_model
    from vllm.utils.torch_utils import set_default_torch_dtype
    cls, _arch = get_model_architecture(mc)
    out["model_class"] = f"{cls.__module__}.{cls.__qualname__}"
    with set_default_torch_dtype(mc.dtype), torch.device("meta"), patches.build_context():
        model = initialize_model(vllm_config=vc, model_config=mc)
    out["layers"] = L.layer_records(model, stock, impl)
    engine_mode(a, vc, model, out)              # MKCA4
    if draft:
        sc = vc.speculative_config
        dmc = sc.draft_model_config
        dcls, _ = get_model_architecture(dmc)
        try:
            if hasattr(sc, "apply_draft_overrides"):            # 0.34: eagle/utils.py load_eagle_model
                dvc = sc.apply_draft_overrides(vc)
                ctx = None
            else:                                               # 0.32: llm_base_proposer.py:1265-1316
                import types
                from vllm.compilation.backends import set_model_tag
                from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer
                dvc = SpecDecodeBaseProposer._create_draft_vllm_config(
                    types.SimpleNamespace(speculative_config=sc, vllm_config=vc))
                ctx = set_model_tag("eagle_head")
            import contextlib
            with (ctx or contextlib.nullcontext()), set_default_torch_dtype(dmc.dtype), torch.device("meta"), \
                    patches.build_context():
                dm = initialize_model(vllm_config=dvc, model_config=dmc)
            out["draft"] = {"method": "mtp", "model_class": f"{dcls.__module__}.{dcls.__qualname__}",
                            "layers": L.layer_records(dm, stock, impl)}
        except Exception as e:  # noqa: BLE001
            out["draft"] = {"error": f"{type(e).__name__}: {str(e)[:400]}"}
    out["patches"] = patches.report()


# new: MKCA4
def engine_mode(a, vc, model, out):
    """``out["engine_mode"]`` (``model_build_lib`` MKCA4): deployed = the serve flags' VllmConfig (the one the model
    was just built with): STOCK_TORCH_COMPILE compiles the whole model in the model runner
    (``gpu_model_runner.load_model``: ``self.model.compile``); otherwise a ``@support_torch_compile`` instance at or above
    a target-class layer whose own ``do_not_compile`` (set in its ``__init__`` from the mode, ``enable_if`` and
    ``@ignore_torch_compile``: ``compilation/decorators.py``) is False is traced once by Dynamo. Judged = the VllmConfig
    of ``meta.regime.engine`` (``EngineArgs(**engine)``, what the layer harness passes, ``fw_vllm.runtime``): compiled
    iff its compilation mode is not NONE."""
    from vllm.config import CompilationMode

    def name(m):
        return getattr(m, "name", str(m))

    def deployed():
        from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper as W
        cc = vc.compilation_config

        def decide(m):
            if not isinstance(m, W):
                return False
            v = m.__dict__.get("do_not_compile")
            return (not v) if isinstance(v, bool) else None
        traced, unknown = L.traced_by(model, [x["path"] for x in out["layers"]], decide)
        mods = dict(model.named_modules())
        mk = [x["path"] for x in out["layers"] if x.get("is_impl")]
        return L.mode_record("meta.regime.serve_flags (EngineArgs -> VllmConfig.compilation_config; the built model's "
                             "@support_torch_compile instances' do_not_compile)",
                             whole_model=cc.mode == CompilationMode.STOCK_TORCH_COMPILE, traced=traced,
                             unknown=unknown, compilation_mode=name(cc.mode), cudagraph_mode=str(cc.cudagraph_mode),
                             enforce_eager=vc.model_config.enforce_eager,
                             opaque_op_split=L.ENGINE_MODE_OP in list(cc.splitting_ops or []),
                             mk_op_ok=sorted({bool(mods[p].__dict__.get("_mk_op_ok")) for p in mk if p in mods}))

    def judged():
        eng = json.loads(a.judged_engine) if a.judged_engine else None
        if not isinstance(eng, dict):
            raise ValueError("no meta.regime.engine given (--judged-engine)")
        EngineArgs, _p = _parser()
        cc = EngineArgs(model=a.model, **eng).create_engine_config().compilation_config
        return {"source": "meta.regime.engine (EngineArgs(**engine) -> VllmConfig.compilation_config)",
                "compiled": cc.mode != CompilationMode.NONE, "compilation_mode": name(cc.mode),
                "cudagraph_mode": str(cc.cudagraph_mode)}
    L.engine_mode_side(out, "deployed", deployed)
    L.engine_mode_side(out, "judged", judged)


def main(versions, patches_file, doc):
    a = L.parser(doc).parse_args()
    import importlib.util
    spec = importlib.util.spec_from_file_location("_mk_cpu_patches", patches_file)
    patches = importlib.util.module_from_spec(spec)

    def go(out):
        out["framework"] = {"name": "vllm", "recipe_versions": list(versions)}
        spec.loader.exec_module(patches)
        patches.apply()
        ft = L.fake_triton_target()
        if ft:
            out["notes"].append(ft)
        from importlib.metadata import version     # the string Freeze stamps and mk_runtime.guard compares
        if version("vllm") not in versions:
            raise SystemExit(f"installed vllm {version('vllm')} is not one this recipe covers {versions}")
        build(patches, a, out)
    return L.run(go)
