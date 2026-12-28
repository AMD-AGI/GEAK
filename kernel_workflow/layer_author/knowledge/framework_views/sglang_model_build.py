"""SGLang part of the MKHAND1 model-build recipes (``sglang_v0_*/model_build.py``; protocol: ``model_build_lib``).

Order (the deployment's): the hand-back's declared bind (the overlay installs it at interpreter start) -> ServerArgs
from the frozen serve flags (SGLang's own CLI parser) -> the global server args -> ModelConfig.from_server_args (sets
``hf_config.context_len``) -> gloo world 1 + model parallel 1 -> ``model_loader.loader._initialize_model`` on meta (the
loader's own construction: config + quant config). SGLang imports with every GPU hidden (no import-time device query);
a construction-time device query is patched in this process only (``cpu_patches.py``). The draft model: only when the
checkpoint has an MTP / NextN head (``num_nextn_predict_layers``); otherwise ``skipped`` with the reason (an EAGLE draft
is a separate checkpoint the frozen regime does not name).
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


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def server_args(a):
    import argparse
    from sglang.srt.server_args import ServerArgs
    p = argparse.ArgumentParser()
    ServerArgs.add_cli_args(p)
    flags = [str(x) for x in json.loads(a.serve_flags)]
    out_flags, skip = [], False
    for f in flags:             # world 1 here: TP 1 (shapes single-rank; the layer class does not depend on it)
        if skip:
            skip = False
            continue
        if f in ("--tp", "--tp-size", "--tensor-parallel-size", "--device"):
            skip = True
            continue
        if f.split("=")[0] in ("--tp", "--tp-size", "--tensor-parallel-size", "--device"):
            continue
        out_flags.append(f)
    flags = out_flags + ["--tp-size", "1"]
    flags += ["--device", "cpu"]   # the framework's own CPU model-loader unit tests do this: no GPU memory / arch query
                                   # at argument resolution; the model class is chosen by the architecture, not the device
    ns, unknown = p.parse_known_args(["--model-path", a.model] + flags)
    sa = ServerArgs.from_cli_args(ns)
    sa.load_format = "dummy"
    if a.num_layers:
        sa.json_model_override_args = json.dumps({"num_hidden_layers": a.num_layers})
    return sa, unknown


def build(patches, a, out):
    import torch
    stock, impl = L.install_bind(a.ks, a.target, a.impl, out)
    sa, unknown = server_args(a)
    if unknown:
        out["notes"].append(f"serve flags not server args (ignored): {unknown}")
    from sglang.srt.utils import device as D
    import sglang.srt.arg_groups.memory_hook as MH
    for m in (D, MH):           # argument resolution sizes memory from the device; a constant here (nothing allocated)
        if hasattr(m, "get_device_memory_capacity"):
            m.get_device_memory_capacity = lambda *a, **k: 192 * 1024
    patches.PATCHES.append("sglang get_device_memory_capacity -> 192 GiB (argument resolution only)")
    from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
    reset_context()             # the framework's own CPU model-loader unit tests' setUp (test_quantized_reload_scale_layout)
    publish(sa, role="test", ranks=SpawnRanks(world_rank=0, gpu_id=0))
    from sglang.srt.configs.model_config import ModelConfig
    mc = ModelConfig.from_server_args(sa)
    hc = getattr(mc, "hf_text_config", None) or mc.hf_config
    out["num_hidden_layers"] = getattr(hc, "num_hidden_layers", None)
    out["context_len"] = getattr(mc, "context_len", None)
    out["deploy_max"] = out["context_len"]        # what every Mk instance's _mk_deploy_max must be
    from sglang.srt.distributed import parallel_state as ps
    ps.init_distributed_environment(backend="gloo", world_size=1, rank=0, local_rank=0,
                                    distributed_init_method=f"tcp://127.0.0.1:{_free_port()}")
    ps.initialize_model_parallel()
    from sglang.srt.layers.dp_attention import initialize_dp_attention
    initialize_dp_attention(sa)
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.model_loader import loader as LD
    from sglang.srt.model_loader.utils import get_model_architecture
    cls, _ = get_model_architecture(mc)
    out["model_class"] = f"{cls.__module__}.{cls.__qualname__}"
    quant = None
    try:
        quant = LD._get_quantization_config(mc, LoadConfig(load_format="dummy"))
    except Exception as e:  # noqa: BLE001 -- an unquantized checkpoint: None
        out["notes"].append(f"quant config: {type(e).__name__}: {str(e)[:200]}")
    with torch.device("meta"), patches.build_context():
        model = LD._initialize_model(mc, LoadConfig(load_format="dummy"), quant)
    out["layers"] = L.layer_records(model, stock, impl)
    engine_mode(a, model, out)                  # MKCA4
    if a.draft:
        n = int(getattr(hc, "num_nextn_predict_layers", 0) or 0)
        out["draft"] = ({"skipped": "the checkpoint has no MTP / NextN head (an EAGLE draft is another checkpoint, "
                                    "not part of the frozen regime)"} if n == 0 else
                        {"error": "cannot certify: this recipe has no NextN draft build yet (a recipe gap, not a hand-back "
                                  "defect; add the SGLang NextN build to the recipe)"})
    out["patches"] = patches.report()


# new: MKCA4
def engine_mode(a, model, out):
    """``out["engine_mode"]`` (``model_build_lib`` MKCA4). SGLang torch.compiles the model forward only under
    ``enable_torch_compile`` (``torch_compile_decoration.patch_model`` in the decode graph runner; the
    ``tc_piecewise`` prefill backend is removed in these versions: ``cuda_graph_config`` rejects it) unless the model
    says ``_can_torch_compile`` False (``base_runner``). Deployed = the flag the runner reads
    (``runtime_context.get_flags().capture``, published from the serve flags' ServerArgs above); judged = the same
    flag resolved for ``ServerArgs(**meta.regime.engine)`` (the layer harness's worker: ``fw_sglang.server_args_kwargs``
    keeps ServerArgs fields only: ``server_args_field_set``, dataclass or msgspec Struct)."""
    def deployed():
        from sglang.srt.runtime_context import get_flags
        flag = get_flags().capture.enable_torch_compile
        can = getattr(model, "_can_torch_compile", True)
        traced, unknown = L.traced_by(model, [x["path"] for x in out["layers"]], lambda m: False)
        whole = (flag and can is not False) if isinstance(flag, bool) else None
        return L.mode_record("meta.regime.serve_flags (ServerArgs -> runtime_context flags.capture.enable_torch_compile)",
                             whole_model=whole, traced=traced, unknown=unknown, enable_torch_compile=flag,
                             can_torch_compile=can)

    def judged():
        import dataclasses
        from sglang.srt.server_args import ServerArgs
        eng = json.loads(a.judged_engine) if a.judged_engine else None
        if not isinstance(eng, dict):
            raise ValueError("no meta.regime.engine given (--judged-engine)")
        fields = ({f.name for f in dataclasses.fields(ServerArgs)} if dataclasses.is_dataclass(ServerArgs)
                  else set(getattr(ServerArgs, "__struct_fields__", None) or ()))     # msgspec Struct (newer)
        if not fields:
            raise ValueError("ServerArgs: neither a dataclass nor a msgspec Struct (no field names)")
        kw = {k: v for k, v in eng.items() if k in fields and k not in ("model_path", "tp_size", "device")}
        sj = ServerArgs(model_path=a.model, tp_size=1, device="cpu", **kw)
        try:
            from sglang.srt.runtime_context import _resolved_or_field
            flag = _resolved_or_field(sj, "enable_torch_compile", None)
        except ImportError:
            flag = getattr(sj, "enable_torch_compile", None)
        return {"source": "meta.regime.engine (ServerArgs(**engine) -> enable_torch_compile)",
                "compiled": flag if isinstance(flag, bool) else None, "enable_torch_compile": flag,
                "dropped": sorted(k for k in eng if k not in fields)}
    L.engine_mode_side(out, "deployed", deployed)
    L.engine_mode_side(out, "judged", judged)


def main(versions, patches_file, doc):
    a = L.parser(doc).parse_args()
    import importlib.util
    spec = importlib.util.spec_from_file_location("_mk_cpu_patches", patches_file)
    patches = importlib.util.module_from_spec(spec)

    def go(out):
        out["framework"] = {"name": "sglang", "recipe_versions": list(versions)}
        os.environ.setdefault("USER", "mk_model_build")       # getpass in sglang import (uid without a passwd entry)
        spec.loader.exec_module(patches)
        patches.apply()
        ft = L.fake_triton_target()
        if ft:
            out["notes"].append(ft)
        from importlib.metadata import version
        if version("sglang") not in versions:
            raise SystemExit(f"installed sglang {version('sglang')} is not one this recipe covers {versions}")
        build(patches, a, out)
    return L.run(go)
