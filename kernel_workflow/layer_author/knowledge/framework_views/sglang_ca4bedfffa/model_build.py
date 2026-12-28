"""MKCA4 model-build recipe for SGLang 0.0.0+gca4bedfffa (the hand-back gate builds the real model class on the meta
device on the CPU through the declared bind; protocol: ../model_build_lib.py; CPU patches of this process:
cpu_patches.py; the shared SGLang part ../sglang_model_build.py is for 0.5.23 s26 -- ca4 moved the device helpers, so
the build is here). Another SGLang version: re-check and add a recipe; never widen VERSIONS untested.

Order (the deployment's, ca4 source srt/): the hand-back's declared bind (the overlay installs it at interpreter
start) -> ServerArgs from the frozen serve flags (SGLang's own CLI parser; TP 1, device cpu: the layer class does not
depend on them) -> runtime_context.publish (the process-wide config bags the model code reads) ->
ModelConfig.from_server_args (sets ``hf_config.context_len``, configs/model_config.py:1305) -> gloo world 1 + model
parallel 1 + dp-attention placement -> ``model_loader.loader._initialize_model`` on meta (the loader's own
construction: config + quant config).

The draft (MTP / NextN): the EAGLE worker of the frozen flags builds it from ``speculative_draft_model_path`` (default:
the target checkpoint) with ``ModelConfig.from_server_args(..., is_draft_model=True, context_length=<target
context_len>)`` (managers/tp_worker.py:466-481; the EAGLE worker's contexts speculative/eagle_worker_v2.py:215-231), which maps the
architecture to its NextN class (configs/model_config.py:1008-1066; GLM-5.3: GlmMoeDsaForCausalLMNextN), inside
the worker's MoE backend contexts and ``draft_model_build_scope`` (layers/moe/utils.py:560, :942, :958): the same here, after the target, in the same process (so a
draft module imported after the bind sees what the deployment's sees). A checkpoint without an MTP / NextN head and
no draft path: ``skipped``.

Also reported: ``verify_row_width`` = context_len + ``get_req_to_token_extra_context_len()``
(mem_cache/allocation_sizing.py:96-116) -- the request row width of ``req_to_token`` the deployment allocates
(kv_cache_configurator.py:1570), which bounds every speculative step (the ca4 reference reader's ``ctx_bound``).
"""
import json
import os
import sys

VERSIONS = ("0.0.0+gca4bedfffa",)
READER = "step_view.py"


def matches(name, version):
    return name == "sglang" and version in VERSIONS


def _spec_on(sa):
    return str(getattr(sa, "speculative_algorithm", None) or "").upper() not in ("", "NONE")


def server_args(a):
    """ServerArgs from the frozen serve flags through SGLang's own CLI parser; TP 1 (shapes single-rank; the layer
    class does not depend on it). Unlike 0.5.23 (../sglang_model_build.py) NO ``--device cpu``: ca4 picks layer
    implementations by the device (layers/rotary_embedding/factory.py:541 ``get_rope_cpu``), so the deployment's
    device (the default, a GPU) is resolved, with the device queries answered by cpu_patches.py."""
    import argparse
    from sglang.srt.server_args import ServerArgs
    p = argparse.ArgumentParser()
    ServerArgs.add_cli_args(p)
    drop = ("--tp", "--tp-size", "--tensor-parallel-size", "--device")
    out_flags, skip = [], False
    for f in [str(x) for x in json.loads(a.serve_flags)]:
        if skip:
            skip = False
            continue
        if f in drop:
            skip = True
            continue
        if f.split("=")[0] in drop:
            continue
        out_flags.append(f)
    ns, unknown = p.parse_known_args(["--model-path", a.model] + out_flags + ["--tp-size", "1"])
    sa = ServerArgs.from_cli_args(ns)
    sa.load_format = "dummy"
    if a.num_layers:
        sa.json_model_override_args = json.dumps({"num_hidden_layers": a.num_layers})
    return sa, unknown


def build(patches, a, out, L, SMB):
    import torch
    stock, impl = L.install_bind(a.ks, a.target, a.impl, out)
    sa, unknown = server_args(a)
    if unknown:
        out["notes"].append(f"serve flags not server args (ignored): {unknown}")
    from sglang.srt.utils import common as UC
    UC.get_device_memory_capacity = lambda *x, **k: 192 * 1024   # argument resolution only (nothing is allocated)
    for mn in ("sglang.srt.arg_groups.memory_hook", "sglang.srt.arg_groups.kv_shard_hook"):
        m = sys.modules.get(mn)
        if m is not None and hasattr(m, "get_device_memory_capacity"):
            m.get_device_memory_capacity = UC.get_device_memory_capacity
    patches.PATCHES.append("sglang get_device_memory_capacity -> 192 GiB (argument resolution only)")
    from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
    reset_context()
    publish(sa, role="test", ranks=SpawnRanks(world_rank=0, gpu_id=0))
    # the MoE runtime flags from the published config, as the scheduler does once per process (managers/
    # scheduler.py:1004; layers/moe/utils.py:479): the MoE layer class / backend follows them (review MAJOR-1)
    from sglang.srt.layers.moe.utils import initialize_moe_config
    from sglang.srt.runtime_context import get_flags
    initialize_moe_config()
    mf = get_flags().moe
    out["moe_config"] = {"initialized": True, **{k: str(getattr(mf, k, None)) for k in (
        "a2a_backend", "runner_backend", "speculative_a2a_backend", "speculative_runner_backend")}}
    from sglang.srt.configs.model_config import ModelConfig
    mc = ModelConfig.from_server_args(sa)
    hc = getattr(mc, "hf_text_config", None) or mc.hf_config
    out["num_hidden_layers"] = getattr(hc, "num_hidden_layers", None)
    out["context_len"] = getattr(mc, "context_len", None)
    out["deploy_max"] = out["context_len"]        # what every Mk instance's _mk_deploy_max must be
    out["speculative_algorithm"] = str(getattr(sa, "speculative_algorithm", None))
    from sglang.srt.distributed import parallel_state as ps
    # the process groups' device (distributed/parallel_state.py _group_coordinator_device): cuda on a HIP build even
    # with no visible GPU; the gloo world of this process is CPU (the layer class does not depend on it)
    ps._group_coordinator_device = lambda local_rank: torch.device("cpu")
    patches.PATCHES.append("sglang parallel_state._group_coordinator_device -> cpu (gloo world 1)")
    ps.init_distributed_environment(backend="gloo", world_size=1, rank=0, local_rank=0,
                                    distributed_init_method=f"tcp://127.0.0.1:{SMB._free_port()}")
    ps.initialize_model_parallel()
    from sglang.srt.layers.dp_attention import initialize_dp_attention
    initialize_dp_attention(sa)
    try:
        from sglang.srt.mem_cache.allocation_sizing import get_req_to_token_extra_context_len
        out["verify_row_width"] = int(out["context_len"]) + int(get_req_to_token_extra_context_len())
    except Exception as e:  # noqa: BLE001 -- reported, never guessed
        out["notes"].append(f"verify_row_width: {type(e).__name__}: {str(e)[:200]}")
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.model_loader import loader as LD
    from sglang.srt.model_loader.utils import get_model_architecture

    def init(model_config):
        quant = None
        try:
            quant = LD._get_quantization_config(model_config, LoadConfig(load_format="dummy"))
        except Exception as e:  # noqa: BLE001 -- an unquantized checkpoint: None
            out["notes"].append(f"quant config: {type(e).__name__}: {str(e)[:200]}")
        with torch.device("meta"), patches.build_context():
            return LD._initialize_model(model_config, LoadConfig(load_format="dummy"), quant)

    cls, _ = get_model_architecture(mc)
    out["model_class"] = f"{cls.__module__}.{cls.__qualname__}"
    model = init(mc)
    out["layers"] = L.layer_records(model, stock, impl)
    SMB.engine_mode(a, model, out)        # MKCA4 item 4: judged vs deployed engine mode (the shared SGLang record)
    if a.draft:
        out["draft"] = draft(sa, mc, hc, init, stock, impl, L)
    out["patches"] = patches.report()


def draft(sa, mc, hc, init, stock, impl, L):
    """The deployment's draft model (module doc), or ``skipped`` / ``error``."""
    if not _spec_on(sa):
        return {"skipped": "the frozen serve flags run no speculative decoding (no draft model)"}
    algo = str(sa.speculative_algorithm).upper()
    path = getattr(sa, "speculative_draft_model_path", None) or sa.model_path
    n = int(getattr(hc, "num_nextn_predict_layers", 0) or 0)
    if path == sa.model_path and n == 0:
        return {"skipped": f"{algo} with the target checkpoint, which has no MTP / NextN head"}
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.layers.moe.utils import (draft_model_build_scope, speculative_moe_a2a_backend_context,
                                             speculative_moe_backend_context)
    from sglang.srt.model_loader.utils import get_model_architecture
    # the EAGLE worker's construction contexts (speculative/eagle_worker_v2.py:215-231) except the two topology ones:
    # draft_tp_context / draft_pp_context re-shape the TP / PP groups of a multi-rank world; this world is 1 x 1
    # (the layer class does not depend on the group shape)
    with speculative_moe_backend_context(), speculative_moe_a2a_backend_context(), draft_model_build_scope():
        dmc = ModelConfig.from_server_args(sa, model_path=path, model_revision=getattr(
            sa, "speculative_draft_model_revision", None), is_draft_model=True, context_length=mc.context_len)
        dcls, _ = get_model_architecture(dmc)
        dmodel = init(dmc)
    return {"method": algo, "model_path": path, "model_class": f"{dcls.__module__}.{dcls.__qualname__}",
            "build_contexts": ["speculative_moe_backend_context", "speculative_moe_a2a_backend_context",
                               "draft_model_build_scope"],
            "build_contexts_omitted": {"draft_tp_context, draft_pp_context": "topology only; world 1 x 1 here"},
            "layers": L.layer_records(dmodel, stock, impl)}


def main(doc):
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.dirname(here))
    import model_build_lib as L
    import sglang_model_build as SMB
    a = L.parser(doc).parse_args()
    import importlib.util
    spec = importlib.util.spec_from_file_location("_mk_cpu_patches", os.path.join(here, "cpu_patches.py"))
    patches = importlib.util.module_from_spec(spec)

    def go(out):
        out["framework"] = {"name": "sglang", "recipe_versions": list(VERSIONS)}
        os.environ.setdefault("USER", "mk_model_build")       # getpass in sglang import (uid without a passwd entry)
        spec.loader.exec_module(patches)
        patches.apply()
        ft = L.fake_triton_target()
        if ft:
            out["notes"].append(ft)
        from importlib.metadata import version
        if version("sglang") not in VERSIONS:
            raise SystemExit(f"installed sglang {version('sglang')} is not one this recipe covers {VERSIONS}")
        build(patches, a, out, L, SMB)
    return L.run(go)


if __name__ == "__main__":
    sys.exit(main(__doc__))
