"""In-process CPU-safety patches for vLLM 0.32.1rc1.dev602+g5d35ce393.rocm100 (MKHAND1 model build; from the mkhand1
vllm032 probe, $P/hand1/probe/vllm032). This process only; no installed file is touched.

Import this BEFORE anything imports vllm.  Every patch is listed in PATCHES and printed by build_model.py.

Why: vllm/platforms/__init__.py resolves RocmPlatform via amdsmi (sysfs: 8 handles visible even with
CUDA/HIP_VISIBLE_DEVICES='' and without /dev/kfd access); then vllm/platforms/rocm.py:215 runs
`_GCN_ARCH = _get_gcn_arch()` at import time; the amdsmi path fails for the non-root uid
(amdsmi_get_gpu_asic_info -> AMDSMI_STATUS_FILE_ERROR) and the fallback rocm.py:209
`torch.cuda.get_device_properties("cuda")` -> torch/cuda/__init__.py:747 _lazy_init -> :539
torch._C._cuda_init() -> RuntimeError('No CUDA GPUs are available').
"""
import os
import sys
import traceback
import types

PATCHES = []
CUDA_INIT_ATTEMPTS = []

FAKE_ARCH = os.environ.get("MK_BUILD_FAKE_GCN_ARCH", "gfx942")  # host: kfd topology gfx_target_version 90402


def _rec(name, why):
    PATCHES.append({"patch": name, "why": why})


OUT = os.environ.get("MK_BUILD_SCRATCH") or __import__("tempfile").mkdtemp(prefix="mk_model_build_")


def apply():
    if PATCHES:
        return PATCHES  # idempotent
    # P-env: every cache / temp file of this process goes under OUT (rule: never write outside OUT).
    for k, sub in (("VLLM_CACHE_ROOT", "cache/vllm"), ("XDG_CACHE_HOME", "cache/xdg"), ("TMPDIR", "tmp"),
                   ("TRITON_CACHE_DIR", "cache/triton"), ("TORCHINDUCTOR_CACHE_DIR", "cache/inductor"),
                   ("VLLM_CONFIG_ROOT", "cache/vllm_config")):
        d = os.path.join(OUT, sub)
        os.makedirs(d, exist_ok=True)
        os.environ[k] = d
    import tempfile
    tempfile.tempdir = os.environ["TMPDIR"]
    _rec("env VLLM_CACHE_ROOT/XDG_CACHE_HOME/TMPDIR/TRITON_CACHE_DIR/TORCHINDUCTOR_CACHE_DIR/VLLM_CONFIG_ROOT -> OUT/cache|tmp",
         "keep all writes under OUT")
    import torch
    import torch.cuda

    # P0 guard: any attempt to create a CUDA/HIP context raises and is recorded (never reaches the driver).
    def _blocked_cuda_init(*a, **k):
        CUDA_INIT_ATTEMPTS.append("".join(traceback.format_stack(limit=25)))
        raise RuntimeError("mkprobe: torch._C._cuda_init blocked (CPU-only probe)")

    torch._C._cuda_init = _blocked_cuda_init
    _rec("torch._C._cuda_init -> raise+record", "guard: no GPU context can ever be created by this process")

    # P0b guard: torch.cuda.Stream()/Event() go straight to the HIP runtime (torch/cuda/streams.py:43) without
    # torch.cuda._lazy_init -> block + record them too.  (Observed: vllm/utils/torch_utils.py:866 aux_stream()
    # from fused_moe/runner/shared_experts.py:78 -> hipErrorNoDevice.)
    class _BlockedStream:
        def __new__(cls, *a, **k):
            CUDA_INIT_ATTEMPTS.append("".join(traceback.format_stack(limit=25)))
            raise RuntimeError("mkprobe: torch.cuda.Stream/Event blocked (CPU-only probe)")
    torch.cuda.Stream = _BlockedStream
    torch.cuda.Event = _BlockedStream
    _rec("torch.cuda.Stream / torch.cuda.Event -> raise+record", "guard: direct HIP runtime entry points")

    # P0c env honoured by vLLM: no shared-experts aux stream (fused_moe/runner/shared_experts.py:74-78).
    os.environ["VLLM_DISABLE_SHARED_EXPERTS_STREAM"] = "1"
    _rec("env VLLM_DISABLE_SHARED_EXPERTS_STREAM=1", "avoids torch.cuda.Stream() in aux_stream() (torch_utils.py:866) for MoE layers")

    # P1: device properties for rocm.py:_get_gcn_arch (import-time) and any later capability queries.
    props = types.SimpleNamespace(
        gcnArchName=FAKE_ARCH, name="AMD Instinct MI300X (mkprobe fake)", major=9, minor=4,
        total_memory=192 * (1 << 30), multi_processor_count=304, L2_cache_size=4 << 20,
        warp_size=64, is_integrated=False, uuid="mkprobe",
    )
    torch.cuda.get_device_properties = lambda device=None: props
    _rec("torch.cuda.get_device_properties -> fake props gcnArchName=%s major=9 minor=4" % FAKE_ARCH,
         "vllm/platforms/rocm.py:209 (import-time _GCN_ARCH, rocm.py:215)")

    # P2: cheap device queries that must not lazily init the runtime.
    torch.cuda.get_device_capability = lambda device=None: (9, 4)
    torch.cuda.get_device_name = lambda device=None: props.name
    torch.cuda.current_device = lambda: 0
    torch.cuda.set_device = lambda device: None
    _rec("torch.cuda.get_device_capability/get_device_name/current_device/set_device -> constants/no-op",
         "defensive: these call _lazy_init in torch/cuda/__init__.py")

    # P3: the model registry inspects model classes in a fresh python subprocess
    # (vllm/model_executor/models/registry.py:1120 _run_in_subprocess, :1591) which would not carry these
    # patches and dies at rocm.py:215. Run the inspection in-process instead.
    from vllm.model_executor.models import registry
    registry._run_in_subprocess = lambda fn: fn()
    _rec("vllm.model_executor.models.registry._run_in_subprocess -> fn() in-process",
         "registry.py:1120 inspection subprocess would re-hit rocm.py:215 without the patches")

    # P4: explicit device placements that override the torch.device('meta') context.
    # RocmPlatform has no current_device; Platform.__getattr__ (platforms/interface.py:1303) forwards to
    # torch.cuda.current_device -> an explicit cuda:0 in e.g. qwen_gdn_linear_attn.py:672 (RMSNormGated).
    from vllm.platforms import current_platform
    current_platform.current_device = lambda: torch.device("meta")
    _rec("current_platform.current_device (instance attr) -> torch.device('meta')",
         "layers/mamba/gdn/qwen_gdn_linear_attn.py:672 device=current_platform.current_device()")
    return PATCHES


def report():
    return {"patches": PATCHES, "cuda_init_attempts": len(CUDA_INIT_ATTEMPTS),
            "cuda_init_attempt_stacks": CUDA_INIT_ATTEMPTS[:3]}


def build_context():
    import contextlib
    return contextlib.nullcontext()


def before_build(device="meta"):
    return None
