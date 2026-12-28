"""In-process CPU patches for SGLang 0.0.0+gca4bedfffa (MKCA4 model build; from the 0.5.23 s26 ones, MKHAND1). This
process only; no installed file is modified. A guard makes any CUDA / HIP runtime init raise (recorded): nothing may create a GPU
context. Construction-time device queries answer as the host's gfx942."""
import traceback
import types

PATCHES = []
BLOCKED = []


def apply():
    if PATCHES:
        return PATCHES
    import torch

    def _blocked(*a, **k):
        BLOCKED.append("".join(traceback.format_stack(limit=20)))
        raise RuntimeError("mk model build: torch._C._cuda_init blocked (CPU only)")
    torch._C._cuda_init = _blocked
    PATCHES.append("torch._C._cuda_init -> raise + record")
    props = types.SimpleNamespace(gcnArchName="gfx942", name="AMD Instinct MI300X (model build fake)", major=9,
                                  minor=4, total_memory=192 << 30, multi_processor_count=304, warp_size=64)
    torch.cuda.get_device_properties = lambda device=None: props
    torch.cuda.get_device_capability = lambda device=None: (9, 4)
    torch.cuda.current_device = lambda: 0
    torch.cuda.set_device = lambda d: None
    PATCHES.append("torch.cuda.get_device_properties / capability / current_device / set_device -> gfx942 constants")
    # ca4 reads the device capability at IMPORT (layers/quantization/fp8_utils.py:386 ``get_device_capability() >=
    # (9, 4)`` via utils/common.py:1162-1165, which asks torch.cuda only when ``torch.cuda.is_available()``): the
    # deployment's answer (a visible gfx942) here too; any real CUDA / HIP init still raises through the guard above
    torch.cuda.is_available = lambda: True
    torch.cuda.device_count = lambda: 1
    PATCHES.append("torch.cuda.is_available -> True, device_count -> 1 (ca4 import-time capability queries; no init)")
    # rotary_embedding/base.py:135-142: with no visible GPU (_is_hip False) the rope fallback op is looked up in
    # vllm._custom_ops (absent in this image); the deployment (HIP) takes sgl_kernel. Construction only looks it up:
    # an inert stand-in that raises if called
    import importlib.util
    import sys
    if importlib.util.find_spec("vllm") is None:
        def _no_call(*a, **k):
            raise RuntimeError("model build stand-in: vllm._custom_ops is never called on the meta device")
        pkg, ops = types.ModuleType("vllm"), types.ModuleType("vllm._custom_ops")
        pkg.__path__ = []
        ops.rotary_embedding = _no_call
        pkg._custom_ops = ops
        sys.modules.setdefault("vllm", pkg)
        sys.modules.setdefault("vllm._custom_ops", ops)
        PATCHES.append("sys.modules vllm._custom_ops -> inert stand-in (rope fallback lookup on a GPU-less host)")
    # aiter detects the arch by running rocminfo at import (aiter/jit/utils/chip_info.py _detect_native); rocminfo
    # cannot open /dev/kfd here (and HSA must not be opened): a one-agent gfx942 listing instead
    import subprocess as _sp
    _orig_run = _sp.run
    fake = ("Agent 1\n  Name:                    gfx942\n  Device Type:             GPU\n"
            "  ASIC Revision:           1\n  Compute Unit:            304\n")

    def _run(cmd, *a, **k):
        argv0 = cmd[0] if isinstance(cmd, (list, tuple)) and cmd else (cmd if isinstance(cmd, str) else "")
        if str(argv0).split("/")[-1].split()[0] in ("rocminfo", "hipinfo", "rocm_agent_enumerator", "amd-smi",
                                                    "rocm-smi"):
            out = fake if k.get("text") or k.get("universal_newlines") else fake.encode()
            return _sp.CompletedProcess(cmd, 0, stdout=out, stderr="" if isinstance(out, str) else b"")
        return _orig_run(cmd, *a, **k)
    _sp.run = _run
    PATCHES.append("subprocess.run: rocminfo / hipinfo / rocm_agent_enumerator / amd-smi / rocm-smi -> a gfx942 listing")
    return PATCHES


def build_context():
    import contextlib
    return contextlib.nullcontext()


def report():
    return {"patches": PATCHES, "cuda_init_attempts": len(BLOCKED), "stacks": BLOCKED[:2]}
