"""In-process CPU patches for vLLM 0.34.1rc1.dev173+g5aea30579.rocm100 (MKHAND1 model build; from the mkhand1 vllm034
probe, $P/hand1/probe/vllm034). This process only; no installed file is modified.

Goal: let vLLM's ROCm model code import and construct on torch.device('meta') with GPUs hidden,
without ever creating a GPU (HIP) context.  Every patch is listed in PATCHES (printed in the JSON).

Guard: torch._C._cuda_init is wrapped so that ANY attempt to initialise the HIP runtime raises
`GpuContextBlocked` (with the caller stack recorded in BLOCKED_CALLS) instead of touching a device.
"""
import os
import sys
import traceback
import types

import torch

PATCHES = []          # (name, what) for the report
BLOCKED_CALLS = []    # stacks of attempted CUDA/HIP inits

FAKE_ARCH = os.environ.get("MK_BUILD_FAKE_GCN_ARCH", "gfx942:sramecc+:xnack-")  # host GPUs: gfx_target_version 90402
FAKE_CAP = (9, 4)


class GpuContextBlocked(RuntimeError):
    pass


def _note(name, what):
    PATCHES.append({"patch": name, "what": what})


class _FakeProps:
    def __init__(self, idx=0):
        self.name = "AMD Instinct MI300X (probe fake)"
        self.gcnArchName = FAKE_ARCH
        self.major, self.minor = FAKE_CAP
        self.total_memory = 192 * (1 << 30)
        self.multi_processor_count = 304
        self.warp_size = 64
        self.L2_cache_size = 4 * (1 << 20)
        self.max_threads_per_multi_processor = 2048
        self.regs_per_multiprocessor = 65536
        self.shared_memory_per_block = 65536
        self.shared_memory_per_block_optin = 65536
        self.shared_memory_per_multiprocessor = 65536
        self.uuid = "probe-fake-%d" % idx
        self.pci_bus_id = idx
        self.is_integrated = False
        self.is_multi_gpu_board = False

    def __repr__(self):
        return "_FakeProps(%s)" % self.gcnArchName


class _DummyStream:
    """Stands in for torch.cuda.Stream / torch.cuda.Event at construction time (no HIP call)."""

    def __init__(self, *a, **k):
        self.device = torch.device("meta")

    def __getattr__(self, name):
        def _f(*a, **k):
            return None
        return _f

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def apply():
    # G0: guard -- any real HIP runtime init raises (records the stack). With HIP_VISIBLE_DEVICES='' it would
    # fail anyway ('No CUDA GPUs are available'); the guard makes the attempt explicit and attributable.
    orig_init = torch._C._cuda_init

    def _blocked_init(*a, **k):
        BLOCKED_CALLS.append("".join(traceback.format_stack(limit=25)))
        raise GpuContextBlocked("probe: torch._C._cuda_init blocked (no GPU context allowed)")

    torch._C._cuda_init = _blocked_init
    _note("torch._C._cuda_init", "replaced by a guard that raises GpuContextBlocked and records the caller")

    # P1: the import-time device query (vllm/platforms/rocm.py:211 _get_gcn_arch fallback, reached at
    # rocm.py:217 because amdsmi_get_gpu_asic_info fails for the non-root uid: AMDSMI_STATUS_FILE_ERROR).
    torch.cuda.get_device_properties = lambda device=None: _FakeProps()
    _note("torch.cuda.get_device_properties", "returns a fake props object (gcnArchName=%s, MI300X-like)" % FAKE_ARCH)
    # P2: capability queries (RocmPlatform.get_device_capability -> torch.cuda.get_device_capability, rocm.py:1030)
    torch.cuda.get_device_capability = lambda device=None: FAKE_CAP
    _note("torch.cuda.get_device_capability", "returns %r" % (FAKE_CAP,))
    # P3: streams/events created in __init__ (e.g. deepseek_v4/amd/model.py:1188 torch.cuda.Stream(),
    # model.py:804 torch.cuda.Event())
    torch.cuda.Stream = _DummyStream
    torch.cuda.Event = _DummyStream
    _note("torch.cuda.Stream/Event", "dummy classes (no HIP stream/event creation)")
    torch.cuda.current_stream = lambda device=None: _DummyStream()
    _note("torch.cuda.current_stream", "returns a dummy stream")
    torch.cuda.current_device = lambda: 0
    _note("torch.cuda.current_device", "returns 0")
    torch.cuda.set_device = lambda d: None
    _note("torch.cuda.set_device", "no-op")
    torch.cuda.is_available = lambda: True
    _note("torch.cuda.is_available", "returns True (callers then hit the patched query functions)")
    torch.cuda.device_count = lambda: 2
    _note("torch.cuda.device_count", "returns 2")

    # A1: aiter detects the arch by running rocminfo (aiter/jit/utils/chip_info.py:42 _gpu_info_output, used by
    # _detect_native :47 <- get_gfx_runtime :146 <- aiter/utility/dtypes.py:41 at aiter import). rocminfo cannot open
    # /dev/kfd for this uid (and opening HSA is not wanted); return a synthetic one-agent gfx942 listing instead.
    import subprocess as _sp
    _orig_run = _sp.run
    fake = ("Agent 1\n  Name:                    gfx942\n  Device Type:             GPU\n"
            "  ASIC Revision:           1\n  Compute Unit:            304\n")

    def _run(cmd, *a, **k):
        argv0 = cmd[0] if isinstance(cmd, (list, tuple)) and cmd else (cmd if isinstance(cmd, str) else "")
        if str(argv0).split("/")[-1].split()[0] in ("rocminfo", "hipinfo", "rocm_agent_enumerator", "amd-smi", "rocm-smi"):
            PATCHES.append({"patch": "subprocess.run intercepted", "what": str(cmd)[:120]})
            out = fake if k.get("text") or k.get("universal_newlines") else fake.encode()
            return _sp.CompletedProcess(cmd, 0, stdout=out, stderr="" if isinstance(out, str) else b"")
        return _orig_run(cmd, *a, **k)

    _sp.run = _run
    _note("subprocess.run", "rocminfo/hipinfo/rocm_agent_enumerator/amd-smi/rocm-smi return a fake gfx942 agent listing")

    # R1: vLLM's registry inspects model classes in a fresh python subprocess
    # (vllm/model_executor/models/registry.py:1223 -> _run_in_subprocess :1706) which would not carry these patches
    # and dies on the same import-time device query; run the inspection in-process instead (guarded above).
    import vllm.model_executor.models.registry as _reg
    _reg._run_in_subprocess = lambda fn: fn()
    _note("vllm.model_executor.models.registry._run_in_subprocess", "runs fn() in-process (patched process)")


class MetaForce(torch.overrides.TorchFunctionMode):
    """Rewrites every explicit device= argument (e.g. device='cuda' / current_platform.device_type) to meta and
    turns .to(cuda)/.cuda() into meta, so explicit-device allocations in __init__ (deepseek_v4/amd/model.py:1192
    torch.empty(..., device=self.device)) neither init HIP nor escape the meta context."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if "device" in kwargs and kwargs["device"] is not None:
            kwargs["device"] = torch.device("meta")
        if kwargs.get("pin_memory"):
            kwargs["pin_memory"] = False
        name = getattr(func, "__name__", "")
        if name == "cuda":
            return func(*args, **kwargs) if False else args[0].to("meta")
        if name == "to":
            new_args = []
            for a in args:
                if isinstance(a, (str, torch.device)) and torch.device(a).type != "meta" and torch.device(a).type != "cpu":
                    a = torch.device("meta")
                new_args.append(a)
            args = tuple(new_args)
        if name == "pin_memory":
            return args[0]
        return func(*args, **kwargs)


_note("MetaForce (TorchFunctionMode)", "forces device=meta on explicit device args; .cuda()/.to(cuda) -> meta")


def build_context():
    """The context the model is constructed in (explicit device= forced to meta)."""
    return MetaForce()


def before_build(device="meta"):
    """vllm/v1/worker/gpu_worker.py:624 creates the workspace manager before the model runner; sparse-MLA impls
    (rocm_aiter_mla_sparse.py:1092) take buffers from it in __init__ -> meta here."""
    try:
        from vllm.v1.worker.workspace import init_workspace_manager
    except ImportError:
        return
    init_workspace_manager(torch.device(device))


def report():
    return {"patches": PATCHES, "cuda_init_attempts": len(BLOCKED_CALLS)}
