#!/usr/bin/env python3
# new: MKFIX7 (MKCA4 item 4: the hand-back gate's deployed-mode GPU leg)
"""The deployed-mode leg of ``handback_check.check --gpu`` (verify final): does the hand-back's kernel run PER CALL on
every claimed layer when the deployment compiles the layer's model (``engine_mode_problems``: judged eager vs deployed
compiled, e.g. T16 vLLM 0.32 VLLM_COMPILE + FULL_AND_PIECEWISE, ``Qwen3_5Model`` ``@support_torch_compile``)?

How it runs (``run``; GPU, inside the verify's lease on its TP group). Refused before any server starts when: the
hand-back's kernel_src is not the delivered tree the CPU part of the check validated (``expected_sha``), the serve
flags' tensor-parallel size is not in support.json ``tp``, the GPU ids are fewer than that world, or kernel_src names
the leg's census (``CENSUS_MARKERS``). Then:
  1. one real server start per leg: ``vllm serve <meta.model_path> <meta.regime.serve_flags VERBATIM> --host --port``
     in a HERMETIC env (``served_env``: an allowlist + ``meta.regime.env`` VERBATIM + the setup keys, recorded in full),
     PRIVATE EMPTY compile caches (vLLM / inductor / triton, under the leg), the hand-back's declared bind
     (``kernel_src/mk_bind.json``) installed by the PINNED ``e2e_workflow/scripts/overlay_setup.py add-declared-bind``
     (the installer a deployment uses) and, before it, the judge's raw census (``deployed_census.py``, a required
     installer, told its output dir by a private sidecar). The served tree is a copy of the hand-back's kernel_src
     (+ support.json); the hand-back itself must keep the validated sha to the leg's end;
  2. requests: per claimed width W (support.json ``widths``), ``ROUNDS`` completions of W same-length prompts sent as
     one request (prefilled together, decoded at R == W), greedy, ``ignore_eos``; their time window is recorded;
  3. shutdown (the process group the leg started, nothing else).
Legs: ``deployed`` (the hand-back), then -- only when it passes -- two CONTROLS that must FAIL in this same leg code:
``control_not_engaged`` (the copy's mk_guard.json framework stamp altered: the real guard refuses, every call native)
and ``control_width`` (the copy's adapter drops the decode case of one claimed width from ``MK_CASES``: that width is
native). A control that passes makes the leg FAIL (the leg could not tell a working kernel from a broken one); so does
a control that fails for any other reason than its own (``control_verdict``: inconclusive).

How it is judged (``evaluate``; CPU, every count re-derived from the raw files, never from a summary):
  * ``leg_start.json`` binds the evidence: the served kernel_src tree sha, serve flags / regime env == meta verbatim
    (no ``--enforce-eager``), the served env (allowlist / regime / setup only, PYTHONPATH = the overlay + site
    packages), the compile caches empty at start, the census source == this judge's ``deployed_census.py``,
    overlay_setup.py == the judge manifest's pin, its steps all rc 0 and its installers census-then-bind, both
    required; ``leg_end.json``: the served tree unchanged, every request answered with W completions, a request window;
  * server.log: the resolved compilation mode / cudagraph mode (vLLM's ``compilation_config=`` lines) == the model-build
    recipe's ``engine_mode.deployed`` (non-empty strings) and ``mk::layer_call`` in the splitting ops (the census
    ``config`` line of every rank agrees); one ``[mk_guard] {"event": "engaged"}`` line per rank, no refused line, no
    ``[mk_guard] REFUSED`` / ``[mk_claims] REFUSED graph capture`` line;
  * census (``fwd.<pid>.jsonl``) per rank (exactly the TP ranks of the served world): every claimed index's layer
    instance reached ``guard.admit`` and was admitted, its identity sources agree (and the guard report
    ``guard.rank<r>.pid<p>.json`` has the same owner admitted), no other index admitted; per claimed width W (>= 2
    distinct widths): every decode step at R == W runs the kernel exactly once on every claimed layer -- python-run
    forwards (eager / piecewise: the opaque op ran) by their own calls, a forward run inside a graph capture (vLLM 0.32
    model runner v2: ``torch.cuda.graph()`` around ``set_forward_context(NONE)``) by the launches that graph recorded
    at capture_end, every graph replay (v2: ``graphs[desc].replay()``, no forward context, no python) by the launches
    of the graph it replays (by gid; a v1-runner FULL replay inside the forward context by the capture of its batch
    descriptor) -- with at least one python-run forward, one captured graph and one replay inside the request window
    (a served request) at every claimed width. An eager decode step whose context (the claims' reader: the first entry
    with an int ``max_seq_len``) exceeds support.json max_context must run native (the FULL capture warmups at the
    deployed maximum do); a kernel run in a forward of an unclaimed phase / unknown kind, a decode step at an unclaimed
    width, a replayed non-decode graph or a graph captured outside a forward that holds kernel launches, and a replay
    of a graph never seen captured, are problems.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import handback_lib as FG  # noqa: E402

LA = os.path.dirname(HERE)
GEAK = os.path.dirname(os.path.dirname(LA))
OVERLAY_SETUP = os.path.join(GEAK, "e2e_workflow", "scripts", "overlay_setup.py")
OVERLAY_SETUP_KEY = os.path.relpath(OVERLAY_SETUP, LA)     # judge-manifest key (build_manifest EXTERNAL_PINNED)
OWN_MANIFEST = os.path.join(HERE, "manifest.json")
JUDGE_MANIFEST = OWN_MANIFEST           # the manifest whose overlay_setup.py pin evaluate holds the served overlay to
BIND_INSTALLER = "mk_bind"                                  # overlay_setup add-declared-bind's installer id
CENSUS_SRC = os.path.join(HERE, "deployed_census.py")
CENSUS_MODULE = "mk_leg_census"
CENSUS_ENV = "MK_LEG_CENSUS_OUT"        # == deployed_census.OUT_ENV
CENSUS_SCHEMA = "mk.deployed_leg_census/1"
START_SCHEMA = "mk.deployed_mode_leg/1"
END_SCHEMA = "mk.deployed_mode_leg_end/1"
OP = "mk::layer_call"                   # == mk_runtime.opaque.OP
LEGS = ("deployed", "control_not_engaged", "control_width")
CONTROLS = LEGS[1:]
CONTROL_STAMP_SUFFIX = "+mk-deployed-leg-control-not-engaged"
CONTROL_WIDTH_MARK = "# MKFIX7 deployed-mode leg control_width (the gate's copy, never delivered)"
# The served env (review M6) = ALLOW_ENV inherited + meta.regime.env verbatim + the setup keys, nothing else:
#  * ALLOW_ENV / ALLOW_ENV_PREFIXES: the process basics, inherited when present;
#  * LEG_SETUP_KEYS: set by the leg itself (private empty caches, the overlay PYTHONPATH, the guard report dir, the GPU
#    set, ...); a regime key among them refuses the leg (serve_plan);
#  * INHERITED_SETUP_KEYS: install LOCATIONS of the interpreter's own libraries / toolchain / aiter's JIT build cache
#    (they select where the image's files are, not a code path), inherited verbatim unless the regime sets them;
#  * PYTHONPATH = the leg's overlay + only the inherited entries inside a site-packages / dist-packages dir that are
#    outside this repository (e.g. the image's amd_smi bindings), never the judge's tree.
# Every other inherited key -- in particular VLLM_ / ROCM_ / HIP_ / HSA_ / AITER_ / TORCH* / PYTORCH_ / NCCL_ / RCCL_
# (FRAMEWORK_ENV_PREFIXES) -- is dropped; evaluate refuses a served env with any key that is not allowed / regime /
# setup.
LEG_SETUP_KEYS = ("PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "VLLM_CACHE_ROOT", "TORCHINDUCTOR_CACHE_DIR",
                  "TRITON_CACHE_DIR", "MK_GUARD_REPORT", "MK_TASK_DIR", "TVM_FFI_DISABLE_TORCH_C_DLPACK",
                  "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_ARCHS")
INHERITED_SETUP_KEYS = ("LD_LIBRARY_PATH", "ROCM_PATH", "ROCM_HOME", "HIP_PATH", "HIP_CLANG_PATH",
                        "HIP_DEVICE_LIB_PATH", "AITER_JIT_DIR")
SETUP_ENV_KEYS = LEG_SETUP_KEYS + INHERITED_SETUP_KEYS
ALLOW_ENV = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LANGUAGE", "TMPDIR", "TZ", "VIRTUAL_ENV", "CONDA_PREFIX",
             "CONDA_DEFAULT_ENV")
ALLOW_ENV_PREFIXES = ("LC_",)
FRAMEWORK_ENV_PREFIXES = ("VLLM_", "ROCM_", "ROCR_", "HIP_", "HSA_", "AITER_", "TORCH", "PYTORCH_", "NCCL_", "RCCL_",
                          "CUDA_", "TRITON_", "MIOPEN_", "GPU_", "AMD_", "HF_", "TRANSFORMERS_", "TOKENIZERS_",
                          "SAFETENSORS_", "OMP_", "MKL_", "UCX_", "LD_", "PYTHON", "SGLANG_", "MK_", "KINETO", "TVM_",
                          "XLA_", "FLASH", "CK_", "NVTE_", "NV")
GUARD_TAG = "[mk_guard] "
GUARD_REPORT_RE = re.compile(r"^guard\.rank(\d+)\.pid(\d+)\.json$")
CENSUS_FILE_RE = re.compile(r"^fwd\.(\d+)\.jsonl$")
LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
PROMPT_LEN = 64
MAX_TOKENS = 16
ROUNDS = 2
HEALTH_TIMEOUT = int(os.environ.get("MK_DEPLOYED_LEG_HEALTH_TIMEOUT", "3600"))
REQUEST_TIMEOUT = 900
PORT_BASE, PORT_SPAN = 30000, 1000


# new: MKFIX7
def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


# new: MKFIX7
def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True, default=str)
    os.replace(tmp, path)


# new: MKFIX7
def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


# new: MKFIX7
def _read(path, cap=256 << 20):
    try:
        with open(path, "rb") as fh:
            return fh.read(cap).decode("utf-8", "replace")
    except OSError:
        return ""


# new: MKFIX7
def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


# -- what is served ---------------------------------------------------------------------------------------------------

# new: MKFIX7
def serve_plan(meta):
    """``{"flags", "env", "model", "problems"}``: the frozen ``meta.regime.serve_flags`` / ``env`` verbatim (str)."""
    reg = meta.get("regime") if isinstance(meta.get("regime"), dict) else {}
    P = []
    flags = reg.get("serve_flags")
    if isinstance(flags, str):
        flags = flags.split()
    if not isinstance(flags, list) or not flags:
        P.append("meta.regime.serve_flags missing: the deployed server cannot be started as frozen")
        flags = []
    flags = [str(x) for x in flags]
    if "--enforce-eager" in flags:
        P.append("meta.regime.serve_flags has --enforce-eager: not a compiled deployment")
    env = reg.get("env") if isinstance(reg.get("env"), dict) else None
    if env is None:
        P.append("meta.regime.env missing (not an object)")
        env = {}
    env = {str(k): str(v) for k, v in env.items()}
    clash = sorted(set(env) & set(LEG_SETUP_KEYS))
    if clash:
        P.append(f"meta.regime.env sets the leg's setup-only keys {clash}: the regime cannot be served verbatim")
    model = str(meta.get("model_path") or "")
    if not model:
        P.append("meta.model_path missing")
    return {"flags": flags, "env": env, "model": model, "problems": P}


# new: MKFIX7
def control_copy(hb_dir, dst, kind, bind_file, width=None):
    """Build a control hand-back copy at ``dst`` (kernel_src + support.json of ``hb_dir``) -> problems ([] = built).
    ``control_not_engaged``: mk_guard.json ``framework.version`` (or commit) altered -> the guard refuses (framework
    mismatch), every call native. ``control_width``: the bind file gets ``MK_CASES`` without the decode case of
    ``width`` appended (module level, read at call time) -> that width is refused at step admission."""
    if os.path.exists(dst):
        return [f"{dst} exists"]
    os.makedirs(dst)
    shutil.copytree(os.path.join(hb_dir, "kernel_src"), os.path.join(dst, "kernel_src"),
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if os.path.isfile(os.path.join(hb_dir, "support.json")):
        shutil.copy2(os.path.join(hb_dir, "support.json"), os.path.join(dst, "support.json"))
    ks = os.path.join(dst, "kernel_src")
    if kind == "control_not_engaged":
        p = os.path.join(ks, "mk_guard.json")
        g = _json(p)
        fw = g.get("framework") if isinstance(g, dict) else None
        if not isinstance(fw, dict) or not (fw.get("version") or fw.get("commit")):
            return ["control_not_engaged: kernel_src/mk_guard.json has no framework stamp to alter"]
        k = "version" if fw.get("version") else "commit"
        fw[k] = str(fw[k]) + CONTROL_STAMP_SUFFIX
        os.chmod(p, 0o644)
        with open(p, "w") as fh:
            json.dump(g, fh, indent=4)
        return []
    if kind == "control_width":
        if not _is_int(width):
            return ["control_width: no width to refuse"]
        rel = str(bind_file or "")
        rel = rel[len("kernel_src/"):] if rel.startswith("kernel_src/") else rel
        p = os.path.join(ks, rel)
        if not rel or not os.path.isfile(p):
            return [f"control_width: the bind file {bind_file!r} is not in kernel_src"]
        text = _read(p)
        if not re.search(r"^MK_CASES\s*=", text, re.M):
            return ["control_width: the adapter has no module-level MK_CASES (the width cannot be refused)"]
        os.chmod(p, 0o644)
        with open(p, "a") as fh:
            fh.write(f"\n\n{CONTROL_WIDTH_MARK}: width {width} refused at step admission\n"
                     f"MK_CASES = tuple(c for c in MK_CASES if not (c[0] == 'decode' and int(c[1]) == {int(width)}))\n")
        return []
    return [f"unknown control {kind!r}"]


# -- evidence parsing (CPU) ------------------------------------------------------------------------------------------

_MODE_RE = re.compile(r"'mode':\s*<CompilationMode\.(\w+):")
_LEVEL_RE = re.compile(r"'level':\s*(\d+)")
_CG_RE = re.compile(r"'cudagraph_mode':\s*<CUDAGraphMode\.(\w+):")
_SPLIT_RE = re.compile(r"'splitting_ops':\s*\[([^\]]*)\]")


# new: MKFIX7
def server_configs(text):
    """Every resolved ``compilation_config={...}`` of a vLLM server log: ``[{compilation_mode, cudagraph_mode,
    splitting_ops}]`` (a field unreadable -> None)."""
    out = []
    for ln in str(text or "").splitlines():
        i = ln.find("compilation_config={")
        if i < 0:
            continue
        s = ln[i:]
        m, c, sp = _MODE_RE.search(s), _CG_RE.search(s), _SPLIT_RE.search(s)
        out.append({"compilation_mode": m.group(1) if m else None, "cudagraph_mode": c.group(1) if c else None,
                    "splitting_ops": re.findall(r"'([^']*)'", sp.group(1)) if sp else None})
    return out


# new: MKFIX7
def engagement_lines(text):
    """The guard's machine-readable ``[mk_guard] {json}`` lines (any prefix) of a log."""
    dec, out = json.JSONDecoder(), []
    for raw in str(text or "").splitlines():
        i = raw.find(GUARD_TAG + "{")
        if i < 0:
            continue
        try:
            d, _ = dec.raw_decode(raw[i + len(GUARD_TAG):])
        except ValueError:
            continue
        if isinstance(d, dict) and d.get("event") in ("engaged", "refused"):
            out.append(d)
    return out


# new: MKFIX7
def census_records(cdir):
    """``({pid: [record]}, problems)`` of the raw census lines (``fwd.<pid>.jsonl``); a line that does not parse or
    is not this census's schema / pid is a problem (never skipped silently)."""
    by, P = {}, []
    try:
        names = sorted(os.listdir(cdir))
    except OSError:
        return {}, [f"census dir {cdir} missing"]
    for n in names:
        m = CENSUS_FILE_RE.match(n)
        if not m:
            continue
        pid = int(m.group(1))
        for k, ln in enumerate(_read(os.path.join(cdir, n)).splitlines()):
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except ValueError:
                P.append(f"census {n}:{k + 1} does not parse")
                continue
            if not isinstance(r, dict) or r.get("schema") != CENSUS_SCHEMA or r.get("pid") != pid:
                P.append(f"census {n}:{k + 1} is not a {CENSUS_SCHEMA} record of pid {pid}")
                continue
            by.setdefault(pid, []).append(r)
    return by, P


# new: MKFIX7
def identity_index(sources):
    """The layer index every identity source agrees on (ints, and ``layers.<i>`` in module paths), else None."""
    if not isinstance(sources, dict):
        return None
    seen = []
    for v in (sources.get("ints") or {}).values():
        if _is_int(v):
            seen.append(v)
    for v in (sources.get("paths") or {}).values():
        m = LAYER_RE.search(str(v))
        if m is None:
            return None
        seen.append(int(m.group(1)))
    return seen[0] if seen and len(set(seen)) == 1 else None


# new: MKFIX7
def guard_reports(gdir):
    """``{(rank, pid): report}`` of the guard's MK_GUARD_REPORT files."""
    out = {}
    try:
        names = os.listdir(gdir)
    except OSError:
        return out
    for n in names:
        m = GUARD_REPORT_RE.match(n)
        if m:
            out[(int(m.group(1)), int(m.group(2)))] = _json(os.path.join(gdir, n))
    return out


# new: MKFIX7
def _fmt(xs, k=8):
    xs = sorted(xs)
    return f"{xs[:k]}{'...' if len(xs) > k else ''} ({len(xs)})"


# new: MKFIX7 (review m5)
def serve_world(flags):
    """The TP world the frozen serve flags start (``--tensor-parallel-size`` / ``-tp``, ``=`` form too; absent: vLLM's
    default 1); None when unreadable."""
    flags = [str(x) for x in flags or []]
    val = "1"
    for i, f in enumerate(flags):
        for name in ("--tensor-parallel-size", "-tp"):
            if f == name:
                val = flags[i + 1] if i + 1 < len(flags) else None
            elif f.startswith(name + "="):
                val = f[len(name) + 1:]
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


# new: MKFIX7 (review m7)
def gpu_list(gpu_ids):
    return [x.strip() for x in str(gpu_ids or "").split(",") if x.strip()]


# new: MKFIX7 (review m6)
CENSUS_MARKERS = (CENSUS_ENV, CENSUS_SCHEMA, CENSUS_MODULE, "deployed_census", "mk_leg_census.out")


# new: MKFIX7 (review m6)
def census_reference_problems(ks):
    """The code under test may not name the leg's census (its env key, schema, module, sidecar): a hand-back that does
    could write census lines of its own. Raises the bar; in-process measurement stays forgeable by determined code."""
    hits = []
    for root, dirs, files in os.walk(ks):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for n in sorted(files):
            text = _read(os.path.join(root, n), cap=64 << 20)
            for m in CENSUS_MARKERS:
                if m in text:
                    hits.append(f"{os.path.relpath(os.path.join(root, n), ks)}: {m}")
    return [f"kernel_src names the leg's census ({hits[:4]}): refused"] if hits else []


# new: MKFIX7 (review M4)
PHASE_KINDS = {"decode": "decode", "verify": "target_verify", "target_verify": "target_verify", "prefill": "prefill",
               "extend": "prefill", "mixed": "mixed", "draft": "draft", "draft_decode": "draft",
               "draft_extend": "draft"}


# new: MKFIX7 (review M4)
def claimed_step_kinds(phases):
    """The census step kinds of support.json's claimed phases (default: decode); an unmapped phase maps to nothing."""
    ph = phases if isinstance(phases, (list, tuple)) and phases else ["decode"]
    return {PHASE_KINDS[p] for p in ph if p in PHASE_KINDS}


# new: MKFIX7 (review M3)
def pinned_overlay_setup(manifest=None):
    """The judge manifest's pin of overlay_setup.py (None: not pinned / no manifest)."""
    man = _json(manifest or JUDGE_MANIFEST)
    files = man.get("files") if isinstance(man, dict) else None
    v = files.get(OVERLAY_SETUP_KEY) if isinstance(files, dict) else None
    return v if isinstance(v, str) and v else None


# new: MKFIX7 (review M3)
def overlay_problems(st, leg_dir, manifest=None):
    """The served overlay was written by the PINNED overlay_setup.py, every step succeeded, and its manifest (the raw
    ``overlay/_overlay_manifest.json``, == the copy in leg_start) installs the census before the hand-back's bind, both
    required."""
    P = []
    pin = pinned_overlay_setup(manifest)
    if pin is None:
        P.append(f"overlay_setup.py is not pinned in the judge manifest ({OVERLAY_SETUP_KEY}): the served overlay is "
                 "not of a pinned installer (fail closed)")
    elif st.get("overlay_setup_sha256") != pin:
        P.append(f"leg_start.json overlay_setup.py sha {str(st.get('overlay_setup_sha256'))[:12]} != the judge "
                 f"manifest's pin {pin[:12]}")
    steps = st.get("overlay_steps") if isinstance(st.get("overlay_steps"), list) else []
    kinds = [((x.get("args") or [None])[0] if isinstance(x, dict) else None) for x in steps]
    if kinds != ["add-installer", "add-declared-bind"]:
        P.append(f"leg_start.json overlay steps {kinds} != [add-installer (census), add-declared-bind]")
    bad = [x.get("args", [None])[0] for x in steps if not isinstance(x, dict) or x.get("rc") != 0]
    if bad:
        P.append(f"overlay step(s) {bad} did not succeed (rc != 0)")
    om = _json(os.path.join(leg_dir, "overlay", "_overlay_manifest.json"))
    if not isinstance(om, dict) or om != st.get("overlay_manifest"):
        P.append("the served overlay manifest (overlay/_overlay_manifest.json) is missing or != leg_start.json's copy")
    inst = [x for x in ((om or {}).get("installers") or []) if isinstance(x, dict)] if isinstance(om, dict) else []
    ids = [x.get("id") for x in inst]
    if ids != [CENSUS_MODULE, BIND_INSTALLER]:
        P.append(f"overlay installers {ids} != [{CENSUS_MODULE}, {BIND_INSTALLER}] (the census before the bind)")
    if any(x.get("required") is not True for x in inst):
        P.append("overlay installers not all required (a failing census / bind would be skipped)")
    return P


# new: MKFIX7 (review M5)
class _Problems(list):
    """The problem list of ``evaluate``, each problem also filed under the evaluate section current when it was
    added (``by_sec``): a control is judged on WHICH sections failed, not on any problem at all."""
    SECTIONS = ("setup", "binding", "config", "census", "guard", "kernel")

    def __init__(self):
        super().__init__()
        self.sec, self.by_sec = "setup", {k: [] for k in self.SECTIONS}

    def append(self, x):
        super().append(x)
        self.by_sec[self.sec].append(x)

    def extend(self, xs):
        for x in xs:
            self.append(x)

    def __iadd__(self, xs):
        self.extend(xs)
        return self


# new: MKFIX7 (review m1)
def _same_mode(a, b):
    return isinstance(a, str) and isinstance(b, str) and bool(a) and a == b


# new: MKFIX7
def _rank_of(recs):
    rs = {r.get("rank") for r in recs if r.get("rank") is not None}
    return rs


# new: MKFIX7
def evaluate(leg_dir, *, meta, layers, widths, world, deployed, served_sha, served_ks=None, max_context=None,
             phases=None, judge_manifest=None):
    """Problems + counts of one leg's raw evidence (module doc). ``served_sha``: the tree sha the served kernel_src
    must have (the validated hand-back's for the deployed leg, the control copy's for a control; review M2: the
    binding to the sha the CPU part validated is ``run``'s, on the hand-back itself); ``served_ks``: the served
    kernel_src path the guard decisions must name;
    ``max_context``: support.json's (an eager decode step whose context exceeds it must run native); ``phases``:
    support.json's claimed phases (default decode): a kernel run in a forward of any other kind -- or of an unknown
    kind / width -- is a problem (review M4). ``sections`` / ``facts``: the problems by section and the raw per-rank
    facts a control is judged on (``control_verdict``, review M5)."""
    P, W = _Problems(), []
    layers = sorted({int(x) for x in layers or []})
    widths = sorted({int(x) for x in widths or []})
    L = len(layers)
    claimed_kinds = claimed_step_kinds(phases)
    counts = {}
    facts = {"ranks": {}, "requests": {}}
    window = None           # review m4: (start, end) time of the requests; only replays inside it are served steps
    out = {"problems": P, "warnings": W, "counts": counts, "leg_dir": leg_dir, "facts": facts}
    st = _json(os.path.join(leg_dir, "leg_start.json"))
    end = _json(os.path.join(leg_dir, "leg_end.json"))
    if not layers:
        P.append("support.json claims no layers")
    if len(widths) < 2:
        P.append(f"support.json widths {widths}: the leg needs >= 2 different batch sizes to show the python runs per "
                 "call (fail closed)")
    if not _is_int(world) or world < 1:
        P.append(f"world size {world!r} unknown")
        world = 0
    elif serve_world(serve_plan(meta)["flags"]) != world:
        P.append(f"world size {world} != the serve flags' tensor-parallel size "
                 f"{serve_world(serve_plan(meta)['flags'])}")
    # (0) binding
    P.sec = "binding"
    plan = serve_plan(meta)
    if not isinstance(st, dict) or st.get("schema") != START_SCHEMA:
        P.append("leg_start.json missing or not a mk.deployed_mode_leg/1 record: the evidence is not bound")
        st = {}
    else:
        if st.get("kernel_src_sha256") != served_sha:
            P.append(f"leg_start.json kernel_src sha {str(st.get('kernel_src_sha256'))[:12]} != {str(served_sha)[:12]}: "
                     "the evidence is not of this kernel_src")
        if st.get("serve_flags") != plan["flags"]:
            P.append(f"leg_start.json serve flags {st.get('serve_flags')} != meta.regime.serve_flags {plan['flags']}")
        cmd = st.get("cmd") if isinstance(st.get("cmd"), list) else []
        if "--enforce-eager" in cmd or cmd[3:3 + len(plan["flags"])] != plan["flags"]:
            P.append("leg_start.json: the server command does not carry the frozen serve flags verbatim right after the "
                     "model (or has --enforce-eager)")
        if st.get("regime_env") != plan["env"]:
            P.append(f"leg_start.json regime env {st.get('regime_env')} != meta.regime.env {plan['env']}")
        senv = st.get("setup_env") if isinstance(st.get("setup_env"), dict) else None
        if senv is None or set(senv) - set(SETUP_ENV_KEYS) or set(senv) & set(plan["env"]):
            P.append(f"leg_start.json setup env {sorted(senv or {})} is not within the setup-only keys / overrides "
                     "a regime key")
        if st.get("cache_entries_at_start") != 0:
            P.append(f"leg_start.json: the compile cache was not empty at start ({st.get('cache_entries_at_start')!r})")
        if st.get("census_sha256") != _sha_file(CENSUS_SRC):
            P.append("leg_start.json: the served census is not this judge's deployed_census.py")
        if served_ks is not None and os.path.abspath(str(st.get("served_kernel_src"))) != os.path.abspath(served_ks):
            P.append(f"leg_start.json served kernel_src {st.get('served_kernel_src')} != {served_ks}")
        if st.get("bind") != "add-declared-bind":
            P.append("leg_start.json: the hand-back was not installed by overlay_setup add-declared-bind")
        P += overlay_problems(st, leg_dir, judge_manifest)
        P += served_env_problems(st, plan, leg_dir)
    if not isinstance(end, dict) or end.get("schema") != END_SCHEMA:
        P.append("leg_end.json missing: the server run did not finish")
        end = {}
    else:
        if end.get("kernel_src_sha256") != served_sha:
            P.append("leg_end.json: the served kernel_src changed during the run")
        if not end.get("health"):
            P.append(f"the server never became healthy: {end.get('why') or 'no health'}")
        reqs = end.get("requests") if isinstance(end.get("requests"), list) else []
        facts["requests"] = {"sent": len(reqs), "expected": ROUNDS * len(widths)}
        if len(reqs) != ROUNDS * len(widths):
            P.append(f"{len(reqs)} requests sent, not {ROUNDS} rounds x {len(widths)} widths (the server stopped "
                     "answering?)")
        got = {}
        for q in reqs:
            if isinstance(q, dict) and q.get("ok") and q.get("choices") == q.get("width"):
                got[q.get("width")] = got.get(q.get("width"), 0) + 1
            elif isinstance(q, dict):
                P.append(f"request at width {q.get('width')} failed: {str(q.get('error') or q)[:200]}")
        miss = [w for w in widths if not got.get(w)]
        if miss:
            P.append(f"no answered request at widths {miss}")
        rw = end.get("request_window")
        if (isinstance(rw, list) and len(rw) == 2 and all(isinstance(t, (int, float)) and not isinstance(t, bool)
                                                         for t in rw) and rw[0] <= rw[1]):
            window = (float(rw[0]), float(rw[1]))
        else:
            P.append(f"leg_end.json has no request window ({rw!r}): no replay can be tied to a served request")
    # (1) server log
    P.sec = "config"
    log = _read(os.path.join(leg_dir, "server.log"))
    cfgs = server_configs(log)
    dep = deployed if isinstance(deployed, dict) else {}
    if not cfgs:
        P.append("server.log has no resolved compilation_config: the deployed engine mode is not shown")
    for c in cfgs:      # review m1: both sides non-empty strings (None == None shows nothing)
        if not _same_mode(c["compilation_mode"], dep.get("compilation_mode")):
            P.append(f"server compilation mode {c['compilation_mode']} != the recipe's deployed "
                     f"{dep.get('compilation_mode')}")
        if not _same_mode(c["cudagraph_mode"], dep.get("cudagraph_mode")):
            P.append(f"server cudagraph mode {c['cudagraph_mode']} != the recipe's deployed {dep.get('cudagraph_mode')}")
        if not isinstance(c["splitting_ops"], list) or OP not in c["splitting_ops"]:
            P.append(f"server splitting ops lack {OP}: the compiled model traces the adapter once")
    if dep.get("opaque_op_split") is not True:
        W.append(f"the recipe's deployed opaque_op_split is {dep.get('opaque_op_split')!r} (the server log decides)")
    P.sec = "guard"
    if "[mk_claims] REFUSED graph capture" in log:
        P.append("server.log: [mk_claims] REFUSED graph capture (graphs captured the native layer)")
    if re.search(r"\[mk_guard\] REFUSED", log):
        P.append("server.log: [mk_guard] REFUSED lines (the guard sent calls native)")
    eng = engagement_lines(log)
    for d in eng:
        if d.get("event") == "refused":
            P.append(f"[mk_guard] refused rank {d.get('rank')} pid {d.get('pid')}: {str(d.get('reason'))[:200]}")
    # (2) census
    P.sec = "census"
    by, cp = census_records(os.path.join(leg_dir, "census"))
    P += cp
    rank_pid = {}
    for pid, recs in sorted(by.items()):
        if not any(r.get("t") in ("fwd", "admit") for r in recs):
            continue
        rs = _rank_of(recs)
        if len(rs) != 1:
            P.append(f"census pid {pid}: rank {sorted(rs, key=str)} (not exactly one)")
            continue
        r = rs.pop()
        if r in rank_pid:
            P.append(f"census: rank {r} served by two processes ({rank_pid[r]}, {pid})")
            continue
        rank_pid[r] = pid
    if sorted(rank_pid) != list(range(world)):
        P.append(f"census ranks {sorted(rank_pid)} != the TP ranks {list(range(world))}")
    reports = guard_reports(os.path.join(leg_dir, "guard"))
    want = set(layers)
    for r in sorted(rank_pid):
        pid = rank_pid[r]
        recs = by[pid]
        tag = f"rank {r}"
        P.sec = "config"
        cfg = [x for x in recs if x.get("t") == "config"]
        if not cfg or any(x.get("error") for x in cfg):
            P.append(f"{tag}: the census has no readable compilation config of this process")
        for x in cfg:
            if not (_same_mode(x.get("compilation_mode"), dep.get("compilation_mode"))
                    and _same_mode(x.get("cudagraph_mode"), dep.get("cudagraph_mode"))):
                P.append(f"{tag}: the worker's compilation {x.get('compilation_mode')} / cudagraph "
                         f"{x.get('cudagraph_mode')} != the recipe's deployed {dep.get('compilation_mode')} / "
                         f"{dep.get('cudagraph_mode')}")
            if OP not in (x.get("splitting_ops") or []):
                P.append(f"{tag}: the worker's splitting ops lack {OP}")
        # engagement line of this process
        P.sec = "guard"
        el = [d for d in eng if d.get("pid") == pid]
        if not any(d.get("event") == "engaged" and d.get("rank") == r for d in el):
            P.append(f"{tag}: no [mk_guard] engaged line of pid {pid}")
        # identity: oid -> index; admitted set
        idx_of, admitted, bad_id = {}, {}, []
        for x in recs:
            if x.get("t") != "admit":
                continue
            i = identity_index(x.get("sources"))
            ci = x.get("claims_index")
            if i is None or (ci is not None and ci != i):
                bad_id.append(x.get("owner"))
                continue
            idx_of[x.get("oid")] = i
            admitted.setdefault(i, []).append((bool(x.get("admitted")), x.get("owner")))
        if bad_id:
            P.append(f"{tag}: layer instances whose identity sources disagree / are missing: {bad_id[:4]}")
        ok_idx = {i for i, v in admitted.items() if len(v) == 1 and v[0][0]}
        dup = sorted(i for i, v in admitted.items() if len(v) > 1)
        if dup:
            P.append(f"{tag}: layer indices reached guard.admit from more than one instance: {dup[:8]}")
        if want - ok_idx:
            P.append(f"{tag}: claimed layers not admitted by the guard: {_fmt(want - ok_idx)}")
        if ok_idx - want:
            P.append(f"{tag}: unclaimed layers admitted (the kernel would run there): {_fmt(ok_idx - want)}")
        rep = reports.get((r, pid))
        if not isinstance(rep, dict):
            P.append(f"{tag}: no guard report guard.rank{r}.pid{pid}.json")
        else:
            decs = [d for d in rep.get("decisions") or [] if isinstance(d, dict)]
            adm_owner = {d.get("owner") for d in decs if d.get("admitted")}
            ref_owner = {d.get("owner") for d in decs if not d.get("admitted")}
            want_owner = {v[0][1] for i, v in admitted.items() if i in want and len(v) == 1}
            if want_owner - adm_owner or ref_owner & want_owner:
                P.append(f"{tag}: the guard report does not admit every claimed layer's owner "
                         f"({len(want_owner - adm_owner)} missing, {len(ref_owner & want_owner)} refused)")
            if served_ks is not None and any(os.path.abspath(str(d.get("ks"))) != os.path.abspath(served_ks)
                                             for d in decs):
                P.append(f"{tag}: guard decisions name another kernel_src than the served {served_ks}")
        # forwards, graphs, replays (every count from the raw lines)
        P.sec = "kernel"
        fwd = [x for x in recs if x.get("t") == "fwd"]
        orphans = [x for x in recs if x.get("t") == "orphan_call"]
        if orphans:
            P.append(f"{tag}: {len(orphans)} kernel runs outside any forward context")
        gcalls = {x.get("gid"): x.get("calls") for x in recs if x.get("t") == "graph" and x.get("gid") is not None}
        gfwd = {}
        for x in fwd:
            if x.get("graph") is not None:
                gfwd.setdefault(x["graph"], x)
        caps = {}       # v1-runner FULL graphs (CUDAGraphWrapper inside the forward context): by batch descriptor
        for x in fwd:
            if x.get("graph") is None and x.get("capture") and x.get("mode") == "FULL":
                caps.setdefault(x.get("desc"), []).append(x)
        per_w = {w: {"python": 0, "capture": 0, "replay": 0, "short": [], "unresolved": 0, "native_above_max": 0,
                     "n": 0, "zero": 0, "replay_unserved": 0} for w in widths}

        def served(x):
            t = x.get("ts")
            return (window is not None and isinstance(t, (int, float)) and not isinstance(t, bool)
                    and window[0] <= t <= window[1])
        outside, above, P_rank = {}, [], []

        def judge(w, cat, seq, ran):
            if w not in per_w:
                if ran:
                    outside[w] = outside.get(w, 0) + 1
                return
            pw = per_w[w]
            pw["n"] += 1
            if ran is None:
                pw["unresolved"] += 1
                return
            if not ran:
                pw["zero"] += 1
            got = [idx_of.get(o) for o in ran]
            if None in got or sorted(got) != layers:
                pw["short"].append((cat, seq, len([g for g in got if g is not None]),
                                    sorted(want - set(g for g in got if g is not None))[:6],
                                    len(got) - len(set(got))))
                return
            pw[cat] += 1

        unclaimed = {}
        for x in fwd:
            if x.get("kind") != "decode" or not _is_int(x.get("R")):
                # review M4: no kernel run in a step of a phase support.json does not claim (prefill / mixed /
                # target_verify / draft / idle) nor of an unknown kind / width (fail closed)
                k = x.get("kind")
                if x.get("calls") or x.get("cap_calls"):
                    if k == "decode":
                        unclaimed.setdefault("decode step of unknown width", []).append(x.get("seq"))
                    elif k not in claimed_kinds or k in ("unknown", None):
                        unclaimed.setdefault(f"unclaimed {k} step", []).append(x.get("seq"))
                    else:
                        W.append(f"{tag}: the kernel ran in a claimed {k} step (seq {x.get('seq')}): this leg judges "
                                 "decode steps only")
                continue
            w, mode = x["R"], x.get("mode")
            if x.get("graph") is not None:                     # run inside a graph capture (model runner v2 FULL)
                gc = gcalls.get(x["graph"])
                judge(w, "capture", x.get("seq"), None if gc is None else gc)
            elif x.get("capture") and mode == "FULL":            # v1 runner: the wrapper captured in the forward
                judge(w, "capture", x.get("seq"), x.get("cap_calls") or [])
            elif mode == "FULL" and not x.get("calls"):          # v1 runner: a replay inside the forward context
                c = caps.get(x.get("desc"))
                judge(w, "replay" if served(x) else "replay_unserved", x.get("seq"),
                      None if not c else (c[-1].get("cap_calls") or []))
            else:                                                # the python ran (eager / piecewise: the op split)
                ctx = x.get("ctx")
                if _is_int(ctx) and _is_int(max_context) and ctx > max_context:
                    if x.get("calls"):                           # the claims must have sent it native
                        above.append((w, x.get("seq"), ctx))
                    elif w in per_w:
                        per_w[w]["native_above_max"] += 1
                    continue
                judge(w, "python", x.get("seq"), x.get("calls") or [])
        unknown = 0
        for x in recs:
            if x.get("t") != "replay":
                continue
            gid = x.get("gid")
            f = gfwd.get(gid)
            if gid is None or gid not in gcalls:
                unknown += 1
            elif f is None:                                      # a graph captured outside a forward (pieces)
                if gcalls[gid]:
                    P_rank.append(f"{tag}: a replayed graph {gid} with kernel launches was captured outside any "
                                  "forward (its step is unknown)")
            elif f.get("kind") == "decode" and _is_int(f.get("R")):
                judge(f["R"], "replay" if served(x) else "replay_unserved",
                      f"replay of graph {gid} (captured at seq {f.get('seq')})", gcalls[gid])
            elif gcalls[gid]:
                P_rank.append(f"{tag}: the kernel is in a replayed {f.get('kind')} graph {gid} (not a decode step)")
        if unknown:
            P.append(f"{tag}: {unknown} graph replays of graphs this census did not see captured")
        for what, seqs in sorted(unclaimed.items()):
            P.append(f"{tag}: the kernel ran in {len(seqs)} forwards it may not run in: {what} (claimed phases "
                     f"{sorted(claimed_kinds)}; first seq {seqs[0]})")
        P += list(dict.fromkeys(P_rank))
        if above:
            P.append(f"{tag}: the kernel ran in {len(above)} eager decode steps above max_context {max_context} "
                     f"(first: width {above[0][0]} seq {above[0][1]} context {above[0][2]})")
        for w in widths:
            pw = per_w[w]
            counts[f"rank{r}.w{w}"] = {k: (len(v) if isinstance(v, list) else v) for k, v in pw.items()}
            counts[f"rank{r}.w{w}"]["launches_per_forward"] = L
            if pw["short"]:
                cat, seq, n, miss, dupn = pw["short"][0]
                P.append(f"{tag} width {w}: {len(pw['short'])} decode forwards without one kernel launch on every "
                         f"claimed layer (first: {cat} seq {seq}: {n}/{L} launches, missing {miss}, {dupn} repeated)")
            if pw["unresolved"]:
                P.append(f"{tag} width {w}: {pw['unresolved']} decode graphs whose captured launches are unknown "
                         "(no capture record of that graph)")
            for cat in ("python", "capture", "replay"):
                if not pw[cat]:
                    P.append(f"{tag} width {w}: no {cat} decode forward with {L}/{L} kernel launches"
                             + (" inside the request window" if cat == "replay" else ""))
        if outside:
            P.append(f"{tag}: the kernel ran at widths outside support.json {widths}: {sorted(outside)}")
        facts["ranks"][r] = {
            "engaged": any(d.get("event") == "engaged" and d.get("rank") == r for d in el),
            "refused": any(d.get("event") == "refused" and d.get("rank") == r for d in el),
            "admitted_claimed": len(ok_idx & want),
            "calls": sum(len(x.get("calls") or []) + len(x.get("cap_calls") or []) for x in fwd)
            + sum(len(v or []) for v in gcalls.values()) + len(orphans),
            "widths": {w: counts[f"rank{r}.w{w}"] for w in widths}}
    out["ok"] = not P
    out["sections"] = {k: list(v) for k, v in P.by_sec.items()}
    out["ranks"] = {str(k): v for k, v in rank_pid.items()}
    return out


# new: MKFIX7 (review M5)
def control_verdict(kind, ev, *, widths, world, ctl_w=None):
    """``(failed_as_required, shown)`` of a control leg's evaluation. A control shows something only when its server
    was healthy, answered every request and the binding / config / census checks passed; then the SPECIFIC failure
    must be shown -- ``control_not_engaged``: the guard refused on every rank, no rank engaged, no claimed layer
    admitted, zero kernel calls everywhere, decode steps seen at every claimed width; ``control_width``: the guard
    engaged and admitted as for the hand-back, every rank has decode forwards at ``ctl_w`` and none of them ran the
    kernel, every other width is complete, and every kernel problem is of width ``ctl_w``. Otherwise the control is
    inconclusive (``shown`` = why)."""
    why = []
    sec = ev.get("sections") or {}
    for s in ("setup", "binding", "config", "census"):
        if sec.get(s):
            why.append(f"{s}: {sec[s][0]}" + (f" (+{len(sec[s]) - 1})" if len(sec[s]) > 1 else ""))
    F = (ev.get("facts") or {}).get("ranks") or {}
    if not _is_int(world) or sorted(F) != list(range(world)):
        why.append(f"census ranks {sorted(F)} != the TP ranks of world {world}")
    widths = sorted(widths or [])
    if kind == "control_not_engaged":
        for r in sorted(F):
            f = F[r]
            if not f["refused"] or f["engaged"]:
                why.append(f"rank {r}: the guard did not refuse (refused {f['refused']}, engaged {f['engaged']})")
            if f["admitted_claimed"]:
                why.append(f"rank {r}: {f['admitted_claimed']} claimed layers admitted")
            if f["calls"]:
                why.append(f"rank {r}: {f['calls']} kernel calls")
            seen = [w for w in widths if (f["widths"].get(w) or {}).get("n")]
            if seen != widths:
                why.append(f"rank {r}: decode steps seen only at widths {seen} of {widths}")
        shown = (f"the guard refused on every rank ({len(F)}), no claimed layer admitted, 0 kernel calls in "
                 + ", ".join(f"{sum(F[r]['widths'][w]['n'] for r in F)} decode forwards at width {w}"
                             for w in widths if F and all(w in F[r]['widths'] for r in F)))
    elif kind == "control_width":
        if sec.get("guard"):
            why.append(f"guard: {sec['guard'][0]}")
        for r in sorted(F):
            fw = F[r]["widths"].get(ctl_w) or {}
            if not fw.get("n") or fw.get("zero") != fw.get("n"):
                why.append(f"rank {r} width {ctl_w}: {fw.get('zero')} of {fw.get('n')} decode forwards ran no kernel "
                           "(all of them must, and some must exist)")
            for w in widths:
                if w == ctl_w:
                    continue
                c = F[r]["widths"].get(w) or {}
                if c.get("short") or c.get("unresolved") or not all(c.get(k) for k in ("python", "capture", "replay")):
                    cc = {k: c.get(k) for k in ("python", "capture", "replay", "short", "unresolved")}
                    why.append(f"rank {r} width {w}: not complete ({cc})")
        other = [p for p in sec.get("kernel") or [] if not re.match(rf"rank \d+ width {ctl_w}:", p)]
        if other:
            why.append(f"kernel problems not of width {ctl_w}: {other[:2]}")
        if not any(re.match(rf"rank \d+ width {ctl_w}:", p) for p in sec.get("kernel") or []):
            why.append(f"no width {ctl_w} problem")
        shown = (f"width {ctl_w} ran no kernel in "
                 + ", ".join(f"rank {r}: {F[r]['widths'][ctl_w]['n']} decode forwards" for r in sorted(F)
                             if ctl_w in F[r]["widths"])
                 + f"; widths {[w for w in widths if w != ctl_w]} complete")
    else:
        return False, [f"unknown control {kind!r}"]
    return (not why), (why if why else shown)


# -- the GPU part -----------------------------------------------------------------------------------------------------

# new: MKFIX7
def _free_port():
    for p in range(PORT_BASE + (os.getpid() % PORT_SPAN), PORT_BASE + PORT_SPAN):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# new: MKFIX7
def _gpu_archs():
    try:
        p = subprocess.run(["rocminfo"], capture_output=True, text=True, timeout=60)
        m = re.search(r"gfx[0-9a-f]+", p.stdout)
        return m.group(0) if m else None
    except (OSError, subprocess.SubprocessError):
        return None


# new: MKFIX7
def _get(url, timeout=10):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status
    except (urllib.error.URLError, OSError, ValueError):
        return None


# new: MKFIX7
def _post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


# new: MKFIX7
def prompts(width, rnd):
    """``width`` prompts of PROMPT_LEN token ids (same length: prefilled together, decoded at R == width)."""
    return [[1000 + ((rnd * 7919 + i * 131 + j * 17) % 20000) for j in range(PROMPT_LEN)] for i in range(width)]


# new: MKFIX7
def _stop(proc):
    """Stop the process group this leg started (SIGINT, SIGTERM, SIGKILL)."""
    try:
        pg = os.getpgid(proc.pid)
    except OSError:
        return "gone"
    for sig, wait in ((signal.SIGINT, 90), (signal.SIGTERM, 30), (signal.SIGKILL, 30)):
        try:
            os.killpg(pg, sig)
        except OSError:
            return "gone"
        t0 = time.time()
        while time.time() - t0 < wait:
            if proc.poll() is not None:
                try:
                    os.killpg(pg, 0)
                except OSError:
                    return f"stopped by {sig.name}"
            time.sleep(1)
    return "still running after SIGKILL"


# new: MKFIX7 (review M6)
def _under(path, root):
    try:
        return os.path.commonpath([os.path.abspath(path), os.path.abspath(root)]) == os.path.abspath(root)
    except ValueError:
        return False


# new: MKFIX7 (review M6)
def site_entry(p):
    """An inherited PYTHONPATH entry the served processes may keep: absolute, inside a site-packages / dist-packages
    dir (the image's own install), outside this repository (never the judge's tree)."""
    parts = os.path.normpath(str(p)).split(os.sep)
    return (os.path.isabs(str(p)) and ("site-packages" in parts or "dist-packages" in parts)
            and not _under(str(p), GEAK))


# new: MKFIX7 (review M6)
def served_env(environ, plan, overlay, setup):
    """``(env, setup)``: the hermetic served env (ALLOW_ENV comment) and the complete setup part of it."""
    base = {k: v for k, v in environ.items() if k in ALLOW_ENV or k.startswith(ALLOW_ENV_PREFIXES)}
    setup = dict(setup)
    for k in INHERITED_SETUP_KEYS:
        if k in environ and k not in plan["env"]:
            setup[k] = environ[k]
    keep = [p for p in str(environ.get("PYTHONPATH") or "").split(os.pathsep) if p and site_entry(p)]
    setup["PYTHONPATH"] = os.pathsep.join([overlay] + list(dict.fromkeys(keep)))
    setup = {k: str(v) for k, v in setup.items() if k not in plan["env"]}
    return dict(base, **plan["env"], **setup), setup


# new: MKFIX7 (review M6)
def served_env_problems(st, plan, leg_dir):
    """The served env recorded in leg_start.json is ALLOW_ENV + regime (verbatim) + setup, PYTHONPATH the overlay first
    and then only ``site_entry`` paths."""
    P = []
    env = st.get("served_env")
    setup = st.get("setup_env") if isinstance(st.get("setup_env"), dict) else {}
    if not isinstance(env, dict):
        return ["leg_start.json has no served env record: the served processes' env is not shown"]
    for k, v in sorted(env.items()):
        if k in plan["env"]:
            if v != plan["env"][k]:
                P.append(f"served env {k}={v!r} != meta.regime.env's {plan['env'][k]!r}")
        elif k in setup:
            if v != setup[k]:
                P.append(f"served env {k} != leg_start.json's setup value")
        elif k in ALLOW_ENV or k.startswith(ALLOW_ENV_PREFIXES):
            continue
        elif k.startswith(FRAMEWORK_ENV_PREFIXES):
            P.append(f"served env has the framework / GPU-runtime key {k} that is neither meta.regime.env nor a "
                     "setup key (it changes what is served)")
        else:
            P.append(f"served env has {k}: not in the allowlist, meta.regime.env or the setup keys")
    for k in sorted(set(plan["env"]) - set(env)):
        P.append(f"served env lacks the regime key {k}")
    for k in sorted(set(setup) - set(env)):
        P.append(f"served env lacks the setup key {k}")
    pp = str(env.get("PYTHONPATH") or "").split(os.pathsep)
    if pp[0] != os.path.join(leg_dir, "overlay") or not all(site_entry(p) for p in pp[1:]):
        P.append(f"served env PYTHONPATH {pp[:4]} is not the leg's overlay followed only by site-packages entries "
                 "outside this repository")
    return P


# new: MKFIX7
def serve_leg(hb, leg_dir, meta, widths, gpu_ids, *, kind="deployed", health_timeout=None):
    """GPU: one server start of hand-back copy ``hb`` (kernel_src + support.json), the requests, shutdown. Writes
    ``leg_start.json`` / ``server.log`` / ``census/`` / ``guard/`` / ``leg_end.json`` under ``leg_dir``. Returns the
    leg_end record."""
    plan = serve_plan(meta)
    os.makedirs(leg_dir)
    for d in ("census", "guard", "vllm_cache", "inductor_cache", "triton_cache"):
        os.makedirs(os.path.join(leg_dir, d))
    ks = os.path.join(hb, "kernel_src")
    ov = os.path.join(leg_dir, "overlay")
    os.makedirs(ov)
    shutil.copy2(CENSUS_SRC, os.path.join(ov, CENSUS_MODULE + ".py"))
    _write_json(os.path.join(ov, CENSUS_MODULE + ".out.json"), {"out": os.path.join(leg_dir, "census")})   # m6
    steps, ov_sha = [], _sha_file(OVERLAY_SETUP)
    for args in (["add-installer", "--overlay", ov, "--id", CENSUS_MODULE, "--module", CENSUS_MODULE],
                 ["add-declared-bind", "--overlay", ov, "--ks", ks]):
        p = subprocess.run([sys.executable, "-B", OVERLAY_SETUP] + args, capture_output=True, text=True,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        steps.append({"args": args, "rc": p.returncode, "out": (p.stdout + p.stderr)[-600:]})
    port = _free_port()
    cmd = ["vllm", "serve", plan["model"]] + plan["flags"] + ["--host", "127.0.0.1", "--port", str(port)]
    setup = {"PYTHONDONTWRITEBYTECODE": "1", "VLLM_CACHE_ROOT": os.path.join(leg_dir, "vllm_cache"),
             "TORCHINDUCTOR_CACHE_DIR": os.path.join(leg_dir, "inductor_cache"),
             "TRITON_CACHE_DIR": os.path.join(leg_dir, "triton_cache"),
             "MK_GUARD_REPORT": os.path.join(leg_dir, "guard"),
             "MK_TASK_DIR": hb, "TVM_FFI_DISABLE_TORCH_C_DLPACK": "1"}
    gl = gpu_list(gpu_ids)
    if gl:
        setup.update(HIP_VISIBLE_DEVICES=",".join(gl), CUDA_VISIBLE_DEVICES=",".join(gl))
    ga = _gpu_archs()
    if ga:
        setup["GPU_ARCHS"] = ga
    env, setup = served_env(os.environ, plan, ov, setup)       # review M6: hermetic (never over a regime key)
    start = {"schema": START_SCHEMA, "leg": kind, "handback_copy": hb, "served_kernel_src": ks,
             "kernel_src_sha256": FG.tree_sha(ks), "serve_flags": plan["flags"],
             "regime_env": plan["env"], "setup_env": setup, "served_env": env, "cmd": cmd, "gpu_ids": gpu_ids,
             "widths": widths,
             "cache_entries_at_start": sum(len(os.listdir(os.path.join(leg_dir, d)))
                                           for d in ("vllm_cache", "inductor_cache", "triton_cache")),
             "census_sha256": _sha_file(os.path.join(ov, CENSUS_MODULE + ".py")), "bind": "add-declared-bind",
             "overlay_setup": OVERLAY_SETUP,
             "overlay_setup_sha256": ov_sha if ov_sha == _sha_file(OVERLAY_SETUP) else "changed during the steps",
             "overlay_steps": steps,
             "overlay_manifest": _json(os.path.join(ov, "_overlay_manifest.json")), "plan_problems": plan["problems"],
             "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    _write_json(os.path.join(leg_dir, "leg_start.json"), start)
    end = {"schema": END_SCHEMA, "leg": kind, "health": False, "requests": [], "why": None}
    world = serve_world(plan["flags"])
    gp = [] if world and len(gl) >= world else [f"GPU ids {gl} fewer than the world {world} (review m7)"]
    if plan["problems"] or gp or any(s["rc"] for s in steps):
        end["why"] = f"not started: {plan['problems'] or gp or [s for s in steps if s['rc']]}"
        end["kernel_src_sha256"] = FG.tree_sha(ks)
        _write_json(os.path.join(leg_dir, "leg_end.json"), end)
        return end
    t0 = time.time()
    cwd = leg_dir + ".cwd"          # review m6: the server's cwd is an empty dir outside the evidence
    os.makedirs(cwd)
    with open(os.path.join(leg_dir, "server.log"), "w") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, cwd=cwd,
                                start_new_session=True)
    end["server_pid"] = proc.pid
    url = f"http://127.0.0.1:{port}"
    try:
        lim = health_timeout or HEALTH_TIMEOUT
        while time.time() - t0 < lim:
            if proc.poll() is not None:
                end["why"] = f"the server exited ({proc.returncode}) before it was healthy"
                break
            if _get(url + "/health") == 200:
                end["health"] = True
                break
            time.sleep(5)
        else:
            end["why"] = f"not healthy after {lim} s"
        end["health_s"] = round(time.time() - t0, 1)
        if end["health"]:
            tw0 = time.time()
            for rnd in range(ROUNDS):
                for w in widths:
                    q = {"width": w, "round": rnd, "ok": False}
                    t1 = time.time()
                    try:
                        r = _post(url + "/v1/completions", {"model": plan["model"], "prompt": prompts(w, rnd),
                                                            "max_tokens": MAX_TOKENS, "temperature": 0,
                                                            "ignore_eos": True}, REQUEST_TIMEOUT)
                        ch = r.get("choices") or []
                        q.update(ok=True, choices=len(ch), finish=sorted({str(c.get("finish_reason")) for c in ch}),
                                 completion_tokens=(r.get("usage") or {}).get("completion_tokens"))
                    except Exception as e:  # noqa: BLE001 -- recorded, judged by evaluate
                        q["error"] = f"{type(e).__name__}: {e}"[:300]
                    q["seconds"] = round(time.time() - t1, 2)
                    end["requests"].append(q)
            end["request_window"] = [tw0, time.time()]     # review m4
    finally:
        end["shutdown"] = _stop(proc)
        end["returncode"] = proc.poll()
        end["seconds"] = round(time.time() - t0, 1)
        end["kernel_src_sha256"] = FG.tree_sha(ks)
        end["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _write_json(os.path.join(leg_dir, "leg_end.json"), end)
    return end


# new: MKFIX7
def copy_handback(handback, dst):
    """The served copy: ``kernel_src`` (no caches) + ``support.json`` (the guard reads it next to kernel_src)."""
    os.makedirs(dst)
    shutil.copytree(os.path.join(handback, "kernel_src"), os.path.join(dst, "kernel_src"),
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if os.path.isfile(os.path.join(handback, "support.json")):
        shutil.copy2(os.path.join(handback, "support.json"), os.path.join(dst, "support.json"))
    return dst


# new: MKFIX7
def run(handback, meta, support, build, work, gpu_ids, *, expected_sha, gated_sha=None, rewrite=None, serve=None,
        controls="after_pass", only=None, judge_manifest=None):
    """The leg (module doc): ``{"problems", "evidence", "legs"}``; ``evidence`` is set only when the deployed leg
    passed AND both controls failed. ``expected_sha``: the delivered kernel_src tree sha the CPU part of the check
    validated (``handback_check.check``'s ``now``, bound to ut_result and the accepting verdict) -- the hand-back's
    kernel_src must have it when the leg starts and when it ends (review M2); ``gated_sha`` / ``rewrite``: the gated
    sha and whether a K2 delivery rewrite tied delivered to gated (``rewrite_problems``), recorded in the evidence.
    ``serve(hb, leg_dir, meta, widths, gpu_ids, kind=)`` replaces ``serve_leg`` (tests). ``controls``: ``after_pass``
    (default: only after a passing deployed leg) | ``always``. ``only``: run just these legs (a CLI re-run; the result
    is never evidence). ``judge_manifest``: the manifest holding overlay_setup.py's pin (default: this judge's; the
    CLI's ``--judge-manifest`` for a GPU proof before a re-pin -- named in the evidence, with a warning)."""
    serve = serve or serve_leg
    judge_manifest = judge_manifest or JUDGE_MANIFEST
    work = os.path.abspath(work)
    support = support if isinstance(support, dict) else {}
    layers = support.get("layers") or []
    widths = sorted({int(x) for x in support.get("widths") or [] if _is_int(x)})
    tp = support.get("tp") or []
    em = (build or {}).get("engine_mode") if isinstance(build, dict) else None
    deployed = em.get("deployed") if isinstance(em, dict) else None
    bind_file = ((meta.get("candidate_bind") or {}).get("file"))
    res = {"problems": [], "warnings": [], "evidence": None, "legs": {}, "work": work}
    P = res["problems"]
    if os.path.abspath(judge_manifest) != os.path.abspath(OWN_MANIFEST):
        res["warnings"].append(f"overlay_setup.py is held to {judge_manifest}, not the judge's own manifest "
                               f"{OWN_MANIFEST}")
    if os.path.exists(work) and os.listdir(work):
        P.append(f"the leg work dir {work} is not empty (evidence is never reused)")
        return res
    hb_ks = os.path.join(handback, "kernel_src")
    if not (isinstance(expected_sha, str) and expected_sha):
        P.append("no expected kernel_src sha: the leg is bound to the tree the CPU part of the check validated "
                 "(fail closed)")
        return res
    hb_sha = FG.tree_sha(hb_ks) if os.path.isdir(hb_ks) else None
    if hb_sha != expected_sha:
        P.append(f"the hand-back's kernel_src is {str(hb_sha)[:12]} at the leg's start, not the validated "
                 f"{expected_sha[:12]}: refused")
        return res
    plan = serve_plan(meta)
    pre = list(plan["problems"])
    world = serve_world(plan["flags"])          # review m5: the served world, which support.json must claim
    if world is None or not isinstance(tp, list) or world not in tp:
        pre.append(f"the serve flags' tensor-parallel size {world} is not in support.json tp {tp}")
    gl = gpu_list(gpu_ids)                      # review m7: never the node's default GPUs
    if not world or len(gl) < world:
        pre.append(f"GPU ids {gl} are fewer than the world {world}: refused (an empty set would serve on any GPU)")
    pre += census_reference_problems(hb_ks)     # review m6
    if pre:
        P += pre
        return res
    os.makedirs(work, exist_ok=True)

    def one(kind, hb, sha):
        leg_dir = os.path.join(work, kind)
        try:
            serve(hb, leg_dir, meta, widths, gpu_ids, kind=kind)
        except Exception as e:  # noqa: BLE001 -- the leg failed to run: judged as missing evidence
            res["warnings"].append(f"{kind}: the server leg raised {type(e).__name__}: {e}")
        ev = evaluate(leg_dir, meta=meta, layers=layers, widths=widths, world=world, deployed=deployed,
                      served_sha=sha, served_ks=os.path.join(hb, "kernel_src"),
                      max_context=support.get("max_context"), phases=support.get("phases"),
                      judge_manifest=judge_manifest)
        res["legs"][kind] = {"ok": ev["ok"], "problems": list(ev["problems"]), "counts": ev["counts"],
                             "warnings": ev["warnings"], "dir": leg_dir, "served_sha": sha}
        return ev

    legs = list(only or LEGS)
    dep_ok = None
    if "deployed" in legs:
        hb = copy_handback(handback, os.path.join(work, "hb", "deployed"))
        ev = one("deployed", hb, expected_sha)
        dep_ok = ev["ok"]
        P += [f"deployed: {p}" for p in ev["problems"]]
        res["warnings"] += ev["warnings"]
    ctl_w = widths[-1] if widths else None
    for kind in [k for k in CONTROLS if k in legs]:
        if dep_ok is False and controls != "always":
            res["legs"][kind] = {"skipped": "the deployed leg failed"}
            continue
        hb = os.path.join(work, "hb", kind)
        cp = control_copy(handback, hb, kind, bind_file, width=ctl_w)
        if cp:
            P += [f"{kind}: could not be built: {p}" for p in cp]
            res["legs"][kind] = {"built": False, "problems": cp}
            continue
        ev = one(kind, hb, FG.tree_sha(os.path.join(hb, "kernel_src")))
        ok_fail, shown = False, None
        if ev["ok"]:
            P.append(f"{kind}: the control PASSED the leg (it must fail): the leg cannot tell a kernel that does not "
                     "run from one that does")
        else:     # review M5: failed for ITS reason on a healthy, bound server -- else inconclusive (the leg fails)
            ok_fail, shown = control_verdict(kind, ev, widths=widths, world=world, ctl_w=ctl_w)
            if not ok_fail:
                P.append(f"{kind}: inconclusive (the control failed, but not as required): {shown[:4]}")
        res["legs"][kind].update(failed_as_required=ok_fail, shown=shown)
        res["legs"][kind]["control_width"] = ctl_w if kind == "control_width" else None
    end_sha = FG.tree_sha(hb_ks) if os.path.isdir(hb_ks) else None
    if end_sha != expected_sha:
        P.append(f"the hand-back's kernel_src changed during the leg ({expected_sha[:12]} -> {str(end_sha)[:12]}): the "
                 "evidence is of no validated tree")
    if only is None and not P and all(k in res["legs"] and not res["legs"][k].get("skipped") for k in LEGS):
        res["evidence"] = {"schema": START_SCHEMA, "work": work, "kernel_src_sha256": expected_sha,
                           "delivered_kernel_src_sha256": expected_sha, "gated_kernel_src_sha256": gated_sha,
                           "delivery_rewrite": rewrite, "judge_manifest": judge_manifest,
                           "counts": res["legs"]["deployed"]["counts"],
                           "controls_failed": {k: res["legs"][k]["shown"] for k in CONTROLS}}
    elif only is not None and not P:
        P.append(f"only legs {legs} were run: not a complete deployed-mode leg (no evidence)")
    return res


# new: MKFIX7
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="GPU: run the leg on a hand-back (inside the GPU lease)")
    r.add_argument("--handback", required=True)
    r.add_argument("--task", required=True)
    r.add_argument("--work", required=True)
    r.add_argument("--gpu-ids", required=True)
    r.add_argument("--build", help="a model-build JSON (default: handback_check.run_model_build in this env)")
    r.add_argument("--expected-sha", required=True, help="the delivered kernel_src tree sha the CPU check validated")
    r.add_argument("--gated-sha", default=None)
    r.add_argument("--controls", choices=("after_pass", "always"), default="after_pass")
    r.add_argument("--only", action="append", choices=LEGS)
    r.add_argument("--judge-manifest", default=None, help="the manifest holding overlay_setup.py's pin (default: the "
                   "judge's own; a GPU proof before a re-pin -- named in the evidence)")
    r.add_argument("--out", required=True)
    e = sub.add_parser("evaluate", help="CPU: re-judge one leg dir from its raw files")
    e.add_argument("--leg-dir", required=True)
    e.add_argument("--handback", required=True)
    e.add_argument("--task", required=True)
    e.add_argument("--build", required=True)
    e.add_argument("--served-sha", required=True)
    e.add_argument("--served-ks", default=None)
    e.add_argument("--judge-manifest", default=None)
    e.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    meta = _json(os.path.join(a.task, "meta.json"), {}) or {}
    support = _json(os.path.join(a.handback, "support.json"), {}) or {}
    if a.cmd == "run":
        if a.build:
            build = _json(a.build)
        else:
            import handback_check as HC
            build = HC.run_model_build(a.handback, meta)
            _write_json(a.out + ".build.json", build)
        res = run(a.handback, meta, support, build, a.work, a.gpu_ids, expected_sha=a.expected_sha,
                  gated_sha=a.gated_sha, controls=a.controls, only=a.only, judge_manifest=a.judge_manifest)
    else:
        build = _json(a.build)
        em = (build or {}).get("engine_mode") or {}
        res = evaluate(a.leg_dir, meta=meta, layers=support.get("layers"), widths=support.get("widths"),
                       world=serve_world(serve_plan(meta)["flags"]),
                       deployed=em.get("deployed"), served_sha=a.served_sha, served_ks=a.served_ks,
                       max_context=support.get("max_context"), phases=support.get("phases"),
                       judge_manifest=a.judge_manifest)
    _write_json(a.out, res)
    print("DEPLOYED_LEG: " + json.dumps({"ok": not res["problems"], "problems": len(res["problems"]),
                                         "evidence": bool(res.get("evidence"))}))
    return 0 if not res["problems"] else 1


if __name__ == "__main__":
    sys.exit(main())
