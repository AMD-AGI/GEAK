"""Hooks of a stage task dir (``stage_scaffold.py build``), vendored into it and pinned.

A stage task is one stage of a layer contract as an op task of the multi-rank harness: the layer
of the layer task is built once per rank (``cases_vllm.LayerEnv``, from the layer task's own
``layer_weights/`` and ``reference_io/``, which are pinned by absolute path, never copied), and a
case calls ``meta.target_callable(layer, **inputs)``: the native stage function from the
contract's ``ref_stages.STAGE_IO`` on the baseline leg, ``kernel_src/mk_stage.py:run`` on the
candidate leg.

    STAGE_IO = {"<stage id>": {
        "inputs": fn(S, i, r) -> {name: tensor},  # rank r's inputs at captured step i, deployed dtype
        "ref": fn(S, i, X, r) -> outputs,         # float64 outputs of rank r; X = {rank: inputs}
        "native": fn(layer, **inputs) -> outputs, # the framework's own code for the stage
        "kv": bool,                               # runs on the step's KV cache: call(..., kv=DecodeKV)
    }}

A stage that writes the current token into the KV cache declares it in stages.json:
``"kv_write": {"numerics": {"tol": ...}, "layout": {"kv_strides": {"page", "head", "pos", "v_offset"},
"kv_fmt", "kv_heads", "qk", "v", "block_size"}}`` and gives ``STAGE_IO[sid]["kv_ref"](S, i, X, r) ->
(K [rows, kv_heads, qk], V [rows, kv_heads, v])`` float64, what the step must write. Before every
call (eager, random, graph replay) the step's cache is put back to its captured state; after it, the
current token's slot is read back through the layout (only the slot, not the cache) and appended as
output ``kv_slot`` (judged against ``kv_ref`` at ``kv_write.numerics``), and the count of cache bytes
changed anywhere else as ``kv_untouched`` (exact: 0). A stage that writes nothing, the wrong slot or
anywhere else fails like a wrong output. ``MK_STAGE_SKIP_KV_WRITE=1`` puts the cache back before the
read (the smoke's and the gate's negative: a stage that skips the write must FAIL).

A layer replayed per KV cache (``cases_vllm.LayerEnv.caches``: several caches, or one registered by
prefix) gives a ``kv: True`` stage the step's ``MultiKV`` (every cache seeded from its own captured pages)
and every stage call the forward context of ``LayerEnv.forward_context`` (caches bound, per-cache metadata
built for the call, before a graph capture for the replay and timing cases); such a stage declares
``kv_write_skip`` (a ``kv_write`` of one cache layout is refused at setup): without a reset, each call
writes its own slots before it reads them.

``S`` is the ``contract_stage.Session`` of the layer task. ``X`` holds every rank's inputs when the
stage's ``tp`` > 1 (a reduction across ranks), else only rank r's. Random draws redraw every
floating-point input at the same shape, dtype and RMS, except the ``stages.json`` inputs marked
``"draw": "keep"``; an input whose ``rank`` starts with ``all`` gets the same draw on every rank.

Correctness is against float64: ``compare_call`` returns the outputs followed by their references,
and ``h.correct`` (set in ``setup``) compares output k with reference k at the stage's numerics
for that output (``contract_stage.compare``). The reported error is err / tol, so ``meta.tol`` is
1; an exact output (``max_abs: 0``) reports its count of differing elements. Checks: eager on
``eager_per_sig`` captured steps per sig, random draws, graph replay at the largest sig,
independence; no sequence.

On the candidate leg (``target_callable`` resolves outside ``mk_stage_native``) the native stage is
fenced off: every ``STAGE_IO`` native and ``mk_stage_native.NATIVE`` entry raises, and so does a
forward of any module of the layer. ``MK_STAGE_ALLOW_NATIVE=1`` lifts the fence; only the smoke
copies whose candidate is the native stage on purpose set it.

Stage inputs (docs/ut_lite_design.md §4): ``chained`` (default) -- eager cases take the layer's own boundary
values at the step (``STAGE_IO.inputs`` on the layer task's reference), random / replay / independence redraw
them; ``independent`` (``MK_STAGE_INPUTS=independent``, ``stage_gate.py check --inputs independent``) -- every
case, eager included, draws its floating-point inputs at the port's shape, dtype and RMS from a fixed seed
(``redraw``; integer and ``draw: keep`` ports as chained), so no boundary value of the layer reaches the stage;
the float64 reference is computed on the same draws.
"""

from __future__ import annotations

import importlib.util
import math
import os
import re
import sys

_D = os.path.dirname(os.path.abspath(__file__))
NATIVE_MODULE = "mk_stage_native"
ALLOW_NATIVE = "MK_STAGE_ALLOW_NATIVE"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cv = _load(os.path.join(_D, "cases_vllm.py"), "_stage_cases_vllm")
# D (stage_scaffold.py smoke, --share-weights): a live-prefix layer task's layer-L weights come from the smoke's
# in-memory holder (weights_share.py, HIP IPC, never a file) instead of one checkpoint vehicle per pool rank; the
# vehicle stays the fallback on any miss. Only a smoke sets MK_WEIGHTS_SHARE: everywhere else nothing changes.
WEIGHTS_SHARE_ENV = "MK_WEIGHTS_SHARE"
if os.environ.get(WEIGHTS_SHARE_ENV) and os.path.isfile(os.path.join(_D, "weights_share.py")):
    cv._load = _load(os.path.join(_D, "weights_share.py"), "_stage_weights_share").wrap_loader(cv._load)
# The layer-harness module of each framework (frameworks.Framework.cases_module), vendored next to this file.
CASES_MODULES = {"vllm": "cases_vllm", "sglang": "cases_sglang"}


def cases_module(framework="vllm"):
    """The vendored layer-harness module of ``framework`` (vLLM: the module loaded above)."""
    name = CASES_MODULES[str(framework or "vllm").lower()]
    if name == "cases_vllm":
        return cv
    mod = sys.modules.get(f"_stage_{name}")
    return mod if mod is not None else _load(os.path.join(_D, f"{name}.py"), f"_stage_{name}")


def slug(stage_id):
    return "s_" + re.sub(r"\W", "_", str(stage_id))


def as_tuple(out, torch):
    return tuple(cv.leaves(out, torch))


def resolve(dotted):
    import importlib
    mod, _, attr = dotted.partition(":")
    obj = importlib.import_module(mod)
    for part in attr.split("."):
        if part:
            obj = getattr(obj, part)
    return obj


STAGE_INPUTS_ENV = "MK_STAGE_INPUTS"
INDEPENDENT_SEED = 7_000_000


def independent_inputs():
    """``MK_STAGE_INPUTS=independent``: eager cases draw their inputs too (see the module docstring)."""
    return os.environ.get(STAGE_INPUTS_ENV, "chained") == "independent"


def draw_seed(seed, index, rank, replicated):
    return (int(seed) * 1000003 + int(index) * 7919 + (0 if replicated else int(rank) + 1)) % (2 ** 62)


def redraw(inputs, specs, seed, rank, torch):
    """``inputs`` with every floating-point tensor redrawn (same shape, dtype, RMS) unless its spec
    says ``"draw": "keep"``; deterministic in (seed, input index, rank unless replicated)."""
    by_name = {s.get("name"): s for s in specs or []}
    out = {}
    for k, (name, t) in enumerate(sorted(inputs.items())):
        s = by_name.get(name) or {}
        if not torch.is_tensor(t) or not t.is_floating_point() or s.get("draw") == "keep":
            out[name] = t
            continue
        rep = str(s.get("rank", "")).strip().lower().startswith("all")
        g = torch.Generator().manual_seed(draw_seed(seed, k, rank, rep))
        rms = float(t.float().pow(2).mean().sqrt()) if t.numel() else 1.0
        x = torch.randn(tuple(t.shape), generator=g, dtype=torch.float32)
        out[name] = (x * max(rms, 1e-3)).to(dtype=t.dtype)
    return out


def output_numerics(stage):
    """[(name, numerics)] in stages.json output order."""
    import contract_stage as CS
    return [(o["name"], CS.stage_numerics(stage, o["name"])) for o in stage.get("outputs") or []]


def make_correct(torch, numerics):
    """``h.correct`` for ``compare_call`` outputs: (outputs..., refs...) against nothing else."""
    import contract_stage as CS

    def correct(out, _ref, _tol):
        po = list(out) if isinstance(out, (tuple, list)) else [out]
        n = len(numerics)
        if len(po) != 2 * n:
            return False, float("inf")
        ok, worst = True, 0.0
        names = [name for name, _ in numerics]
        for (name, num), o, r in zip(numerics, po[:n], po[n:]):
            try:
                if num.get("index_set_scores"):
                    # per-place scores of an index-set output: aligned with that output's own selection
                    of = (num["index_set_scores"] or {}).get("of")
                    k, e = CS.compare_index_scores(o.detach(), po[names.index(of)].detach(), r.to(o.device), num)
                else:
                    k, e = CS.compare(o.detach(), r.to(o.device), num)
            except Exception:
                return False, float("inf")
            e = e if (num.get("max_abs") == 0.0 or num.get("index_set")) else e / float(num["tol"])
            if not math.isfinite(e):
                k, e = False, float("inf")
            ok, worst = ok and k, max(worst, e)
        return ok, worst

    return correct


# ---------------------------------------------------------------------------
# KV write of the current token (stages.json ``kv_write``)
# ---------------------------------------------------------------------------

SKIP_KV_WRITE = "MK_STAGE_SKIP_KV_WRITE"   # negative control: the cache is put back after the call
KV_SLOT, KV_UNTOUCHED = "kv_slot", "kv_untouched"
TIMING = "timing"                          # third element of a timing case's args key: (i, seed, "timing")


def timing_key(key):
    """A stage_args key ``(i, seed)`` marked as a timing case."""
    return tuple(key or (None, None))[:2] + (TIMING,)


def is_timing_key(key):
    return isinstance(key, tuple) and len(key) > 2 and key[2] == TIMING
KV_FMT_BYTES = {"bf16": 2, "fp16": 2, "fp8_e4m3fnuz": 1, "fp8_e4m3": 1}
# a NaN of each cache format, as one repeated byte (bf16 / fp16 0xFFFF, e4m3fnuz 0x80, OCP e4m3 0x7F)
POISON = {"bf16": 0xFF, "fp16": 0xFF, "fp8_e4m3fnuz": 0x80, "fp8_e4m3": 0x7F}
STRIDE_KEYS = ("page", "head", "pos", "v_offset")


def kv_layout(kv_write):
    """The validated ``kv_write.layout`` (``contract_stage.kv_write_layout``): how the current token's
    K / V sit in the cache the stage writes (K[page, head, pos, 0:qk] at page*page + head*head +
    pos*pos elements, V at v_offset past it)."""
    import contract_stage as CS
    return CS.kv_write_layout(kv_write)


def kv_slot_offsets(slots, lay):
    """Byte offsets ``[rows][heads][qk + v]`` of the current token's K then V in the cache, and the
    rows that write (a padding row has slot < 0 and writes nothing)."""
    import contract_stage as CS
    es = KV_FMT_BYTES[lay["kv_fmt"]]
    st, B = lay["kv_strides"], int(lay["block_size"])
    offs, valid = [], []
    for s in slots:
        s = int(s)
        valid.append(s >= 0)
        page, pos = (s // B, s % B) if s >= 0 else (0, 0)
        heads = []
        for g in range(int(lay["kv_heads"])):
            base = page * st["page"]
            heads.append([(base + e) * es for e in CS.kv_elem_offsets(lay, g, pos, "k")]
                         + [(base + e) * es for e in CS.kv_elem_offsets(lay, g, pos, "v")])
        offs.append(heads)
    return offs, valid


class KVSlot:
    """Per decode batch: the pristine cache, the byte index of the current token's K / V and the mask
    of the bytes the step may write; ``read`` / ``untouched`` are tensor ops only (graph capturable)."""

    def __init__(self, cache, slots, lay, torch):
        self.lay, self.cache = lay, cache
        self.pristine = cache.clone()
        offs, self.valid = kv_slot_offsets(slots, lay)
        es = KV_FMT_BYTES[lay["kv_fmt"]]
        idx = torch.tensor(offs, dtype=torch.int64, device=cache.device)          # [rows, H, qk+v]
        self.idx = (idx.unsqueeze(-1) + torch.arange(es, device=cache.device)).reshape(-1)
        self.shape = tuple(idx.shape)
        mask = torch.zeros(cache.numel() * cache.element_size(), dtype=torch.bool, device=cache.device)
        rows = [r for r, v in enumerate(self.valid) if v]
        if rows:
            mask[idx[rows].reshape(-1, 1).add(torch.arange(es, device=cache.device)).reshape(-1)] = True
        self.mask = mask
        # A captured cache may already hold the current token (pages recorded after the write): the
        # slot the step writes is poisoned with the format's NaN, so a stage that skips the write, or
        # reads the slot before writing it, fails on every case and not only on redrawn inputs.
        self._bytes(self.pristine)[mask] = POISON[lay["kv_fmt"]]
        self.keep = torch.tensor([1.0 if v else 0.0 for v in self.valid], dtype=torch.float32,
                                 device=cache.device).view(-1, 1, 1)

    def _bytes(self, t):
        return t.reshape(-1).view(__import__("torch").uint8)

    def reset(self):
        self.cache.copy_(self.pristine)

    def read(self):
        torch = __import__("torch")
        raw = self._bytes(self.cache).index_select(0, self.idx)
        dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp8_e4m3fnuz": torch.float8_e4m3fnuz,
              "fp8_e4m3": torch.float8_e4m3fn}[self.lay["kv_fmt"]]
        return raw.view(dt).to(torch.float32).view(self.shape) * self.keep

    def untouched(self):
        """Bytes changed outside the current token's K / V (must be 0), as a 1-element float32."""
        torch = __import__("torch")
        changed = (self._bytes(self.cache) != self._bytes(self.pristine)) & ~self.mask
        return changed.sum().to(torch.float32).view(1)


def kv_slot_offsets_split(slots, lay):
    """``kv_slot_offsets`` for a cache whose V lives in a second buffer (``layout.v_strides``): byte
    offsets ``[rows][heads][qk]`` into the K buffer and ``[rows][heads][v]`` into the V buffer."""
    es = KV_FMT_BYTES[lay["kv_fmt"]]
    st, vs, B = lay["kv_strides"], lay["v_strides"], int(lay["block_size"])
    koffs, voffs, valid = [], [], []
    for s in slots:
        s = int(s)
        valid.append(s >= 0)
        page, pos = (s // B, s % B) if s >= 0 else (0, 0)
        kh, vh = [], []
        for g in range(int(lay["kv_heads"])):
            kb = page * st["page"] + g * st["head"] + pos * st["pos"]
            vb = page * vs["page"] + g * vs["head"] + pos * vs["pos"]
            kh.append([(kb + j) * es for j in range(int(lay["qk"]))])
            vh.append([(vb + j) * es for j in range(int(lay["v"]))])
        koffs.append(kh)
        voffs.append(vh)
    return koffs, voffs, valid


class KVSlotSplit:
    """``KVSlot`` for a K buffer and a separate V buffer (SGLang's token pool: K ``[rows, H, qk]`` and
    V ``[rows, H, v]``, page size 1): the same reset / read / untouched contract over both."""

    def __init__(self, buffers, slots, lay, torch):
        self.lay = lay
        self.k, self.v = buffers
        self.pristine = (self.k.clone(), self.v.clone())
        koffs, voffs, self.valid = kv_slot_offsets_split(slots, lay)
        es = KV_FMT_BYTES[lay["kv_fmt"]]
        ar = torch.arange(es, device=self.k.device)
        rows = [r for r, v in enumerate(self.valid) if v]
        self.idx, self.mask = [], []
        for buf, offs in ((self.k, koffs), (self.v, voffs)):
            idx = torch.tensor(offs, dtype=torch.int64, device=buf.device)          # [rows, H, n]
            self.idx.append((idx.unsqueeze(-1) + ar).reshape(-1))
            mask = torch.zeros(buf.numel() * buf.element_size(), dtype=torch.bool, device=buf.device)
            if rows:
                mask[idx[rows].reshape(-1, 1).add(ar).reshape(-1)] = True
            self.mask.append(mask)
        self.shape = (len(slots), int(lay["kv_heads"]), int(lay["qk"]) + int(lay["v"]))
        self.kshape = (len(slots), int(lay["kv_heads"]), int(lay["qk"]))
        self.vshape = (len(slots), int(lay["kv_heads"]), int(lay["v"]))
        for t, m in zip(self.pristine, self.mask):
            self._bytes(t)[m] = POISON[lay["kv_fmt"]]
        self.keep = torch.tensor([1.0 if v else 0.0 for v in self.valid], dtype=torch.float32,
                                 device=self.k.device).view(-1, 1, 1)

    def _bytes(self, t):
        return t.reshape(-1).view(__import__("torch").uint8)

    def reset(self):
        self.k.copy_(self.pristine[0])
        self.v.copy_(self.pristine[1])

    def read(self):
        torch = __import__("torch")
        dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp8_e4m3fnuz": torch.float8_e4m3fnuz,
              "fp8_e4m3": torch.float8_e4m3fn}[self.lay["kv_fmt"]]
        k = self._bytes(self.k).index_select(0, self.idx[0]).view(dt).to(torch.float32).view(self.kshape)
        v = self._bytes(self.v).index_select(0, self.idx[1]).view(dt).to(torch.float32).view(self.vshape)
        return torch.cat([k, v], dim=-1) * self.keep

    def untouched(self):
        torch = __import__("torch")
        n = None
        for cur, pr, m in zip((self.k, self.v), self.pristine, self.mask):
            c = ((self._bytes(cur) != self._bytes(pr)) & ~m).sum()
            n = c if n is None else n + c
        return n.to(torch.float32).view(1)


def kv_ref_tensor(kv_ref_out, valid, torch):
    """``STAGE_IO[sid]["kv_ref"]``'s ``(K [rows, H, qk], V [rows, H, v])`` float64 as one
    ``[rows, H, qk + v]`` tensor, padding rows zeroed."""
    k, v = kv_ref_out
    if v is None:   # a latent cache (layout v 0): K only
        v = k.new_zeros(tuple(k.shape[:2]) + (0,))
    t = torch.cat([k.to(torch.float64), v.to(torch.float64)], dim=-1)
    keep = torch.tensor([1.0 if x else 0.0 for x in valid], dtype=torch.float64).view(-1, 1, 1)
    return t * keep.to(t.device)


class NativeFenced(RuntimeError):
    pass


def fence_native(stage_io, layer):
    """Make every way to the native stage raise in this process; returns the hook handles."""
    def trap(what):
        def f(*_a, **_k):
            raise NativeFenced(f"the candidate called {what}: a stage kernel may read the layer's weights, "
                               f"not run the framework's code (AUTHORING.md)")
        return f

    for sid, io in stage_io.items():
        io["native"] = trap(f"the native stage {sid}")
    nat = sys.modules.get(NATIVE_MODULE)
    if nat is not None and isinstance(getattr(nat, "NATIVE", None), dict):
        for sid in list(nat.NATIVE):
            nat.NATIVE[sid] = trap(f"{NATIVE_MODULE}.NATIVE[{sid!r}]")
    hooks = []
    if layer is not None and hasattr(layer, "named_modules"):
        for name, mod in layer.named_modules():
            hooks.append(mod.register_forward_pre_hook(trap(f"layer module {name or type(layer).__name__}")))
    return hooks


class _StageCasesMixin:
    """The stage-harness half of ``StageCases``, over any framework's ``DecoderCases`` (MRO)."""

    def __init__(self, stage_dir, *, layer_task, native_dir, stage, target, prefix, contexts, widths,
                 eager_per_sig=2, replay_draws=3, slack=8, verify=None):
        super().__init__(layer_task, target=target, prefix=prefix, contexts=contexts, widths=widths,
                         eager_per_sig=eager_per_sig, fresh_steps=0, replay_draws=replay_draws, slack=slack,
                         verify=verify)
        self.stage_dir, self.native_dir, self.stage_id = stage_dir, native_dir, stage
        self.S = self.io = self.spec = self.fn = None
        self._refs, self._base = {}, {}
        self.candidate, self._fence = False, []

    # -- runtime -------------------------------------------------------------------------------

    def setup(self, h, meta, rank, world):
        import torch
        if self.native_dir not in sys.path:
            sys.path.insert(0, self.native_dir)
        import contract_stage as CS
        super().setup(h, meta, rank, world)
        # A stage reads / writes the cache through the contract's page layout (kv_write.layout.kv_strides: block-
        # outermost pages, KVSlot's byte offsets and poison write on a flat view): keep the plain compact cache even
        # when the layer task is a live-prefix one (LayerEnv.planned_kv: the engine-core layout is for the layer
        # harness's eager replay only). Stage tasks therefore behave exactly as before that layout existed.
        if getattr(self.env, "planned_kv", False):
            self.env.planned_kv = False
        self.rank = rank
        stages, ref = CS.load_contract(self.native_dir)
        lib = sys.modules.get("ref_stage_lib")
        if lib is not None and hasattr(lib, "set_work_device"):
            lib.set_work_device(self.env.device)
        self.spec = next(s for s in CS.stage_list(stages) if s.get("id") == self.stage_id)
        self.io = ref.STAGE_IO[self.stage_id]
        self.S = CS.Session(self.task)
        self.S._io[rank] = self.env.ref
        self.S._ids[rank] = set()
        self.numerics = output_numerics(self.spec)
        # A stage that writes the current token into the KV cache is judged on what it wrote: the
        # slot's K / V against STAGE_IO's kv_ref, and every other byte of the cache unchanged.
        self.kv_write = self.spec.get("kv_write") if self.io.get("kv") else None
        self.kv_lay = kv_layout(self.kv_write) if self.kv_write else None
        if self.kv_write and self._per_cache:
            # KVSlot reads one cache through one layout; a layer with several caches (or one registered by
            # prefix, entry-unit slots) has no single cache the declaration could name.
            raise NotImplementedError(
                f"stage {self.stage_id}: kv_write on a layer replayed per KV cache "
                f"({[c.name for c in self.env.caches]}) is not supported by the stage harness; declare "
                "kv_write_skip with the reason in stages.json")
        if self.kv_write:
            self.numerics = self.numerics + [(KV_SLOT, self.kv_write["numerics"]),
                                             (KV_UNTOUCHED, {"max_abs": 0.0})]
        # Looked up at setup time: on the candidate leg the overlay has rebound it.
        self.fn = resolve(meta["target_callable"])
        h.correct = make_correct(torch, self.numerics)
        self.candidate = getattr(self.fn, "__module__", "") != NATIVE_MODULE
        if self.candidate and os.environ.get(ALLOW_NATIVE) != "1":
            self._fence = fence_native(ref.STAGE_IO, self.env.layer)

    @property
    def _per_cache(self):
        """The layer is replayed per KV cache (``LayerEnv.caches``: several caches, or one registered by
        prefix): its stage calls take their forward context from ``LayerEnv.forward_context``."""
        return getattr(self.env, "caches", None) is not None

    def _ctx(self, kv, inputs):
        """The forward context of the layer call, also without KV: vLLM ops beyond attention (the
        fused MoE runner) look themselves up through it. A framework whose ``LayerEnv`` has a
        ``stage_context(kv, inputs)`` (SGLang) provides its own. A layer replayed per cache gets the
        context its own forward uses (``LayerEnv.forward_context``: every cache bound, metadata by
        registry name built for this call, slot mappings, the index-set token count of the call)."""
        import torch
        hook = getattr(self.env, "stage_context", None)
        if callable(hook):
            return hook(kv, inputs)
        if self._per_cache:
            n = None
            if kv is None:
                n = next((int(v.shape[0]) for v in inputs.values() if torch.is_tensor(v) and v.dim()), 1)
            return self.env.forward_context(kv, num_tokens=n)
        from vllm.forward_context import set_forward_context
        if kv is None:
            rows = next((int(v.shape[0]) for v in inputs.values() if torch.is_tensor(v) and v.dim()), 1)
            return set_forward_context(None, self.env.vllm_config, num_tokens=rows)
        self.env.attn.kv_cache = kv.cache
        n = int(kv.seq_lens.numel())
        return set_forward_context({self.env.layer_name: kv.md}, self.env.vllm_config, num_tokens=n,
                                   slot_mapping={self.env.layer_name: kv.slots})

    def call(self, args):
        import torch
        inputs, kv, key = args
        timing = is_timing_key(key)
        if not torch.cuda.is_current_stream_capturing():
            inputs = {k: v.clone() if torch.is_tensor(v) else v for k, v in inputs.items()}
        return self._invoke(inputs, kv, timing=timing)

    def _kvslot(self, kv):
        """The batch's ``KVSlot`` (made once per DecodeKV, before any graph capture: it reads the
        slots on the host and keeps the pristine cache)."""
        import torch
        ks = getattr(kv, "_mk_kvslot", None)
        if ks is None:
            if self.kv_lay.get("v_strides") is not None:      # V in its own buffer (SGLang token pool)
                ks = KVSlotSplit(kv.kv_buffers, [int(x) for x in kv.slots.tolist()], self.kv_lay, torch)
            else:
                ks = KVSlot(kv.cache, [int(x) for x in kv.slots.tolist()], self.kv_lay, torch)
            kv._mk_kvslot = ks
        return ks

    def _run_fn(self, inputs, kv, timing=False):
        """The stage call; with ``kv_write`` the cache is reset to the step's captured state first and
        the slot read back after (``MK_STAGE_SKIP_KV_WRITE=1``: put back before the read -- a stage
        that does not write). ``timing`` (a timing case): the stage call alone -- the reset, read-back
        and untouched-bytes check are correctness bookkeeping, ~50 us of extra kernels per call that
        would otherwise sit inside the timed graph of both legs (P1); the stage still writes the same
        slot with the same values on every call."""
        import torch
        extra = {"kv": kv} if self.io.get("kv") else {}
        ks = self._kvslot(kv) if (self.kv_write and kv is not None and not timing) else None
        if ks is not None:
            ks.reset()
        outs = as_tuple(self.fn(self.env.layer, **inputs, **extra), torch)
        if ks is not None:
            if self.candidate and os.environ.get(SKIP_KV_WRITE) == "1":
                ks.reset()
            outs = outs + (ks.read(), ks.untouched())
        return outs

    def _invoke(self, inputs, kv, timing=False):
        import torch
        with torch.no_grad(), self._ctx(kv, inputs):
            return self._run_fn(inputs, kv, timing=timing)

    def compare_call(self, args):
        import torch
        out = tuple(t.clone() for t in self.call(args))
        dev = out[0].device if out else self.env.device
        return out + tuple(r.to(dev) for r in self.ref64(args[2]))

    # -- inputs and references -----------------------------------------------------------------

    def inputs(self, q, i, seed=None):
        import torch
        if (q, i) not in self._base:
            with torch.no_grad():
                self._base[(q, i)] = dict(self.io["inputs"](self.S, i, q))
        base = self._base[(q, i)]
        if seed is None and independent_inputs():
            seed = INDEPENDENT_SEED + int(i)
        if seed is None:
            return dict(base)
        return redraw(base, self.spec.get("inputs"), seed, q, torch)

    def ref64(self, key):
        import torch
        key = tuple(key)[:2]                 # a timing case's key carries a third marker element
        if key not in self._refs:
            i, seed = key
            ranks = self.S.ranks if int(self.spec.get("tp") or 1) > 1 else [self.rank]
            X = {q: self.inputs(q, i, seed) for q in ranks}
            with torch.no_grad():
                # W8: a self_first all-reduce reference holds every rank's result (ref_stage_lib.ar_rank_view;
                # an identity for every other reference and with a ref_stage_lib before W8)
                view = getattr(sys.modules.get("ref_stage_lib"), "ar_rank_view", None) or (lambda t, _r: t)
                refs = tuple(view(t, self.rank).detach().cpu()
                             for t in as_tuple(self.io["ref"](self.S, i, X, self.rank), torch))
                if self.kv_write:
                    # every row of a captured decode batch writes (decode_kv maps each row's slot into
                    # the compact cache), so no row is padding here
                    kvr = self.io["kv_ref"](self.S, i, X, self.rank)
                    k = kvr[0] if isinstance(kvr, (tuple, list)) else kvr["k"]
                    valid = [True] * int(k.shape[0])
                    refs = refs + (kv_ref_tensor(kvr if isinstance(kvr, (tuple, list)) else (kvr["k"], kvr["v"]),
                                                 valid, torch).cpu(),
                                   torch.zeros(1, dtype=torch.float32))
                self._refs[key] = refs
            if len(self._refs) > 64:
                self._refs.pop(next(iter(self._refs)))
        return self._refs[key]

    def stage_args(self, i, seed=None, kv=None):
        import torch
        dev = self.env.device
        inputs = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in self.inputs(self.rank, i, seed).items()}
        if kv is None and self.io.get("kv"):
            kv = self.kv(self.steps[i])
        return inputs, kv, (i, seed)

    # -- hooks ---------------------------------------------------------------------------------

    def eager_cases(self, h, meta):
        out = []
        for sig, _, _, idxs in self.sigs():
            for i in idxs[:self.eager_per_sig]:
                out.append({"sig": sig, "args": self.stage_args(i), "ref": self.ref64((i, None))})
        return out

    def timing_cases(self, h, meta):
        out = []
        for sig, w, _, idxs in self.sigs():
            inputs, kv, key = self.stage_args(idxs[0])
            if kv is not None and self._per_cache:
                # as DecoderCases: the timing graph replays metadata built before its capture, and an eager
                # timing call rebuilds only when another batch's build rewrote the builders' buffers
                self.env.prepare_graph(kv)
                kv.reuse_md = True
            out.append({"sig": sig, "regime": "decode", "m": w, "args": (inputs, kv, timing_key(key))})
        return out

    def random_shapes(self, h, meta):
        return [{"sig": sig, "make_inputs": (lambda rng, i=idxs[0]: self.stage_args(i, seed=rng.initial_seed()))}
                for sig, _, _, idxs in self.sigs()]

    def independence_pair(self, h, meta):
        i = self.sigs()[0][3][0]
        return self.stage_args(i, seed=11), self.stage_args(i, seed=12)

    def replay(self, h, meta):
        """Capture once at the largest sig on static inputs (and its KV); each case copies a fresh
        draw of the floating-point inputs in, and its float64 refs are read back with the outputs."""
        import torch
        sig, _, _, idxs = max(self.sigs(), key=lambda x: (x[1], x[2]))
        i = idxs[0]
        inputs, kv, _ = self.stage_args(i)
        if kv is not None and self._per_cache:   # the metadata the graph replays, built once before its capture
            self.env.prepare_graph(kv)
        static = {k: v.clone() if torch.is_tensor(v) else v for k, v in inputs.items()}
        names = [k for k, v in sorted(static.items()) if torch.is_tensor(v) and v.is_floating_point()]
        static_out = [torch.zeros_like(t) for t in self.call((inputs, kv, None))]
        state = {"ref": ()}

        def fill(case):
            for k in names:
                static[k].copy_(case["_vals"][k])
            state["ref"] = self.ref64(case["_key"])

        def run():
            with self._ctx(kv, static):
                outs = self._run_fn(static, kv)
            if len(outs) != len(static_out):
                raise RuntimeError(f"stage returned {len(outs)} tensors, {len(static_out)} expected")
            for dst, src in zip(static_out, outs):
                dst.copy_(src)

        def read_out():
            out = tuple(t.clone() for t in static_out)
            return out + tuple(r.to(out[0].device) for r in state["ref"])

        cases = []
        for j in range(self.replay_draws):
            a, _, key = self.stage_args(i, seed=200 + j, kv=kv)
            cases.append({"sig": sig, "_vals": {k: a[k] for k in names}, "_key": key,
                          "ref": self.ref64(key)})
        return {"fill": fill, "run": run, "read_out": read_out, "cases": cases, "capture_idx": 0}


# vLLM internals read here (stage_context) (format: framework_reads.py; resolved in the installed vLLM by tests/test_vllm_reads.py).
VLLM_READS = {"vllm.forward_context": ["set_forward_context(num_tokens)"]}


class StageCases(_StageCasesMixin, cv.DecoderCases):
    """``DecoderCases`` of the layer task (same steps, sigs and KV), calling one stage."""


_CLASSES = {"vllm": StageCases}


def stage_cases_class(framework="vllm"):
    """``StageCases`` over ``framework``'s ``DecoderCases`` (vLLM: ``StageCases`` itself)."""
    fw = str(framework or "vllm").lower()
    if fw not in _CLASSES:
        base = cases_module(fw).DecoderCases
        _CLASSES[fw] = type(f"StageCases_{fw}", (_StageCasesMixin, base),
                            {"__doc__": f"``StageCases`` over {fw}'s ``DecoderCases``."})
    return _CLASSES[fw]
