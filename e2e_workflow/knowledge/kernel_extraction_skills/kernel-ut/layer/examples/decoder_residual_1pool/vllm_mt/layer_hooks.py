# ported from: kernel_workflow/layer/scripts/freeze_layer.py:render_cases:1015 @044c6464 -- the cases.py it rendered for OLD row T13
# (frozen task w300_eval/dev_t0fix/p3/mk/la_qw_q3_32b_v032_densemt/eval/layers/la_qw_q3_32b_v032_densemt_dense_tp2_task/cases.py); changes: harness files load from <task>/hooks/; SPEC values are T13's (fill yours); new entries kv_rows (single cache) / locate / probe_sequences appended.
"""layer_hooks.py EXAMPLE for family decoder_residual_1pool on vllm.

WRITTEN FOR vLLM 0.32.1rc1.dev602+g5d35ce393 (commit 5d35ce393, ROCm image vllm-openai-rocm v0.32.1rc1): MKUT8 T13 /
T13n froze + cold-verified with it. EXAMPLE, NOT A DEPENDENCY (fixed code never imports it); another version:
references/layer-framework.md §3.

OLD rows: T13 (vLLM 0.32 Qwen3-32B dense). Method, not judge: copy it to <task>/layer_hooks.py, vendor <task>/hooks/ (layer/tools/vendor_hooks.py --fw vllm) (+ layer/tools/prune_checkpoint.py into
<task>/hooks/), fill SPEC, then adapt the framework-interface code in hooks/ (fw_vllm*.py, layer_capture*.py) to the
installed version. The judge (<task>/mk_ut/) loads this module as the OLD cases.py protocol and never imports
layer/examples.

Every protocol hook is cases_vllm_mt.DecoderCases (OLD freeze_layer.render_cases output): the layer runs with the args
it was captured with, on a compact KV cache seeded from the captured pages; see that class for which steps make
which case.

SPEC (the agent fills it; OLD render_cases wrote it from freeze_spec.json):
  target    "module:Class" of the native decoder layer (meta.candidate_bind.target)
  prefix    the module prefix the vehicle constructs layer L with ("model.layers.<L>", VL wrappers
            "language_model.model.layers.<L>"; facts/prefix_rank*.json "prefix")
  contexts  the uniform decode grid's context buckets (meta.context_buckets)
  widths    decode widths (requests per step; meta.widths)

forward_exc_guard (below): OLD render_cases appended it when meta.forward_exc_guard was declared (GLM-I13,
MoE SharedExperts slots); T13 declared it. It is method: drop the block for a layer without MoE shared experts.
"""

import importlib.util
import os

_D = os.path.dirname(os.path.abspath(__file__))     # the task root (OLD: cases.py and every harness file sat here)
_H = os.path.join(_D, "hooks")                       # PORT: the method package (layer/tools/vendor_hooks.py --fw vllm)
_S = importlib.util.spec_from_file_location("cases_vllm_mt", os.path.join(_H, "cases_vllm_mt.py"))
cv = importlib.util.module_from_spec(_S)
_S.loader.exec_module(cv)

# ---- SPEC (agent fills; T13 values) ----
SPEC = {"target": "vllm.model_executor.models.qwen3:Qwen3DecoderLayer", "prefix": "model.layers.1", "contexts": [1024, 8192], "widths": [1, 4]}
_C = cv.DecoderCases(_D, **SPEC)


def setup(h, meta, rank, world):
    # PORT (MKUT8): the capture (`mkut run --step capture` = synth_ref build, generation mode) writes facts/*.json and
    # layer_weights/ (OLD freeze_layer capture -> facts.migrate); never in the cold verify / repro / preflight builds
    fw = _hook_module("facts_writer")
    capture = fw.capture_writes_facts(_D)
    _C.setup(h, meta, rank, world)
    if capture:
        fw.write_capture_facts(_D, rank, world)


def teardown():
    _C.teardown()


def call(args):
    return _C.call(args)


def compare_call(args):
    return _C.compare_call(args)


def capture_context():
    return _C.capture_context()


def eager_cases(h, meta):
    return _C.eager_cases(h, meta)


def sequence_cases(h, meta):
    return _C.sequence_cases(h, meta)


def kv_write_cases(h, meta):
    return _C.kv_write_cases(h, meta)


def kv_written(args):
    return _C.kv_written(args)


def kv_format():
    return _C.kv_format()


def timing_cases(h, meta):
    return _C.timing_cases(h, meta)


def random_shapes(h, meta):
    return _C.random_shapes(h, meta)


def independence_pair(h, meta):
    return _C.independence_pair(h, meta)


def replay(h, meta):
    return _C.replay(h, meta)


def informative(out, with_alt=True):
    return _C.informative(out, with_alt)


def screen_note():
    return _C.screen_note()


def replay_draws_spec(h, meta):
    return _C.replay_draws_spec(h, meta)


def set_draw_seeds(replay=None):
    _C.set_draw_seeds(replay)


# ---------------------------------------------------------------------------------------------------------------------
# new entries (INTERFACE.md section 3; used by the judge outside the rank protocol)
# ---------------------------------------------------------------------------------------------------------------------
_MK_SIB = {}


def _hook_module(name):
    """``hooks/<name>.py`` by path, loaded once under a private name (never the instance the harness loaded)."""
    if name not in _MK_SIB:
        spec = importlib.util.spec_from_file_location(f"_mk_lh_{name}", os.path.join(_H, f"{name}.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _MK_SIB[name] = m
    return _MK_SIB[name]


# port of: kernel_workflow/layer/scripts/verify_freeze.py:CONTROL_TEMPLATE:4017 @044c6464 (its _kv_slots(layer), template
# braces unescaped; layer_capture loaded once from hooks/ instead of on every call; returns {name: rows} for controls_rt)
def kv_rows(layer, args, kwargs):
    """``{registry name: (kv_cache, block dim, block ids)}``: the cache blocks this forward's ``slot_mapping`` writes
    (OLD single-cache skip_kv_write restored exactly these blocks). The name is the vLLM registry name of the cache
    (facts/kv.json ``caches[].key``: the ``skip_kv_write@<name>`` the judge renders)."""
    import torch
    from vllm.forward_context import get_forward_context
    m = _hook_module("layer_capture")
    if hasattr(m, "find_kv_cache"):
        name, _, attn = m.find_kv_cache(layer)
    else:  # a task pinned before the registry lookup
        _, attn = m.find_attention(layer)
        name = getattr(attn, "layer_name", None)
    if attn is None:
        raise RuntimeError("skip_kv_write: layer has no KV-cache attention")
    kvc = attn.kv_cache[0] if isinstance(attn.kv_cache, (list, tuple)) else attn.kv_cache
    am = get_forward_context().attn_metadata
    if isinstance(am, (list, tuple)):
        am = am[0]
    if isinstance(am, dict):
        am = am[name]
    slots = am.slot_mapping
    bd, bs = m._block_dim(kvc), m._block_size(kvc, attn)
    blocks = torch.unique(slots[slots >= 0].to(torch.long) // bs)
    if blocks.numel() and int(blocks.max()) >= kvc.shape[bd]:
        # An out-of-range index_select aborts the process from the device; say why instead.
        raise RuntimeError(f"skip_kv_write: block {int(blocks.max())} out of range for kv_cache "
                           f"{tuple(kvc.shape)} (block dim {bd}, block size {bs})")
    return {name: (kvc, bd, blocks)}


# new: J-W (record-only in S1); body = OLD prefix_live.find_layer(model, native_class(target), index)
def locate(model, layer_index):
    """The decoder layer instance the deployment calls at ``layer_index``: the one instance of the native
    ``SPEC["target"]`` class whose module path ends in ``layers.<i>`` (or whose layer index is i)."""
    pl = _hook_module("prefix_live")
    _mod, _name, cls = pl.native_class(SPEC["target"])
    return pl.find_layer(model, cls, int(layer_index))[1]


def probe_sequences(env, kind, phase, steps):
    """Module B probe sequences: single / cached / fresh (+ tv_* for target_verify), built by
    hooks/probe_seq.py (copy of layer/examples/probe_sequences/probe_seq.py: OLD stage_probe build_sequences:1381 /
    _build_sglang:1505 / _build_sglang_verify:1590 / _build_multi:1669 @044c6464, bodies unchanged). Never re-seed
    state per step, never poison slots here (the judge does). A phase this harness has no builder for raises
    NotImplementedError: Module B then blocks the Direct stage for it."""
    return _hook_module("probe_seq").probe_sequences_for(_ProbeCases, env, kind, phase, steps)


class _ProbeCases:
    """build_sequences' cases argument (OLD: the generated cases.py module, whose _C is the DecoderCases)."""
    _C = _C
    eager_cases = staticmethod(lambda h, meta: eager_cases(h, meta))
    sequence_cases = staticmethod(lambda h, meta: sequence_cases(h, meta))


# -- forward exception guard (GLM-I13; freeze_layer render_cases, meta.forward_exc_guard) ---------------------------
# vLLM's MoE SharedExperts sets its output slot (_output[idx]) before the routed experts run and only clears it when the
# runner reads it back: a layer forward that raises in between leaves it set and every later forward asserts. The
# harness swallows some forward exceptions and goes on, where (TP > 1) the ranks' collectives may be unpaired. Around
# _C.env.forward (every leg forward): a raise with a slot left set clears it and raises _MkPoolTainted (a BaseException:
# the rank stops, verify re-runs the pool alone); a raise without one is re-raised as it is; a slot set at the start of
# a forward (left by one that returned normally) raises '[forward_exc_guard] stale slot', never reset. Verbatim from
# forward_exc_guard.GUARD_SRC (verify_freeze checks it).
class _MkPoolTainted(BaseException):
    """A layer forward raised with a MoE shared-experts output slot left set: this rank's pool cannot go on."""


def _feg_shared_experts(env):
    """Every vLLM MoE ``SharedExperts`` (an ``_output`` list) reachable from the env's layer modules or from its vLLM
    config's forward registry (every MoE runner of the process), per root whether it could be read, and the class
    names of the shared experts a module holds (a MoE runner's ``_shared_experts``) that are not such a slot owner."""
    found, seen, roots, held = [], set(), {}, []
    reg = getattr(getattr(getattr(env, "vllm_config", None), "compilation_config", None), "static_forward_context",
                  None)
    walk = [("layer", [getattr(env, "layer", None)])]
    if isinstance(reg, dict):
        walk.append(("forward registry", list(reg.values())))
    else:
        roots["forward registry"] = "not a dict: " + type(reg).__name__
    for name, objs in walk:
        try:
            n = 0
            for o in objs:
                mods = getattr(o, "modules", None)
                if not callable(mods):
                    continue
                n += 1
                for m in mods():
                    if id(m) in seen:
                        continue
                    seen.add(id(m))
                    if type(m).__name__ == "SharedExperts" and isinstance(getattr(m, "_output", None), list):
                        found.append(m)
                    try:
                        h = getattr(m, "_shared_experts", None)
                    except Exception:
                        h = None
                    if h is not None:
                        held.append(h)
            roots[name] = True if n or name != "layer" else "no modules()"
        except Exception as exc:
            roots[name] = repr(exc)[:200]
    ids = {id(m) for m in found}
    return found, roots, sorted({type(h).__name__ for h in held if id(h) not in ids})


def _feg_install(c):
    """Wrap ``c.env.forward`` (an instance attribute; the class and the harness bytes are untouched)."""
    import sys
    env = c.env
    fwd = env.forward
    ses, roots, unknown = _feg_shared_experts(env)
    if not any(v is True for v in roots.values()):
        raise RuntimeError("[forward_exc_guard] neither the layer's modules nor the vLLM forward registry can be read "
                           "(" + repr(roots) + "): the declared guard (meta.forward_exc_guard) cannot find the MoE "
                           "shared-experts slots")
    if unknown:
        raise RuntimeError("[forward_exc_guard] a MoE runner holds shared experts that are not a SharedExperts with an "
                           "_output slot list (" + ", ".join(unknown) + "): vLLM's slot protocol changed and the "
                           "declared guard (meta.forward_exc_guard) cannot find the slots")
    st = c._mk_feg
    print("[forward_exc_guard] installed: " + str(len(ses)) + " MoE shared-experts slot owner(s); roots "
          + ", ".join(k + ("" if v is True else " (" + str(v) + ")") for k, v in roots.items()),
          file=sys.stderr, flush=True)

    def left_set():
        return sum(1 for m in ses for x in m._output if x is not None)

    def forward(kv, *a, **kw):
        if st["tainted"] is not None:
            st["exc"] = _MkPoolTainted(st["tainted"])
            raise st["exc"] from st["cause"]
        if st["stale"] is not None:
            raise RuntimeError(st["stale"])
        n = left_set()
        if n:
            st["stale"] = ("[forward_exc_guard] stale slot: " + str(n) + " MoE shared-experts output slot(s) set at "
                           "the start of a layer forward: an earlier forward returned normally without consuming them "
                           "(a layer / adapter bug; never reset)")
            print(st["stale"], file=sys.stderr, flush=True)
            raise RuntimeError(st["stale"])
        try:
            return fwd(kv, *a, **kw)
        except BaseException as exc:
            try:
                n = left_set()
            except Exception:
                n = -1
            print("[forward_exc_guard] layer forward raised " + type(exc).__name__ + ": " + repr(exc)[:300]
                  + "; slots_left_set=" + (str(n) if n >= 0 else "unknown"), file=sys.stderr, flush=True)
            if n == 0:
                raise
            for m in ses:
                try:
                    for i in range(len(m._output)):
                        m._output[i] = None
                except Exception:
                    pass
            st["cause"] = exc
            st["tainted"] = ("[forward_exc_guard] pool tainted: a layer forward raised " + type(exc).__name__
                             + " with " + (str(n) if n >= 0 else "an unknown number of") + " MoE shared-experts output "
                             "slot(s) left set (cleared): this rank stops (its peers' collectives may be unpaired)")
            st["exc"] = _MkPoolTainted(st["tainted"])
            raise st["exc"] from exc

    forward._mk_feg = True
    env.forward = forward


def _mk_forward_exc_guard(c):
    """Install the guard on the DecoderCases instance ``c``: ``c.setup`` wraps the env's forward once it is built;
    ``c.teardown`` of a tainted rank prints the fatal traceback and exits without the teardown barrier."""
    c_setup, c_teardown = c.setup, c.teardown
    c._mk_feg = {"stale": None, "tainted": None, "cause": None, "exc": None}

    def guarded_setup(h, meta, rank, world):
        c_setup(h, meta, rank, world)
        _feg_install(c)

    def guarded_teardown():
        st = c._mk_feg
        if st["tainted"] is None:
            return c_teardown()
        import os
        import sys
        import traceback
        e = st["exc"]
        traceback.print_exception(type(e), e, e.__traceback__, file=sys.stderr)
        print(st["tainted"] + " (exit 1 without the teardown barrier)", file=sys.stderr, flush=True)
        sys.stdout.flush()
        os._exit(1)

    c.setup, c.teardown = guarded_setup, guarded_teardown


_mk_forward_exc_guard(_C)
