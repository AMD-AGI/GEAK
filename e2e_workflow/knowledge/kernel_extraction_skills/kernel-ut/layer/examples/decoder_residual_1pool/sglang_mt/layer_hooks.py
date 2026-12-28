# ported from: kernel_workflow/layer/scripts/freeze_layer.py:render_cases:1015 @044c6464 -- the cases.py it rendered for OLD row T15
# (frozen task w300_eval/dev_t0fix/p3/mk/la_qw_q3_30ba3b_sgl_moemt/eval/layers/la_qw_q3_30ba3b_sgl_moemt_moe_tp2_task/cases.py); changes: harness files load from <task>/hooks/ (the r1 prelude too); SPEC values are T15's; new entries kv_rows (K / V token rows, keyed by facts/kv.json) / split_out / join_out / locate / probe_sequences appended.
"""layer_hooks.py EXAMPLE for family decoder_residual_1pool on sglang.

WRITTEN FOR SGLang 0.5.23.dev20261126+g512127045d (commit 512127045d): MKUT8 T15 / T15n froze + cold-verified with
it. EXAMPLE, NOT A DEPENDENCY (fixed code never imports it); another version: references/layer-framework.md §3.

OLD rows: T15 (SGLang 0.5.23 Qwen3-30B-A3B MoE). Method, not judge: copy it to <task>/layer_hooks.py, vendor <task>/hooks/ (layer/tools/vendor_hooks.py --fw sglang) (+ layer/tools/prune_checkpoint.py into
<task>/hooks/), fill SPEC, then adapt the framework-interface code in hooks/ (fw_sglang*.py, layer_capture*.py) to the
installed version. The judge (<task>/mk_ut/) loads this module as the OLD cases.py protocol and never imports
layer/examples.

Every protocol hook is cases_sglang_mt.DecoderCases (OLD freeze_layer.render_cases output): the layer runs with the args
it was captured with, on a compact KV cache seeded from the captured pages; see that class for which steps make
which case.

SPEC (the agent fills it; OLD render_cases wrote it from freeze_spec.json):
  target    "module:Class" of the native decoder layer (meta.candidate_bind.target)
  prefix    the module prefix the vehicle constructs layer L with ("model.layers.<L>", VL wrappers
            "language_model.model.layers.<L>"; facts/prefix_rank*.json "prefix")
  contexts  the uniform decode grid's context buckets (meta.context_buckets)
  widths    decode widths (requests per step; meta.widths)

The sgl_fix r1 repairs (hooks/cases_sglang_r1.py, meta.sgl_fix generation r1) are installed into cv right after
it is loaded (OLD render_prelude). r1 refuses harness modules whose sha256 is not in its KNOWN_SHA: update that
table after editing any of the six files it lists.
"""

import importlib.util
import os

_D = os.path.dirname(os.path.abspath(__file__))     # the task root (OLD: cases.py and every harness file sat here)
_H = os.path.join(_D, "hooks")                       # PORT: the method package (layer/tools/vendor_hooks.py --fw sglang)
_S = importlib.util.spec_from_file_location("cases_sglang_mt", os.path.join(_H, "cases_sglang_mt.py"))
cv = importlib.util.module_from_spec(_S)
_S.loader.exec_module(cv)
import sys
_R1 = importlib.util.spec_from_file_location("_csr1_cases_sglang_r1", os.path.join(_H, "cases_sglang_r1.py"))
r1 = importlib.util.module_from_spec(_R1)
sys.modules[_R1.name] = r1
_R1.loader.exec_module(r1)
r1.install(_D, cv)


# PORT (MKDRAFT5-3): every sequence / fresh / kv_write step names the phase of the step it was built from (its report
# PORT  entry `seq[i]:` / `kv_write:<cache>[i]:tv_freshN` has no parseable sig; J-F5 counts a phase-aimed control
# PORT  only on a case of that phase: judge controls.case_phase). The proven cases_sglang_mt.py bytes stay; wrapped here
# PORT  as the KV pool keys are: _seq_run (one phase per run), _fresh_verify (target_verify), the decode fresh steps.
def _install_case_phase(D):  # PORT
    if getattr(D._seq_run, "_mk_case_phase", False):  # PORT
        return  # PORT
    s0, f0, v0 = D._seq_run, D.fresh_sequence, D._fresh_verify  # PORT

    def _seq_run(self, sigs):  # PORT
        ph = cv._sig_phase(sigs[0][0]) if sigs else None  # PORT
        return [dict(c, phase=ph) if ph else c for c in s0(self, sigs)]  # PORT

    def _fresh_verify(self, entry, seed):  # PORT
        return [dict(c, phase=cv.M.VERIFY) for c in v0(self, entry, seed)]  # PORT

    def fresh_sequence(self, seed=300):  # PORT
        return [c if "phase" in c else dict(c, phase=cv.M.DECODE) for c in f0(self, seed)]  # PORT

    for f in (_seq_run, _fresh_verify, fresh_sequence):  # PORT
        f._mk_case_phase = True  # PORT
    D._seq_run, D._fresh_verify, D.fresh_sequence = _seq_run, _fresh_verify, fresh_sequence  # PORT


_install_case_phase(cv.DecoderCases)  # PORT (MKDRAFT5-3)

# ---- SPEC (agent fills; T15 values) ----
SPEC = {"target": "sglang.srt.models.qwen3_moe:Qwen3MoeDecoderLayer", "prefix": "model.layers.1", "contexts": [1024, 8192], "widths": [1, 4]}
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


# port of: kernel_workflow/layer/scripts/verify_freeze.py:CONTROL_TEMPLATE_SGLANG:4119 @044c6464 (_fb / _main / _get_out /
# _set_out / _kv_rows, template braces unescaped; returned as the hook entries controls_rt calls)
def _fb(args, kwargs):
    return args[2] if len(args) > 2 else kwargs.get("forward_batch")


def _main(out):
    """The hidden output of a layer that returns (hidden, top-k) (an SGLang DSA layer), else the output itself."""
    if isinstance(out, tuple) and len(out) == 2 and not isinstance(out[0], tuple) and (
            getattr(out[0], "contribution", None) is not None or out[1] is None or not out[1].is_floating_point()):
        return out[0], out[1:]
    return out, None


def split_out(out, args, kwargs):
    """(branch, residual) tensors of the layer's output state: this rank's owed FFN partial (``OwedOutput.contribution``
    or the tensor itself) and ``forward_batch.residual_stream.residual`` (OLD ``_get_out``)."""
    fb = _fb(args, kwargs)
    out, _ = _main(out)
    c = getattr(out, "contribution", None)
    branch = c.value if c is not None else out
    st = getattr(fb, "residual_stream", None)
    return branch, (st.residual if st is not None else None)


def join_out(out, args, kwargs, branch, residual):
    """The layer output with ``branch`` / ``residual`` put back (OLD ``_set_out``)."""
    fb = _fb(args, kwargs)
    out, rest = _main(out)
    c = getattr(out, "contribution", None)
    if c is not None:
        c.value = branch
    else:
        out = branch
    st = getattr(fb, "residual_stream", None)
    if st is not None and residual is not None:
        st.residual = residual
    return out if rest is None else (out,) + rest


def _kv_key(path):
    """The facts/kv.json cache key of the SGLang attention module ``path`` (SGLang records key = attn_module = the
    module path inside the layer): ``skip_kv_write@<key>`` (rendered from kv.json) must find it in ``kv_rows``."""
    import json
    with open(os.path.join(_D, "facts", "kv.json")) as fh:
        caches = json.load(fh).get("caches") or []
    for c in caches:
        if path in (c.get("key"), c.get("attn_module"), c.get("path")):
            return c["key"]
    raise RuntimeError(f"skip_kv_write: attention {path!r} is no facts/kv.json cache ({[c.get('key') for c in caches]})")


def kv_rows(layer, args, kwargs):
    """``{<kv.json key>: (K buffer, 0, loc), "<kv.json key>:v": (V buffer, 0, loc)}``: this layer's K / V token rows at
    ``forward_batch.out_cache_loc`` in SGLang's token pool (SWA layers: mapped to the SWA pool), as uint8 views (OLD
    ``_kv_rows``; one entry per buffer)."""
    # PORT (MKUT8 T07): K under the facts/kv.json key (what skip_kv_write@<key> names when >1 cache is bound; OLD's
    # "<path>:k" matched no key), V beside it as "<key>:v". The whole-layer skip_kv_write restores both.
    import torch
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
    fb = _fb(args, kwargs)
    path, attn = next(((p, m) for p, m in layer.named_modules() if hasattr(m, "tp_k_head_num")
                       and hasattr(m, "layer_id")), (None, None))
    if attn is None:
        raise RuntimeError("skip_kv_write: layer has no KV-cache attention")
    key = _kv_key(path)
    pool = get_token_to_kv_pool()
    lid = int(attn.layer_id)
    loc = fb.out_cache_loc.to(torch.int64)
    mapping = getattr(pool, "layers_mapping", None) or {}
    if lid in mapping and mapping[lid][1]:
        loc = pool.full_to_swa_index_mapping[loc].to(torch.int64)
    # bytes: index_copy_ / index_select have no fp8 kernels
    return {key: (pool.get_key_buffer(lid).view(torch.uint8), 0, loc),
            f"{key}:v": (pool.get_value_buffer(lid).view(torch.uint8), 0, loc)}


# new: J-W (record-only in S1); body = OLD cases_sglang.LayerEnv.build's lookup (``mr.model.model.layers[index]``)
def locate(model, layer_index):
    """The decoder layer instance SGLang calls at ``layer_index`` (``model``: the ``*ForCausalLM`` the runner holds)."""
    return model.model.layers[int(layer_index)]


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
