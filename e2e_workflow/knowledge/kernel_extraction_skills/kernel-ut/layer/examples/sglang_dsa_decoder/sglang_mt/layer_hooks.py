# ported from: kernel_workflow/layer/scripts/freeze_layer.py:render_cases:1015 @044c6464 -- the cases.py it rendered for OLD row T07
# (frozen task w300_eval/dev_t0fix/p3/mk/la_glm_53ca4_d2m/eval/layers/la_glm_53ca4_d2m_dense_topk_tp2_task/cases.py, byte-identical to T15's except SPEC); changes: generalised from the MKUT8 T07 task's layer_hooks.py (runs/ut8/T07, frozen + cold-verified): the decoder_residual_1pool SGLang shim with the T07 SPEC block, the two KV pools named by their facts/kv.json keys (KV_POOL_KEYS, _install_kv_pool_keys over r1's "kv" / "index_k"), kv_rows per pool (MLA latent rows + index-K pages), TOPK_HARNESS naming the returned-top-k harness (write_cases.py stamps generator.sglang_topk, generate_meta.py checks it); T07's own _write_capture_facts dropped (hooks/facts_writer.write_capture_facts does the same); split_out / join_out / locate / probe_sequences as in the 1-pool example.
"""layer_hooks.py EXAMPLE for family sglang_dsa_decoder (GLM-5.x / DSv3.2-style DSA layer on SGLang, own indexer that
RETURNS its top-k for the next layers).

WRITTEN FOR SGLang 0.0.0+gca4bedfffa (commit ca4bedfffa): MKUT8 T07 froze + cold-verified with it. EXAMPLE, NOT A
DEPENDENCY (fixed code never imports it); another version: references/layer-framework.md §3.

OLD row T07 (SGLang ca4bedfffa, GLM-5.3 layer 2 dense_topk, TP2); the MKUT8 T07 task froze and cold-verified with this
shim (1 / 52 compare diffs vs OLD, stricter: per-pool skip_kv_write). Method, not judge: copy it to
<task>/layer_hooks.py, vendor <task>/hooks/ (layer/tools/vendor_hooks.py --fw sglang) (keep topk_out.py + cases_sglang_topk.py,
+ the prune cut, layer/tools/prune_select.py --vendor), fill the SPEC block, then adapt the framework-interface code in
hooks/ (fw_sglang*.py, layer_capture*.py) to the installed version. The judge (<task>/mk_ut/) loads this module as the
OLD cases.py protocol and never imports layer/examples.

Every protocol hook is cases_sglang_mt.DecoderCases (OLD freeze_layer.render_cases output): the layer runs with the args
it was captured with, on a compact KV cache seeded from the captured pages; see that class for which steps make
which case.

SPEC (the agent fills it; OLD render_cases wrote it from freeze_spec.json):
  target    "module:Class" of the native decoder layer (meta.candidate_bind.target)
  prefix    the module prefix the vehicle constructs layer L with ("model.layers.<L>", VL wrappers
            "language_model.model.layers.<L>"; facts/prefix_rank*.json "prefix")
  contexts  the uniform decode grid's context buckets (meta.context_buckets)
  widths    decode widths (requests per step; meta.widths)
  KV_POOL_KEYS  r1's KV-write pool names ("kv": the MLA latent, "index_k": the indexer's index-K pages) -> the
            facts/kv.json cache keys (family pools attn_mqa / index_k): every name the judge sees is a kv.json key
  TOPK_HARNESS  "cases_sglang_topk" when the layer returns its own top-k (generate_meta.py --plan says so from the
            config): cases_sglang_mt then builds on cases_sglang_topk (topk_out.files_for(meta): meta.compare.topk_out)
            and write_cases.py stamps generator.sglang_topk from this name; None for a layer that does not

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

# ---- SPEC (per row: the agent fills this block; T07 values) ----------------------------------------------------
SPEC = {"target": "sglang.srt.models.deepseek_v2:DeepseekV2DecoderLayer", "prefix": "model.layers.2", "contexts": [1024, 8192], "widths": [1, 4]}
KV_POOL_KEYS = {"kv": "self_attn.attn_mqa", "index_k": "self_attn.attn_mqa.index_k"}
TOPK_HARNESS = "cases_sglang_topk"     # the returned-top-k harness (U3); None when the layer returns no top-k
# ---- end SPEC -----------------------------------------------------------------------------------------------------


# MKUT8 T07: the KV-write pool names == the facts/kv.json cache keys (D-17; family sglang_dsa_decoder pools attn_mqa,
# index_k). fw_sglang_r1.patch_index_k_write names the two caches "kv" / "index_k"; renamed here, so kv_format(), the
# case seeds and kv_written (cases_vllm.DecoderCases: self.kv_values) carry the kv.json keys.
def _kv_renamed(d):
    if not isinstance(d, dict):
        return d
    return {KV_POOL_KEYS.get(k, k): v for k, v in d.items()}


def _install_kv_pool_keys(D):
    f0, v0 = D.kv_format, D.kv_values
    if getattr(f0, "_mk_kv_pool_keys", False):
        return

    def kv_format(self):
        return _kv_renamed(f0(self))

    def kv_values(self, kv):
        return _kv_renamed(v0(self, kv))

    kv_format._mk_kv_pool_keys = kv_values._mk_kv_pool_keys = True
    D.kv_format, D.kv_values = kv_format, kv_values


_install_kv_pool_keys(cv.DecoderCases)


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
if TOPK_HARNESS and not all(os.path.isfile(os.path.join(_H, f)) for f in ("topk_out.py", TOPK_HARNESS + ".py")):
    raise RuntimeError("TOPK_HARNESS " + TOPK_HARNESS + ": hooks/ lacks topk_out.py / " + TOPK_HARNESS + ".py (vendor "
                       "them: layer/tools/vendor_hooks.py --fw sglang): the returned top-k would be unchecked")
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


def kv_rows(layer, args, kwargs):
    """``{kv.json key: (buffer, 0, rows)}`` of the rows this forward writes, per facts/kv.json cache (OLD ``_kv_rows``,
    one entry per pool so ``skip_kv_write@<pool>`` restores exactly that cache):
    ``KV_POOL_KEYS["kv"]``: the MLA latent pool's token rows at ``forward_batch.out_cache_loc`` (K buffer; V is a
    view of the same latent rows); ``KV_POOL_KEYS["index_k"]``: the DSA indexer's index-K pages holding those
    tokens (``get_index_k_with_scale_buffer``, ``[pages, page_size * 132]`` uint8; this forward changes only its own
    token's bytes in them, so restoring the page restores exactly the written key + scale). No index-K buffer (a
    layer without its own indexer): the latent entry only."""
    import torch
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
    fb = _fb(args, kwargs)
    path, attn = next(((p, m) for p, m in layer.named_modules() if hasattr(m, "tp_k_head_num")
                       and hasattr(m, "layer_id")), (None, None))
    if attn is None:
        raise RuntimeError("skip_kv_write: layer has no KV-cache attention")
    pool = get_token_to_kv_pool()
    lid = int(attn.layer_id)
    loc = fb.out_cache_loc.to(torch.int64)
    mapping = getattr(pool, "layers_mapping", None) or {}
    if lid in mapping and mapping[lid][1]:
        loc = pool.full_to_swa_index_mapping[loc].to(torch.int64)
    lcs = r1._harness_cs(cv).lcs
    kb, vb = pool.get_key_buffer(lid), pool.get_value_buffer(lid)
    if not lcs._same_storage(kb, vb):
        raise RuntimeError("skip_kv_write: the MLA pool's V is not a view of its K latent (one kv.json cache)")
    out = {KV_POOL_KEYS["kv"]: (kb.view(torch.uint8), 0, loc)}      # bytes: index_copy_ has no fp8 kernels
    ik = lcs.index_k_buffer(layer, pool)
    if isinstance(ik, str):
        raise RuntimeError(f"skip_kv_write: {ik}")
    if ik is not None:
        buf, ips, _ = ik
        out[KV_POOL_KEYS["index_k"]] = (buf.view(torch.uint8), 0, torch.unique(loc // int(ips)))
    return out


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
