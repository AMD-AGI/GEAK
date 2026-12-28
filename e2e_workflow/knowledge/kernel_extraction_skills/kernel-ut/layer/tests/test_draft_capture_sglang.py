"""MKDRAFT3 G3: examples/sglang/hooks/draft_capture_sglang.py (WRITTEN FOR SGLang ca4bedfffa), the drafter capture
harness, on FAKES shaped like ca4 (no SGLang, CPU): a DraftRecorder installed on a live (fake) entry owner sees the
draft cycles a (fake) framework runs and derives every observation and the per-step evidence from the observed
tensors; capture_finalize writes facts/draft.json + merges the evidence into facts/steps.json, which then pass the
judge (draft_fact_problems / draft_observed_problems / draft_steps_problems / draft_informativeness_problems on
the shipped family). Whatever
the framework did not show (no pad, no count measurement, a seed that is not the extend's last accepted row, an h
that is not the previous output, positions off the extend rows rule, steps that are not the reference's) is
refused. A static test resolves every new SGLANG_READS name in the ca4 source tree. Fails on f908c1b5 (no harness)."""
import ast
import copy
import importlib.util
import inspect
import json
import os
import sys
import types

import pytest

import draft_fixture as DF

torch = pytest.importorskip("torch")

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOOKS = os.path.join(LAYER, "examples", "sglang", "hooks")
HARNESS = os.path.join(HOOKS, "draft_capture_sglang.py")
CA4 = os.environ.get("MK_SGLANG_CA4_SRC",
                     "/nfs/data/dev_ji/avo/monokernel_dev/_scratch/w300_eval/src/sglang_ca4bedfffa/python")
sys.path.insert(0, os.path.join(LAYER, "judge"))
import ut_gates as U  # noqa: E402

Q, CHAIN, W, H = 3, 2, 16, 4
PREFIX, ACCEPT = [5, 30], [3, 1]          # request 0 below the seed width (pads), request 1 above (full seed)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture()
def hooks(tmp_path):
    """A drafter task's hooks/: the sglang package files the harness needs + the drafter extras (vendor_hooks)."""
    vh = _load("_t_dcs_vh", os.path.join(LAYER, "tools", "vendor_hooks.py"))
    d = tmp_path / "task" / "hooks"
    vh.vendor("sglang", str(d), draft=True)
    return d


@pytest.fixture()
def DC(hooks):
    name = f"_t_dcs_{abs(hash(str(hooks)))}"
    m = _load(name, str(hooks / "draft_capture_sglang.py"))
    yield m
    for k in [k for k in sys.modules if k.startswith("_dcs_")]:
        sys.modules.pop(k, None)
    sys.modules.pop(name, None)


ENTRY_SRC = '''
import torch
from torch import nn

_is_cuda = False


class Norm(nn.Module):
    def __init__(self, w, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(w)
        self.variance_epsilon = eps

    def forward(self, x):
        return x * self.weight


class ReplicatedLinear(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(h, 2 * h, dtype=torch.bfloat16))
        self.h = h

    def forward(self, x):
        return x[..., :self.h] + x[..., self.h:]


class Attn(nn.Module):
    def __init__(self, lid):
        super().__init__()
        self.indexer = nn.Identity()
        self.layer_id = lid


class Dec(nn.Module):
    """forward(positions, h, forward_batch, zero_allocator, prev_topk_indices=None) -> (hidden, topk): the top-k of a
    row at position p holds the min(p + 1, W) keys 0..p, -1 padded (sequence positions)."""
    W = 16

    def __init__(self, lid):
        super().__init__()
        self.self_attn = Attn(lid)
        self.layer_id = lid

    def forward(self, positions, h, forward_batch, zero_allocator, prev_topk_indices=None):
        col = torch.arange(self.W)[None, :]
        n = torch.clamp(positions[:, None] + 1, max=self.W)
        topk = torch.where(col < n, col, torch.full_like(col, -1)).to(torch.int32)
        out = h + positions[:, None].float()
        if prev_topk_indices is not None:
            out = out + (prev_topk_indices[: h.shape[0]] >= 0).sum(1, keepdim=True).float()
        return out, topk


class Emb(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.weight = w


class FakeNextN(nn.Module):
    def __init__(self, emb, lid=3, h=4):
        super().__init__()
        self.embed_tokens = Emb(emb)
        self.enorm = Norm(torch.full((h,), 2.0))
        self.hnorm = Norm(torch.full((h,), 3.0))
        self.eh_proj = ReplicatedLinear(h)
        self.rot_weight = None
        self.decoder = Dec(lid)
        self.shared_head = nn.Module()
        self.shared_head.norm = Norm(torch.full((h,), 1.5))

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        h = forward_batch.spec_info.hidden_states
        eh_input = torch.cat((self.enorm(input_embeds), self.hnorm(h)), dim=-1)
        hidden_states = self.eh_proj(eh_input)
        seed = forward_batch.spec_info.dsa_topk_indices if getattr(forward_batch, "reuse_dsa_topk_indices", False) \\
            else None
        hidden_states, topk = self.decoder(positions, hidden_states, forward_batch, None, prev_topk_indices=seed)
        cap = getattr(forward_batch.spec_info, "dsa_seed_topk_capture", None)
        sel = getattr(forward_batch.spec_info, "dsa_seed_topk_select", None)
        if cap is not None and sel is not None:          # ca4's draft extend after a prefill: the selected rows
            cap[: len(sel)].copy_(topk[torch.as_tensor(sel)])
        elif cap is not None:
            cap[: topk.shape[0]].copy_(topk)
        return self.shared_head.norm(hidden_states)
'''


class _Mode:
    def __init__(self, kind):
        self.kind = kind

    def is_draft_extend_v2(self):
        return self.kind == "DRAFT_EXTEND_V2"

    def is_decode(self):
        return self.kind == "DECODE"

    def is_extend(self):
        return self.kind in ("EXTEND", "DRAFT_EXTEND_V2")


class _Spec(types.SimpleNamespace):
    def is_draft_input(self):
        return True

    def is_verify_input(self):
        return False


@pytest.fixture()
def nextn(tmp_path):
    p = tmp_path / "_fake_nextn_g3.py"
    p.write_text(ENTRY_SRC)
    mod = _load(f"_fake_nextn_g3_{abs(hash(str(tmp_path)))}", str(p))
    return mod.FakeNextN(torch.nn.Parameter(torch.zeros(10, H)))


def run_cycle(nx, prefix, accept, *, gen, h_in=None, break_at=None):
    """One draft cycle as ca4 runs it: DRAFT_EXTEND_V2 (R x Q rows at P_r .. P_r+Q-1, seq_lens = prefix,
    select r*Q + a_r - 1, the seed captured into spec_info) then CHAIN draft decodes (position P_r + a_r - 1 + j, h =
    the previous output at the selected rows, the seed = capture[select] reused by every step). ``break_at``: inject
    one framework defect (tests)."""
    R = len(prefix)
    sel = [r * Q + a - 1 for r, a in enumerate(accept)]
    pos = [p + j for p in prefix for j in range(Q)]
    if break_at == "extend_positions":
        pos[1] += 1
    si = _Spec(hidden_states=torch.randn(R * Q, H, generator=gen) if h_in is None else h_in,
               num_accept_tokens=torch.tensor(accept), num_front_tokens=0, select_index=torch.tensor(sel),
               dsa_seed_topk_capture=torch.zeros(R * Q, W, dtype=torch.int32))
    if break_at in ("no_front", "no_select"):            # kfix m4: the framework object lacks the field
        delattr(si, "num_front_tokens" if break_at == "no_front" else "select_index")
    elif break_at in ("front_none", "front_1", "select_none", "select_off"):
        k, v = {"front_none": ("num_front_tokens", None), "front_1": ("num_front_tokens", 1),
                "select_none": ("select_index", None), "select_off": ("select_index", torch.tensor([0, 3]))}[break_at]
        setattr(si, k, v)
    fb = types.SimpleNamespace(forward_mode=_Mode("DRAFT_EXTEND_V2"), spec_info=si, seq_lens=torch.tensor(prefix),
                               batch_size=R, reuse_dsa_topk_indices=False)
    post = nx(None, torch.tensor(pos), fb, input_embeds=torch.randn(R * Q, H, generator=gen))
    seed = si.dsa_seed_topk_capture[torch.tensor([0, 1] if break_at == "row_map" else sel)]
    h = post[torch.tensor(sel)]
    for j in range(1, CHAIN + 1):
        dpos = [p + a - 1 + j for p, a in zip(prefix, accept)]
        if break_at == "decode_positions" and j == 2:
            dpos[0] += 1
        hh = h + 1.0 if break_at == "recycle" and j == 2 else h
        dsi = _Spec(hidden_states=hh, dsa_topk_indices=seed)
        dsl = [x + 7 for x in dpos] if break_at == "decode_seq_lens" and j == 2 else dpos
        fb = types.SimpleNamespace(forward_mode=_Mode("DECODE"), spec_info=dsi, seq_lens=torch.tensor(dsl),
                                   batch_size=R, reuse_dsa_topk_indices=True)
        h = nx(None, torch.tensor(dpos), fb, input_embeds=torch.randn(R, H, generator=gen))
    return R * Q, R


def _probe(call):
    """A count-rule measurement stand-in (the harness's native measurement; here: the fake attends the seed's count)."""
    return "valid_entries"


def _recorder(DC, nx, count_probe=_probe):
    return DC.DraftRecorder(nx, Q=Q, chain=CHAIN, reuse=True, width=W, count_probe=count_probe).install()


KV = [{"key": "attn_mqa"}, {"key": "index_k"}]


# ------------------------------------------------------------------------------------------------ the recorder

def test_recorder_observes_the_framework(DC, nextn):
    gen = torch.Generator().manual_seed(0)
    rec = _recorder(DC, nextn)
    assert "forward" in vars(nextn) and "forward" in vars(nextn.decoder)
    with rec.recording():
        run_cycle(nextn, PREFIX, ACCEPT, gen=gen)
    run_cycle(nextn, [p + a for p, a in zip(PREFIX, ACCEPT)], [1, 2], gen=gen)       # a native (unrecorded) cycle
    rec.remove()
    assert "forward" not in vars(nextn) and "forward" not in vars(nextn.decoder)    # removed, the class forward again
    obs = rec.observed(KV)
    assert obs == {"seq_lens_semantics": {"draft_extend": "prefix_excl_q", "draft_decode": "prefix_excl_q"},
                   "recycle": "post_final_norm",
                   "extend_rows_rule": "verify_rows", "kv_caches": KV, "seed_dtype": "int32", "seed_pad": -1,
                   "row_map": "last_accepted_row", "count_rule": "valid_entries"}
    blk = rec.observed_block()
    assert blk["draft_calls"] == 6 and (blk["extend_steps"], blk["decode_steps"]) == (1, 2)
    assert blk["checked"] == {"seq_lens_semantics": 6, "extend_rows_rule": 2, "recycle": 4, "row_map": 4, "seed": 4,
                              "count_rule": 4}
    ext, d1, d2 = rec.rows
    assert ext["phase"] == "draft_extend" and ext["tokens"] == 6 and ext["hidden_distinct_rows"] == 6
    assert "seed_distinct_rows" not in ext                         # an extend consumes no seed
    assert ext["positions"] == [5, 6, 7, 30, 31, 32] and ext["seq_lens"] == [5, 30]
    assert d1["positions"] == [8, 31] and d2["positions"] == [9, 32]
    assert (d1["seed_distinct_rows"], d1["seed_rows_with_pad"]) == (2, 1)    # request 0 (pos 7 < W) padded


def test_recorder_evidence_is_from_the_tensors(DC, nextn):
    """Identical h rows / one-request seeds give the uninformative counts (not the declaration's)."""
    rec = _recorder(DC, nextn)
    with rec.recording():
        run_cycle(nextn, [40, 40], [3, 3], gen=torch.Generator().manual_seed(1), h_in=torch.ones(6, H))
    rec.remove()
    ext, d1, _ = rec.rows
    assert ext["hidden_distinct_rows"] == 1                       # every row of the h handed over is the same
    assert (d1["seed_distinct_rows"], d1["seed_rows_with_pad"]) == (1, 0)    # both requests full, same seed
    with pytest.raises(DC.fw().DraftError, match="seed_pad"):
        rec.observed(KV)                                          # no pad ever seen: never defaulted to -1


@pytest.mark.parametrize("defect,needle", [
    ("extend_positions", "P_r .. P_r\\+Q-1"),
    ("decode_positions", "P_r \\+ a_r - 1 \\+ j"),
    ("recycle", "neither the previous step's post-norm output"),
    ("row_map", "last accepted rows"),
])
def test_framework_defects_refused(DC, nextn, defect, needle):
    rec = _recorder(DC, nextn)
    with pytest.raises(DC.fw().DraftError, match=needle):
        with rec.recording():
            run_cycle(nextn, PREFIX, ACCEPT, gen=torch.Generator().manual_seed(2), break_at=defect)
    rec.remove()


@pytest.mark.parametrize("defect,needle", [
    ("no_front", "spec_info has no num_front_tokens"),
    ("no_select", "spec_info has no select_index"),
    ("front_none", "num_front_tokens None: not 0"),
    ("front_1", "num_front_tokens 1: not 0"),
    ("select_off", "select_index \\[0, 3\\] != the last accepted rows"),
])
def test_kfix_extend_fields_never_defaulted(DC, nextn, defect, needle):
    """kfix m4: an absent num_front_tokens / select_index is refused (no default, no skipped check); fails on fba35508
    for no_front / no_select / front_none (read there as 0 / skipped)"""
    rec = _recorder(DC, nextn)
    with pytest.raises(DC.fw().DraftError, match=needle):
        with rec.recording():
            run_cycle(nextn, PREFIX, ACCEPT, gen=torch.Generator().manual_seed(2), break_at=defect)
    rec.remove()


def test_kfix_select_index_none_rows_still_observed(DC, nextn):
    """select_index None (the framework's eager extend input carries none): accepted, and the selected rows are still
    checked by observation (the row map on the consumed seed, the recycle at those rows: both counted)"""
    rec = _recorder(DC, nextn)
    with rec.recording():
        run_cycle(nextn, PREFIX, ACCEPT, gen=torch.Generator().manual_seed(2), break_at="select_none")
    rec.remove()
    assert rec.observed_block()["checked"]["row_map"] >= 1 and rec.observed_block()["checked"]["recycle"] >= 1


def test_missing_observations_refused(DC, nextn):
    rec = _recorder(DC, nextn, count_probe=None)
    with rec.recording():
        run_cycle(nextn, PREFIX, ACCEPT, gen=torch.Generator().manual_seed(3))
    rec.remove()
    with pytest.raises(DC.fw().DraftError, match="count_rule"):
        rec.observed(KV)                                          # measured, never assumed
    with pytest.raises(DC.fw().DraftError, match="kv_caches"):
        rec.observed([])
    rec2 = _recorder(DC, nextn)
    rec2.remove()
    with pytest.raises(DC.fw().DraftError, match="extend and its chain"):
        rec2.observed(KV)                                         # nothing ran


def test_decode_without_its_extend_refused(DC, nextn):
    rec = _recorder(DC, nextn)
    dsi = _Spec(hidden_states=torch.ones(2, H), dsa_topk_indices=torch.zeros(2, W, dtype=torch.int32))
    fb = types.SimpleNamespace(forward_mode=_Mode("DECODE"), spec_info=dsi, seq_lens=torch.tensor([8, 9]),
                               batch_size=2, reuse_dsa_topk_indices=True)
    with pytest.raises(DC.fw().DraftError, match="without its own cycle's draft extend"):
        nextn(None, torch.tensor([8, 9]), fb, input_embeds=torch.ones(2, H))
    rec.remove()


def test_merge_evidence_matches_the_reference(DC, nextn):
    rec = _recorder(DC, nextn)
    with rec.recording():
        run_cycle(nextn, PREFIX, ACCEPT, gen=torch.Generator().manual_seed(4))
    rec.remove()
    ref = {"schema": "mk.facts/1", "steps": [{"index": i, "phase": r["phase"], "num_reqs": r["num_reqs"],
                                              "tokens": r["tokens"], "q_per_req": r["q_per_req"], "width": 2,
                                              "seq_lens": r["seq_lens"]} for i, r in enumerate(rec.rows)]}
    got = DC.merge_evidence(ref, rec.rows)
    assert [s["hidden_distinct_rows"] for s in got["steps"]] == [6, 2, 2]
    for k, v in (("phase", "draft_decode"), ("num_reqs", 1), ("tokens", 3), ("seq_lens", [5, 31])):
        bad = copy.deepcopy(ref)
        bad["steps"][0][k] = v
        with pytest.raises(DC.fw().DraftError):
            DC.merge_evidence(bad, rec.rows)
    with pytest.raises(DC.fw().DraftError, match="recorded draft steps"):
        DC.merge_evidence({"steps": ref["steps"][:2]}, rec.rows)


# ------------------------------------------------------------------------------------------------ finalize -> judge

@pytest.fixture()
def fake_sglang(monkeypatch):
    spec = types.SimpleNamespace(speculative_num_draft_tokens=Q, speculative_num_steps=CHAIN + 1,
                                 speculative_eagle_topk=1, speculative_use_rejection_sampling=False)
    mods = {}
    for n in ("sglang", "sglang.srt", "sglang.srt.runtime_context", "sglang.srt.configs",
              "sglang.srt.configs.model_config", "sglang.srt.speculative", "sglang.srt.speculative.eagle_info"):
        mods[n] = types.ModuleType(n)
        monkeypatch.setitem(sys.modules, n, mods[n])
    mods["sglang.srt.runtime_context"].get_spec = lambda: spec
    mc = mods["sglang.srt.configs.model_config"]
    mc.get_dsa_index_kpool = lambda c: getattr(c, "index_kpool", 1)
    mc.get_dsa_mtp_topk_width = lambda c: c.index_topk + getattr(c, "index_kpool", 1) - 1

    class EagleDraftExtendInput:
        dsa_seed_topk_capture = None
        dsa_seed_topk_select = None
        select_index = None
    mods["sglang.srt.speculative.eagle_info"].EagleDraftExtendInput = EagleDraftExtendInput
    return spec


def _worker(nx, **kw):
    hf = types.SimpleNamespace(num_hidden_layers=3, num_nextn_predict_layers=1, n_routed_experts=256,
                               num_experts_per_tok=8, n_shared_experts=1, scoring_func="sigmoid",
                               routed_scaling_factor=2.5, index_topk=W)
    target = types.SimpleNamespace(model=types.SimpleNamespace(model=types.SimpleNamespace(
        embed_tokens=types.SimpleNamespace(weight=nx.embed_tokens.weight))), token_to_kv_pool=object())
    runner = types.SimpleNamespace(is_draft_worker=True, model_config=types.SimpleNamespace(hf_config=hf),
                                   spec_algorithm=types.SimpleNamespace(name="EAGLE"), token_to_kv_pool=object(),
                                   model=types.SimpleNamespace(model=nx))
    w = dict(draft_runner=runner, target_worker=types.SimpleNamespace(model_runner=target),
             speculative_num_draft_tokens=Q, speculative_num_steps=CHAIN + 1, topk=1,
             index_share_for_mtp_iteration=True, seed_dsa_topk_from_draft_extend=True, dsa_seed_topk_width=W)
    w.update(kw)
    return types.SimpleNamespace(**w)


def _meta(M):
    return DF.meta(M, q_per_req=Q, draft_chain=CHAIN, draft_num_reqs=[2], draft_contexts=[32], draft_ctx_mix=None,
                   draft_seed={"reuse": True, "width": W})


def _captured_task(tmp_path, DC, nx, M, meta):
    """The task after facts_writer.write_capture_facts (steps.json without evidence, kv.json) + a recorded capture."""
    task = tmp_path / "task"
    (task / "facts").mkdir(parents=True, exist_ok=True)
    (task / "meta.json").write_text(json.dumps(meta))
    rec = _recorder(DC, nx)
    with rec.recording():
        run_cycle(nx, PREFIX, ACCEPT, gen=torch.Generator().manual_seed(5))
    rec.remove()
    sig = {"draft_extend": "de_r2q3_ctx32", "draft_decode": "dd_r2_ctx32"}
    steps = [{"index": i, "case": sig[r["phase"]], "phase": r["phase"], "width": 2, "num_reqs": 2,
              "q_per_req": r["q_per_req"], "tokens": r["tokens"], "seq_lens": r["seq_lens"]}
             for i, r in enumerate(rec.rows)]
    (task / "facts" / "steps.json").write_text(json.dumps({"schema": "mk.facts/1", "n_steps": 3, "steps": steps}))
    (task / "facts" / "kv.json").write_text(json.dumps({"caches": KV}))
    return task, rec


def test_capture_finalize_passes_the_judge(DC, nextn, tmp_path, fake_sglang):
    M = U._mt()
    meta = _meta(M)
    task, rec = _captured_task(tmp_path, DC, nextn, M, meta)
    w = _worker(nextn)
    assert DC.capture_finalize(str(task), 1, rec, w, meta) is None             # rank 0 writes
    got = DC.capture_finalize(str(task), 0, rec, w, meta, prune_result={"draft_layer": {"src": 78, "dst": 3},
                                                                        "num_hidden_layers": 3})
    assert got == ["draft.json", "steps.json"]
    body = json.loads((task / "facts" / "draft.json").read_text())
    steps = json.loads((task / "facts" / "steps.json").read_text())
    assert body["draft_layer_ids"] == [78] and body["hidden"]["vehicle_layers"] == [0, 1, 2]
    assert body["vehicle"]["draft_layer"] == {"src": 78, "dst": 3}
    assert body["seed"]["pad"] == -1 and body["seed"]["count_rule"] == "valid_entries"
    assert body["observed"]["checked"]["row_map"] == 2 and body["observed"]["decode_steps"] == 2
    assert U.draft_fact_problems(body, meta, M) == [] and U.draft_observed_problems(body, meta, M) == []
    assert U.draft_steps_problems(steps, meta, M, body) == []
    with open(os.path.join(LAYER, "families", "sglang_dsa_draft.json")) as fh:
        fam = json.load(fh)
    assert U.draft_informativeness_problems(str(task), meta, fam, iface={}) == []
    import jsonschema
    for name, doc in (("facts.draft.schema.json", body), ("facts.steps.schema.json", steps)):
        with open(os.path.join(LAYER, "interface", "schemas", name)) as fh:
            assert not list(jsonschema.Draft202012Validator(json.load(fh)).iter_errors(doc)), name


@pytest.mark.parametrize("kw,needle", [
    ({"speculative_num_draft_tokens": 4}, "speculative_num_draft_tokens 4"),
    ({"speculative_num_steps": 5}, "speculative_num_steps 5"),
    ({"topk": 2}, "topk 2"),
    ({"index_share_for_mtp_iteration": False}, "seed share False"),
    ({"seed_dsa_topk_from_draft_extend": False}, "from draft extend False"),
    ({"dsa_seed_topk_width": 2048}, "dsa_seed_topk_width 2048"),
])
def test_check_draft_worker_refuses_another_drafter(DC, nextn, fake_sglang, kw, needle):
    M = U._mt()
    with pytest.raises(DC.fw().DraftError, match=needle):
        DC.check_draft_worker(_worker(nextn, **kw), _meta(M))
    w = _worker(nextn)
    w.draft_runner.is_draft_worker = False
    with pytest.raises(DC.fw().DraftError, match="is_draft_worker"):
        DC.check_draft_worker(w, _meta(M))


def test_vehicle_map_refuses(DC):
    """MKDRAFT4: ca4 builds the NextN decoder as layer 0 of the draft runner (observed on GPU); the vehicle maps by the
    checkpoint NAME index: the live draft config's num_hidden_layers (and the cut's) == the renamed draft layer."""
    body = {"draft_layer_ids": [0], "hidden": {}, "target_num_hidden_layers": 3}
    with pytest.raises(DC.fw().DraftError, match="draft_layer"):
        DC.vehicle_map(body, {"pruned": "x"})
    with pytest.raises(DC.fw().DraftError, match="renamed draft layer 4"):
        DC.vehicle_map(body, {"draft_layer": {"src": 78, "dst": 4}, "num_hidden_layers": 4})
    with pytest.raises(DC.fw().DraftError, match="renamed draft layer 3"):
        DC.vehicle_map(body, {"draft_layer": {"src": 78, "dst": 3}})          # the cut's count unread
    out = DC.vehicle_map(body, {"draft_layer": {"src": 78, "dst": 3}, "num_hidden_layers": 3})
    assert out["draft_layer_ids"] == [78] and out["live_layer_ids"] == [0] and out["hidden"]["vehicle_layers"] == [0, 1, 2]


def test_ca4_seq_lens_per_phase_and_prefill_cycle(DC, nextn):
    """MKDRAFT4 (ca4 observed, explore x1e): the draft extend after a prefill (ForwardMode.EXTEND, seed selected per
    request) opens a non-reference cycle whose chain is checked; DRAFT_EXTEND_V2 seq_lens = P + Q (prefix_plus_q) and
    every chain step seq_lens = P + a (chain_base): recorded per phase, never forced into one value."""
    gen = torch.Generator().manual_seed(0)
    rec = _recorder(DC, nextn, count_probe=None)
    L = [10, 20]
    si = _Spec(hidden_states=torch.randn(sum(L), H, generator=gen), dsa_seed_topk_select=[L[0] - 1, sum(L) - 1],
               dsa_seed_topk_capture=torch.zeros(2, W, dtype=torch.int32), num_front_tokens=0)
    pos = [j for n in L for j in range(n)]
    fb = types.SimpleNamespace(forward_mode=_Mode("EXTEND"), spec_info=si, seq_lens=torch.tensor(L), batch_size=2,
                               reuse_dsa_topk_indices=False)
    post = nextn(None, torch.tensor(pos), fb, input_embeds=torch.randn(sum(L), H, generator=gen))
    seed, h = si.dsa_seed_topk_capture.clone(), post[torch.tensor(si.dsa_seed_topk_select)]
    for j in range(1, CHAIN + 1):                      # the prefill chain: L - 1 + j, seq_lens = L (chain base)
        dpos = [n - 1 + j for n in L]
        fb = types.SimpleNamespace(forward_mode=_Mode("DECODE"), spec_info=_Spec(hidden_states=h, dsa_topk_indices=seed),
                                   seq_lens=torch.tensor(L), batch_size=2, reuse_dsa_topk_indices=True)
        h = nextn(None, torch.tensor(dpos), fb, input_embeds=torch.randn(2, H, generator=gen))
    assert rec.prefill_cycles == 1 and rec.rows == []
    # two prefill batches (the scheduler's prefill budget) before one decode batch: one cycle, admission order
    rec2 = _recorder(DC, nextn, count_probe=None)
    hs, seeds = [], []
    for n in L:
        si2 = _Spec(hidden_states=torch.randn(n, H, generator=gen), dsa_seed_topk_select=[n - 1],
                    dsa_seed_topk_capture=torch.zeros(1, W, dtype=torch.int32), num_front_tokens=0)
        fb = types.SimpleNamespace(forward_mode=_Mode("EXTEND"), spec_info=si2, seq_lens=torch.tensor([n]),
                                   batch_size=1, reuse_dsa_topk_indices=False)
        post2 = nextn(None, torch.arange(n), fb, input_embeds=torch.randn(n, H, generator=gen))
        hs.append(post2[n - 1:n])
        seeds.append(si2.dsa_seed_topk_capture.clone())
    h2, seed2 = torch.cat(hs), torch.cat(seeds)
    for j in range(1, CHAIN + 1):
        fb = types.SimpleNamespace(forward_mode=_Mode("DECODE"), spec_info=_Spec(hidden_states=h2, dsa_topk_indices=seed2),
                                   seq_lens=torch.tensor(L), batch_size=2, reuse_dsa_topk_indices=True)
        h2 = nextn(None, torch.tensor([n - 1 + j for n in L]), fb, input_embeds=torch.randn(2, H, generator=gen))
    rec2.remove()
    assert rec2.prefill_cycles == 1 and rec2.sem == {"draft_decode": {"chain_base"}}
    for P, A in ((L, [1, 3]), ([10 + 1, 20 + 3], [3, 2])):   # two ca4 cycles: extend P..P+Q-1, chain at P+a-1+j
        sel = [r * Q + a - 1 for r, a in enumerate(A)]
        esi = _Spec(hidden_states=torch.randn(2 * Q, H, generator=gen), num_accept_tokens=torch.tensor(A),
                    num_front_tokens=0, select_index=None, dsa_seed_topk_capture=torch.zeros(2 * Q, W, dtype=torch.int32))
        fb = types.SimpleNamespace(forward_mode=_Mode("DRAFT_EXTEND_V2"), spec_info=esi,
                                   seq_lens=torch.tensor([p + Q for p in P]), batch_size=2, reuse_dsa_topk_indices=False)
        with rec.recording():
            post = nextn(None, torch.tensor([p + j for p in P for j in range(Q)]), fb,
                         input_embeds=torch.randn(2 * Q, H, generator=gen))
        seed, h = esi.dsa_seed_topk_capture[torch.tensor(sel)], post[torch.tensor(sel)]
        base = [p + a for p, a in zip(P, A)]
        for j in range(1, CHAIN + 1):
            fb = types.SimpleNamespace(forward_mode=_Mode("DECODE"),
                                       spec_info=_Spec(hidden_states=h, dsa_topk_indices=seed),
                                       seq_lens=torch.tensor(base), batch_size=2, reuse_dsa_topk_indices=True)
            with rec.recording():
                h = nextn(None, torch.tensor([b - 1 + j for b in base]), fb, input_embeds=torch.randn(2, H, generator=gen))
    rec.remove()
    assert rec.sem == {"draft_extend": {"prefix_plus_q"}, "draft_decode": {"chain_base"}}
    with pytest.raises(DC.fw().DraftError, match="count_rule"):    # no count probe ran: still refused
        rec.observed(KV)
    rec.count_probe = _probe
    rec.seen["count_rule"] = {"valid_entries"}
    obs = rec.observed(KV)
    assert obs["seq_lens_semantics"] == {"draft_extend": "prefix_plus_q", "draft_decode": "chain_base"}
    assert len(rec.rows) == 2 * (1 + CHAIN) and rec.checked["row_map"] == 2 * CHAIN


def test_decode_seq_lens_no_single_semantics_refused(DC, nextn):
    """A chain whose seq_lens follow none of the rules on some step is refused (never a guessed value)."""
    gen = torch.Generator().manual_seed(1)
    rec = _recorder(DC, nextn)
    with pytest.raises(DC.fw().DraftError, match="seq_lens"):
        run_cycle(nextn, PREFIX, ACCEPT, gen=gen, break_at="decode_seq_lens")
    rec.remove()


def test_identity_stamps_the_drafter_files(DC, hooks, tmp_path):
    ident = DC.identity(str(hooks))
    assert sorted(ident["files"]) == sorted(DC.FILES)
    man = {"generator": {"sglang_draft": ident}}
    assert DC.identity_problems(str(tmp_path / "task"), man) == []
    (hooks / "probe_seq_draft.py").write_text((hooks / "probe_seq_draft.py").read_text() + "\n")
    assert any("probe_seq_draft.py" in p for p in DC.identity_problems(str(tmp_path / "task"), man))
    os.unlink(hooks / "mt_cases_draft.py")
    with pytest.raises(FileNotFoundError, match="mt_cases_draft.py"):
        DC.identity(str(hooks))


def test_control_body_contexts(DC, nextn):
    """control_body: the DRAFT_CONTROL_BODIES text as a context manager over the entry owner (perturb, restore)."""
    with DC.control_body("swap_entry_norms", {"layer": nextn}):
        assert torch.equal(nextn.enorm.weight, torch.full((H,), 3.0))
    assert torch.equal(nextn.enorm.weight, torch.full((H,), 2.0))
    seen = []
    orig = type(nextn.decoder).forward

    def spy(self, *a, **k):
        seen.append(k.get("prev_topk_indices"))
        return orig(self, *a, **k)
    seed = torch.tensor([[0, 1, -1], [0, 1, 2]], dtype=torch.int32)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(type(nextn.decoder), "forward", spy)
        with DC.control_body("seed_row0", {"layer": nextn}):
            nextn.decoder(torch.tensor([3, 4]), torch.ones(2, H), None, None, prev_topk_indices=seed)
    assert torch.equal(seen[-1], seed[:1].expand(2, 3)) and "forward" not in vars(nextn.decoder)
    with pytest.raises(RuntimeError, match="no custom drafter control 'stale_seed'"):
        DC.control_body("stale_seed", {"layer": nextn})
    with pytest.raises(RuntimeError, match="env\\['layer'\\]"):
        DC.control_body("seed_row0", {})


# ------------------------------------------------------------------------------------------------ label / reads

def test_example_header_and_purity():
    src = open(HARNESS).read()
    assert src.startswith("# WRITTEN FOR SGLang 0.0.0+gca4bedfffa (commit ca4bedfffa")
    assert "EXAMPLE, NOT A DEPENDENCY" in " ".join(src[:3000].split())
    for n in ast.parse(src).body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in n.names] + [getattr(n, "module", None) or ""]
            assert not any(x.split(".")[0] in ("sglang", "torch", "vllm", "aiter") for x in names), names


def test_every_read_exists_in_the_ca4_tree():
    import test_fw_sglang_draft as TF
    root = os.path.join(CA4, "sglang")
    if not os.path.isdir(os.path.join(root, "srt")):
        pytest.skip(f"no SGLang ca4bedfffa source tree at {CA4} (set MK_SGLANG_CA4_SRC)")
    DCm = _load("_t_dcs_reads", HARNESS)
    missing = []
    for mod, names in DCm.SGLANG_READS.items():
        rel = mod.split(".")
        path = os.path.join(CA4, *rel) + ".py"
        if not os.path.isfile(path):
            missing.append(f"{mod}: no module file")
            continue
        tree = ast.parse(open(path).read())
        classes = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
        top = TF._module_names(tree)
        for name in names:
            cls, _, attr = name.partition(".")
            if not attr:
                if cls not in top:
                    missing.append(f"{mod}:{name}")
            elif cls not in classes or attr not in TF._class_names(classes[cls]) | _properties(classes[cls]):
                missing.append(f"{mod}:{name}")
    assert not missing, missing
    # the decoder keyword the recorder reads the consumed seed from (SEED_KW) is a parameter of the ca4 layer forward
    tree = ast.parse(open(os.path.join(CA4, "sglang", "srt", "models", "deepseek_v2.py")).read())
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "DeepseekV2DecoderLayer")
    fwd = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    assert DCm.SEED_KW in [a.arg for a in fwd.args.args + fwd.args.kwonlyargs]
    # ... and the entry owner passes it by that keyword
    nx = ast.parse(open(os.path.join(CA4, "sglang", "srt", "models", "deepseek_nextn.py")).read())
    assert f"{DCm.SEED_KW}=" in ast.unparse(nx)


def _properties(cls_node):
    """``@property`` methods are attributes too (``TpModelWorker.model_runner``)."""
    return {n.name for n in cls_node.body if isinstance(n, ast.FunctionDef)
            and any(isinstance(d, ast.Name) and d.id == "property" for d in n.decorator_list)}


def test_graph_capture_calls_are_not_read(DC, nextn, monkeypatch):
    """Under CUDA-graph capture the recorder touches no tensor (counted only); a RECORDED step there is refused."""
    monkeypatch.setattr(DC, "_capturing", lambda: True)
    rec = _recorder(DC, nextn)
    run_cycle(nextn, PREFIX, ACCEPT, gen=torch.Generator().manual_seed(9))
    assert rec.graph_calls == 3 and rec.calls == []
    with pytest.raises(DC.fw().DraftError, match="under CUDA-graph capture"):
        with rec.recording():
            run_cycle(nextn, PREFIX, ACCEPT, gen=torch.Generator().manual_seed(9))
    rec.remove()
