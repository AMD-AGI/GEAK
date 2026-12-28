"""MKDRAFT-3 (4): examples/sglang/hooks/fw_sglang_draft.py (WRITTEN FOR SGLang ca4bedfffa), on fakes (no SGLang):
the two draft step kinds, the seed of a draft_decode step, the entry checks (rot_weight refused, the cat / fused
path -> eps_shared, eh_proj TP layout, pos0 mask from the source), the observe_* helpers, and draft_facts -- whose
body passes ut_gates.draft_fact_problems against the task meta and refuses whatever it cannot read.
A static test resolves every SGLANG_READS name in the ca4 source tree (skipped when the tree is absent).
Fails on 68fb3fd5 (no fw_sglang_draft.py)."""
import ast
import importlib.util
import os
import sys
import textwrap
import types

import pytest

import draft_fixture as DF

torch = pytest.importorskip("torch")

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOOK = os.path.join(LAYER, "examples", "sglang", "hooks", "fw_sglang_draft.py")
CA4 = os.environ.get("MK_SGLANG_CA4_SRC",
                     "/nfs/data/dev_ji/avo/monokernel_dev/_scratch/w300_eval/src/sglang_ca4bedfffa/python")
sys.path.insert(0, os.path.join(LAYER, "judge"))
import ut_gates as U  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def D():
    return _load("_t_fw_sglang_draft", HOOK)


ENTRY_SRC = '''
import torch
from torch import nn

_is_cuda = {is_cuda}


class Norm(nn.Module):
    def __init__(self, w, eps):
        super().__init__()
        self.weight = nn.Parameter(w)
        self.variance_epsilon = eps


class {lin}(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(4, 8, dtype=torch.bfloat16))


class Emb(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.weight = w


class Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.indexer = nn.Identity()
        self.layer_id = 0


class Dec(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Attn()
        self.layer_id = 78                 # read by draft_facts (never assumed = num_hidden_layers)


class FakeNextN(nn.Module):
    def __init__(self, emb):
        super().__init__()
        self.embed_tokens = Emb(emb)
        self.enorm = Norm(torch.full((4,), 2.0), 1e-5)
        self.hnorm = Norm(torch.full((4,), 3.0), 2e-5)
        self.eh_proj = {lin}()
        self.rot_weight = None
        self.decoder = Dec()
        self.shared_head = nn.Module()
        self.shared_head.norm = Norm(torch.ones(4), 1e-5)

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        h = forward_batch.spec_info.hidden_states
        {pos0}eh_input = torch.cat((self.enorm(input_embeds), self.hnorm(h)), dim=-1)
        hidden_states = self.eh_proj(eh_input)
        return self.decoder(positions, hidden_states, forward_batch, None)
'''


def _entry_module(tmp_path, name, *, is_cuda=False, lin="ReplicatedLinear", pos0=False):
    src = ENTRY_SRC.format(is_cuda=is_cuda, lin=lin,
                           pos0="input_embeds = torch.where((positions == 0)[:, None], 0, input_embeds)\n        "
                           if pos0 else "")
    p = tmp_path / f"{name}.py"
    p.write_text(src)
    return _load(name, str(p))


@pytest.fixture()
def fake_sglang(monkeypatch):
    """sglang.srt.runtime_context.get_spec / configs.model_config / speculative.eagle_info, as ca4 shapes them."""
    spec = types.SimpleNamespace(speculative_num_draft_tokens=6, speculative_num_steps=5, speculative_eagle_topk=1,
                                 speculative_use_rejection_sampling=False)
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


def _hf(**kw):
    c = dict(num_hidden_layers=78, num_nextn_predict_layers=1, n_routed_experts=256, num_experts_per_tok=8,
             n_shared_experts=1, scoring_func="sigmoid", routed_scaling_factor=2.5, index_topk=2048,
             index_share_for_mtp_iteration=True)
    c.update(kw)
    return types.SimpleNamespace(**c)


def _objs(mod, hf=None, *, share=True, width=2048, from_extend=True):
    emb = torch.nn.Parameter(torch.zeros(10, 4))
    nextn = mod.FakeNextN(emb)
    target = types.SimpleNamespace(model=types.SimpleNamespace(model=types.SimpleNamespace(
        embed_tokens=types.SimpleNamespace(weight=emb))), token_to_kv_pool=object())
    runner = types.SimpleNamespace(is_draft_worker=True, model_config=types.SimpleNamespace(hf_config=hf or _hf()),
                                   spec_algorithm=types.SimpleNamespace(name="EAGLE"), token_to_kv_pool=object())
    worker = types.SimpleNamespace(index_share_for_mtp_iteration=share, dsa_seed_topk_width=width,
                                   seed_dsa_topk_from_draft_extend=from_extend, dsa_index_topk=2048)
    return nextn, worker, runner, target


OBS = {"recycle": "post_final_norm", "extend_rows_rule": "verify_rows", "seq_lens_semantics": "prefix_excl_q",
       "kv_caches": [{"key": "attn_mqa"}, {"key": "index_k"}], "seed_dtype": "torch.int32", "seed_pad": -1,
       "row_map": "last_accepted_row", "count_rule": "valid_entries", "attends_own_row": False}


# ------------------------------------------------------------------------------------------------ step kinds

class _Mode:
    def __init__(self, kind):
        self.kind = kind

    def is_draft_extend_v2(self):
        return self.kind == "DRAFT_EXTEND_V2"

    def is_decode(self):
        return self.kind == "DECODE"


class _Spec:
    def __init__(self, draft, verify=False):
        self.d, self.v = draft, verify

    def is_draft_input(self):
        return self.d

    def is_verify_input(self):
        return self.v


def _fb(mode, spec, **kw):
    return types.SimpleNamespace(forward_mode=_Mode(mode), spec_info=spec, **kw)


def test_step_kinds(D):
    assert D.draft_step_kind(_fb("DRAFT_EXTEND_V2", _Spec(True))) == "draft_extend"
    assert D.draft_step_kind(_fb("DECODE", _Spec(True))) == "draft_decode"
    assert D.draft_step_kind(_fb("DECODE", None)) is None                  # a target decode step
    assert D.draft_step_kind(_fb("DECODE", _Spec(False, True))) is None    # a target verify input
    assert D.draft_step_kind(_fb("TARGET_VERIFY", _Spec(False, True))) is None
    with pytest.raises(D.DraftError):
        D.draft_step_kind(_fb("DRAFT_EXTEND_V2", _Spec(False, True)))


def test_step_seed(D):
    seed = torch.full((5, 8), -1, dtype=torch.int32)
    fb = _fb("DECODE", types.SimpleNamespace(dsa_topk_indices=seed), reuse_dsa_topk_indices=True)
    assert D.step_seed(fb, "draft_decode", 4, 8) is seed
    assert D.step_seed(fb, "draft_extend", 4, 8) is None
    for bad in (dict(T=6, width=8), dict(T=4, width=16)):
        with pytest.raises(D.DraftError):
            D.step_seed(fb, "draft_decode", **bad)
    fb.spec_info.dsa_topk_indices = seed.long()
    with pytest.raises(D.DraftError):
        D.step_seed(fb, "draft_decode", 4, 8)
    fb.spec_info.dsa_topk_indices, fb.reuse_dsa_topk_indices = seed, False
    with pytest.raises(D.DraftError, match="reuse_dsa_topk_indices"):
        D.step_seed(fb, "draft_decode", 4, 8)


# ------------------------------------------------------------------------------------------------ entry

def test_entry_facts_cat_path(D, tmp_path):
    mod = _entry_module(tmp_path, "_fake_nextn_cat")
    nextn, _, _, target = _objs(mod)
    e = D.entry_facts(nextn, target.model.model)
    assert e["form"] == "eh_proj(cat(enorm(e), hnorm(h)))" and e["path"] == "cat"
    assert e["eps"] == {"enorm": 1e-5, "hnorm": 2e-5} and e["eps_shared"] is False
    assert e["pos0_mask"] is False and e["embed_source"] == "target_shared"
    assert e["eh_proj"]["tp"] == "replicated" and e["eh_proj"]["shape"] == [4, 8] and e["eh_proj"]["dtype"] == "bfloat16"
    assert abs(e["norm_weights_rel"] - 1.0 / 3.0) < 1e-6


def test_entry_facts_fused_path_pos0_split_and_own_embedding(D, tmp_path):
    mod = _entry_module(tmp_path, "_fake_nextn_fused", is_cuda=True, lin="ColumnParallelLinear", pos0=True)
    nextn, _, _, target = _objs(mod)
    e = D.entry_facts(nextn, types.SimpleNamespace(embed_tokens=types.SimpleNamespace(
        weight=torch.nn.Parameter(torch.zeros(10, 4)))))
    assert e["eps_shared"] is True and e["eps"] == {"enorm": 1e-5, "hnorm": 1e-5} and e["path"] == "fused_eh_norm"
    assert e["pos0_mask"] is True and e["eh_proj"]["tp"] == "column_split" and e["embed_source"] == "own"


def test_entry_refusals(D, tmp_path):
    mod = _entry_module(tmp_path, "_fake_nextn_ref")
    nextn, _, _, target = _objs(mod)
    nextn.rot_weight = torch.eye(4)
    with pytest.raises(D.DraftError, match="rot_weight is not None"):
        D.check_entry(nextn)
    nextn.rot_weight = None
    del nextn.shared_head.norm
    with pytest.raises(D.DraftError, match="shared_head"):
        D.check_entry(nextn)
    mod2 = _entry_module(tmp_path, "_fake_nextn_lin", lin="WeirdLinear")
    n2, _, _, t2 = _objs(mod2)
    with pytest.raises(D.DraftError, match="TP layout unknown"):
        D.entry_facts(n2, t2.model.model)
    with pytest.raises(D.DraftError, match="embed_source"):
        D.embed_source(nextn, None)
    del sys.modules["_fake_nextn_lin"]._is_cuda
    with pytest.raises(D.DraftError, match="_is_cuda"):
        D._fused_path(n2)
    assert D.entry_form_problems("x = torch.cat((self.hnorm(h), self.enorm(e))); self.eh_proj(x)")


# ------------------------------------------------------------------------------------------------ observe_*

def test_observe_helpers(D):
    post, pre = torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]])
    assert D.observe_recycle(post.clone(), post, pre) == "post_final_norm"
    assert D.observe_recycle(pre.clone(), post, pre) == "pre_final_norm"
    with pytest.raises(D.DraftError):
        D.observe_recycle(post + 1, post, pre)
    ext = torch.arange(12 * 3, dtype=torch.int32).reshape(12, 3)          # R 2, Q 6
    seed = ext[[5, 6]]                                                     # a = [6, 1]
    assert D.observe_row_map(ext, seed, 6, [6, 1], select=[5, 6]) == "last_accepted_row"
    with pytest.raises(D.DraftError):
        D.observe_row_map(ext, ext[[0, 6]], 6, [6, 1])                     # row 0: not the last accepted row
    with pytest.raises(D.DraftError):
        D.observe_row_map(ext, seed, 6, [6, 1], select=[5, 11])
    pos = [10, 11, 12, 20, 21, 22]
    assert D.observe_seq_lens_semantics(pos, [13, 23], 3) == "prefix_plus_q"
    assert D.observe_seq_lens_semantics(pos, [10, 20], 3) == "prefix_excl_q"
    with pytest.raises(D.DraftError):
        D.observe_seq_lens_semantics(pos, [11, 21], 3)
    ev = D.step_evidence(2, 2, torch.tensor([[1.0], [2.0], [2.0]]),
                         seed=torch.tensor([[0, 1, -1], [0, 1, 2], [0, 1, 2]]), pad=-1)
    assert ev == {"hidden_distinct_rows": 2, "seed_distinct_rows": 2, "seed_rows_with_pad": 1}
    assert D.step_evidence(1, 6, torch.ones(6, 2)) == {"hidden_distinct_rows": 1}


# ------------------------------------------------------------------------------------------------ draft_facts

def _observed_only(probs):
    """MKDRAFT3 G3: a draft_facts body without the capture harness's ``observed`` block is refused for that alone."""
    return len(probs) == 1 and "no observed block" in probs[0]


def test_draft_facts_pass_the_judge(D, tmp_path, fake_sglang):
    M = U._mt()
    meta = DF.meta(M)
    mod = _entry_module(tmp_path, "_fake_nextn_facts")
    nextn, worker, runner, target = _objs(mod)
    body = D.draft_facts(nextn, worker, runner, target, meta=meta, observed=OBS)
    assert U.draft_fact_problems(body, meta, M) == []
    assert _observed_only(U.draft_observed_problems(body, meta, M))  # G3: the readers alone are not a capture
    body["observed"] = DF.observed(meta, M)                          # what draft_capture_sglang adds
    assert U.draft_observed_problems(body, meta, M) == []
    assert body["seed"]["width"] == 2048 and body["seed"]["select"] == "dsa_seed_topk_select"
    assert body["draft_layer_ids"] == [78] and body["chain"] == 4 and body["q_per_req"] == 6
    assert body["logits_rows"] == {"draft_extend": "selected_per_request", "draft_decode": "all"}
    import jsonschema
    import json
    with open(os.path.join(LAYER, "interface", "schemas", "facts.draft.schema.json")) as fh:
        assert not list(jsonschema.Draft202012Validator(json.load(fh)).iter_errors(body))


def test_draft_facts_width_rule_and_kpool(D, tmp_path, fake_sglang):
    M = U._mt()
    mod = _entry_module(tmp_path, "_fake_nextn_kpool")
    nextn, worker, runner, target = _objs(mod, _hf(index_kpool=4), width=2051)
    meta = DF.meta(M, draft_seed={"reuse": True, "width": 2051})
    body = D.draft_facts(nextn, worker, runner, target, meta=meta, observed=OBS)
    assert body["seed"]["width"] == 2051 and body["seed"]["index_kpool"] == 4
    body["observed"] = DF.observed(meta, M)
    assert U.draft_fact_problems(body, meta, M) == []
    worker.dsa_seed_topk_width = 2048                  # copied from index_topk: refused
    with pytest.raises(D.DraftError, match="index_topk \\+ index_kpool - 1"):
        D.draft_facts(nextn, worker, runner, target, meta=meta, observed=OBS)


def test_draft_facts_no_share_and_step0_shape(D, tmp_path, fake_sglang):
    M = U._mt()
    mod = _entry_module(tmp_path, "_fake_nextn_noshare")
    nextn, worker, runner, target = _objs(mod, share=False, width=None, from_extend=False)
    meta = DF.meta(M, draft_seed={"reuse": False, "width": None})
    body = D.draft_facts(nextn, worker, runner, target, meta=meta, observed={k: OBS[k] for k in D.OBSERVED})
    assert body["seed"] == {"reuse": False, "mechanism": None, "width": None}
    body["observed"] = DF.observed(meta, M)
    assert U.draft_fact_problems(body, meta, M) == []
    worker.index_share_for_mtp_iteration = True       # share on, no extend seed width: another shape
    body = D.draft_facts(nextn, worker, runner, target, meta=DF.meta(M), observed=OBS)
    assert body["seed"]["chain_reuse"] == "after_step0"
    assert any("chain_reuse 'after_step0'" in p for p in U.draft_fact_problems(body, DF.meta(M), M))


@pytest.mark.parametrize("what", ["not_draft_runner", "observed", "observed_seed", "hf_missing", "two_mtp",
                                  "no_experts", "shared_pool", "rejection"])
def test_draft_facts_refuses_or_records(D, tmp_path, fake_sglang, what):
    M = U._mt()
    mod = _entry_module(tmp_path, f"_fake_nextn_{what}")
    nextn, worker, runner, target = _objs(mod)
    obs = dict(OBS)
    meta = DF.meta(M)
    if what == "not_draft_runner":
        runner.is_draft_worker = False
    elif what == "observed":
        obs.pop("recycle")
    elif what == "observed_seed":
        obs.pop("row_map")
    elif what == "hf_missing":
        runner.model_config.hf_config = None
    elif what == "two_mtp":
        runner.model_config.hf_config = _hf(num_nextn_predict_layers=2)
    elif what == "no_experts":
        runner.model_config.hf_config = _hf(n_routed_experts=None)
    elif what == "shared_pool":
        runner.token_to_kv_pool = target.token_to_kv_pool
    elif what == "rejection":
        fake_sglang.speculative_use_rejection_sampling = True
    if what in ("shared_pool", "rejection"):        # recorded as read; the judge / family refuse it
        body = D.draft_facts(nextn, worker, runner, target, meta=meta, observed=obs)
        if what == "shared_pool":
            assert body["kv"]["separate_from_target"] is False
            assert any("separate from the target" in p for p in U.draft_fact_problems(body, meta, M))
        else:
            assert body["sampling"] == {"greedy_only": False, "rejection_sampling": True}
        return
    with pytest.raises(D.DraftError):
        D.draft_facts(nextn, worker, runner, target, meta=meta, observed=obs)


# ------------------------------------------------------------------------------------------------ static

def test_example_header_and_purity():
    head = " ".join(open(HOOK).read(3000).split())
    assert "EXAMPLE, NOT A DEPENDENCY" in head and "WRITTEN FOR SGLang 0.0.0+gca4bedfffa (commit ca4bedfffa" in head
    tree = ast.parse(open(HOOK).read())
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert all(not (getattr(n, "module", None) or "").startswith(("sglang", "torch")) and
               not any(a.name.startswith(("sglang", "torch")) for a in n.names) for n in top)


REQUIRED_READS = ("DeepseekModelNextN.forward", "DeepseekModelNextN.enorm", "DeepseekModelNextN.hnorm",
                  "DeepseekModelNextN.eh_proj", "EagleDraftInput.hidden_states", "EagleDraftExtendInput.hidden_states",
                  "ForwardBatch.reuse_dsa_topk_indices", "SpecInput.dsa_topk_indices",
                  "EagleDraftExtendInput.dsa_seed_topk_capture", "EagleDraftExtendInput.dsa_seed_topk_select",
                  "EagleDraftExtendInput.select_index", "final_norm", "DeepseekModelNextN.shared_head",
                  "ForwardMode.is_draft_extend_v2")


def test_reads_list_the_task_names(D):
    names = {n for v in D.SGLANG_READS.values() for n in v}
    assert set(REQUIRED_READS) <= names, set(REQUIRED_READS) - names


def _class_names(cls_node):
    """Names a class defines: methods, class-level (annotated) assignments, self.<x> assigned in its methods."""
    out = set()
    for n in cls_node.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.add(n.name)
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            out.add(n.target.id)
        elif isinstance(n, ast.Assign):
            out |= {t.id for t in n.targets if isinstance(t, ast.Name)}
    for n in ast.walk(cls_node):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self" and \
                isinstance(getattr(n, "ctx", None), ast.Store):
            out.add(n.attr)
    return out


def _module_names(tree):
    out = set()
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, ast.Assign):
            out |= {t.id for t in n.targets if isinstance(t, ast.Name)}
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            out.add(n.target.id)
    return out


def test_every_read_exists_in_the_ca4_tree(D):
    root = os.path.join(CA4, "sglang")
    if not os.path.isdir(os.path.join(root, "srt")):
        pytest.skip(f"no SGLang ca4bedfffa source tree at {CA4} (set MK_SGLANG_CA4_SRC)")
    missing = []
    for mod, names in D.SGLANG_READS.items():
        rel = mod.split(".")
        path = os.path.join(CA4, *rel) + ".py"
        if not os.path.isfile(path):
            path = os.path.join(CA4, *rel, "__init__.py")
        if not os.path.isfile(path):
            missing.append(f"{mod}: no module file")
            continue
        tree = ast.parse(open(path).read())
        classes = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
        top = _module_names(tree)
        for name in names:
            cls, _, attr = name.partition(".")
            if not attr:
                if cls not in top:
                    missing.append(f"{mod}:{name}")
            elif cls not in classes or attr not in _class_names(classes[cls]):
                missing.append(f"{mod}:{name}")
    assert not missing, missing


def test_draft_facts_read_layer_id_and_topk_never_assume(D, tmp_path, fake_sglang, monkeypatch):
    """MKDRAFT2 review m2: the draft layer id is the decoder's own layer_id (77 here, not num_hidden_layers 78) and an
    unreadable topk / layer_id is refused, never defaulted."""
    M = U._mt()
    meta = DF.meta(M)
    mod = _entry_module(tmp_path, "_fake_nextn_facts_m2")
    nextn, worker, runner, target = _objs(mod)
    nextn.decoder.layer_id = 77
    assert D.draft_facts(nextn, worker, runner, target, meta=meta, observed=OBS)["draft_layer_ids"] == [77]
    nextn.decoder.layer_id = None
    with pytest.raises(D.DraftError, match="layer_id"):
        D.draft_facts(nextn, worker, runner, target, meta=meta, observed=OBS)
    nextn.decoder.layer_id = 78
    sp = D._spec()
    monkeypatch.setattr(sp, "speculative_eagle_topk", None)
    with pytest.raises(D.DraftError, match="speculative_eagle_topk"):
        D.draft_facts(nextn, worker, runner, target, meta=meta, observed=OBS)
