"""MKDRAFT3 G3: the wiring that gives a DRAFTER task (meta.mt.schema mk.mt/2) its capture harness, CPU only.

* tools/vendor_hooks.py: a drafter task's hooks/ = the sglang package + DRAFT_EXTRAS (probe_seq_draft.py,
  control_bodies_sglang.py, mt_cases_draft.py = the judge's mt_cases.py bytes); every target task's package is
  unchanged (same file set, same bytes); --proven with a drafter task refused; --check knows the extras.
* tools/scaffold.py: a fresh layer_hooks.py gets a control_body stub iff the family declares a custom control (the
  drafter family): every target scaffold's layer_hooks.py stays the template's bytes.
* tools/write_cases.py: a drafter task's cases.json carries generator.sglang_draft (the harness identity); a drafter
  task without the harness is refused; a target task's generator block is unchanged.
* the shim examples/sglang_dsa_draft/sglang_draft/layer_hooks.py: every hook entry the judge requires (U-L1) incl.
  control_body + probe_sequences; it passes family.lint_hooks when adopted; control_body returns the
  DRAFT_CONTROL_BODIES context managers; probe_sequences builds probe_seq_draft sequences with the vendored case model
  (probe_seq_draft.probe_sequences_for alone cannot find one in a task); setup refuses until the drafter
  generator / replay harness exists, and with one it records the capture through the DraftRecorder and writes
  facts/draft.json + the steps evidence that pass the judge.
Every test fails on f908c1b5 (no extras, no stub, no stamp, no shim)."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import types

import pytest

import draft_fixture as DF
import example_hooks

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(LAYER, "examples")
SHIM = os.path.join(EX, "sglang_dsa_draft", "sglang_draft", "layer_hooks.py")
VH_TOOL = os.path.join(LAYER, "tools", "vendor_hooks.py")
sys.path.insert(0, os.path.join(LAYER, "judge"))
import family as FAM  # noqa: E402
import ut_gates as U  # noqa: E402

ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
EXTRAS = ("probe_seq_draft.py", "control_bodies_sglang.py", "mt_cases_draft.py", "draft_capture_sglang.py",
          "draft_harness_sglang.py", "draft_replay_sglang.py")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _vh():
    return _load("_t_ds_vh", VH_TOOL)


def _sha(p):
    import hashlib
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _family(name):
    with open(os.path.join(LAYER, "families", f"{name}.json")) as fh:
        return json.load(fh)


def _draft_task(tmp_path, sub="task"):
    t = tmp_path / sub
    t.mkdir(parents=True)
    M = DF.load_mt()
    meta = DF.meta(M)
    meta.update(framework={"name": "sglang"}, tp=2, compare={"form": "decoder_residual"})
    (t / "meta.json").write_text(json.dumps(meta))
    return t, meta


def _target_task(tmp_path, sub="target"):
    t = tmp_path / sub
    t.mkdir(parents=True)
    (t / "meta.json").write_text(json.dumps({"framework": {"name": "sglang"}, "tp": 2,
                                             "mt": {"schema": "mk.mt/1", "phases": ["decode"]}}))
    return t


def _cli(*args):
    r = subprocess.run([sys.executable, "-B", VH_TOOL] + list(args), capture_output=True, text=True, env=ENV,
                       timeout=300)
    return r.returncode, r.stdout + r.stderr


# ------------------------------------------------------------------------------------------------ vendor_hooks

def test_vendor_drafter_extras_only_for_a_drafter_task(tmp_path):
    vh = _vh()
    dt, _ = _draft_task(tmp_path)
    tt = _target_task(tmp_path)
    rc, out = _cli("--fw", "sglang", "--task", str(dt))
    assert rc == 0, out
    assert '"draft": true' in out
    rc, out = _cli("--fw", "sglang", "--task", str(tt))
    assert rc == 0 and '"draft"' not in out, out
    plain = tmp_path / "plain"
    assert _cli("--fw", "sglang", "--dest", str(plain))[0] == 0
    have_t, have_p = sorted(os.listdir(tt / "hooks")), sorted(os.listdir(plain))
    assert have_t == have_p and all(_sha(tt / "hooks" / f) == _sha(plain / f) for f in have_t)   # target: 0 diff
    have_d = sorted(os.listdir(dt / "hooks"))
    assert sorted(set(have_d) - set(have_t)) == sorted(EXTRAS) and set(have_t) <= set(have_d)
    srcs = vh.DRAFT_EXTRAS["sglang"]
    assert srcs["mt_cases_draft.py"] == os.path.join(LAYER, "judge", "mt_cases.py")
    for f in EXTRAS:
        assert _sha(dt / "hooks" / f) == _sha(srcs[f]), f
    assert _cli("--fw", "sglang", "--task", str(dt), "--check")[0] == 0
    os.unlink(dt / "hooks" / "probe_seq_draft.py")
    rc, out = _cli("--fw", "sglang", "--task", str(dt), "--check")
    assert rc == 1 and "probe_seq_draft.py" in out
    rc, out = _cli("--fw", "sglang", "--task", str(dt), "--proven")
    assert rc == 1 and "drafter" in out
    assert _cli("--fw", "sglang", "--dest", str(tmp_path / "d2"), "--draft")[0] == 0
    assert set(EXTRAS) <= set(os.listdir(tmp_path / "d2"))
    assert vh.draft_schema() == DF.load_mt().SCHEMA_DRAFT


# ------------------------------------------------------------------------------------------------ scaffold stub

def _scaffold(tmp_path, family, target, extra, serve, sub):
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    (model / "config.json").write_text(json.dumps({"model_type": "glm_moe_dsa"}))
    task = tmp_path / sub
    r = subprocess.run([sys.executable, "-B", os.path.join(LAYER, "tools", "scaffold.py"), "scaffold", "--task",
                        str(task), "--model", str(model), "--framework", "sglang", "--family", family, "--target",
                        target, "--tp", "2", "--tp-groups", "0+1"] + extra + ["--"] + serve, capture_output=True,
                       text=True, env=ENV, cwd=str(tmp_path), timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    return task


def test_scaffold_control_body_stub_only_for_custom_controls(tmp_path):
    with open(os.path.join(LAYER, "task_template", "layer_hooks.py"), "rb") as fh:
        tpl = fh.read()
    d = _scaffold(tmp_path, "sglang_dsa_draft", "sglang.srt.models.deepseek_nextn:DeepseekModelNextN",
                  ["--prefix", "model.layers.78", "--kind", "draft", "--index", "78", "--contexts", "1024,8192",
                   "--widths", "1,4,6,24", "--phases", "draft_extend,draft_decode", "--draft-num-reqs", "1,4",
                   "--draft-contexts", "1024,8192", "--draft-ctx-mix", "1024,8192,2048,4096", "--draft-seed",
                   "reuse:2048"],
                  ["--tp", "2", "--speculative-algorithm", "EAGLE", "--speculative-num-steps", "5",
                   "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "6"], "draft")
    t = _scaffold(tmp_path, "sglang_dsa_decoder", "sglang.srt.models.deepseek_v2:DeepseekV2DecoderLayer",
                  ["--prefix", "model.layers.6", "--kind", "moe", "--index", "6", "--contexts", "1024,8192",
                   "--widths", "1,4"], ["--tp", "2"], "target")
    assert (t / "layer_hooks.py").read_bytes() == tpl                       # a target scaffold: unchanged
    got = (d / "layer_hooks.py").read_bytes()
    assert got.startswith(tpl) and b"def control_body(kind, env):" in got[len(tpl):]
    meta = json.loads((d / "meta.json").read_text())
    probs = FAM.lint_hooks(str(d), meta, FAM.load_family(os.path.join(d, "run", "family.json")))
    assert not [p for p in probs if "missing entry" in p], probs           # fresh drafter scaffold == target's
    tmeta = json.loads((t / "meta.json").read_text())
    assert not [p for p in FAM.lint_hooks(str(t), tmeta, FAM.load_family(os.path.join(t, "run", "family.json")))
                if "missing entry" in p]


# ------------------------------------------------------------------------------------------------ write_cases stamp

def _adopt(tmp_path, sub="task"):
    """scaffold-free adoption: a drafter task with the vendored package + extras + the shim + mk_ut synth_ref."""
    t, meta = _draft_task(tmp_path, sub)
    _vh().vendor("sglang", str(t / "hooks"), draft=True)
    shutil.copy(SHIM, t / "layer_hooks.py")
    (t / "mk_ut").mkdir()
    for f in ("synth_ref.py", "CONSTANTS.json"):
        shutil.copy(os.path.join(LAYER, "judge", f), t / "mk_ut" / f)
    return t, meta


def test_write_cases_stamps_the_drafter_harness(tmp_path):
    wc = _load("_t_ds_wc", os.path.join(LAYER, "tools", "write_cases.py"))
    t, meta = _adopt(tmp_path)
    man = wc.generate(str(t), steps=7)
    dc = _load("_t_ds_dc", str(t / "hooks" / "draft_capture_sglang.py"))
    assert man["generator"]["sglang_draft"] == dc.identity(str(t / "hooks"))
    assert dc.identity_problems(str(t), man) == []
    assert U.ut_manifest_problems(man, meta) == []                        # the drafter grid, multi_rank, tokens
    os.unlink(t / "hooks" / "draft_capture_sglang.py")
    with pytest.raises(ValueError, match="draft_capture_sglang.py"):
        wc.generate(str(t), steps=7)
    shutil.copy(os.path.join(EX, "sglang", "hooks", "draft_capture_sglang.py"), t / "hooks")
    os.unlink(t / "hooks" / "mt_cases_draft.py")
    with pytest.raises(ValueError, match="mt_cases_draft.py"):
        wc.generate(str(t), steps=7)
    assert wc.draft_identity(str(t), {"mt": {"schema": "mk.mt/1", "phases": ["decode"]}}, DF.load_mt(),
                             "sglang") is None                              # a target task: nothing loaded


def test_judge_ties_facts_to_the_write_cases_stamp(tmp_path):
    """kfix M1: the stamp write_cases writes + the harness's own observed script / version pass the judge's tie;
    an edited stamped hooks/ file after the stamp, or observed facts of another harness version, are refused"""
    wc = _load("_t_ds_wc2", os.path.join(LAYER, "tools", "write_cases.py"))
    t, meta = _adopt(tmp_path)
    man = wc.generate(str(t), steps=7)
    dc = _load("_t_ds_dc2", str(t / "hooks" / "draft_capture_sglang.py"))
    body = {"observed": dict(DF.observed(meta), script=dc.SCRIPT, version=dc.VERSION)}
    assert U.draft_harness_problems(str(t), man, body) == []
    bad = dict(body, observed=dict(body["observed"], version=dc.VERSION + "x"))
    assert any("observed.version" in p for p in U.draft_harness_problems(str(t), man, bad))
    with open(t / "hooks" / "mt_cases_draft.py", "a") as fh:
        fh.write("# edited after the stamp\n")
    assert any("hooks/mt_cases_draft.py differs" in p for p in U.draft_harness_problems(str(t), man, body))


# ------------------------------------------------------------------------------------------------ the shim

def test_shim_defines_every_required_entry_and_passes_hook_lint(tmp_path):
    t, meta = _adopt(tmp_path)
    shutil.copy(os.path.join(LAYER, "tools", "prune_checkpoint.py"), t / "hooks")
    fam = _family("sglang_dsa_draft")
    req = FAM.required_hooks(str(t), meta, fam)
    assert {"control_body", "probe_sequences"} <= set(req)
    meta["integrity"] = {f"hooks/{f}": "0" * 64 for f in os.listdir(t / "hooks")}
    meta["integrity"].update({"layer_hooks.py": "0" * 64, "unittest.py": "0" * 64})
    (t / "unittest.py").write_text("")
    assert FAM.lint_hooks(str(t), meta, fam) == []
    with open(SHIM) as fh:
        head = " ".join(fh.read(3000).split())
    assert head.startswith("# WRITTEN FOR SGLang 0.0.0+gca4bedfffa (commit ca4bedfffa")
    assert "EXAMPLE, NOT A DEPENDENCY" in head


@pytest.fixture()
def shim(tmp_path):
    t, meta = _adopt(tmp_path)
    before = set(sys.modules)
    m = _load(f"_t_ds_shim_{abs(hash(str(t)))}", str(t / "layer_hooks.py"))
    yield m, t, meta
    for k in set(sys.modules) - before:
        sys.modules.pop(k, None)


torch = pytest.importorskip("torch")


def test_shim_control_body(shim):
    m, _, _ = shim

    class Norm(torch.nn.Module):
        def __init__(self, v):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((4,), v))
    layer = torch.nn.Module()
    layer.enorm, layer.hnorm = Norm(2.0), Norm(3.0)
    with m.control_body("swap_entry_norms", {"layer": layer}):
        assert float(layer.enorm.weight[0]) == 3.0 and float(layer.hnorm.weight[0]) == 2.0
    assert float(layer.enorm.weight[0]) == 2.0
    with pytest.raises(RuntimeError, match="no custom drafter control"):
        m.control_body("rope_shift_1", {"layer": layer})


class _Env:
    """A drafter probe env (probe_seq_draft.ENV_CALLS) building args (positions, seq_lens, kv) from the sub-step."""

    def __init__(self, meta):
        self.meta, self.steps = meta, 0
        self.seq_lens_semantics = "prefix_plus_q"

    def draft_kv(self, prefix, spare):
        return object()

    def draft_args(self, s, kv):
        return (list(s["positions"]), list(s["seq_lens"]), kv), {}

    def positions_of(self, a, k):
        return a[0]

    def seq_lens_of(self, a, k):
        return a[1]

    def kv_of(self, a, k):
        return a[2]


def test_shim_probe_sequences(shim):
    """The probe's hook env carries no ENV_CALLS: the shim wraps it in the harness ProbeEnv; without the live pools
    (probe_live None) it is Unverified (NotImplementedError: Module B blocks); probe_seq_draft.probe_sequences_for alone
    finds no drafter case model in a vendored task (why the shim passes it)."""
    m, t, meta = shim
    (t / "facts").mkdir(exist_ok=True)
    (t / "facts" / "draft.json").write_text(json.dumps(DF.facts(meta)))
    with pytest.raises(NotImplementedError, match="draft_kv"):
        m.probe_sequences(types.SimpleNamespace(meta=meta, steps=8), "single", "draft_extend", 4)
    P = m._hook_module("probe_seq_draft")
    with pytest.raises(P.ProbeSeqError, match="no mt_cases.py with the drafter case model"):
        P.probe_sequences_for(m._ProbeCases, _Env(meta), "cached", "draft_decode", 0)


def test_shim_entries_refuse_until_written(shim):
    """Before a replay setup every rank-protocol entry refuses (NotImplementedError naming the missing replay); a
    replay setup without the capture's cached reference refuses (never a guessed reference); the probe hand-over
    pieces the harness does not define yet still refuse."""
    m, _, meta = shim
    assert m.HARNESS == "draft_harness_sglang" and m.REPLAY == "draft_replay_sglang"
    for entry, args in (("call", ({},)), ("eager_cases", (None, meta)), ("kv_rows", (None, (), {})),
                        ("timing_cases", (None, meta)), ("kv_format", ())):
        with pytest.raises(NotImplementedError, match="no replay"):
            getattr(m, entry)(*args)
    with pytest.raises((RuntimeError, OSError)):
        m.setup(None, meta, 0, 1)                         # not a capture: the replay needs the cached reference
    for entry, args in (("call_native", ({},)), ("draft_carry", ({}, None))):
        with pytest.raises(NotImplementedError):
            getattr(m, entry)(*args)


def test_shim_setup_records_the_capture(shim, tmp_path, monkeypatch):
    """With a (fake) drafter harness: setup checks the worker, records the draft cycles it runs through the
    DraftRecorder, then facts_writer + capture_finalize -> facts the judge accepts."""
    import test_draft_capture_sglang as TC
    m, t, _ = shim
    M = U._mt()
    meta = TC._meta(M)
    (t / "meta.json").write_text(json.dumps(meta))
    _fake_sglang(monkeypatch)
    p = tmp_path / "_fake_nextn_shim.py"
    p.write_text(TC.ENTRY_SRC)
    nx = _load("_fake_nextn_shim", str(p)).FakeNextN(torch.nn.Parameter(torch.zeros(10, TC.H)))
    worker = TC._worker(nx)
    rows = []

    class H:
        prune_result = {"draft_layer": {"src": 78, "dst": 3}, "num_hidden_layers": 3}
        count_probe = staticmethod(TC._probe)

        @staticmethod
        def draft_worker(h, meta_, rank, world):
            return worker

        @staticmethod
        def setup(h, meta_, rank, world, recorder=None):
            with recorder.recording():
                TC.run_cycle(nx, TC.PREFIX, TC.ACCEPT, gen=torch.Generator().manual_seed(7))
            rows.extend(recorder.rows)

    class FW:
        @staticmethod
        def capture_writes_facts(task):
            return True

        @staticmethod
        def write_capture_facts(task, rank, world):          # what facts_writer writes from the reference
            sig = {"draft_extend": "de_r2q3_ctx32", "draft_decode": "dd_r2_ctx32"}
            st = [{"index": i, "case": sig[r["phase"]], "phase": r["phase"], "width": 2, "num_reqs": 2,
                   "q_per_req": r["q_per_req"], "tokens": r["tokens"], "seq_lens": r["seq_lens"]}
                  for i, r in enumerate(rows)]
            os.makedirs(os.path.join(task, "facts"), exist_ok=True)
            with open(os.path.join(task, "facts", "steps.json"), "w") as fh:
                json.dump({"schema": "mk.facts/1", "n_steps": len(st), "steps": st}, fh)
            with open(os.path.join(task, "facts", "kv.json"), "w") as fh:
                json.dump({"caches": TC.KV}, fh)

    saved = []

    class R:                                     # the reference tap / save (GPU-proven in draft_replay_sglang)
        class RefTap:
            def __init__(self, nextn, rec, Q):
                self.rec, self.steps = rec, []

            def install(self):
                return self

            def remove(self):
                self.steps = [{"row": r} for r in self.rec.rows]

        @staticmethod
        def canonical_indexer(owner):
            return []

        @staticmethod
        def reference(steps, plan, owner, meta_):
            return {"steps": steps, "mk_cases": plan}

        @staticmethod
        def save_reference(task, rank, ref, meta_):
            saved.append(ref)

        @staticmethod
        def loaded_formats(owner):
            return {"params": {"decoder.mlp.gate.weight": [[4, 8], "torch.bfloat16"]}, "buffers": {}}

    H._STATE = {"plan": ["plan"]}
    monkeypatch.setattr(m, "HARNESS", "_fake_drafter_harness")
    m._MK_SIB["_fake_drafter_harness"] = H
    m._MK_SIB["facts_writer"] = FW
    m._MK_SIB[m.REPLAY] = R
    m.setup(None, meta, 0, 1)
    assert m._CAP["written"] == ["draft.json", "steps.json"]
    assert len(saved) == 1 and len(saved[0]["steps"]) == len(rows) > 0 and saved[0]["mk_cases"] == ["plan"]
    assert json.loads((t / "facts" / "loaded_formats.rank0.json").read_text())["params"]
    # a repro generation (generation mode, no cached reference, facts NOT written): the reference only
    before = {f: (t / "facts" / f).read_text() for f in os.listdir(t / "facts")}
    m._CAP.clear()
    FW.capture_writes_facts = staticmethod(lambda task: False)
    monkeypatch.setattr(m, "_generating", lambda meta_, rank: True)
    rows.clear()
    m.setup(None, meta, 0, 1)
    assert len(saved) == 2 and len(saved[1]["steps"]) == len(rows) > 0
    assert "written" not in m._CAP and {f: (t / "facts" / f).read_text() for f in os.listdir(t / "facts")} == before
    assert "forward" not in vars(nx)                              # the recorder was removed
    body = json.loads((t / "facts" / "draft.json").read_text())
    steps = json.loads((t / "facts" / "steps.json").read_text())
    assert U.draft_fact_problems(body, meta, M) == [] and U.draft_steps_problems(steps, meta, M, body) == []
    assert U.draft_observed_problems(body, meta, M) == []
    assert body["draft_layer_ids"] == [78]


def _fake_sglang(monkeypatch):
    import test_draft_capture_sglang as TC
    spec = types.SimpleNamespace(speculative_num_draft_tokens=TC.Q, speculative_num_steps=TC.CHAIN + 1,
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
    mods["sglang.srt.speculative.eagle_info"].EagleDraftExtendInput = type(
        "EagleDraftExtendInput", (), {"dsa_seed_topk_capture": None, "dsa_seed_topk_select": None,
                                      "select_index": None})


def test_shim_in_the_example_listing():
    assert "sglang_dsa_draft/sglang_draft" in _vh().shims()
    assert example_hooks is not None


def test_shim_declares_no_drive_it_does_not_implement(shim, tmp_path):
    """hand-back DRAFT_HARNESS: a module-level literal (ast.literal_eval, as LA handback_check reads it) with the drafter
    harness schema and NO drive (the harness's DRIVES is empty); declaring a drive the harness does not implement
    refuses the import."""
    import ast
    m, t, _ = shim
    tree = ast.parse((t / "layer_hooks.py").read_text())
    found = [n for n in tree.body if isinstance(n, ast.Assign) and [getattr(x, "id", None) for x in n.targets]
             == ["DRAFT_HARNESS"]]
    assert len(found) == 1
    decl = ast.literal_eval(found[0].value)
    assert decl == {"schema": "mk.draft_harness/1", "drives": ["variant_grid", "num_reqs"]}
    assert set(m._hook_module(m.HARNESS).DRIVES) == {"variant_grid", "num_reqs"}
    src = (t / "layer_hooks.py").read_text().replace('"drives": ["variant_grid", "num_reqs"]}',
                                                     '"drives": ["variant_grid", "extend_as_deployed"]}')
    bad = t / "bad_lh.py"
    bad.write_text(src)
    with pytest.raises(RuntimeError, match="does not implement"):
        _load("_t_ds_bad_lh", str(bad))
