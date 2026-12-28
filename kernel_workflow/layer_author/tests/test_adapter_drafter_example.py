"""MKDRAFT-4: the drafter adapter example (knowledge/handback_template/examples/sglang_nextn_ca4bedfffa, WRITTEN FOR
SGLang ca4bedfffa) on fakes of the ca4 names it reads (DeepseekModelNextN, ForwardBatch / ForwardMode, the EAGLE draft
spec_info, IndexTopKShareState, the residual stream helpers, get_spec / get_attn_backend). The real shared
mk_runtime (step.DraftGate, guard) decides; ``_monokernel_forward`` / ``_build_slot`` are markers.

Checks: a draft extend / draft decode the drafter froze runs the kernel, then the NATIVE complete_output + final_norm
(shared_head.norm) and the seed publish through IndexTopKShareState; every other call (target steps, the draft extend
after a prefill, other R / Q / seed width / backend, a rejection-sampled non-greedy batch, tree drafts, rot_weight,
another algorithm, a first call under graph capture, a guard refusal, a failing first kernel call) runs the native
forward, logged, never as an engaged kernel step."""
import ast
import importlib.metadata
import importlib.util
import io
import json
import os
import shutil
import sys
import types

import pytest

LA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(LA, "knowledge", "handback_template", "examples", "sglang_nextn_ca4bedfffa")
RUNTIME = os.path.join(LA, "runtime", "mk_runtime")
CASES = (("draft_extend", 6, 6), ("draft_extend", 24, 6), ("draft_decode", 1, 1), ("draft_decode", 4, 1))
FROZEN = {"q_per_req": 6, "num_reqs": [1, 4], "seed": {"reuse": True, "width": 2048}, "attention_backend": "be_a"}


class FT:
    """A tensor stand-in: shape / dtype only (the adapter never reads values)."""

    def __init__(self, *shape, dtype="torch.int32", tag=""):
        self.shape, self.dtype, self.tag = tuple(shape), dtype, tag


class Mode:
    def __init__(self, name):
        self.name = name

    def is_draft_extend_v2(self):
        return self.name == "DRAFT_EXTEND_V2"

    def is_decode(self):
        return self.name == "DECODE"

    def is_idle(self):
        return self.name == "IDLE"

    def is_extend(self, include_draft_extend_v2=False):
        return self.name == "EXTEND" or (include_draft_extend_v2 and self.name == "DRAFT_EXTEND_V2")


class SpecType:
    def __init__(self, name):
        self.name = name


class DraftInput:
    """EagleDraftInput / EagleDraftExtendInput (ca4 speculative/eagle_info.py) as far as the adapter reads them."""

    def __init__(self, kind, R, Q, seed=None, capture=None, ntp=None):
        self.spec_input_type = SpecType(kind)
        self.hidden_states = FT(R * Q, 16, dtype="torch.bfloat16", tag="h")
        self.dsa_topk_indices = seed
        self.dsa_seed_topk_capture = capture
        self.dsa_seed_topk_select = None
        self.num_tokens_per_req = ntp


class FB:
    def __init__(self, mode, R, T, spec_info=None, reuse=False, greedy=True):
        self.forward_mode, self.batch_size, self.input_ids = Mode(mode), R, FT(T, dtype="torch.int64", tag="ids")
        self.spec_info, self.reuse_dsa_topk_indices = spec_info, reuse
        self.sampling_info = types.SimpleNamespace(is_all_greedy=greedy)
        self.residual_stream = None


def extend_fb(R=1, Q=6, **kw):
    return FB("DRAFT_EXTEND_V2", R, R * Q, DraftInput("EAGLE_DRAFT", R, Q, capture=FT(R, 2048, tag="capture"), ntp=Q),
              **kw)


def decode_fb(R=1, width=2048, reuse=True, **kw):
    return FB("DECODE", R, R, DraftInput("EAGLE_DRAFT", R, 1, seed=FT(R, width, tag="seed")), reuse=reuse, **kw)


class Log(list):
    pass


@pytest.fixture
def rig(tmp_path, monkeypatch):
    before = dict(sys.modules)
    log = Log()
    ks = tmp_path / "kernel_src"
    shutil.copytree(os.path.join(EX, "kernel_src"), ks)
    shutil.copytree(RUNTIME, ks / "mk_runtime", ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.syspath_prepend(str(ks))

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
        return m
    for p in ("sglang", "sglang.srt", "sglang.srt.models", "sglang.srt.layers", "sglang.srt.layers.attention",
              "sglang.srt.layers.layer_boundary", "sglang.srt.layers.layer_boundary.residual",
              "sglang.srt.model_executor"):
        mod(p)

    class DeepseekModelNextN:
        def __init__(self):
            self.rot_weight = None
            self.shared_head = types.SimpleNamespace(norm="shared_head.norm")

        def embed_input_ids(self, input_ids, forward_batch):
            log.append(("embed", input_ids.tag))
            return FT(input_ids.shape[0], 16, dtype="torch.bfloat16", tag="e")

        def forward(self, input_ids, positions, forward_batch, input_embeds=None):
            log.append(("native",))
            return "native"

    class IndexTopKShareState:      # ca4 layers/attention/index_topk_share.py semantics
        def __init__(self, fb, topk):
            self._fb, self._topk = fb, topk

        @classmethod
        def from_mtp_carry(cls, fb):
            return cls(fb, fb.spec_info.dsa_topk_indices if fb.reuse_dsa_topk_indices else None)

        @property
        def topk_indices(self):
            return self._topk

        def update(self, topk):
            log.append(("share.update", getattr(topk, "tag", topk)))
            self._topk = topk

        def publish(self):
            if self._topk is None:
                return
            if self._fb.reuse_dsa_topk_indices:
                self._fb.spec_info.dsa_topk_indices = self._topk
            if self._fb.forward_mode.is_extend(include_draft_extend_v2=True) and \
                    self._fb.spec_info.dsa_seed_topk_capture is not None:
                log.append(("write_mtp_seed", self._topk.tag))

    def import_replay_handoff(handoff, fb):
        log.append(("import_replay_handoff", handoff.value, handoff.residual, handoff.update, handoff.written))
        return ("stream", handoff.value)

    def complete_output(h, fb):
        log.append(("complete_output", h))
        return ("complete", h)

    def final_norm(h, fb, norm):
        log.append(("final_norm", h, norm))
        return ("normed", h, norm)
    from collections import namedtuple
    mod("sglang.srt.models.deepseek_nextn", DeepseekModelNextN=DeepseekModelNextN)
    mod("sglang.srt.layers.attention.index_topk_share", IndexTopKShareState=IndexTopKShareState)
    mod("sglang.srt.layers.layer_boundary.residual.batch",
        ReplayHandoff=namedtuple("ReplayHandoff", "value residual update written"),
        import_replay_handoff=import_replay_handoff, complete_output=complete_output, final_norm=final_norm)
    sys.modules["sglang.srt.layers.layer_boundary.residual"].batch = sys.modules[
        "sglang.srt.layers.layer_boundary.residual.batch"]
    mod("sglang.srt.layers.layer_boundary.residual.add_norm", PLAIN_ADD="PLAIN_ADD")
    spec = types.SimpleNamespace(speculative_eagle_topk=1, speculative_use_rejection_sampling=False,
                                 speculative_algorithm="EAGLE", speculative_num_draft_tokens=6,
                                 speculative_num_steps=5)
    backend = types.SimpleNamespace(decode_attention_backend_str="be_a")
    cfg = tmp_path / "ckpt"
    cfg.mkdir(exist_ok=True)
    (cfg / "config.json").write_text(json.dumps({"num_nextn_predict_layers": 1}))
    model_cfg = types.SimpleNamespace(model_path=str(cfg), context_length=8192)
    mod("sglang.srt.runtime_context", get_spec=lambda: spec, get_model=lambda: model_cfg)
    mod("sglang.srt.model_executor.forward_context", get_attn_backend=lambda: backend)
    tpg = types.SimpleNamespace(cpu_group=None, world_size=2)
    mod("sglang.srt.distributed", get_tp_group=lambda: tpg)
    for k in [k for k in sys.modules if k == "mk_runtime" or k.startswith("mk_runtime.") or k == "mk_draft_view"]:
        monkeypatch.delitem(sys.modules, k)
    sp = importlib.util.spec_from_file_location("_t_mkdraft_adapter", str(ks / "mk_adapter.py"))
    ad = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(ad)
    ad.MK_CASES, ad.MK_FROZEN = CASES, dict(FROZEN)
    admit_orig = ad._admit
    ad._capturing = lambda: False
    ad._admit = lambda model, fb: log.append(("guard.admit",)) or True
    ad._build_slot = lambda model, st: log.append(("build_slot", tuple(st))) or {"slot": tuple(st)}

    def kernel(model, st, e, h, positions, fb, seed, slot, epoch):
        log.append(("kernel", tuple(st), e.tag, h.tag, positions, getattr(seed, "tag", seed), slot["slot"], epoch))
        return "k_hidden", "k_residual", (FT(st[1], 2048, tag="k_seed") if st[0] == "draft_extend" else None)
    ad._monokernel_forward = kernel
    from mk_runtime import step_draft as S
    S._SKIPPED.clear()
    yield types.SimpleNamespace(ad=ad, log=log, spec=spec, backend=backend, S=S, ks=str(ks), admit_orig=admit_orig,
                                model=ad.MkDeepseekModelNextN(), tpg=tpg, cfg=cfg, model_cfg=model_cfg)
    for k in set(sys.modules) - set(before):
        sys.modules.pop(k, None)


def fwd(rig, fb, model=None):
    rig.log.clear()
    return (model or rig.model).forward(fb.input_ids, "pos", fb)


def skips(err):
    return [json.loads(x[len("[mk_step] "):]) for x in err.splitlines() if x.startswith("[mk_step] ")]


# ---------------------------------------------------------------------------------------------------------------

def test_shipped_example_is_native(rig, capsys):
    rig.ad.MK_CASES = ()
    assert fwd(rig, extend_fb()) == "native"
    rig.ad.MK_CASES, rig.ad.MK_FROZEN, rig.ad._GATE[:] = CASES, dict(FROZEN, attention_backend=None), []
    assert fwd(rig, extend_fb()) == "native"            # the shipped MK_FROZEN (backend unset) refuses
    assert "frozen drafter declaration: attention_backend" in skips(capsys.readouterr().err)[0]["reason"]


def test_draft_extend_runs_the_kernel_then_the_native_tail_and_publishes_the_seed(rig):
    out = fwd(rig, extend_fb(R=4))
    assert out == ("normed", ("complete", ("stream", "k_hidden")), "shared_head.norm")
    assert rig.log == [
        ("guard.admit",), ("embed", "ids"), ("build_slot", ("draft_extend", 24, 4, 6)),
        ("kernel", ("draft_extend", 24, 4, 6), "e", "h", "pos", None, ("draft_extend", 24, 4, 6), 1),
        ("import_replay_handoff", "k_hidden", "k_residual", "PLAIN_ADD", False),
        ("complete_output", ("stream", "k_hidden")),
        ("final_norm", ("complete", ("stream", "k_hidden")), "shared_head.norm"),
        ("share.update", "k_seed"), ("write_mtp_seed", "k_seed")]
    fwd(rig, extend_fb(R=4))
    assert ("build_slot", ("draft_extend", 24, 4, 6)) not in rig.log             # one slot per (phase, T, Q)
    assert [x[-1] for x in rig.log if x[0] == "kernel"] == [2]                    # its epoch advances


def test_draft_decode_consumes_and_republishes_the_reused_seed(rig):
    fb = decode_fb(R=4)
    seed = fb.spec_info.dsa_topk_indices
    out = fwd(rig, fb)
    assert out[0] == "normed"
    k = [x for x in rig.log if x[0] == "kernel"][0]
    assert k[1] == ("draft_decode", 4, 4, 1) and k[5] == "seed"
    assert ("share.update", "seed") in rig.log and fb.spec_info.dsa_topk_indices is seed
    assert ("write_mtp_seed", "seed") not in rig.log


def test_idle_batch_is_native(rig):
    """An idle batch is never a draft view (ca4 skips final_norm only when idle): it never reaches the kernel."""
    fb = extend_fb()
    fb.forward_mode = Mode("IDLE")
    assert fwd(rig, fb) == "native"


@pytest.mark.parametrize("make,needle", [
    (lambda: FB("EXTEND", 1, 300, DraftInput("EAGLE_DRAFT", 1, 300, ntp=1)), "phase extend"),     # after a prefill
    (lambda: FB("DECODE", 4, 4, None), "phase decode"),                                           # a target decode
    (lambda: FB("DECODE", 4, 4, DraftInput("EAGLE_VERIFY", 4, 1)), "phase decode"),
    (lambda: FB("TARGET_VERIFY", 4, 24, DraftInput("EAGLE_VERIFY", 4, 6)), "target_verify"),
    (lambda: extend_fb(R=2), "draft_extend T 12 (R 2 x Q 6) is not a supported case"),
    (lambda: FB("DRAFT_EXTEND_V2", 1, 5, DraftInput("EAGLE_DRAFT", 1, 5, capture=FT(1, 2048), ntp=5)),
     "draft_extend T 5 (R 1 x Q 5) is not a supported case"),
    (lambda: FB("DRAFT_EXTEND_V2", 1, 6, DraftInput("EAGLE_DRAFT", 1, 6, capture=FT(1, 2048), ntp=3)),
     "num_tokens_per_req 3 != T 6 / R 1"),
    (lambda: decode_fb(width=1024), "width 1024 != the frozen seed width 2048"),
    (lambda: decode_fb(reuse=False), "draft_decode without seed reuse"),
    (lambda: extend_fb(reuse=True), "draft_extend with seed reuse on"),
])
def test_other_steps_run_native(rig, capsys, make, needle):
    assert fwd(rig, make()) == "native"
    assert ("kernel",) not in [x[:1] for x in rig.log] and ("guard.admit",) not in rig.log
    assert needle in skips(capsys.readouterr().err)[0]["reason"]


def test_rejection_sampled_non_greedy_decode_is_native(rig, capsys):
    rig.spec.speculative_use_rejection_sampling = True
    assert fwd(rig, decode_fb(greedy=False)) == "native"
    assert "not all greedy" in skips(capsys.readouterr().err)[0]["reason"]
    assert fwd(rig, decode_fb(greedy=True))[0] == "normed"


def test_tree_draft_and_backend_and_algorithm_and_rot_weight(rig, capsys):
    rig.spec.speculative_eagle_topk = 2
    assert fwd(rig, decode_fb()) == "native"
    rig.spec.speculative_eagle_topk = 1
    rig.backend.decode_attention_backend_str = "be_b"
    assert fwd(rig, extend_fb()) == "native"
    rig.spec.speculative_algorithm = "EAGLE3"
    m2 = rig.ad.MkDeepseekModelNextN()
    assert fwd(rig, decode_fb(), m2) == "native"
    rig.spec.speculative_algorithm = "NEXTN"
    m3 = rig.ad.MkDeepseekModelNextN()
    m3.rot_weight = FT(16, 16)
    assert fwd(rig, decode_fb(), m3) == "native"
    reasons = [r["reason"] for r in skips(capsys.readouterr().err)]
    assert any("tree draft (topk 2" in r for r in reasons)
    assert any("draft attention backend 'be_b' != the frozen 'be_a'" in r for r in reasons)
    assert any("speculative algorithm 'EAGLE3'" in r for r in reasons)
    assert any("rot_weight is set" in r for r in reasons)
    assert not [x for x in rig.log if x[0] == "kernel"]


def test_first_call_under_capture_is_refused_for_good_and_logged(rig, capsys):
    rig.ad._capturing = lambda: True
    assert fwd(rig, decode_fb()) == "native"
    rec = skips(capsys.readouterr().err)
    assert rec[0]["event"] == "skipped" and rec[0]["reason"] == "first draft call under graph capture"
    rig.ad._capturing = lambda: False
    assert fwd(rig, decode_fb()) == "native"            # the captured graph runs native: never engaged later
    assert ("guard.admit",) not in rig.log
    assert fwd(rig, decode_fb(R=4))[0] == "normed"      # another (phase, T, Q) whose first call is eager


def test_guard_refusal_is_native(rig):
    rig.ad._admit = lambda model, fb: False
    assert fwd(rig, extend_fb()) == "native"
    assert not [x for x in rig.log if x[0] == "kernel"]


def test_real_guard_first_kernel_call_failure_is_native_for_good(rig, tmp_path, capsys):
    """The real mk_runtime.guard: admit on the drafter's own kernel_src, the first kernel call raises -> native for
    this call (guard.call) and every later one (DraftGate asks the guard each call)."""
    from mk_runtime import guard
    guard.reset()
    ks = tmp_path / "draft_ks"
    ks.mkdir()
    (ks / "mk_guard.json").write_text(json.dumps({
        "schema": "mk.guard/1", "framework": {"name": "pytest", "version": importlib.metadata.version("pytest")},
        "tensors": {"state": {"role": "cache", "dim": 1}}}))
    (ks / "mk_kv_layout.json").write_text(json.dumps({"cache": "draft pool", "why": "test"}))
    rig.ad._KS = str(ks)
    class Pool:             # a draft KV pool tensor as the guard's layout check reads it
        dtype, shape = "torch.int32", (4,)

        def stride(self):
            return (1,)

        def element_size(self):
            return 4

        def data_ptr(self):
            return 1
    rig.ad._guard_tensors = lambda model, fb: {"state": Pool()}
    rig.ad._admit = rig.admit_orig                     # the example's own _admit -> guard.admit(model, _KS, ...)

    def boom(*a):
        raise RuntimeError("first launch failed")
    rig.ad._monokernel_forward = boom
    assert fwd(rig, decode_fb()) == "native"
    assert fwd(rig, decode_fb()) == "native"
    err = capsys.readouterr().err
    assert '"event": "engaged"' in err and '"event": "refused"' in err and "first call: " in err
    assert rig.model.__dict__["_mk_guard"] == (str(ks), False)
    guard.reset()


# -- lint: the example is version-labelled and reader imports nothing; the fixed runtime names no model ----------

def test_example_is_labelled_and_reader_imports_nothing():
    with open(os.path.join(EX, "kernel_src", "mk_adapter.py")) as fh:
        assert fh.readline().startswith("# WRITTEN FOR: SGLang ca4bedfffa")
    with open(os.path.join(EX, "kernel_src", "mk_draft_view.py")) as fh:
        src = fh.read()
    assert "WRITTEN FOR: SGLang ca4bedfffa" in src
    assert not [n for n in ast.walk(ast.parse(src)) if isinstance(n, (ast.Import, ast.ImportFrom))]
    with open(os.path.join(EX, "support.json")) as fh:
        sup = json.load(fh)
    assert sup["phases"] == ["draft_extend", "draft_decode"]
    assert {(c["phase"], c["width"], c["q_per_req"]) for c in sup["cases"]} == set(CASES)


def test_fixed_runtime_names_no_model_or_version():
    """mk_runtime/step_draft.py CODE (docstrings and comments excluded) names no model / framework / version."""
    with open(os.path.join(RUNTIME, "step_draft.py")) as fh:
        tree = ast.parse(fh.read())
    docs = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr) \
                and isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str):
            docs.add(id(n.body[0].value))
    words = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
            words.append(n.value)
        elif isinstance(n, ast.Name):
            words.append(n.id)
        elif isinstance(n, ast.Attribute):
            words.append(n.attr)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.arg)):
            words.append(getattr(n, "name", None) or n.arg)
    code = " ".join(words).lower()
    assert "drafter" in code and "draft_extend" in code         # the scan sees the code
    for bad in ("nextn", "deepseek", "glm", "sglang", "vllm", "ca4bedfffa", "eagle", "dsa_", "forward_batch",
                "spec_info"):
        assert bad not in code, bad



def test_other_tp_or_mtp_layer_count_is_native(rig, capsys):
    """MKDRAFT2 review m4: support.json refuses tp != 2 and several MTP layers; the adapter enforces both (and an
    unreadable checkpoint config) per instance."""
    rig.tpg.world_size = 4
    assert fwd(rig, extend_fb(), rig.ad.MkDeepseekModelNextN()) == "native"
    rig.tpg.world_size = 2
    (rig.cfg / "config.json").write_text(json.dumps({"num_nextn_predict_layers": 2}))
    assert fwd(rig, extend_fb(), rig.ad.MkDeepseekModelNextN()) == "native"
    (rig.cfg / "config.json").unlink()
    assert fwd(rig, extend_fb(), rig.ad.MkDeepseekModelNextN()) == "native"
    reasons = [r["reason"] for r in skips(capsys.readouterr().err)]
    assert any("tp 4 != the frozen 2" in r for r in reasons)
    assert any("num_nextn_predict_layers 2" in r for r in reasons)
    assert any("num_nextn_predict_layers None" in r for r in reasons)
    assert not [x for x in rig.log if x[0] == "kernel"]


@pytest.mark.parametrize("attr,value,needle", [
    ("speculative_num_draft_tokens", 7, "speculative_num_draft_tokens 7 != the frozen q_per_req 6"),
    ("speculative_num_steps", 6, "speculative_num_steps 6: chain != the frozen 4"),
    ("speculative_num_steps", None, "speculative_num_steps None"),
    ("context_length", 16384, "context_length 16384 > the frozen max_context 8192"),
    ("context_length", None, "context_length None"),
])
def test_other_server_q_chain_or_context_is_native_for_every_draft_call(rig, capsys, attr, value, needle):
    """MKDRAFT3-hb: support.json refuses another Q / chain / a context above max_context with fallback native; a
    draft decode cannot see them per call (graph replay), so the adapter refuses the whole server statically: every
    draft call -- the frozen decode shapes included -- runs native (the hand-back's q_per_req / chain / context
    fallback legs read these records)."""
    setattr(rig.model_cfg if attr == "context_length" else rig.spec, attr, value)
    m = rig.ad.MkDeepseekModelNextN()
    assert fwd(rig, extend_fb(R=4), m) == "native"
    assert fwd(rig, decode_fb(R=4), m) == "native"
    recs = skips(capsys.readouterr().err)
    assert len(recs) == 1 and recs[0]["step"] is None and needle in recs[0]["reason"]
    assert not [x for x in rig.log if x[0] in ("kernel", "guard.admit")]
