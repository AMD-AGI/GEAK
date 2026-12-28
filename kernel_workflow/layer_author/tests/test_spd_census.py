"""MKTV-3: the SPD-on deployment check (tools/spd_census): census hook (CPU, fake frameworks), report, selftest.

The hook's per-forward reading: kind from the attention metadata (vLLM: a forward whose metadata names only layers
>= num_hidden_layers is the drafter's) / forward_mode (SGLang: the draft worker's runner), kernel calls counted when
``guard.call``'s kernel path returns, graph replays resolved from the capture of the same key in the process (else
unresolved). End to end: fake vLLM forwards -> hook snapshot -> spd_report: engaged PASS; no kernel FAIL; a draft
forward in the kernel FAIL; a replay never captured FAIL.
"""
import contextlib
import importlib.util
import json
import os
import sys
import types

import pytest

LA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(LA, "tools", "spd_census")
N = 78


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def H(tmp_path, monkeypatch):
    monkeypatch.setenv("MK_CENSUS_OUT", str(tmp_path / "census"))
    if TOOL not in sys.path:
        monkeypatch.syspath_prepend(TOOL)
    h = _load("_t_census_hook", os.path.join(TOOL, "census_hook.py"))
    yield h
    sys.modules.pop("_t_census_hook", None)


def _md(R, Q, prefill=0):
    return types.SimpleNamespace(num_decodes=R, num_decode_tokens=R * Q, num_prefills=prefill,
                                 num_prefill_tokens=8 * prefill, max_query_len=Q)


def _names(idxs):
    return [f"model.layers.{i}.self_attn.attn" for i in idxs]


def _cfg():
    return types.SimpleNamespace(model_config=types.SimpleNamespace(
        hf_text_config=types.SimpleNamespace(num_hidden_layers=N)))


class Mode:
    def __init__(self, name):
        self.name = name


@contextlib.contextmanager
def _orig_ctx(attn_metadata, vllm_config, *a, **kw):
    yield "ctx"


class FakeGraph:
    def capture_begin(self, *a, **kw):
        return "begun"


def _guard(H):
    g = types.SimpleNamespace()
    g.call = H.wrap_guard_call(lambda owner, ks, run, native: run())
    return g


def _vllm_forward(H, sfc, guard, md, mode="NONE", desc="d", layers=(1,), capture=False, kernel=True):
    """One forward: set_forward_context, then (unless replay) the target layers' adapters call guard.call."""
    with sfc(md, _cfg(), cudagraph_runtime_mode=Mode(mode), batch_descriptor=desc):
        if capture:
            H.wrap_capture_begin(FakeGraph.capture_begin)(FakeGraph())
        if mode == "NONE" or capture:
            for _ in layers:
                if kernel:
                    guard.call(None, "ks", lambda: "k", lambda: "n")


def _snapshot(H):
    p = H.flush()
    return [json.loads(x) for x in open(p)]


# -- classification ------------------------------------------------------------------------------------------------

def test_vllm_kind_target_draft_and_shapes(H):
    tgt = {n: _md(4, 4) for n in _names([1, 2])}
    assert H.vllm_kind(tgt, N) == ("target_verify", 4, 16, 4)
    assert H.vllm_kind({n: _md(4, 1) for n in _names([1])}, N) == ("decode", 4, 4, 1)
    assert H.vllm_kind({n: _md(1, 1) for n in _names([78])}, N) == ("draft", 1, 1, 1)
    assert H.vllm_kind({n: _md(2, 1, prefill=1) for n in _names([1])}, N)[0] == "mixed"
    assert H.vllm_kind({n: _md(0, 1, prefill=2) for n in _names([1])}, N)[0] == "prefill"
    assert H.vllm_kind(None, N)[0] == "idle"
    mixed_names = {**{n: _md(1, 1) for n in _names([78])}, **{n: _md(1, 4) for n in _names([1])}}
    assert H.vllm_kind(mixed_names, N)[0] == "target_verify"     # any target layer -> a target forward


def test_sglang_kind(H):
    class FM:
        def __init__(self, k):
            self.k = k

        def __getattr__(self, name):
            if name.startswith("is_"):
                return lambda: name == f"is_{self.k}"
            raise AttributeError(name)

    def fb(k, R, T):
        return types.SimpleNamespace(forward_mode=FM(k), batch_size=R, input_ids=types.SimpleNamespace(shape=(T,)))
    tgt, drf = types.SimpleNamespace(is_draft_worker=False), types.SimpleNamespace(is_draft_worker=True)
    assert H.sglang_kind(tgt, fb("target_verify", 4, 24)) == ("target_verify", 4, 24, 6)
    assert H.sglang_kind(tgt, fb("decode", 4, 4)) == ("decode", 4, 4, 1)
    assert H.sglang_kind(drf, fb("decode", 4, 4))[0] == "draft"
    assert H.sglang_kind(tgt, fb("draft_extend", 4, 24))[0] == "draft"
    assert H.sglang_kind(tgt, fb("extend", 1, 300))[0] == "prefill"


# -- counting -----------------------------------------------------------------------------------------------------

def test_guard_call_counts_only_a_kernel_path_that_returned(H):
    fr = H._push()
    g = types.SimpleNamespace(call=H.wrap_guard_call(lambda owner, ks, run, native: native()))   # refused first call
    assert g.call(None, "ks", lambda: "k", lambda: "n") == "n" and fr.calls == 0
    g2 = _guard(H)
    assert g2.call(None, "ks", lambda: "k", lambda: "n") == "k" and fr.calls == 1
    H._pop(fr)
    assert H.wrap_guard_call(g2.call) is g2.call                  # idempotent


def test_capture_then_replay_resolves_and_unknown_replay_is_unresolved(H):
    sfc = H.wrap_set_forward_context(_orig_ctx)
    g = _guard(H)
    md = {n: _md(1, 4) for n in _names([1])}
    _vllm_forward(H, sfc, g, md, mode="FULL", desc="v1", capture=True)
    for _ in range(5):
        _vllm_forward(H, sfc, g, md, mode="FULL", desc="v1")
    _vllm_forward(H, sfc, g, md, mode="FULL", desc="never_captured")
    recs = {(r["graph"], r["kernel_calls"], r["resolved"]): r["count"] for r in _snapshot(H)}
    assert recs[("capture", 1, True)] == 1 and recs[("replay", 1, True)] == 5 and recs[("replay", None, False)] == 1


def test_captured_native_replays_as_native(H):
    """A graph captured while the adapter went native (e.g. no metadata at capture) replays as native: the report
    then fails supported_native, never counts it as engaged."""
    sfc = H.wrap_set_forward_context(_orig_ctx)
    g = _guard(H)
    md = {n: _md(1, 1) for n in _names([1])}
    _vllm_forward(H, sfc, g, md, mode="FULL", desc="d1", capture=True, kernel=False)
    _vllm_forward(H, sfc, g, md, mode="FULL", desc="d1")
    recs = {(r["graph"], r["kernel_calls"]) for r in _snapshot(H)}
    assert ("replay", 0) in recs and ("capture", 0) in recs


def test_draft_and_target_graph_keys_are_separate(H):
    sfc = H.wrap_set_forward_context(_orig_ctx)
    g = _guard(H)
    _vllm_forward(H, sfc, g, {n: _md(1, 1) for n in _names([1])}, mode="FULL", desc="same", capture=True)
    _vllm_forward(H, sfc, g, {n: _md(1, 1) for n in _names([78])}, mode="FULL", desc="same")
    d = [r for r in _snapshot(H) if r["kind"] == "draft"]
    assert d and d[0]["resolved"] is False                        # the draft graph was never captured here


def test_install_hooks_a_module_imported_later(H, tmp_path, monkeypatch):
    pkg = tmp_path / "fakepkg"
    (pkg / "mk_runtime").mkdir(parents=True)
    (pkg / "mk_runtime" / "__init__.py").write_text("")
    (pkg / "mk_runtime" / "guard.py").write_text("def call(owner, ks, run, native):\n    return run()\n")
    monkeypatch.syspath_prepend(str(pkg))
    for k in ("mk_runtime", "mk_runtime.guard"):
        monkeypatch.delitem(sys.modules, k, raising=False)
    before = list(sys.meta_path)
    try:
        H.install()
        import mk_runtime.guard as g
        assert getattr(g.call, "_mk_census", False)
    finally:
        sys.meta_path[:] = before
        for k in ("mk_runtime", "mk_runtime.guard"):
            sys.modules.pop(k, None)


def test_install_needs_an_output_dir(H, monkeypatch):
    monkeypatch.delenv("MK_CENSUS_OUT")
    with pytest.raises(RuntimeError, match="MK_CENSUS_OUT"):
        H.install()


# -- end to end: hook snapshot -> report ----------------------------------------------------------------------------

def _serve(H, *, kernel=True, draft_kernel=False, uncaptured_replay=False):
    """A served SPD deployment on one rank: graph captures (decode / verify, R 1 and 4), eager prefill, replays of
    target_verify, drafts (graph captured, native unless ``draft_kernel``)."""
    sfc = H.wrap_set_forward_context(_orig_ctx)
    g = _guard(H)
    for R, Q in ((1, 1), (4, 1), (1, 4), (4, 4)):
        _vllm_forward(H, sfc, g, {n: _md(R, Q) for n in _names([1])}, mode="FULL", desc=f"t{R}x{Q}",
                      capture=True, kernel=kernel)
        _vllm_forward(H, sfc, g, {n: _md(R, 1) for n in _names([78])}, mode="FULL", desc=f"d{R}", capture=True,
                      kernel=draft_kernel)
    _vllm_forward(H, sfc, g, {n: _md(0, 1, prefill=1) for n in _names([1])}, kernel=False)
    for _ in range(10):
        for R in (1, 4):
            _vllm_forward(H, sfc, g, {n: _md(R, 4) for n in _names([1])}, mode="FULL", desc=f"t{R}x4")
            _vllm_forward(H, sfc, g, {n: _md(R, 1) for n in _names([78])}, mode="FULL", desc=f"d{R}")
    if uncaptured_replay:
        _vllm_forward(H, sfc, g, {n: _md(2, 4) for n in _names([1])}, mode="FULL", desc="t2x4")
    return H.flush()


@pytest.mark.parametrize("case,want", [("engaged", set()), ("native", {"supported_native", "not_engaged", "timing_not_engaged", "phase_not_engaged"}),
                                       ("draft", {"draft_engaged"}), ("uncaptured", {"census_unresolved"})])
def test_end_to_end_hook_to_report(H, tmp_path, monkeypatch, case, want):
    sel = _load("_t_spd_selftest", os.path.join(TOOL, "spd_selftest.py"))
    on_dir = tmp_path / "census"
    _serve(H, kernel=case != "native", draft_kernel=case == "draft", uncaptured_replay=case == "uncaptured")
    recs = [dict(json.loads(x), rank=0) for p in on_dir.glob("census.*.jsonl") for x in open(p)]
    guard = [] if case == "native" else [sel.GUARD_ON % (0, 1)]
    on = sel.write_leg(str(tmp_path / "legs"), "on", "vllm", recs, guard, tp=1)
    off_recs = [dict(r, kernel_calls=0) for r in recs if r["resolved"]]
    off = sel.write_leg(str(tmp_path / "legs"), "off", "vllm", off_recs, [], tp=1)
    rep = sel.run(str(tmp_path / "legs"), on, off, fw="vllm", tp=1)
    assert {f["code"] for f in rep["failures"]} == want, rep["failures"]
    assert rep["status"] == ("PASS" if not want else "FAIL")
    by = rep["legs"]["on"]["by_kind"]
    assert by["target_verify"]["forwards"] == 22 + (1 if case == "uncaptured" else 0)
    assert by["draft"]["forwards"] == 24 and by["prefill"]["forwards"] == 1


def test_selftest_passes():
    sel = _load("_t_spd_selftest2", os.path.join(TOOL, "spd_selftest.py"))
    assert sel.main([]) == 0


def test_acceptance_parsing_both_frameworks():
    R = _load("_t_spd_report", os.path.join(TOOL, "spd_report.py"))
    v = ("x SpecDecoding metrics: Mean acceptance length: 2.50, Accepted throughput: 1 tokens/s, Drafted throughput: "
         "2 tokens/s, Accepted: 300 tokens, Drafted: 600 tokens, Per-position acceptance rate: 0.6, 0.4, 0.2\n"
         "x SpecDecoding metrics: Mean acceptance length: 3.00, Accepted throughput: 1 tokens/s, Drafted throughput: "
         "2 tokens/s, Accepted: 400 tokens, Drafted: 600 tokens, Per-position acceptance rate: 0.7, 0.5, 0.3\n")
    a = R.acceptance(v, "vllm")
    assert a["n_lines"] == 2 and abs(a["mean"] - 2.75) < 1e-9 and a["accepted"] == 700 and a["drafted"] == 1200
    m = "vllm:spec_decode_num_drafts_total{model_name=\"g\"} 400.0\nvllm:spec_decode_num_accepted_tokens_total 700.0\n"
    assert abs(R.acceptance(v, "vllm", m)["mean"] - 2.75) < 1e-9 and R.acceptance(v, "vllm", m)["source"] == "metrics"
    s = "Decode batch. #running-req: 1, accept len: 3.20, accept rate: 0.5\nDecode batch. accept len: 2.80, x\n"
    assert abs(R.acceptance(s, "sglang")["mean"] - 3.0) < 1e-9
    assert R.acceptance("nothing", "vllm") is None


def test_sglang_runner_capture_replay_and_draft(H):
    """SGLang ca4bedfffa: target graphs are captured in DecodeCudaGraphRunner.capture_one_shape(size) from ModelRunner
    init (outside ModelRunner.forward); ModelRunner.forward -> ModelRunnerOutput.can_run_graph on replay. A replay of
    3 requests reads the bs-4 capture; bs 8 never captured -> unresolved; prefill replays resolve from the prefill
    graph captures (native when none entered the kernel); the draft worker's eager forwards are 'draft'."""
    class FM:
        def __init__(self, name):
            self.name = name

        def __getattr__(self, n):
            if n.startswith("is_"):
                return lambda: n == f"is_{self.name.lower()}"
            raise AttributeError(n)

    g = _guard(H)

    class DecodeRunner:
        def __init__(self, mr, mode, kernel=True):
            self.model_runner, self.capture_forward_mode, self.kernel = mr, FM(mode), kernel

        def capture_one_shape(self, size, *a, **kw):
            H.wrap_capture_begin(FakeGraph.capture_begin)(FakeGraph())
            if self.kernel:
                g.call(None, "ks", lambda: "k", lambda: "n")
    DecodeRunner.capture_one_shape = H.wrap_capture_one_shape(DecodeRunner.capture_one_shape, "decode")

    class PrefillRunner:
        model_runner = None

        def capture_one_shape(self, size, *a, **kw):
            H.wrap_capture_begin(FakeGraph.capture_begin)(FakeGraph())
    PrefillRunner.capture_one_shape = H.wrap_capture_one_shape(PrefillRunner.capture_one_shape, "prefill")

    class Runner:
        decode_cuda_graph_capture_bs = [1, 2, 4, 8]

        def __init__(self, draft):
            self.is_draft_worker = draft

        def forward(self, fb, replay=False, kernel=True):
            if not replay and kernel:
                g.call(None, "ks", lambda: "k", lambda: "n")
            return types.SimpleNamespace(can_run_graph=replay)
    Runner.forward = H.wrap_model_runner_forward(Runner.forward)

    def fb(mode, R, T):
        return types.SimpleNamespace(forward_mode=FM(mode), batch_size=R, input_ids=types.SimpleNamespace(shape=(T,)))
    tgt, drf = Runner(False), Runner(True)
    dr = DecodeRunner(tgt, "TARGET_VERIFY")
    for size in (1, 2, 4):                                          # ModelRunner init: capture() of every size
        dr.capture_one_shape(size, None)
    PrefillRunner().capture_one_shape(256)
    tgt.forward(fb("TARGET_VERIFY", 3, 18), replay=True)
    tgt.forward(fb("TARGET_VERIFY", 8, 48), replay=True)           # bs 8 never captured
    tgt.forward(fb("EXTEND", 1, 300), replay=True)                  # prefill graph
    drf.forward(fb("DECODE", 4, 4), kernel=False)                   # eager draft forward
    recs = {(r["kind"], r["R"], r["graph"], r["kernel_calls"], r["resolved"]): r["count"] for r in _snapshot(H)}
    assert recs[("target_verify", 3, "replay", 1, True)] == 1
    assert recs[("target_verify", 8, "replay", None, False)] == 1
    assert recs[("prefill", 1, "replay", 0, True)] == 1
    assert recs[("draft", 4, "eager", 0, True)] == 1


def test_capture_inside_a_draft_runner_build_counts_for_the_draft(H):
    """A base capture_one_shape running inside an EAGLE draft runner's constructor: its kernel calls also count for
    the draft runner (else a draft kernel call would hide in the inner frame and the draft replays read native)."""
    g = _guard(H)

    class Base:
        def capture_one_shape(self, size, *a, **kw):
            g.call(None, "ks", lambda: "k", lambda: "n")
    Base.capture_one_shape = H.wrap_capture_one_shape(Base.capture_one_shape, "decode")

    class EAGLEDraftCudaGraphRunner(Base):
        def __init__(self):
            self.capture_one_shape(4)

        def execute(self, fb):
            return "out"
    C = EAGLEDraftCudaGraphRunner
    C.__init__ = H.wrap_draft_runner_init(C.__init__, "X")
    C.execute = H.wrap_draft_runner_execute(C.execute, "X")
    C.capture_one_shape = H.wrap_draft_runner_capture(C.capture_one_shape, "X")    # MKDRAFT2: per-size decision
    C().execute(types.SimpleNamespace(batch_size=4, input_ids=types.SimpleNamespace(shape=(4,))))
    d = [r for r in _snapshot(H) if r["kind"] == "draft"]
    assert d and d[0]["kernel_calls"] == 1                         # -> draft_engaged in the report


def test_support_cases_handback_format_and_refusal():
    R = _load("_t_spd_report_cases", os.path.join(TOOL, "spd_report.py"))
    sj = {"phases": ["decode", "target_verify"], "cases": [{"phase": "decode", "width": 4, "q_per_req": 1},
                                                          {"phase": "target_verify", "width": 16, "q_per_req": 4}]}
    assert R.support_cases(sj) == {("decode", 4, 1), ("target_verify", 16, 4)}
    assert R.support_cases({"phases": ["decode"], "widths": [1, 2]}) == {("decode", 1, 1), ("decode", 2, 1)}
    assert R.support_cases({"phases": ["decode", "target_verify"]}) == set()       # -> support_cases_missing
    with pytest.raises(R.UsageError):
        R.support_cases({"cases": [{"phase": "decode"}]})


def test_vllm_acceptance_is_token_weighted_with_q():
    R = _load("_t_spd_report_acc", os.path.join(TOOL, "spd_report.py"))
    line = ("SpecDecoding metrics: Mean acceptance length: %.2f, Accepted throughput: 1 tokens/s, Drafted throughput: "
            "2 tokens/s, Accepted: %d tokens, Drafted: %d tokens, Per-position acceptance rate: 0.5")
    t = "\n".join([line % (3.0, 200, 300), line % (1.5, 50, 300)])   # 100 drafts each of Q-1 = 3 tokens
    a = R.acceptance(t, "vllm", q=4)
    assert abs(a["mean"] - (1 + 250 / 200)) < 1e-9 and a["how"].startswith("token-weighted")


def test_loader_delegates(H, tmp_path, monkeypatch):
    pkg = tmp_path / "p2"
    (pkg / "mk_runtime").mkdir(parents=True)
    (pkg / "mk_runtime" / "__init__.py").write_text("")
    (pkg / "mk_runtime" / "guard.py").write_text("def call(owner, ks, run, native):\n    return run()\n")
    monkeypatch.syspath_prepend(str(pkg))
    for k in ("mk_runtime", "mk_runtime.guard"):
        monkeypatch.delitem(sys.modules, k, raising=False)
    before = list(sys.meta_path)
    try:
        H.install()
        import mk_runtime.guard as g
        assert g.__loader__.is_package("mk_runtime.guard") is False and "def call" in g.__loader__.get_source(
            "mk_runtime.guard")
    finally:
        sys.meta_path[:] = before
        for k in ("mk_runtime", "mk_runtime.guard"):
            sys.modules.pop(k, None)


def test_sglang_draft_graph_runner_capture_and_replay(H):
    """EAGLE draft graphs: built (captured) in the runner's constructor, replayed by execute() outside ModelRunner.forward.
    Native at capture -> replays native; a kernel call during the build -> every replay is draft_engaged."""
    g = _guard(H)

    def make(kernel):
        class Runner:
            def __init__(self):
                self.capture_one_shape(4, None)        # ca4: the constructor captures every size through it

            def capture_one_shape(self, size, forward):
                if kernel:
                    g.call(None, "ks", lambda: "k", lambda: "n")

            def execute(self, fb):
                return "out"
        name = f"R{int(kernel)}"
        Runner.__init__ = H.wrap_draft_runner_init(Runner.__init__, name)
        Runner.execute = H.wrap_draft_runner_execute(Runner.execute, name)
        Runner.capture_one_shape = H.wrap_draft_runner_capture(Runner.capture_one_shape, name)
        return Runner
    fb = types.SimpleNamespace(batch_size=4, input_ids=types.SimpleNamespace(shape=(4,)))
    make(False)().execute(fb)
    make(True)().execute(fb)
    recs = {(r["kind"], r["kernel_calls"], r["resolved"]) for r in _snapshot(H)}
    assert ("draft", 0, True) in recs and ("draft", 1, True) in recs


def test_vllm_draft_graph_key_includes_the_token_count(H):
    """The vLLM drafter passes no batch_descriptor: graphs of different sizes are told apart by num_tokens."""
    sfc = H.wrap_set_forward_context(_orig_ctx)
    g = _guard(H)
    with sfc({n: _md(1, 1) for n in _names([78])}, _cfg(), num_tokens=1, cudagraph_runtime_mode=Mode("FULL")):
        H.wrap_capture_begin(FakeGraph.capture_begin)(FakeGraph())
    with sfc({n: _md(4, 1) for n in _names([78])}, _cfg(), num_tokens=4, cudagraph_runtime_mode=Mode("FULL")):
        pass
    recs = {(r["T"], r["graph"], r["resolved"]) for r in _snapshot(H)}
    assert (1, "capture", True) in recs and (4, "replay", False) in recs
