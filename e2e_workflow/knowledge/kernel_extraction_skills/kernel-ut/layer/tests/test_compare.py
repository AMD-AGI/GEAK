"""judge/compare.py (judge_specs §3) + the vendored harness_lib element rule it extends (CPU, torch CPU tensors)."""
import ast
import importlib.util
import math
import os
import sys
import types

import pytest

TESTS = os.path.dirname(os.path.abspath(__file__))
JUDGE = os.path.join(os.path.dirname(TESTS), "judge")
V430 = os.path.join(TESTS, "fixtures", "harness_lib_v430.py")


def _load(name, alias=None):
    saved = list(sys.path)
    try:
        spec = importlib.util.spec_from_file_location(alias or f"_t_cmp_{name}", os.path.join(JUDGE, f"{name}.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path[:] = saved


@pytest.fixture(scope="module")
def torch():
    try:
        import torch as t
    except Exception as exc:  # noqa: BLE001 (a half-installed torch raises OSError)
        pytest.skip(f"torch unavailable: {exc}")
    return t


@pytest.fixture()
def cm():
    return _load("compare")


@pytest.fixture()
def h():
    """A fresh harness_lib module (the S-6 install mutates it)."""
    return _load("harness_lib", alias=f"_t_cmp_hl_{os.urandom(4).hex()}")


# ---------------------------------------------------------------------------------------------------------
# drift: the element rule is v4.3.0's
# ---------------------------------------------------------------------------------------------------------

def _defs(path):
    with open(path) as fh:
        tree = ast.parse(fh.read())
    return {n.name: ast.dump(n) for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def test_harness_lib_drift(old_tree):
    """correct / _correct_one / _correct_one_nonfinite / assert_independent_outputs: AST of judge/harness_lib.py ==
    v4.3.0 (fixtures/harness_lib_v430.py = `git show v4.3.0:e2e_workflow/scripts/harness_lib.py`) == OLD. The S-6
    integer branch is NOT in the body: compare.install_s6 wraps harness_lib._correct_one at run time."""
    ours, v430 = _defs(os.path.join(JUDGE, "harness_lib.py")), _defs(V430)
    old = _defs(os.path.join(old_tree, "e2e_workflow", "scripts", "harness_lib.py"))
    for fn in ("correct", "_correct_one", "_correct_one_nonfinite", "assert_independent_outputs", "assert_legs_differ"):
        assert ours[fn] == old[fn], f"{fn}: judge/harness_lib.py differs from OLD"
        assert ours[fn] == v430[fn], f"{fn}: judge/harness_lib.py differs from v4.3.0"


# ---------------------------------------------------------------------------------------------------------
# element rule (+ S-6)
# ---------------------------------------------------------------------------------------------------------

def test_correct_float_rule(torch, cm, h):
    cm.install_s6(h)
    ref = torch.ones(64)
    tol = 0.1                     # atol = tol * RMS(ref) = 0.1; bound per element = atol + tol * |r| = 0.2
    ok, err = h.correct(ref + 0.19, ref, tol)
    assert ok and err == pytest.approx(0.19 / 1.1, rel=1e-5)
    ok, err = h.correct(ref + 0.21, ref, tol)
    assert not ok and err == pytest.approx(0.21 / 1.1, rel=1e-5)
    out = ref.clone()
    out[7] += 0.21                # one element over the bound fails the whole tensor
    assert h.correct(out, ref, tol)[0] is False
    assert h.correct(torch.ones(3), torch.ones(4), tol) == (False, float("inf"))
    # multi-leaf: all must pass; a leaf-count mismatch fails
    assert h.correct((ref, ref), (ref, ref + 0.0), tol)[0] is True
    assert h.correct((ref, ref + 0.3), (ref, ref), tol)[0] is False
    assert h.correct((ref,), (ref, ref), tol) == (False, float("inf"))


def test_correct_int_exact(torch, cm, h):
    a = torch.tensor([1, 2, 3], dtype=torch.int32)
    b = torch.tensor([1, 2, 4], dtype=torch.int32)
    # the OLD float rule passes an index one apart at this tol (atol = 0.5 * RMS ~ 1.08): the hole S-6 closes
    assert h.correct(a, b, 0.5)[0] is True
    cm.install_s6(h)
    assert h.correct(a, b, 0.5) == (False, float("inf"))
    assert h.correct(a, a.clone(), 0.5) == (True, 0.0)
    assert h.correct(a.to(torch.int64), a, 0.5) == (True, 0.0)          # same values, other int dtype
    assert h.correct(torch.tensor([True, False]), torch.tensor([True, True]), 0.9)[0] is False
    assert h.correct(torch.tensor([True, False]), torch.tensor([True, False]), 0.9) == (True, 0.0)
    assert h.correct(a.float(), a, 0.5) == (True, 0.0)                    # an int ref against a float leaf: exact
    assert h.correct(a.float() + 0.01, a, 0.5)[0] is False
    assert h.correct(a, a[:2], 0.5) == (False, float("inf"))
    # float leaves are untouched by the S-6 branch
    x = torch.ones(8)
    assert h.correct(x + 0.05, x, 0.1)[0] is True
    # idempotent install, and the module-level helper agrees
    f = h._correct_one
    cm.install_s6(h)
    assert h._correct_one is f
    assert cm.correct_one(a, b, 0.5) == (False, float("inf"))
    assert cm.correct_one(x + 0.05, x, 0.1)[0] is True


def test_nonfinite_positions(torch, cm, h):
    cm.install_s6(h)
    inf, nan = float("inf"), float("nan")
    ref = torch.tensor([1.0, -inf, 2.0])
    assert h.correct(torch.tensor([1.0, -inf, 2.0]), ref, 0.01)[0] is True       # identical -inf passes
    assert h.correct(torch.tensor([1.0, inf, 2.0]), ref, 0.01)[0] is False       # +inf vs -inf
    assert h.correct(torch.tensor([1.0, 5.0, 2.0]), ref, 0.01)[0] is False       # finite vs -inf
    n = torch.tensor([1.0, nan])
    assert h.correct(n, n.clone(), 0.01)[0] is False                              # NaN never matches
    # the tol floor is the RMS of the finite bulk only (an inf does not make atol inf)
    assert h.correct(torch.tensor([1.5, -inf]), torch.tensor([1.0, -inf]), 0.01)[0] is False


# ---------------------------------------------------------------------------------------------------------
# decoder_residual / carried
# ---------------------------------------------------------------------------------------------------------

def _decoder_case(torch, rows=4, d=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    stream_in = torch.randn(rows, d, generator=g)
    attn = 0.05 * torch.randn(rows, d, generator=g)
    br = torch.randn(rows, d, generator=g)
    rr = stream_in + attn
    return br, rr, stream_in


def test_decoder_err_tie_alt(torch, cm):
    br, rr, s = _decoder_case(torch)
    rows = br.shape[0]
    gap = torch.full((rows,), 0.5)
    gap[1] = 1e-4                               # row 1: router near tie
    alt = torch.full_like(br, float("nan"))
    alt[1] = br[1] + 3.0                        # the native output with row 1's k-th / (k+1)-th choice exchanged
    b = br.clone()
    b[1] = alt[1]                               # the candidate routed row 1 the other way
    err, skipped = cm.decoder_err((b, rr), (br, rr), (s, gap, alt), tie_rel=1e-3)
    assert skipped == 0 and err < 1e-6          # judged against the closer of native and alt
    err0, _ = cm.decoder_err((b, rr), (br, rr), (s, gap, alt), tie_rel=0.0)
    assert err0 > 0.5                           # no tie band: row 1 is a plain mismatch
    err1, skipped1 = cm.decoder_err((b, rr), (br, rr), (s, gap), tie_rel=1e-3)
    assert skipped1 == 1 and err1 < 1e-6        # no alt row: the tie row is skipped on the branch, and counted
    b2 = b.clone()
    b2[2] += 1.0                                # a non-tie row still fails
    assert cm.decoder_err((b2, rr), (br, rr), (s, gap, alt), tie_rel=1e-3)[0] > 0.1
    r2 = rr.clone()
    r2[0, 0] += 0.5                             # the residual increment is judged on its own scale
    assert cm.decoder_err((br, r2), (br, rr), (s, gap), tie_rel=0.0)[0] > 1.0


def test_decoder_err_ref_nonfinite(torch, cm):
    br, rr, s = _decoder_case(torch)
    gap = torch.full((br.shape[0],), 0.5)
    bad = br.clone()
    bad[0, 0] = float("nan")
    assert cm.decoder_err((br, rr), (bad, rr), (s, gap)) == (math.inf, 0)      # new S-6: native NaN
    rbad = rr.clone()
    rbad[1, 1] = float("inf")
    assert cm.decoder_err((br, rr), (br, rbad), (s, gap)) == (math.inf, 0)
    assert cm.decoder_err((bad, rr), (br, rr), (s, gap)) == (math.inf, 0)       # OLD: candidate NaN
    assert cm.decoder_err((br, rr), (br, rr), (s, gap))[0] == 0.0


def test_carried_increment_own(torch, cm):
    g = torch.Generator().manual_seed(3)
    base = torch.randn(4, 8, generator=g)
    x_ref = base + 0.01 * torch.randn(4, 8, generator=g)        # output 0: a small increment over its base
    own_ref = torch.randn(4, 8, generator=g)                    # output 1: judged on its own size
    spec = {"outputs": [{"rule": "increment"}, {"rule": "own"}]}
    gap, alt = None, None
    err, sk = cm.carried_err((x_ref, own_ref), (x_ref, own_ref), (base, gap, alt), spec)
    assert err == 0.0 and sk == 0
    # an error the size of the increment fails on output 0 although it is tiny against the stream itself
    inc = (x_ref - base).abs().mean()
    e_inc, _ = cm.carried_err((x_ref + 2 * inc, own_ref), (x_ref, own_ref), (base, gap, alt), spec)
    assert e_inc > 0.5
    # output 1: 1% of its own size passes at tol 0.05, 50% does not
    e_small, _ = cm.carried_err((x_ref, own_ref * 1.01), (x_ref, own_ref), (base, gap, alt), spec)
    e_big, _ = cm.carried_err((x_ref, own_ref * 1.5), (x_ref, own_ref), (base, gap, alt), spec)
    assert e_small < 0.05 < e_big
    assert cm.carried_err((x_ref,), (x_ref, own_ref), (base, gap, alt), spec) == (math.inf, 0)
    assert cm.carried_err((x_ref, own_ref), (x_ref, own_ref), (base,), spec) == (math.inf, 0)   # aux too short


def test_make_correct_no_silent_fallback(torch, cm, h):
    br, rr, s = _decoder_case(torch)
    gap = torch.full((br.shape[0],), 0.5)
    alt = torch.full_like(br, float("nan"))
    c = cm.make_correct(h, {"form": "decoder_residual", "unit": 2.0 ** -8})
    assert c((br, rr), (br, rr, s, gap, alt), 0.01) == (True, 0.0)          # native aux on the ref side
    assert c((br, rr, s, gap, alt), (br, rr), 0.01) == (True, 0.0)          # native vs its capture: the output's
    with pytest.raises(h.HarnessIncompleteError, match="native aux"):
        c((br, rr), (br, rr), 0.01)                                         # OLD: silently h.correct
    spec = {"form": "carried", "outputs": [{"rule": "increment"}, {"rule": "own"}]}
    cc = cm.make_correct(h, spec)
    base = rr - 0.01
    assert cc((rr, br), (rr, br, base, gap, alt), 0.01)[0] is True
    with pytest.raises(h.HarnessIncompleteError):
        cc((rr, br), (rr, br), 0.01)


# ---------------------------------------------------------------------------------------------------------
# top-k
# ---------------------------------------------------------------------------------------------------------

def test_set_mismatch_multiset(torch, cm, h):
    r = torch.tensor([[3, 1, 2, -1], [5, 4, -1, -1]], dtype=torch.int32)
    o = torch.tensor([[1, 2, 3, -1], [4, 5, -1, -1]], dtype=torch.int32)     # same sets, other order
    assert cm.set_mismatch(o, r)[0] == 0
    o2 = torch.tensor([[1, 2, 2, -1], [4, 5, -1, -1]], dtype=torch.int32)    # a duplicate is not the set
    n_bad, rows, notes = cm.set_mismatch(o2, r)
    assert (n_bad, rows) == (1, 2) and notes["row"] == 0 and notes["missing"] == [3]
    o3 = torch.tensor([[1, 2, 3, 7], [4, 5, -1, -1]], dtype=torch.int32)     # the -1 count is part of the set
    assert cm.set_mismatch(o3, r)[0] == 1
    o4 = torch.tensor([[1, 2, 3, -2], [4, 5, -1, -1]], dtype=torch.int32)    # FOREIGN
    assert cm.set_mismatch(o4, r)[0] == 1
    assert cm.set_mismatch(o.float(), r)[0] == 2                             # not an integer leaf: every row
    assert cm.mismatch_err(1, 2) == 1.5 and cm.mismatch_err(2, 2) == 2.0
    assert cm.set_mismatch(o, torch.tensor([[1, 1, 2, -1], [4, 5, -1, -1]], dtype=torch.int32))[0] == 2
    # wrap_topk: the last leaf is the top-k; the others go to the inner judge unchanged
    x = torch.ones(2, 4)
    inner_calls = []

    def inner(out, ref, tol):
        inner_calls.append(len(out))
        return True, 0.001

    j = cm.wrap_topk(h, inner)
    assert cm.is_judged(j) and cm.wrap_topk(h, j) is j
    assert j((x, o), (x, r), 0.01) == (True, 0.001) and inner_calls == [1]
    ok, err = j((x, o2), (x, r), 0.01)
    assert ok is False and err == 1.5
    assert j((x, x), (x, r), 0.01) == (False, math.inf)


# ---------------------------------------------------------------------------------------------------------
# T25b, fresh tol, hidden_partial_base
# ---------------------------------------------------------------------------------------------------------

def test_t25b_scale_invalid_fails_all(torch, cm, h):
    br, rr, s = _decoder_case(torch)
    gap = torch.full((br.shape[0],), 0.5)
    good = lambda out, ref, tol: (True, 0.0)            # noqa: E731
    for bad in ({"branch": 0.5}, {"branch": float("nan")}, {"residual": True}, {"other": 2.0}, [2.0]):
        j = cm.judge_fix_t25b(h, good, {"form": "decoder_residual", "out_scale": bad})
        assert j((br, rr), (br, rr, s, gap), 0.01) == (False, math.inf), bad
    assert cm.out_scales({}) == (1.0, 1.0) and cm.out_scales({"out_scale": {"branch": 2}}) == (2.0, 1.0)
    # a valid scale holds the branch to tol / s_b: an error at 0.6 tol passes the plain judge, fails at s_b = 2
    b = br.clone()
    b[0] += 0.006 * (br[0].abs() + br.pow(2).mean().sqrt())
    plain = cm.make_correct(h, {"form": "decoder_residual"})
    assert plain((b, rr), (br, rr, s, gap), 0.01)[0] is True
    j2 = cm.judge_fix_t25b(h, plain, {"form": "decoder_residual", "out_scale": {"branch": 2.0}})
    ok, err = j2((b, rr), (br, rr, s, gap), 0.01)
    assert ok is False and 0.01 < err < 0.02


def test_t25b_install_wraps_every_correct_assignment(torch, cm, h):
    meta = {"compare": {"form": "decoder_residual", "out_scale": {"branch": 1.5}}}
    cm.install_judge_fix_t25b(h, meta)
    h.correct = lambda out, ref, tol: (True, 0.0)
    assert getattr(h.correct, "_mk_out_scale", False)
    h2 = _load("harness_lib", alias="_t_cmp_hl_noscale")
    cm.install_judge_fix_t25b(h2, {"compare": {"form": "decoder_residual"}})     # no out_scale: untouched
    f = lambda out, ref, tol: (True, 0.0)            # noqa: E731
    h2.correct = f
    assert h2.correct is f


def test_fresh_tol(cm):
    assert cm.FRESH_TOL_X == 4
    assert cm.fresh_tol({"tol": 0.02}) == pytest.approx(0.08)
    assert cm.fresh_tol({"tol": 0.02, "numerics": {"layer_tol_derivation": {"derived": 0.05}}}) == 0.05
    assert cm.fresh_tol({"tol": 0.02, "numerics": {"fresh_tol": 0.03}}) == 0.03
    assert cm.fresh_tol({"numerics": {"layer_tol": 0.01}}) == pytest.approx(0.04)
    assert cm.fresh_tol({}) is None and cm.fresh_tol(None) is None


def test_hidden_partial_base(torch, cm):
    cmp = {"hidden_arg": 0, "residual_arg": 1}
    r = torch.ones(2, 3)
    st = lambda hid: {"args": [hid, r]}                   # noqa: E731
    refs = [{"steps": [st(torch.zeros(2, 3))]}, {"steps": [st(torch.ones(2, 3))]}]
    assert cm.hidden_partial_base(cmp, refs)[0] is True
    same = [{"steps": [st(torch.ones(2, 3))]}, {"steps": [st(torch.ones(2, 3))]}]
    assert cm.hidden_partial_base(cmp, same)[0] is False
    assert cm.hidden_partial_base(cmp, refs[:1])[0] is False
