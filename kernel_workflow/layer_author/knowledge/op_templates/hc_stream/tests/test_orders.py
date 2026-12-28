"""hc_stream W8 (U3) reduction-order switches ``post_order`` / ``collapse_order``.

- params: absent == "" == the off values (derive, render and fill identical AMONG these, under the W8 template), the
  on values render, refusals, the CANDIDATES declaration. The W8 template body itself changed (off values, import
  checks, new branches), so a fill made now is not byte-identical to a pre-W8 fill (and the template sha differs: a
  stage task built before W8 must be re-filled); PreW8FillTest shows that the numerics are unchanged: the pre-W8
  template (git 30faf420) and today's off-value fill compute the same values under the numeric stand-in.
- device: the filled stage module's value helpers (``_new_stream`` / ``_collapse_vals``) executed on CPU with a
  numeric stand-in for the FlyDSL ops (each IEEE fp32 op rounded exactly once, from exact rationals), against a direct
  scalar model of each order written here.
- CPU reference (needs torch; skipped without): ``ref_stage_lib.fma32`` / ``hc_post_f32`` / ``hc_collapse_f32``
  against the same direct model and against the device helpers, element by element; the stages.json binding of
  ``hc_post`` / ``hc_pre`` (absent -> the float64 reference bit for bit; the read recorded).
"""

import ast
import importlib.util
import json
import os
import random
import struct
import sys
import unittest
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
TDIR = os.path.dirname(HERE)
SCRIPTS = os.path.normpath(os.path.join(TDIR, "..", "..", "..", "skills", "layer-contract", "tools"))


def _load(name, path, key):
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


P = _load("params", os.path.join(TDIR, "params.py"), "_hc_orders_params")
M = _load("op_model", os.path.join(TDIR, "op_model.py"), "_hc_orders_op_model")

DSV4 = "dsv4_hc4_h4096_trunc"
TORCH = "torchref_hc2_h2560_rne_stored_w2"


# --- exact fp32 / bf16 arithmetic (the direct model and the device stand-in share only these roundings) ---------

def rne32(q):
    """The fp32 nearest (ties to even) to the rational ``q``, as a Python float (normal and subnormal range)."""
    q = Fraction(q)
    if q == 0:
        return 0.0
    sign, m = (-1 if q < 0 else 1), abs(q)
    e = m.numerator.bit_length() - m.denominator.bit_length()
    if Fraction(2) ** e > m:
        e -= 1
    e = max(e, -126)                      # subnormals share the exponent -126 spacing
    scale = Fraction(2) ** (23 - e)
    n = m * scale
    fl = n.numerator // n.denominator
    rem = n - fl
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and fl % 2):
        fl += 1
    return sign * float(Fraction(fl) / scale)


def f32bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bits2f32(b):
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def trunc_bf16(x):
    return bits2f32(f32bits(x) & 0xFFFF0000)


def rne_bf16(x):
    b = f32bits(x)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return bits2f32(b)


def mul(a, b):
    return rne32(Fraction(a) * Fraction(b))


def add(a, b):
    return rne32(Fraction(a) + Fraction(b))


def fma(a, b, c):
    return rne32(Fraction(a) * Fraction(b) + Fraction(c))


# --- the direct model of each order (written from the switch definitions in params.py) ---------------------------

def model_new(x, post_j, comb_col, res, order):
    n = len(res)
    if order == "s0_first":
        acc = fma(x, post_j, mul(res[0], comb_col[0]))
        rng = range(1, n)
    else:
        acc = mul(x, post_j)
        rng = range(n)
    for i in rng:
        acc = fma(res[i], comb_col[i], acc)
    return acc


def model_collapse(s, pre, order):
    if order == "aiter_dpp4":
        return add(fma(s[0], pre[0], mul(s[1], pre[1])), fma(s[2], pre[2], mul(s[3], pre[3])))
    acc = mul(pre[0], s[0])
    for j in range(1, len(s)):
        acc = fma(pre[j], s[j], acc)
    return acc


# --- the device stand-in: the filled stage module with the FlyDSL ops evaluated on numbers -----------------------

class _R:
    def __init__(self, v):
        self.result = v


class _Types:
    @staticmethod
    def _t(name):
        return type("T", (), {"get": staticmethod(lambda *a, **k: name), "get_signless": staticmethod(lambda n: f"i{n}")})


class _IR:
    F32Type = _Types._t("f32")
    BF16Type = _Types._t("bf16")
    IndexType = _Types._t("index")
    IntegerType = _Types._t("int")

    class FloatAttr:
        @staticmethod
        def get(t, v):
            return rne32(v) if t == "f32" else v

    class IntegerAttr:
        @staticmethod
        def get(t, v):
            return int(v)


def _cast(t, v):
    if t == "i32":
        return f32bits(v) if isinstance(v, float) else v
    if t == "f32":
        return bits2f32(v) if isinstance(v, int) else v
    raise NotImplementedError(t)


class _Arith:
    ConstantOp = staticmethod(lambda t, attr: _R(attr))
    MulFOp = staticmethod(lambda a, b: _R(mul(a, b)))
    AddFOp = staticmethod(lambda a, b: _R(add(a, b)))
    AndIOp = staticmethod(lambda a, b: _R((a & b) & 0xFFFFFFFF))
    TruncFOp = staticmethod(lambda t, v: _R(rne_bf16(v) if t == "bf16" else NotImplemented))
    ExtFOp = staticmethod(lambda t, v: _R(v))


class _Math:
    FmaOp = staticmethod(lambda a, b, c: _R(fma(a, b, c)))


class _LLVM:
    BitcastOp = staticmethod(lambda t, v: _R(_cast(t, v)))


class _Any:
    """Every other name the module body touches at import (decorators are only used inside functions)."""

    def __getattr__(self, name):
        return _Any()

    def __call__(self, *a, **k):
        return _Any()


def device_module(params, template=None):
    """The filled stage module's top level executed with the numeric stand-in (imports dropped). ``template``: the
    template source to fill (default: today's)."""
    src = P.fill(P.template_source() if template is None else template, params)
    tree = ast.parse(src)
    body = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
    env = {"ir": _IR, "arith": _Arith, "math": _Math, "llvm": _LLVM, "flyc": _Any(), "fx": _Any(), "scf": _Any(),
           "gpu": _Any(), "rocdl": _Any(), "Int64": int, "Stream": _Any(), "d": _Any(), "S": _Any(),
           "StandaloneIO": _Any(), "__name__": "_hc_stage_emu"}
    exec(compile(ast.Module(body=body, type_ignores=[]), "<stage_hc_stream filled>", "exec"), env)
    return env


def _derive(name, change=None, drop=()):
    op = M.op_params(name)
    op.update(change or {})
    for k in drop:
        op.pop(k, None)
    return P.derive(M.op_spec(name), op)


def _f32(rng, lo=-4.0, hi=4.0):
    return rne32(rng.uniform(lo, hi))


def _bf16(rng, scale=4.0):
    return trunc_bf16(rne32(rng.gauss(0.0, scale)))


# --- tests --------------------------------------------------------------------------------------------------------

class ParamsTest(unittest.TestCase):
    def test_absent_empty_and_off_values_are_today(self):
        for name in M.shape_names():
            base = _derive(name)
            self.assertTrue(base["ok"], base["reasons"])
            src = P.fill(P.template_source(), base["params"])
            offs = [{"post_order": ""}, {"collapse_order": ""}, {"post_order": "", "collapse_order": ""},
                    {"post_order": "x_first", "collapse_order": "fma_seq"}]
            for change in offs:
                with self.subTest(shape=name, change=change):
                    r = _derive(name, change)
                    self.assertTrue(r["ok"], r["reasons"])
                    self.assertEqual(r["params"], base["params"])
                    self.assertEqual(set(r["params"]), set(P.ORDER))
                    self.assertEqual(P.render(r["params"]), P.render(base["params"]))
                    self.assertEqual(P.fill(P.template_source(), r["params"]), src)
                    self.assertEqual(r["estimate"], base["estimate"])

    def test_on_values_render_after_the_v1_block(self):
        r = _derive(DSV4, {"post_order": "s0_first", "collapse_order": "aiter_dpp4"})
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual((r["params"]["POST_ORDER"], r["params"]["COLLAPSE_ORDER"]), ("s0_first", "aiter_dpp4"))
        block = P.render(r["params"])
        lines = block.splitlines()
        self.assertTrue(lines[-3].startswith("POST_ORDER = 's0_first'"), lines[-3])
        self.assertTrue(lines[-2].startswith("COLLAPSE_ORDER = 'aiter_dpp4'"), lines[-2])
        env = {}
        exec(compile(block, "<block>", "exec"), env)
        self.assertEqual((env["POST_ORDER"], env["COLLAPSE_ORDER"]), ("s0_first", "aiter_dpp4"))
        # one switch on alone renders only itself
        r = _derive(DSV4, {"post_order": "s0_first"})
        self.assertNotIn("COLLAPSE_ORDER", r["params"])
        self.assertNotIn("COLLAPSE_ORDER", P.render(r["params"]))

    def test_refusals(self):
        for change, word in (({"post_order": "rne"}, "post_order"), ({"post_order": None}, "post_order"),
                             ({"post_order": False}, "post_order"), ({"collapse_order": "pair_tree"}, "collapse_order"),
                             ({"collapse_order": 0}, "collapse_order")):
            with self.subTest(change=change):
                r = _derive(DSV4, change)
                self.assertFalse(r["ok"])
                self.assertIn(word, " ".join(r["reasons"]))
        r = _derive(TORCH, {"collapse_order": "aiter_dpp4"})      # n = 2
        self.assertFalse(r["ok"])
        self.assertIn("n = 2 streams", " ".join(r["reasons"]))
        self.assertTrue(_derive(TORCH, {"collapse_order": "fma_seq", "post_order": "s0_first"})["ok"])

    def test_optional_never_required(self):
        for k in P.ORDER_KEYS:
            self.assertNotIn(k, P.REQUIRED)
            self.assertNotIn(k, P.required_for({"fused_norm": True}))

    def test_fit_candidates(self):
        self.assertEqual(P.CANDIDATES["post_order"], ("", "x_first", "s0_first"))
        self.assertEqual(P.CANDIDATES["collapse_order"], ("", "fma_seq", "aiter_dpp4"))
        # the v1 keys and their domains are unchanged
        self.assertEqual({k: P.CANDIDATES[k] for k in ("store_round", "mix_from", "norm_var", "norm_fmt")},
                         {"store_round": P.STORE_ROUNDS, "mix_from": P.MIX_FROMS, "norm_var": P.NORM_VARS,
                          "norm_fmt": P.NORM_FMTS})

    def test_the_stage_module_refuses_an_order_it_does_not_build(self):
        p = dict(_derive(TORCH)["params"], COLLAPSE_ORDER="aiter_dpp4")    # HC 2: derive would refuse
        with self.assertRaises(ValueError):
            device_module(p)
        p = dict(_derive(DSV4)["params"], POST_ORDER="sorted")
        with self.assertRaises(ValueError):
            device_module(p)


class DeviceOrderTest(unittest.TestCase):
    """The filled stage's value helpers, executed with the numeric stand-in, compute exactly the direct model."""

    def _cases(self, n, count, seed):
        rng = random.Random(seed)
        for _ in range(count):
            x = _bf16(rng)
            res = [_bf16(rng) for _ in range(n)]
            post = [_f32(rng, 0.0, 2.0) for _ in range(n)]
            comb = [[_f32(rng, 0.0, 1.0) for _ in range(n)] for _ in range(n)]
            pre = [_f32(rng, 0.0, 1.0) for _ in range(n)]
            yield x, res, post, comb, pre

    def test_new_stream_and_collapse_per_order(self):
        combos = [({}, "x_first", "fma_seq"), ({"post_order": "s0_first"}, "s0_first", "fma_seq"),
                  ({"collapse_order": "aiter_dpp4"}, "x_first", "aiter_dpp4"),
                  ({"post_order": "s0_first", "collapse_order": "aiter_dpp4"}, "s0_first", "aiter_dpp4"),
                  ({"post_order": "x_first", "collapse_order": "fma_seq"}, "x_first", "fma_seq")]
        differs = {"post": 0, "collapse": 0}
        for change, porder, corder in combos:
            r = _derive(DSV4, change)
            self.assertTrue(r["ok"], r["reasons"])
            dev = device_module(r["params"])
            st = trunc_bf16
            for x, res, post, comb, pre in self._cases(4, 150, seed=7):
                with self.subTest(change=change):
                    for j in range(4):
                        col = [comb[i][j] for i in range(4)]
                        got = dev["_new_stream"](x, post[j], col, res)
                        self.assertEqual(got, model_new(x, post[j], col, res, porder))
                        if porder == "s0_first":
                            differs["post"] += got != model_new(x, post[j], col, res, "x_first")
                    s = [st(model_new(x, post[j], [comb[i][j] for i in range(4)], res, porder)) for j in range(4)]
                    coll, lay = dev["_collapse_vals"](x, res, post, comb, pre)
                    want = model_collapse(s, pre, corder)
                    self.assertEqual(coll, want)
                    self.assertEqual(lay, st(want))
                    if corder == "aiter_dpp4":
                        differs["collapse"] += want != model_collapse(s, pre, "fma_seq")
        # the orders are really different arithmetic on these inputs (else the test above proves nothing)
        self.assertGreater(differs["post"], 0)
        self.assertGreater(differs["collapse"], 0)

    def test_rne_stores_and_other_stream_counts(self):
        r = _derive(TORCH, {"post_order": "s0_first"})                # n 2, rne stores
        dev = device_module(r["params"])
        for x, res, post, comb, pre in self._cases(2, 100, seed=11):
            for j in range(2):
                col = [comb[i][j] for i in range(2)]
                self.assertEqual(dev["_new_stream"](x, post[j], col, res), model_new(x, post[j], col, res, "s0_first"))
            s = [rne_bf16(model_new(x, post[j], [comb[i][j] for i in range(2)], res, "s0_first")) for j in range(2)]
            coll, lay = dev["_collapse_vals"](x, res, post, comb, pre)
            self.assertEqual(coll, model_collapse(s, pre, "fma_seq"))
            self.assertEqual(lay, rne_bf16(coll))


PRE_W8 = "30faf420"            # robust2 HEAD before W8: the hc_stream template v1 body


def _pre_w8_template():
    """``stage_hc_stream.py`` at :data:`PRE_W8` (git show), or None when git / that commit is not available."""
    import subprocess
    try:
        top = subprocess.run(["git", "-c", "safe.directory=*", "-C", TDIR, "rev-parse", "--show-toplevel"],
                             capture_output=True, text=True, timeout=60)
        if top.returncode:
            return None
        rel = os.path.relpath(os.path.join(TDIR, "stage_hc_stream.py"), top.stdout.strip())
        r = subprocess.run(["git", "-c", "safe.directory=*", "-C", top.stdout.strip(), "show", f"{PRE_W8}:{rel}"],
                           capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 and r.stdout else None


class PreW8FillTest(unittest.TestCase):
    """A stage filled from the pre-W8 template and today's fill without order keys (or with the off values)
    differ in text (the W8 lines) but compute the same values: same _new_stream / _collapse_vals / _stored
    results on random inputs, for every bench shape (n 2 and 4, rne and trunc stores)."""

    def test_old_fill_and_off_value_fill_compute_the_same_values(self):
        old = _pre_w8_template()
        if old is None:
            self.skipTest(f"git / commit {PRE_W8} not available")
        self.assertNotIn("POST_ORDER", old)                       # really the pre-W8 body
        rng = random.Random(23)
        for name in M.shape_names():
            base = _derive(name)
            self.assertTrue(base["ok"], base["reasons"])
            n = base["params"]["HC"]
            self.assertNotEqual(P.fill(old, base["params"]), P.fill(P.template_source(), base["params"]))
            was = device_module(base["params"], template=old)
            for change in ({}, {"post_order": "", "collapse_order": ""},
                           {"post_order": "x_first", "collapse_order": "fma_seq"}):
                now = device_module(_derive(name, change)["params"])
                for _ in range(60):
                    x = _bf16(rng)
                    res = [_bf16(rng) for _ in range(n)]
                    post = [_f32(rng, 0.0, 2.0) for _ in range(n)]
                    comb = [[_f32(rng, 0.0, 1.0) for _ in range(n)] for _ in range(n)]
                    pre = [_f32(rng, 0.0, 1.0) for _ in range(n)]
                    with self.subTest(shape=name, change=change):
                        for j in range(n):
                            col = [comb[i][j] for i in range(n)]
                            a = now["_new_stream"](x, post[j], col, res)
                            self.assertEqual(a, was["_new_stream"](x, post[j], col, res))
                            self.assertEqual(now["_stored"](a), was["_stored"](a))
                        self.assertEqual(now["_collapse_vals"](x, res, post, comb, pre),
                                         was["_collapse_vals"](x, res, post, comb, pre))


try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def _lib():
    return _load("ref_stage_lib", os.path.join(SCRIPTS, "ref_stage_lib.py"), "_hc_orders_ref_stage_lib")


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class ReferenceOrderTest(unittest.TestCase):
    def setUp(self):
        self.L = _lib()
        self.L.reset_template_reads()

    def test_fma32_is_one_rounding(self):
        L = self.L
        rng = random.Random(3)
        a = [_f32(rng, -8, 8) for _ in range(400)]
        b = [_f32(rng, -8, 8) for _ in range(400)]
        c = [_f32(rng, -64, 64) for _ in range(400)]
        # adversarial: a*b + c whose float64 sum sits exactly half-way between two fp32 values, remainder != 0
        for k in range(1, 60):
            hi = 1.0 + k * 2.0 ** -23
            a.append(1.0 + 2.0 ** -12)
            b.append(rne32(1.0 + 2.0 ** -12))
            c.append(-(hi - 1.0))
            a.append(rne32(1 + 2 ** -23))
            b.append(rne32(1 + 2 ** -23 * k))
            c.append(rne32(2.0 ** -24 * (2 * k + 1)))
        got = L.fma32(torch.tensor(a, dtype=torch.float64), torch.tensor(b, dtype=torch.float64),
                      torch.tensor(c, dtype=torch.float64)).tolist()
        want = [fma(x, y, z) for x, y, z in zip(a, b, c)]
        self.assertEqual(got, want)
        # a case where the plain float64 path double-rounds: exact 1 + 2^-23 + 2^-24 - 2^-60 is below the fp32
        # midpoint (-> 1 + 2^-23), its float64 sum is the midpoint itself (-> 1 + 2^-22 by ties-to-even)
        x, y, z = 2.0 ** -24 * (1 + 2.0 ** -18), 1 - 2.0 ** -18, 1 + 2.0 ** -23
        naive = rne32(x * y + z)
        self.assertEqual(naive, 1 + 2.0 ** -22)
        self.assertEqual(fma(x, y, z), 1 + 2.0 ** -23)
        self.assertEqual(L.fma32(torch.tensor([x], dtype=torch.float64), torch.tensor([y], dtype=torch.float64),
                                 torch.tensor([z], dtype=torch.float64)).tolist(), [1 + 2.0 ** -23])

    def _tensors(self, n=4, H=48, rows=3, seed=5):
        g = torch.Generator().manual_seed(seed)
        x = (4 * torch.randn(rows, H, generator=g)).to(torch.bfloat16)
        res = (4 * torch.randn(rows, n, H, generator=g)).to(torch.bfloat16)
        post = (2 * torch.rand(rows, n, 1, generator=g)).to(torch.float32)
        comb = torch.rand(rows, n, n, generator=g).to(torch.float32)
        pre = torch.rand(rows, n, generator=g).to(torch.float32)
        return x, res, post, comb, pre

    def test_post_and_collapse_emulation_match_the_model_and_the_device(self):
        L = self.L
        x, res, post, comb, pre = self._tensors()
        rows, n, H = res.shape
        for porder, corder in (("x_first", "fma_seq"), ("s0_first", "aiter_dpp4"), ("s0_first", "fma_seq")):
            dev = device_module(_derive(DSV4, {"post_order": porder, "collapse_order": corder})["params"])
            new = L.hc_post_f32(x, res, post, comb, porder)
            stored = L.round_to(new, "bf16", "trunc")
            coll = L.hc_collapse_f32(pre.double(), stored, corder)
            for r in range(rows):
                for c in range(0, H, 5):
                    xv = float(x[r, c])
                    rv = [float(res[r, i, c]) for i in range(n)]
                    pv = [float(post[r, j, 0]) for j in range(n)]
                    cv = [[float(comb[r, i, j]) for j in range(n)] for i in range(n)]
                    for j in range(n):
                        col = [cv[i][j] for i in range(n)]
                        want = model_new(xv, pv[j], col, rv, porder)
                        self.assertEqual(float(new[r, j, c]), want, (porder, r, j, c))
                        self.assertEqual(dev["_new_stream"](xv, pv[j], col, rv), want)
                    s = [trunc_bf16(model_new(xv, pv[j], [cv[i][j] for i in range(n)], rv, porder)) for j in range(n)]
                    prev = [float(pre[r, j]) for j in range(n)]
                    want = model_collapse(s, prev, corder)
                    self.assertEqual(float(coll[r, c]), want, (corder, r, c))
                    self.assertEqual(dev["_collapse_vals"](xv, rv, pv, cv, prev)[0], want)

    def test_unknown_values_are_unsupported_never_a_fallback(self):
        L = self.L
        x, res, post, comb, pre = self._tensors()
        with self.assertRaises(L.Unsupported):
            L.hc_post_f32(x, res, post, comb, "sorted")
        with self.assertRaises(L.Unsupported):
            L.hc_collapse_f32(pre, res.double(), "pair_tree")
        x2, res2, post2, comb2, pre2 = self._tensors(n=2)
        with self.assertRaises(L.Unsupported):
            L.hc_collapse_f32(pre2, res2.double(), "aiter_dpp4")

    # -- the stages.json binding of hc_post / hc_pre --------------------------------------------------------------

    def _module(self, op_params):
        doc = {"stages": [{"id": "hc_attn", "template": {"op": "hc_stream", "op_params": op_params}},
                          {"id": "other"}]}
        g = {"_STAGES": doc, "L": self.L}
        exec("def hc_attn(x, res, post, comb, fn, sc, base, nw):\n"
             "    new = L.hc_post(x, res, post, comb, out_fmt='bf16', round_mode='trunc')\n"
             "    mix = L.hc_post(x, res, post, comb, out_fmt=None)\n"
             "    p, c, row = L.hc_pre(new, fn, sc, base, rms_eps=1e-6, pre_eps=1e-6, sinkhorn_eps=1e-6, post_mult=2.0,"
             " iters=3, norm_weight=nw, norm_eps=1e-6, norm_var='exact', collapse_fmt='bf16', out_fmt='bf16',"
             " round_mode='trunc', mix_stream=mix)\n"
             "    return new, mix, p, c, row\n"
             "def other(x, res, post, comb):\n"
             "    return L.hc_post(x, res, post, comb, out_fmt=None)\n", g)
        return g

    def _weights(self, n, H, seed=9):
        g = torch.Generator().manual_seed(seed)
        m = 2 * n + n * n
        return (0.05 * torch.randn(m, n * H, generator=g), torch.tensor([0.1, 0.08, 0.25]),
                torch.randn(m, generator=g), (1 + 0.1 * torch.randn(H, generator=g)).to(torch.bfloat16))

    def _direct(self, x, res, post, comb, w, porder="", corder=""):
        L = self.L
        new = L.hc_post(x, res, post, comb, out_fmt="bf16", round_mode="trunc", post_order=porder)
        mix = L.hc_post(x, res, post, comb, out_fmt=None, post_order=porder)
        p, c, row = L.hc_pre(new, *w[:3], rms_eps=1e-6, pre_eps=1e-6, sinkhorn_eps=1e-6, post_mult=2.0, iters=3,
                             norm_weight=w[3], norm_eps=1e-6, norm_var="exact", collapse_fmt="bf16", out_fmt="bf16",
                             round_mode="trunc", mix_stream=mix, collapse_order=corder)
        return new, mix, p, c, row

    def _same(self, a, b):
        self.assertEqual(len(a), len(b))
        for u, v in zip(a, b):
            self.assertTrue(torch.equal(u, v))

    def test_absent_is_the_float64_reference_bit_for_bit(self):
        L = self.L
        x, res, post, comb, _ = self._tensors()
        w = self._weights(4, x.shape[-1])
        base = M.op_params(DSV4)
        for op_params in (base, dict(base, post_order="", collapse_order="")):
            g = self._module(op_params)
            got = g["hc_attn"](x, res, post, comb, *w)
            self._same(got, self._direct(x, res, post, comb, w))
            # an absent key is not a read (old Contracts keep their read sets); a stated "" is
            L.reset_template_reads()
            g["hc_attn"](x, res, post, comb, *w)
            self.assertEqual(L.template_reads(), set() if "post_order" not in op_params else
                             {("hc_attn", "post_order"), ("hc_attn", "collapse_order")})
        # outside any stage function (op_model, a helper): the float64 reference, nothing read
        L.reset_template_reads()
        self._same([L.hc_post(x, res, post, comb, out_fmt=None)],
                   [self.L._einsum("...ij,...ih->...jh", L.f64(comb), L.f64(res)) + L.f64(post) * L.f64(x).unsqueeze(-2)])
        self.assertEqual(L.template_reads(), set())

    def test_the_stage_s_values_are_used_and_the_reads_recorded(self):
        L = self.L
        x, res, post, comb, _ = self._tensors()
        w = self._weights(4, x.shape[-1])
        g = self._module(dict(M.op_params(DSV4), post_order="s0_first", collapse_order="aiter_dpp4"))
        L.reset_template_reads()
        got = g["hc_attn"](x, res, post, comb, *w)
        self.assertEqual(L.template_reads(), {("hc_attn", "post_order"), ("hc_attn", "collapse_order")})
        want = self._direct(x, res, post, comb, w, "s0_first", "aiter_dpp4")
        self._same(got, want)
        flt = self._direct(x, res, post, comb, w)
        self.assertFalse(torch.equal(got[1], flt[1]))            # the fp32 order is really applied
        # a non-template stage function binds nothing
        L.reset_template_reads()
        self.assertTrue(torch.equal(g["other"](x, res, post, comb), flt[1]))
        self.assertEqual(L.template_reads(), set())

    def test_a_value_the_reference_does_not_model_raises_unsupported(self):
        L = self.L
        x, res, post, comb, _ = self._tensors()
        w = self._weights(4, x.shape[-1])
        g = self._module(dict(M.op_params(DSV4), post_order="sorted"))
        with self.assertRaises(L.Unsupported) as cm:
            g["hc_attn"](x, res, post, comb, *w)
        self.assertEqual((cm.exception.sid, cm.exception.key), ("hc_attn", "post_order"))


if __name__ == "__main__":
    unittest.main()
