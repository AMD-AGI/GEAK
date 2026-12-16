"""W8: ``@allreduce.order`` -- the fp32 summation order of a TP all-reduce (stages.json ``allreduce.order``; absent =
``exact``, the float64 sum every Contract before W8 has).

- stdlib: the key / values agree across contract_stage, ref_stage_lib and the linear / moe_experts templates; order
  parsing, buckets and their resolution; stage_switch_keys; the templates' derive (absent / exact = today's params and
  parameter block byte for byte; a stated order renders AR_ORDER; refusals); the run-local probe evidence
  (contract_fit.ar_probe_value) with its identity checks; the mk_runtime all-reduce IR (flydsl only, CPU: the default
  order emits the code it emitted before).
- torch (CPU): the reference emulation (each order, per rank) against the probe's simulator semantics; a capture on
  realistic data cannot tell the orders apart; round_to's binding (absent = today's bytes, no read recorded),
  Unsupported for values it cannot model, the per-rank view in check-refs; fit-params without / with probe evidence.
"""

import copy
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(_HERE)
SCRIPTS = os.path.join(LAYER, "scripts")
KNOWLEDGE = os.path.join(LAYER, "knowledge")
RUNTIME = os.path.join(LAYER, "runtime")
sys.path.insert(0, SCRIPTS)
sys.dont_write_bytecode = True

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

try:
    import flydsl  # noqa: F401
    HAVE_FLYDSL = True
except ImportError:
    HAVE_FLYDSL = False

import contract_fit as CF  # noqa: E402
import contract_stage as CS  # noqa: E402
import ref_stage_lib as L  # noqa: E402
import stage_templates as ST  # noqa: E402

AR, ORD = "@allreduce.round", "@allreduce.order"
DIGEST = "sha256:" + "ab" * 32
OTHER = "sha256:" + "cd" * 32


def _load(op, name):
    spec = importlib.util.spec_from_file_location(f"_w8_{op}_{name}", os.path.join(ST.TEMPLATES, op, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def kn_hashes():
    out = {}
    for root, _dirs, files in os.walk(KNOWLEDGE):
        for f in files:
            p = os.path.join(root, f)
            with open(p, "rb") as fh:
                out[os.path.relpath(p, KNOWLEDGE)] = hashlib.sha256(fh.read()).hexdigest()
    return out


def read(path):
    with open(path, "rb") as fh:
        return fh.read()


# ---------------------------------------------------------------------------
# stdlib
# ---------------------------------------------------------------------------

class KeyAndValuesTest(unittest.TestCase):
    def test_constants_agree(self):
        self.assertEqual(CS.AR_ORDER_KEY, ORD)
        self.assertEqual(L.AR_ORDER_KEY, ORD)
        self.assertEqual(L.TemplateParams.AR_ORDER_KEY, ORD)
        self.assertEqual(CS.AR_ORDERS, L.AR_ORDERS)
        self.assertEqual(CS.AR_ORDERS[0], "exact")                 # the default = today's float64 sum
        self.assertEqual(CS.AR_FIELDS, {AR: "round", ORD: "order"})
        for op in ("linear", "moe_experts"):
            P = _load(op, "params")
            self.assertEqual(P.AR_ORDER_KEY, ORD)
            self.assertEqual(P.AR_ORDERS, CS.AR_ORDERS)
            self.assertEqual(P.CANDIDATES[ORD], CS.AR_ORDERS)
            self.assertEqual(P.CANDIDATES[AR], P.AR_ROUNDS)         # the rounding entry is unchanged
            self.assertEqual(CS.template_candidates(op)[ORD], CS.AR_ORDERS)

    def test_only_templates_with_the_rounding_declare_the_order(self):
        for op in ST.available():
            c = CS.template_candidates(op)
            self.assertEqual(ORD in c, AR in c, op)

    def test_parse_and_canon(self):
        for v in L.AR_ORDERS:
            self.assertEqual(L.parse_order(v), v)
        b = {"bytes<=65536": "self_first", "bytes<=155648": "rank_asc", "else": "owner_first"}
        self.assertEqual(L.parse_order(b), ("bytes", [(True, 65536, "self_first"), (True, 155648, "rank_asc")],
                                            "owner_first"))
        self.assertEqual(L.canon_order({"<=8": "rank_asc", "else": "rank_asc"}), "rank_asc")
        self.assertEqual(L.canon_order(b), b)
        for bad in ("fastest", 3, None, {}, {"bytes<=8": "rank_asc"}, {"else": "rank_asc"},
                    {"bytes<=8": "x", "else": "rank_asc"}, {"bytes<=8": "rank_asc", "numel<=9": "self_first",
                                                            "else": "rank_asc"},
                    {"bytes<=16": "rank_asc", "bytes<=8": "self_first", "else": "rank_asc"},
                    {"bytes<=8": "rank_asc", "bytes<=8 ": "self_first", "else": "rank_asc"},
                    {"rows>8": "rank_asc", "else": "self_first"}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    L.parse_order(bad)

    def test_resolve_by_bytes_numel_rows(self):
        w4 = {"<=8": "self_first", "<=19": "rank_asc", "else": "owner_first"}     # the W4.2 H=4096 table (rows)
        for rows, want in ((1, "self_first"), (8, "self_first"), (9, "rank_asc"), (19, "rank_asc"),
                           (20, "owner_first"), (128, "owner_first")):
            self.assertEqual(L.resolve_order(w4, (rows, 4096)), want, rows)
        by = {"bytes<65536": "self_first", "bytes<=155648": "rank_asc", "else": "owner_first"}
        self.assertEqual(L.resolve_order(by, (7, 4096)), "self_first")           # 57344 B
        self.assertEqual(L.resolve_order(by, (8, 4096)), "rank_asc")             # 65536 B: not < 65536
        self.assertEqual(L.resolve_order(by, (19, 4096)), "rank_asc")
        self.assertEqual(L.resolve_order(by, (20, 4096)), "owner_first")
        self.assertEqual(L.resolve_order({"numel<=4096": "self_first", "else": "rank_asc"}, (1, 4096)),
                         "self_first")
        self.assertEqual(L.resolve_order("rank_asc", (3, 5)), "rank_asc")

    def test_template_resolution_is_the_reference_one(self):
        P = _load("linear", "params")
        cases = ["rank_asc", "exact", {"<=8": "self_first", "<=19": "rank_asc", "else": "owner_first"},
                 {"bytes<65536": "self_first", "else": "rank_asc"}, {"numel<=8192": "owner_first", "else": "rank_asc"}]
        for v in cases:
            for rows in (1, 2, 8, 9, 20):
                nbytes = rows * 4096 * 2
                self.assertEqual(P.ar_order_of(v, nbytes, nbytes // 2, rows), L.resolve_order(v, (rows, 4096)),
                                 (v, rows))
        for bad in ("x", {"else": "rank_asc"}, {"<=8": "rank_asc"}, {"<=9": "rank_asc", "<=8": "self_first",
                                                                      "else": "rank_asc"}):
            with self.assertRaises(ValueError):
                P.ar_order_of(bad, 8192, 4096, 1)


class SwitchKeysTest(unittest.TestCase):
    def test_order_applies_only_when_stated(self):
        cands = {"tile": (16, 32), AR: ("rne", "trunc"), ORD: CS.AR_ORDERS}
        st = {"template": {"op_params": {"tile": 32}}, "allreduce": {"round": "trunc"}}
        self.assertEqual(CS.stage_switch_keys(st, cands), ["tile", AR])         # every Contract before W8
        st["allreduce"]["order"] = "rank_asc"
        self.assertEqual(CS.stage_switch_keys(st, cands), ["tile", AR, ORD])
        self.assertEqual(CS.stage_switch_keys({"template": {}, "allreduce": {"order": "rank_asc"}}, cands), [])

    def test_field_values(self):
        self.assertEqual(CS.ar_field_value({"allreduce": {"round": "rne"}}, ORD), "exact")
        self.assertEqual(CS.ar_field_value({"allreduce": {"round": "rne", "order": "rank_asc"}}, ORD), "rank_asc")
        self.assertIsNone(CS.ar_field_value({}, ORD))
        self.assertEqual(CF._get({"allreduce": {"round": "rne"}}, ORD), "exact")
        st = {"allreduce": {"round": "rne"}}
        CF._set(st, ORD, "rank_asc")
        self.assertEqual(st, {"allreduce": {"round": "rne", "order": "rank_asc"}})

    def test_fit_summary_consistency(self):
        root = tempfile.mkdtemp()
        try:
            CS._write_json(os.path.join(root, "stages.json"), {"stages": [
                {"id": "a", "tp": 4, "allreduce": {"round": "rne", "order": "rank_asc"}},
                {"id": "b", "tp": 4, "allreduce": {"round": "rne"}}]})
            CS._write_json(os.path.join(root, CS.FIT_FILE), {"stages": {
                "a": {"status": "changed", "selected": {ORD: "rank_asc"}},
                "b": {"status": "confirmed", "selected": {AR: "rne", ORD: "exact"}}}})
            self.assertTrue(CS.fit_summary(root)["consistent"])
            CS._write_json(os.path.join(root, CS.FIT_FILE), {"stages": {
                "b": {"status": "changed", "selected": {ORD: "rank_asc"}}}})
            s = CS.fit_summary(root)
            self.assertFalse(s["consistent"])
            self.assertIn("'exact'", s["warnings"][0])
        finally:
            shutil.rmtree(root)


class TemplateDeriveTest(unittest.TestCase):
    SHAPES = {"linear": ("fp8blk_ar_tp4_rne_colscale_k1024_n2560", "bf16_ar_tp2_trunc_exactgrid_k1536_n2048_w2"),
              "moe_experts": ("mxfp4_concat_clamp10_addend_ar_tp4_trunc_e256_k6_h4096_i512",
                              "mxfp4_concat_clamp7_addend_ar_tp2_trunc_padded_e32_k4_h1536_i384_w3")}

    def derive(self, P, M, name, order=None, tp=None):
        spec = copy.deepcopy(M.op_spec(name))
        if order is not None:
            spec["allreduce"]["order"] = order
        if tp is not None:
            spec["tp"] = tp
        return P.derive(spec, M.op_params(name), gfx="gfx942")

    def test_absent_and_exact_are_todays_params_and_block(self):
        for op, names in self.SHAPES.items():
            P, M = _load(op, "params"), _load(op, "op_model")
            src = P.template_source()
            for name in names:
                with self.subTest(op=op, shape=name):
                    r0 = self.derive(P, M, name)
                    self.assertTrue(r0["ok"], r0["reasons"])
                    self.assertNotIn("AR_ORDER", r0["params"])
                    r1 = self.derive(P, M, name, order="exact")
                    self.assertEqual(r1, r0)
                    self.assertEqual(P.fill(src, r1["params"]), P.fill(src, r0["params"]))

    def test_a_stated_order_renders_ar_order(self):
        for op, names in self.SHAPES.items():
            P, M = _load(op, "params"), _load(op, "op_model")
            for name in names:
                r0 = self.derive(P, M, name)
                for order in ("rank_asc", "self_first", "owner_first"):
                    with self.subTest(op=op, shape=name, order=order):
                        r = self.derive(P, M, name, order=order)
                        self.assertTrue(r["ok"], r["reasons"])
                        self.assertEqual(r["params"]["AR_ORDER"], order)
                        self.assertEqual({k: v for k, v in r["params"].items() if k != "AR_ORDER"}, r0["params"])
                        head, end = P.render(r0["params"]).rsplit("\n", 1)
                        line = f"AR_ORDER = {order!r}".ljust(32) + f"# {P.NOTES['AR_ORDER']}"
                        self.assertEqual(P.render(r["params"]), f"{head}\n{line}\n{end}")

    def test_a_bucket_resolves_per_build_width(self):
        P, M = _load("linear", "params"), _load("linear", "op_model")
        name = "bf16_ar_tp2_trunc_exactgrid_k1536_n2048_w2"       # WIDTH 2, N 2048: 8192 B
        r = self.derive(P, M, name, order={"bytes<=4096": "self_first", "bytes<=8192": "rank_asc",
                                           "else": "owner_first"})
        self.assertEqual(r["params"]["AR_ORDER"], "rank_asc")
        r = self.derive(P, M, name, order={"<=1": "self_first", "else": "owner_first"})      # rows 2
        self.assertEqual(r["params"]["AR_ORDER"], "owner_first")
        r = self.derive(P, M, name, order={"<=2": "exact", "else": "owner_first"})
        self.assertNotIn("AR_ORDER", r["params"])

    def test_refusals(self):
        for op, names in self.SHAPES.items():
            P, M = _load(op, "params"), _load(op, "op_model")
            name = names[0]
            for bad in ("fastest", {"<=8": "rank_asc"}, {"bytes<=8": "rank_asc", "numel<=9": "rank_asc",
                                                          "else": "rank_asc"}):
                with self.subTest(op=op, bad=bad):
                    r = self.derive(P, M, name, order=bad)
                    self.assertFalse(r["ok"])
                    self.assertTrue(any("allreduce.order" in x for x in r["reasons"]), r["reasons"])
            r = self.derive(P, M, name, order="rank_asc", tp=1)
            self.assertTrue(any("no all-reduce" in x for x in r["reasons"]), r["reasons"])

    def test_launcher_passes_the_order_only_when_stated(self):
        for op in ("linear", "moe_experts"):
            src = open(os.path.join(ST.TEMPLATES, op, "mk_stage.py")).read()
            self.assertIn('AR_ORDER = getattr(_stage_module, "AR_ORDER", "rank_asc")', src)
            self.assertIn('**({"order": AR_ORDER} if AR_ORDER != "rank_asc" else {})', src)
            stage = "stage_" + op
            self.assertIn(f"import {stage} as _stage_module", src)     # renamed with the stage by write_kernel_src


def probe_doc(digest=DIGEST, aiter="0.1.29.post1", mode="vllm", world=4, H=4096, orders=None, rounding="rne",
              env=None, verdicts=None, arch="gfx942"):
    rows = (1, 2, 4, 7, 8, 9, 16, 19, 20, 32, 64, 128)
    orders = orders or {r: "rank_asc" for r in rows}
    per = {}
    for r in rows:
        per[str(r)] = {"bytes": r * H * 2, "decision": {"order": orders[r], "rounding": rounding,
                                                         "verdict": (verdicts or {}).get(r, "confirmed")}}
    e = {"IMAGE_DIGEST": digest, "GPU_ARCHS": arch}
    e.update(env if env is not None else {"VLLM_ROCM_USE_AITER": "1", "VLLM_ROCM_USE_AITER_CUSTOM_AR": "1",
                                           "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION": "NONE"})
    return {"schema": CF.AR_PROBE_SCHEMA, "mode": mode, "world": world, "H": H, "env": e,
            "image": {"pkg:amd-aiter": aiter}, "devices": [{"gcnArchName": f"{arch}:sramecc+:xnack-"}],
            "errors": [], "per_rows": per}


OLD_ORDERS = {r: ("self_first" if r <= 8 else "rank_asc" if r <= 19 else "owner_first")
              for r in (1, 2, 4, 7, 8, 9, 16, 19, 20, 32, 64, 128)}
META = {"gfx": "gfx942", "regime": {"env": {"VLLM_ROCM_USE_AITER": "1"}},
        "framework": {"name": "vllm", "image_digest": DIGEST, "packages": {"aiter": {"version": "0.1.29.post1"}}}}
FW = {"name": "vllm", "image_digest": DIGEST}
STAGE = {"id": "attn", "tp": 4, "allreduce": {"round": "rne"}, "outputs": [{"name": "attn_out", "shape": "[w,4096]",
                                                                            "dtype": "bf16"}]}


class ProbeEvidenceTest(unittest.TestCase):
    def value(self, *docs, st=STAGE, meta=META, widths=(1,)):
        probes = [{"path": f"/p{i}.json", "sha256": "x", "doc": d} for i, d in enumerate(docs)]
        return CF.ar_probe_value(probes, st, meta, FW, list(widths))

    def test_same_image_gives_its_order(self):
        r = self.value(probe_doc())
        self.assertEqual((r["value"], r["rounding"]), ("rank_asc", "rne"), r)
        self.assertEqual(r["applicable_probes"], ["/p0.json"])
        self.assertEqual(r["sizes"][0]["bytes"], 8192)

    def test_the_old_image_table_by_size(self):
        old = probe_doc(orders=OLD_ORDERS, rounding="trunc")
        self.assertEqual(self.value(old)["value"], "self_first")                   # 1 row at H 4096
        self.assertEqual(self.value(old, widths=(16,))["value"], "rank_asc")
        r = self.value(old, widths=(1, 16, 32))
        self.assertEqual(r["value"], {"bytes<=8192": "self_first", "bytes<=131072": "rank_asc",
                                      "else": "owner_first"}, r)
        self.assertEqual(L.resolve_order(r["value"], (16, 4096)), "rank_asc")
        # 7168 columns: 14336 B lies between rows 1 (8192 B) and 2 (16384 B), both self_first
        st = dict(STAGE, outputs=[{"shape": "[w,7168]", "dtype": "bf16"}])
        self.assertEqual(self.value(old, st=st)["value"], "self_first")
        # 5 rows of 7168 = 71680 B: between rows 8 (65536 B, self_first) and 9 (73728 B, rank_asc): no decision
        r = self.value(old, st=st, widths=(5,))
        self.assertIsNone(r["value"])
        self.assertIn("inconclusive_between_samples", r["why"])

    def test_identity_checks(self):
        cases = {
            "digest": probe_doc(digest=OTHER),
            "aiter": probe_doc(aiter="0.1.26"),
            "no aiter": probe_doc(aiter=None),
            "world": probe_doc(world=8),
            "arch": probe_doc(arch="gfx950"),
            "env": probe_doc(env={"VLLM_ROCM_USE_AITER": "1", "AITER_CUSTOM_AR_DISABLE_LAMPORT": "1"}),
            "mode aiter only": probe_doc(mode="aiter"),
            "mode sglang": probe_doc(mode="sglang"),
        }
        for why, doc in cases.items():
            with self.subTest(why=why):
                r = self.value(doc)
                self.assertIsNone(r["value"], r)
                if why == "mode aiter only":                 # a corroboration file alone never decides
                    self.assertEqual(r["probes"][0]["role"], "corroboration")
                else:
                    self.assertTrue(r["probes"][0]["problems"], r)
        r = self.value(probe_doc(verdicts={1: "ambiguous"}))
        self.assertIsNone(r["value"])
        self.assertIn("verdict", r["why"])
        r = self.value(probe_doc(), st=dict(STAGE, outputs=[{"shape": "[w,4096]", "dtype": "fp32"}]))
        self.assertIsNone(r["value"])
        r = self.value(probe_doc(), widths=(256,))                                  # beyond the sampled sizes
        self.assertIsNone(r["value"])
        self.assertIn("outside", r["why"])

    def test_env_defaults_and_corroboration(self):
        # a var at its default on one side and unset on the other agrees; the task records only some vars
        self.assertEqual(CF._env_mismatch({"VLLM_ROCM_USE_AITER_CUSTOM_AR": "1"}, {}), [])
        self.assertTrue(CF._env_mismatch({"AITER_FLY_AR": "1"}, {}))
        self.assertTrue(CF._env_mismatch({"AITER_CUSTOM_AR_MAX_SIZE": "1"}, {}))   # no known default
        r = self.value(probe_doc(), probe_doc(mode="aiter", env={}))
        self.assertEqual(r["value"], "rank_asc")
        r = self.value(probe_doc(), probe_doc(mode="aiter", env={}, orders=OLD_ORDERS))
        self.assertIsNone(r["value"])
        self.assertIn("disagree", r["why"])

    def test_load(self):
        root = tempfile.mkdtemp()
        try:
            good, bad = os.path.join(root, "g.json"), os.path.join(root, "b.json")
            CS._write_json(good, probe_doc())
            CS._write_json(bad, {"schema": "x"})
            got = CF.load_ar_probe(f"{good},{bad},{os.path.join(root, 'none.json')}")
            self.assertIn("doc", got[0])
            self.assertEqual(got[0]["sha256"], hashlib.sha256(read(good)).hexdigest())
            self.assertIn("not a", got[1]["error"])
            self.assertIn("FileNotFoundError", got[2]["error"])
        finally:
            shutil.rmtree(root)


@unittest.skipUnless(HAVE_FLYDSL, "flydsl")
class DeviceIrTest(unittest.TestCase):
    """mk_runtime allreduce_sum, emitted on the CPU into a plain module: the default order emits exactly what an
    explicit rank_asc emits (the pre-W8 code path), the other orders emit a rank / owner selection."""

    def emit(self, order=None, n_elems=4096, n_ranks=4):
        if RUNTIME not in sys.path:
            sys.path.insert(0, RUNTIME)
        from mk_runtime import device as d
        from flydsl._mlir import ir
        from flydsl._mlir.dialects import func
        with ir.Context() as ctx, ir.Location.unknown():
            ctx.allow_unregistered_dialects = True
            m = ir.Module.create()
            i64, i32 = ir.IntegerType.get_signless(64), ir.IntegerType.get_signless(32)
            with ir.InsertionPoint(m.body):
                f = func.FuncOp("f", ir.FunctionType.get([i64, i64, i64, i64, i64, i32, i32, i32, i64], []))
                b = f.add_entry_block()
                with ir.InsertionPoint(b):
                    a = b.arguments
                    kw = dict(region=a[0], regions_dev=a[1], partials_dev=a[2], out=a[3], n_elems=n_elems,
                              dtype="bf16", seq=a[4], n_ranks=n_ranks, rank=a[5], tid=a[6], bid=a[7], threads=256,
                              n_blocks=4, grid_phase=0, grid_per_launch=1, xrank_index=0, xrank_per_launch=1,
                              deadline=a[8], site=20, rounding="rne")
                    if order is not None:
                        kw["order"] = order
                    d.allreduce_sum(**kw)
                    func.ReturnOp([])
            return str(m)

    def test_default_is_rank_asc_and_the_others_differ(self):
        base = self.emit()
        self.assertEqual(self.emit("rank_asc"), base)
        self.assertNotIn("arith.select", base)
        sf, of = self.emit("self_first"), self.emit("owner_first")
        self.assertIn("arith.remui", sf)
        self.assertIn("arith.select", sf)
        self.assertIn("arith.minui", of)
        self.assertNotIn("arith.minui", self.emit("owner_first", n_elems=8))      # part 0: the last rank owns all
        with self.assertRaises(ValueError):
            self.emit("fastest")
        with self.assertRaises(ValueError):
            self.emit("owner_first", n_elems=5003)


# ---------------------------------------------------------------------------
# torch
# ---------------------------------------------------------------------------

def _sim(parts, order, rank):
    """The probe's simulate_acc (w4/probe_ar_round.py): fp32, one add per step, owner slices of 8-element packs."""
    world = len(parts)
    flat = torch.stack([p.to(torch.float32).reshape(-1) for p in parts])

    def seq(ranks, sl=slice(None)):
        acc = flat[ranks[0], sl].clone()
        for k in ranks[1:]:
            acc = acc + flat[k, sl]
        return acc
    if order == "rank_asc":
        return seq(list(range(world)))
    if order == "self_first":
        return seq([(rank + i) % world for i in range(world)])
    n = flat.shape[1]
    part = (n // 8) // world
    out = torch.empty(n, dtype=torch.float32)
    for o in range(world):
        lo, hi = o * part * 8, (n if o == world - 1 else (o + 1) * part * 8)
        out[lo:hi] = seq([(o + i) % world for i in range(world)], slice(lo, hi))
    return out


def crafted_parts(world=4, rows=4, cols=64, seed=0):
    """bf16 partials, a third of the elements the probe's P_order pattern (2^24, 1, -2^24, 1) rotated by rank and
    element, the rest random."""
    g = torch.Generator().manual_seed(seed)
    pat = torch.tensor([2.0 ** 24, 1.0, -(2.0 ** 24), 1.0], dtype=torch.float64)
    e = torch.arange(rows * cols).reshape(rows, cols)
    out = []
    for r in range(world):
        x = torch.randn(rows, cols, generator=g, dtype=torch.float64)
        x = torch.where(e % 3 == 0, pat[(r + e) % 4], x)
        out.append(x.to(torch.bfloat16).to(torch.float64))
    return out


DOC = {"stages": [{"id": "attn", "tp": 4, "allreduce": {"round": "rne"}}, {"id": "norm", "tp": 1}]}


def stage_fns(doc):
    g = {"_STAGES": doc, "L": L}
    exec("def attn(parts, lit='rne'):\n    return L.round_to(L.allreduce(parts), 'bf16', lit)\n"
         "def attn_partial_fmt(parts):\n    return L.allreduce(parts, partial_fmt='bf16')\n", g)
    return g


@unittest.skipUnless(HAVE_TORCH, "torch")
class EmulationTest(unittest.TestCase):
    def test_each_order_per_rank_is_the_probe_simulator(self):
        parts = crafted_parts()
        for order in ("rank_asc", "self_first", "owner_first"):
            for rank in range(4):
                got = L.allreduce_seq(parts, order, rank)
                want = _sim(parts, order, rank).reshape(parts[0].shape).to(torch.float64)
                self.assertTrue(torch.equal(got, want), (order, rank))
        ra = L.allreduce_seq(parts, "rank_asc")
        self.assertFalse(torch.equal(ra, L.allreduce_seq(parts, "self_first", 1)))
        self.assertFalse(torch.equal(ra, L.allreduce_seq(parts, "owner_first")))
        self.assertFalse(torch.equal(L.allreduce_seq(parts, "self_first", 0), L.allreduce_seq(parts, "self_first", 2)))
        self.assertTrue(torch.equal(L.allreduce_seq(parts, "owner_first", 0), L.allreduce_seq(parts, "owner_first", 3)))
        # fewer packs than ranks: the last rank owns everything (the probe's owner_slices)
        small = [p.reshape(-1)[:8] for p in parts]
        self.assertTrue(torch.equal(L.allreduce_seq(small, "owner_first"),
                                    _sim(small, "owner_first", 0).to(torch.float64)))

    def test_realistic_partials_cannot_tell_the_orders_apart(self):
        g = torch.Generator().manual_seed(3)
        parts = [torch.randn(8, 4096, generator=g, dtype=torch.float64).to(torch.bfloat16).to(torch.float64)
                 for _ in range(4)]
        exact = L._round_mode(sum(parts), "bf16", "rne")
        for order in ("rank_asc", "self_first", "owner_first"):
            for rank in range(4):
                for rnd in ("rne", "trunc"):
                    self.assertTrue(torch.equal(L._round_mode(L.allreduce_seq(parts, order, rank), "bf16", rnd),
                                                L._round_mode(sum(parts), "bf16", rnd)), (order, rank, rnd))
        self.assertTrue(torch.equal(L._round_mode(L.allreduce_seq(parts, "rank_asc"), "bf16", "rne"), exact))


@unittest.skipUnless(HAVE_TORCH, "torch")
class BindingTest(unittest.TestCase):
    def setUp(self):
        L.reset_template_reads()
        L.reset_ar_notes()

    def test_absent_order_is_todays_bytes_and_reads(self):
        parts = crafted_parts()
        g = stage_fns(DOC)
        y = g["attn"](parts)
        self.assertTrue(torch.equal(y, L._round_mode(sum(parts), "bf16", "rne")))
        self.assertEqual(L.template_reads(), {("attn", AR)})                 # no order read
        self.assertIsNone(getattr(L.allreduce(parts), L.AR_PARTS, None))
        self.assertIsNone(getattr(g["attn_partial_fmt"](parts), L.AR_PARTS, None))
        self.assertIsNone(getattr(y, L.AR_RANKED, None))
        self.assertIs(L.ar_rank_view(y, 2), y)
        doc = copy.deepcopy(DOC)
        doc["stages"][0]["allreduce"]["order"] = "exact"                       # stated exact: the same bytes
        y2 = stage_fns(doc)["attn"](parts)
        self.assertTrue(torch.equal(y2, y))
        self.assertIn(("attn", ORD), L.template_reads())

    def test_rank_asc_and_owner_first(self):
        parts = crafted_parts()
        for order in ("rank_asc", "owner_first"):
            doc = copy.deepcopy(DOC)
            doc["stages"][0]["allreduce"]["order"] = order
            g = stage_fns(doc)
            for rnd in ("rne", "trunc"):
                doc["stages"][0]["allreduce"]["round"] = rnd
                y = g["attn"](parts, rnd)
                acc = L.allreduce_seq(parts, order)
                self.assertTrue(torch.equal(y, L._round_mode(acc, "bf16", rnd)), (order, rnd))
                self.assertFalse(torch.equal(y, L._round_mode(sum(parts), "bf16", rnd)), (order, rnd))
                sid, tap = getattr(y, L.AR_TAP)
                self.assertEqual(sid, "attn")
                self.assertTrue(torch.equal(tap, acc))
                self.assertIsNotNone(getattr(tap, L.AR_SCALE, None))
                self.assertIsNone(getattr(y, L.AR_RANKED, None))
        self.assertIn(("attn", ORD), L.template_reads())

    def test_self_first_per_rank(self):
        parts = crafted_parts()
        doc = copy.deepcopy(DOC)
        doc["stages"][0]["allreduce"]["order"] = "self_first"
        y = stage_fns(doc)["attn"](parts)
        ranked = getattr(y, L.AR_RANKED)
        self.assertEqual(sorted(ranked), [0, 1, 2, 3])
        for r in range(4):
            want = L._round_mode(L.allreduce_seq(parts, "self_first", r), "bf16", "rne")
            self.assertTrue(torch.equal(L.ar_rank_view(y, r), want), r)
            self.assertEqual(getattr(ranked[r], L.AR_TAP)[0], "attn")
        self.assertIs(L.ar_rank_view(y, 0), y)
        self.assertFalse(torch.equal(L.ar_rank_view(y, 1), y))

    def test_a_bucket_resolves_on_the_tensor(self):
        parts = crafted_parts(rows=4, cols=64)            # 256 elements, 512 B
        for bucket, want in (({"bytes<=512": "owner_first", "else": "rank_asc"}, "owner_first"),
                             ({"bytes<512": "owner_first", "else": "self_first"}, "self_first"),
                             ({"<=4": "exact", "else": "rank_asc"}, None)):
            doc = copy.deepcopy(DOC)
            doc["stages"][0]["allreduce"]["order"] = bucket
            y = stage_fns(doc)["attn"](parts)
            acc = sum(parts) if want is None else L.allreduce_seq(parts, want)
            self.assertTrue(torch.equal(y, L._round_mode(acc, "bf16", "rne")), bucket)

    def test_values_it_cannot_model_are_unsupported(self):
        parts = crafted_parts()
        g64 = torch.Generator().manual_seed(1)
        f64_parts = [torch.randn(4, 64, generator=g64, dtype=torch.float64) for _ in range(4)]
        cases = [("fastest", parts), ({"<=8": "rank_asc"}, parts),                     # unknown / malformed
                 ("rank_asc", parts[:3]),                                               # not the stage's tp ranks
                 ("rank_asc", f64_parts),                                               # not fp32 partials
                 ("owner_first", [p.reshape(-1)[:20] for p in parts])]                  # not whole packs
        for value, ps in cases:
            with self.subTest(value=value, n=len(ps)):
                doc = copy.deepcopy(DOC)
                doc["stages"][0]["allreduce"]["order"] = value
                with self.assertRaises(L.Unsupported) as cm:
                    stage_fns(doc)["attn"](ps)
                self.assertEqual((cm.exception.sid, cm.exception.key), ("attn", ORD))
        # the float64 partials with partial_fmt: rounded first, so modelled
        doc = copy.deepcopy(DOC)
        doc["stages"][0]["allreduce"]["order"] = "rank_asc"
        g = {"_STAGES": doc, "L": L}
        exec("def attn(parts):\n    return L.round_to(L.allreduce(parts, partial_fmt='bf16'), 'bf16', 'rne')\n", g)
        y = g["attn"](f64_parts)
        q = [L._round_fmt(p, "bf16") for p in f64_parts]
        self.assertTrue(torch.equal(y, L._round_mode(L.allreduce_seq(q, "rank_asc"), "bf16", "rne")))


# ---- a synthetic TP4 task (CPU) --------------------------------------------------------------------------------

H, T, TP, STEPS = 64, 8, 4, 2

REFS = '''
import json
import os
import ref_stage_lib as L

_STAGES = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stages.json")))


def proj(X, W):
    parts = [L.round_to(L.linear(X[q], W(q)), "bf16") for q in sorted(X)]
    return L.round_to(L.allreduce(parts), "bf16", {literal!r})


def _ref(S, i, X):
    return proj(X, lambda q: S.w(q, "proj.weight"))


def _proj(S, i):
    X = {{r: S.boundary(r, i, "proj")["args"][0] for r in S.ranks}}
    y = _ref(S, i, X)
    for r in S.ranks:
        yield r, "out", y, S.boundary(r, i, "proj")["out"]


def _layer(S, i):
    X = {{r: S.step(r, i)["args"][0] for r in S.ranks}}
    y = _ref(S, i, X)
    for r in S.ranks:
        yield r, "out", L.ar_rank_view(y, r), S.step(r, i)["out"]


CHECKS = {{"proj": {{"stages": ["proj"], "run": _proj}}}}
LAYER = _layer

STAGE_IO = {{
    "proj": {{"inputs": lambda S, i, r: {{"x": S.boundary(r, i, "proj")["args"][0]}},
             "ref": lambda S, i, X, r: _ref(S, i, {{q: X[q]["x"] for q in X}}),
             "native": lambda layer, x: layer.proj(x)}},
}}
'''


def make_task(root, capture_order="rank_asc", capture_round="rne", current="rne", order=None, crafted=False,
              tol=0.02, seed=0):
    """(task, contract): ``proj`` (tp 4, no template) captured per rank as the fp32 ``capture_order`` sum of the
    ranks' bf16 partials, rounded ``capture_round``; ``crafted``: inputs that make the orders differ."""
    task = os.path.join(root, "layers", "t_task")
    contract = os.path.join(root, "contracts", "k")
    os.makedirs(contract)
    g = torch.Generator().manual_seed(seed)
    pw = [(torch.randn(H, H, generator=g) / 8).to(torch.bfloat16) for _ in range(TP)]
    steps = [[] for _ in range(TP)]
    for _i in range(STEPS):
        x = torch.randn(T, H, generator=g).to(torch.bfloat16)
        parts = [L._round_fmt(x.double() @ w.double().t(), "bf16") for w in pw]
        if crafted:
            e = torch.arange(T * H).reshape(T, H)
            pat = torch.tensor([2.0 ** 24, 1.0, -(2.0 ** 24), 1.0], dtype=torch.float64)
            parts = [torch.where(e % 3 == 0, pat[(r + e) % 4], p) for r, p in enumerate(parts)]
        for r in range(TP):
            acc = L.allreduce_seq(parts, capture_order, r)
            out = L._round_mode(acc, "bf16", capture_round).to(torch.bfloat16)
            steps[r].append({"args": [x.clone()], "kwargs": {}, "out": out.clone(), "extra": {},
                             "boundaries": {"proj": [{"args": [x.clone()], "kwargs": {}, "out": out.clone()}]}})
    for d in ("reference_io", "layer_weights"):
        os.makedirs(os.path.join(task, d))
    for r in range(TP):
        torch.save({"layer": "m:L", "boundaries": ["proj"], "steps": steps[r]},
                   os.path.join(task, "reference_io", f"rank{r}.pt"))
        torch.save({"params": {"proj.weight": pw[r]}, "buffers": {}, "attrs": {}, "deep": {}},
                   os.path.join(task, "layer_weights", f"rank{r}.pt"))
    CS._write_json(os.path.join(task, "meta.json"), {
        "tp": TP, "tol": tol, "gfx": "gfx942", "regime": {"env": {"VLLM_ROCM_USE_AITER": "1"}},
        "framework": {"name": "vllm", "version": "9.9.9", "src_commit": "abcdef1234567", "image_digest": DIGEST,
                      "packages": {"aiter": {"version": "0.1.29.post1"}}},
        "numerics": {"baseline_noise": {"max_rel_err": 0.0}}})
    ar = {"round": current}
    if order is not None:
        ar["order"] = order
    doc = {"numerics": {"layer_derived": max(0.05, 2 * tol)},
           "stages": [{"id": "proj", "tp": TP, "allreduce": ar, "numerics": {"out": {"tol": tol}},
                       "inputs": [{"name": "x"}], "outputs": [{"name": "out", "shape": f"[w,{H}]", "dtype": "bf16"}],
                       "note": "row-parallel projection"}]}
    CS._write_json(os.path.join(contract, "stages.json"), doc)
    CS._write_json(os.path.join(contract, CS.DRAFT_STAGES), doc)
    CS._write_json(os.path.join(contract, "draft_report.json"),
                   {"backends": {"ar": "aiter_custom", "ar_round": "trunc", "ar_round_source": "backend_table_derived"}})
    refs = REFS.format(literal=current)
    if crafted:
        refs = refs.replace('parts = [L.round_to(L.linear(X[q], W(q)), "bf16") for q in sorted(X)]',
                            'parts = _crafted([L.round_to(L.linear(X[q], W(q)), "bf16") for q in sorted(X)])')
        refs += '''

def _crafted(parts):
    import torch
    e = torch.arange(parts[0].numel()).reshape(parts[0].shape)
    pat = torch.tensor([2.0 ** 24, 1.0, -(2.0 ** 24), 1.0], dtype=torch.float64)
    return [torch.where(e % 3 == 0, pat[(r + e) % 4], p) for r, p in enumerate(parts)]
'''
    with open(os.path.join(contract, "ref_stages.py"), "w") as fh:
        fh.write(refs)
    with open(os.path.join(contract, CS.DRAFT_REF), "w") as fh:
        fh.write(refs)
    return task, contract


def write_probe(root, **kw):
    path = os.path.join(root, "probe_" + hashlib.sha256(json.dumps(kw, sort_keys=True).encode()).hexdigest()[:8]
                        + ".json")
    CS._write_json(path, probe_doc(world=TP, H=H, **kw))
    return path


def set_order(contract, order):
    p = os.path.join(contract, "stages.json")
    doc = json.loads(read(p))
    if order is None:
        doc["stages"][0]["allreduce"].pop("order", None)
    else:
        doc["stages"][0]["allreduce"]["order"] = order
    CS._write_json(p, doc)


@unittest.skipUnless(HAVE_TORCH, "torch")
class CheckRefsPerRankTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_self_first_matches_every_rank_bit_for_bit(self):
        task, c = make_task(self.root, capture_order="self_first", crafted=True, tol=1e9)
        r = CS.cmd_check_refs(task, c, write=False)              # exact (absent): the crafted elements differ
        self.assertGreater(r["checks"]["proj"]["max_err"], 0.0, r["checks"]["proj"])
        for order, exact in (("self_first", True), ("rank_asc", False), ("owner_first", False)):
            set_order(c, order)
            r = CS.cmd_check_refs(task, c, write=False)
            self.assertTrue(r["checks"]["proj"]["ok"], (order, r["checks"]["proj"]))
            self.assertEqual(r["checks"]["proj"]["max_err"] == 0.0, exact, (order, r["checks"]["proj"]))
            self.assertEqual(r["checks"]["proj"]["cases"], TP * STEPS)

    def test_realistic_capture_same_numbers_for_every_order(self):
        task, c = make_task(self.root)
        base = CS.cmd_check_refs(task, c, write=False)
        self.assertTrue(base["ok"], base["problems"])
        for order in CS.AR_ORDERS:
            set_order(c, order)
            r = CS.cmd_check_refs(task, c, write=False)
            self.assertEqual({k: r["checks"]["proj"][k] for k in ("ok", "cases", "max_err", "worst")},
                             {k: base["checks"]["proj"][k] for k in ("ok", "cases", "max_err", "worst")}, order)


@unittest.skipUnless(HAVE_TORCH, "torch")
class FitOrderTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.quiet = lambda m: None

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_without_probe_nothing_about_the_order(self):
        task, c = make_task(self.root)
        sj = read(os.path.join(c, "stages.json"))
        f = CF.fit_params(task, c, log=self.quiet, mode="all")
        rec = f["stages"]["proj"]
        self.assertEqual(rec["candidate_keys"], [AR])
        self.assertNotIn("ar_order_evidence", rec)
        self.assertNotIn(ORD, json.dumps(f))
        self.assertNotIn("ar_probe", f)
        self.assertEqual(read(os.path.join(c, "stages.json")), sj)

    def test_probe_of_this_image_decides_rank_asc(self):
        task, c = make_task(self.root)
        probe = write_probe(self.root)
        kn = kn_hashes()
        self.assertTrue(CS.cmd_check_refs(task, c)["ok"])        # every check passes: only the probe triggers
        f = CF.fit_params(task, c, log=self.quiet, ar_probe=[probe])
        rec = f["stages"]["proj"]
        self.assertEqual(rec["status"], "changed", rec)
        self.assertEqual(rec["changed"], {ORD: {"from": "exact", "to": "rank_asc"}})
        self.assertEqual(rec["only_keys"], [ORD])
        self.assertIn("ar_probe evidence", rec["fitted_why"])
        self.assertTrue(rec["ar_order_evidence"]["used"], rec["ar_order_evidence"])
        self.assertEqual(f["verdict"], "PASS")
        self.assertTrue(f["written"])
        st = json.loads(read(os.path.join(c, "stages.json")))["stages"][0]
        self.assertEqual(st["allreduce"]["order"], "rank_asc")
        self.assertEqual(st["allreduce"]["round"], "rne")
        self.assertEqual(st["allreduce"]["fit"]["fields"], {ORD: {"from": "exact", "to": "rank_asc"}})
        self.assertTrue(CS.fit_summary(c)["consistent"])
        self.assertEqual(f["ar_probe"][0]["path"], os.path.abspath(probe))
        d = json.loads(read(os.path.join(c, CS.DELTA_FILE)))["deltas"]
        self.assertEqual([(x["field"], x["fitted_value"], x["table"]) for x in d],
                         [(ORD, "rank_asc", "vllm/tp_all_reduce")])
        self.assertEqual(kn_hashes(), kn)
        # a second run: the order is the probe's, nothing to do
        f2 = CF.fit_params(task, c, log=self.quiet, ar_probe=[probe])
        self.assertEqual(f2["stages"]["proj"]["status"], "skipped_refs_pass")

    def test_probe_not_applicable_changes_nothing(self):
        for why, kw in (("digest", {"digest": OTHER}), ("aiter", {"aiter": "0.1.26"}),
                        ("rounding conflict", {"rounding": "trunc"}),
                        ("not confirmed", {"verdicts": {1: "ambiguous"}})):
            with self.subTest(why=why):
                root = os.path.join(self.root, why.replace(" ", "_"))
                task, c = make_task(root)
                sj = read(os.path.join(c, "stages.json"))
                probe = write_probe(root, **kw)
                f = CF.fit_params(task, c, log=self.quiet, ar_probe=[probe], mode="all")
                rec = f["stages"]["proj"]
                self.assertNotIn(ORD, rec.get("changed") or {}, rec)
                self.assertFalse(rec["ar_order_evidence"]["used"], rec["ar_order_evidence"])
                self.assertEqual(read(os.path.join(c, "stages.json")), sj)

    def test_rounding_and_order_together(self):
        """The n2_e1 situation: the draft's trunc against an rne capture, probe rank_asc / rne of this image."""
        task, c = make_task(self.root, current="trunc")
        probe = write_probe(self.root)
        f = CF.fit_params(task, c, log=self.quiet, ar_probe=[probe], mode="all")
        rec = f["stages"]["proj"]
        self.assertEqual(rec["candidate_keys"], [AR, ORD])
        self.assertEqual(rec["ar_evidence"]["decision"], "rne", rec["ar_evidence"])
        self.assertEqual(rec["changed"], {AR: {"from": "trunc", "to": "rne"}, ORD: {"from": "exact",
                                                                                    "to": "rank_asc"}}, rec)
        st = json.loads(read(os.path.join(c, "stages.json")))["stages"][0]
        self.assertEqual((st["allreduce"]["round"], st["allreduce"]["order"]), ("rne", "rank_asc"))
        # the old image's probe (another digest) on the same capture: rounding fitted, order untouched
        root2 = os.path.join(self.root, "old")
        task2, c2 = make_task(root2, current="trunc")
        old = write_probe(root2, digest=OTHER, aiter="0.1.26", orders=OLD_ORDERS, rounding="trunc")
        f = CF.fit_params(task2, c2, log=self.quiet, ar_probe=[old], mode="all")
        rec = f["stages"]["proj"]
        self.assertEqual(rec["changed"], {AR: {"from": "trunc", "to": "rne"}}, rec)
        self.assertNotIn("order", json.loads(read(os.path.join(c2, "stages.json")))["stages"][0]["allreduce"])

    def test_a_capture_that_observes_the_order_decides_itself(self):
        # a stage without a template (review fix): owner_first is no candidate there (only exact / rank_asc are
        # written), but a stated owner_first is the baseline and the capture keeps it
        task, c = make_task(self.root, capture_order="owner_first", crafted=True, tol=1e9, order="owner_first")
        probe = write_probe(self.root)                           # says rank_asc: the capture says otherwise
        f = CF.fit_params(task, c, log=self.quiet, ar_probe=[probe], mode="all", dry_run=True)
        rec = f["stages"]["proj"]
        self.assertEqual(rec["selected"][ORD], "owner_first", rec)
        self.assertFalse(rec["ar_order_evidence"]["used"])
        self.assertIn("observes the order", rec["ar_order_evidence"]["why"])
        self.assertEqual(sorted(rec["domain"][ORD]["values"]), ["exact", "owner_first", "rank_asc"])

    def test_no_template_stage_never_gets_an_order_its_kernel_is_not_checked_for(self):
        """Review fix (finding 2): on a stage without a template an order other than exact / rank_asc is never
        written -- neither from the capture (no candidate) nor from probe evidence (recorded as refused)."""
        task, c = make_task(self.root, capture_order="owner_first", crafted=True, tol=1e9, order="exact")
        f = CF.fit_params(task, c, log=self.quiet, mode="all", dry_run=True)
        rec = f["stages"]["proj"]
        self.assertEqual(sorted(rec["domain"][ORD]["values"]), ["exact", "rank_asc"], rec["domain"])
        self.assertNotEqual(rec["selected"][ORD], "owner_first", rec)
        # a probe of THIS image that names self_first (as the old image's LL path does at 1 row)
        root = os.path.join(self.root, "sf")
        task, c = make_task(root)
        sj = read(os.path.join(c, "stages.json"))
        probe = write_probe(root, orders={r: "self_first" for r in OLD_ORDERS})
        f = CF.fit_params(task, c, log=self.quiet, ar_probe=[probe])
        rec = f["stages"]["proj"]
        self.assertEqual(rec["status"], "skipped_refs_pass", rec)       # no trigger: the value is refused
        f = CF.fit_params(task, c, log=self.quiet, ar_probe=[probe], mode="all")
        rec = f["stages"]["proj"]
        ev = rec["ar_order_evidence"]
        self.assertEqual(ev["refused"]["value"], "self_first", ev)
        self.assertIsNone(ev["value"])
        self.assertFalse(ev["used"])
        self.assertNotIn(ORD, rec.get("changed") or {}, rec)
        self.assertEqual(read(os.path.join(c, "stages.json")), sj)
        self.assertIn("size_basis", ev)


class ReviewFixStdlibTest(unittest.TestCase):
    """Review fixes (AR): aiter-mode probes on another aiter path are not comparable; the probe record states its
    size basis; check-refs / finish warnings for an order without a rounding and for an unchecked order on a stage
    without a template."""

    def value(self, *docs, st=STAGE):
        probes = [{"path": f"/p{i}.json", "sha256": "x", "doc": d} for i, d in enumerate(docs)]
        return CF.ar_probe_value(probes, st, META, FW, [1])

    def test_aiter_probe_on_another_aiter_path_does_not_vote(self):
        nolamport = {"AITER_CUSTOM_AR_DISABLE_LAMPORT": "1"}
        # agreeing: not recorded as corroboration
        r = self.value(probe_doc(), probe_doc(mode="aiter", env=nolamport))
        self.assertEqual(r["value"], "rank_asc", r)
        self.assertIn("not comparable", r["probes"][1]["problems"][0])
        self.assertEqual([x["path"] for x in r["sizes"][0]["per_probe"]], ["/p0.json"])
        # disagreeing: no veto
        r = self.value(probe_doc(), probe_doc(mode="aiter", env=nolamport, orders=OLD_ORDERS))
        self.assertEqual(r["value"], "rank_asc", r)
        # a VLLM_* var a direct aiter probe never sets is not compared; an aiter one at its default agrees
        r = self.value(probe_doc(), probe_doc(mode="aiter", env={"AITER_CUSTOM_AR_DISABLE_LAMPORT": "0"},
                                              orders=OLD_ORDERS))
        self.assertIsNone(r["value"])
        self.assertIn("disagree", r["why"])

    def test_size_basis_recorded(self):
        r = self.value(probe_doc())
        self.assertEqual(r["size_basis"]["widths_are_allreduced_sizes"], "assumed")

    def test_order_values(self):
        self.assertEqual(CS.ar_order_values("self_first"), {"self_first"})
        self.assertEqual(CS.ar_order_values({"<=8": "self_first", "else": "rank_asc"}), {"self_first", "rank_asc"})
        self.assertIsNone(CS.ar_order_values("fastest"))
        self.assertEqual(set(CF.NO_TEMPLATE_ORDERS), set(CS.AR_DEFAULT_ORDERS))

    def test_order_warnings(self):
        def st(ar, template=None, tp=4, sid="s"):
            d = {"id": sid, "tp": tp, "allreduce": ar}
            if template:
                d["template"] = {"op": template}
            return d
        self.assertEqual(CS.ar_order_warnings({"stages": [st({"round": "rne"}), {"id": "n", "tp": 1}]}), [])
        for ok in ("exact", "rank_asc", {"<=8": "exact", "else": "rank_asc"}):
            self.assertEqual(CS.ar_order_warnings({"stages": [st({"round": "rne", "order": ok})]}), [], ok)
        self.assertEqual(CS.ar_order_warnings({"stages": [st({"round": "rne", "order": "self_first"}, "linear")]}),
                         [])
        w = CS.ar_order_warnings({"stages": [st({"order": "self_first"})]})
        self.assertEqual(len(w), 1)
        self.assertIn("without allreduce.round is ignored", w[0])
        for bad in ("self_first", "owner_first", {"<=8": "self_first", "else": "rank_asc"}):
            w = CS.ar_order_warnings({"stages": [st({"round": "trunc", "order": bad})]})
            self.assertEqual(len(w), 1, bad)
            self.assertIn("no gate checks it", w[0])

    def test_finish_carries_the_warnings_only_with_an_order(self):
        src = open(os.path.join(SCRIPTS, "contract_stage.py")).read()
        self.assertIn("ar_binding_warnings(L.ar_notes(), stages) + ar_order_warnings(stages)", src)
        self.assertIn("warnings += ar_order_warnings(sj)", src)


@unittest.skipUnless(HAVE_TORCH, "torch")
class ReviewFixTorchTest(unittest.TestCase):
    def setUp(self):
        L.reset_template_reads()
        L.reset_ar_notes()

    def test_ordered_sum_needs_an_int_tp(self):
        parts = crafted_parts()
        for tp in (None, "4", True, 1):
            with self.subTest(tp=tp):
                doc = copy.deepcopy(DOC)
                doc["stages"][0]["allreduce"]["order"] = "owner_first"
                if tp is None:
                    doc["stages"][0].pop("tp")
                else:
                    doc["stages"][0]["tp"] = tp
                with self.assertRaises(L.Unsupported):
                    stage_fns(doc)["attn"](parts)
        # exact needs no count: today's float64 sum
        doc = copy.deepcopy(DOC)
        doc["stages"][0].pop("tp")
        doc["stages"][0]["allreduce"]["order"] = "exact"
        self.assertTrue(torch.equal(stage_fns(doc)["attn"](parts), L._round_mode(sum(parts), "bf16", "rne")))


if __name__ == "__main__":
    unittest.main()
