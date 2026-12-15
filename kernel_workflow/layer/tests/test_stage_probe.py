"""CPU tests of stage_probe.py (route=direct, docs/direct_layer.md §5, §8, §11.1) on a three-stage toy layer.

    scale   x -> y = 2x                                       (bf16)
    route   y -> z = y * (e + 1), e = argmax(y @ G^T)          a routing choice (top-1 of 4 "experts")
    state   z -> o = z + tile(mean of every cached K row and the current one); writes K = z[:4], V = z[4:]
            into the KV cache at the current slot (bf16 cache, block size 4)

A simulated kernel produces the probe records the GPU side would (``stage_probe.probe_call`` layout);
faults are injected into it, and the judge must name the stage and the category. Also: the probe sink
(mk_runtime/probe.py), the site table and its translation (mk_runtime/sites.py, W2), the CPU half of the
rank driver (``probe_call``) and the records round trip.
"""

import json
import os
import shutil
import sys
import tempfile
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))
_RT = os.path.join(os.path.dirname(os.path.join(os.path.dirname(_HERE), "scripts")), "runtime")
if _RT not in sys.path:
    sys.path.insert(0, _RT)

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

import contract_stage as CS  # noqa: E402
import stage_probe as SP  # noqa: E402
from mk_runtime import abi, probe as PR, sites as SI  # noqa: E402

H, E, BS = 8, 4, 4                          # hidden, experts, KV block size
KW = {"numerics": {"tol": 0.01},
      "layout": {"kv_strides": {"page": BS * H, "head": BS * H, "pos": H, "v_offset": 4}, "kv_fmt": "bf16",
                 "kv_heads": 1, "qk": 4, "v": 4, "block_size": BS}}

REFS = '''
import torch
import ref_stage_lib as L

H, BS = 8, 4

def _pages_k(pages, n):
    """K rows of the first n positions of the window (bf16 cache, raw uint8 pages [blocks, BS, 2H])."""
    if n <= 0:
        return torch.zeros(0, 4, dtype=torch.float64)
    flat = pages.contiguous().reshape(-1, BS, 2 * H).view(torch.bfloat16)      # [blocks, BS, H]
    return flat.reshape(-1, H)[:n, :4].double()

def scale_ref(S, i, X, r):
    return (L.f64(X[r]["x"]) * 2.0,)

def route_ref(S, i, X, r):
    y = L.f64(X[r]["y"])
    e = torch.argmax(y @ S.w(r, "gate").double().t(), dim=-1)
    return (y * (e[:, None] + 1).double(),)

def state_ref(S, i, X, r):
    z = L.f64(X[r]["z"])
    ex = S.extra(r, i)
    kw = ex["kv_window"][0]
    # like a real contract: the window agrees with the batch metadata of the call (seq_lens, block table)
    assert int(ex["seq_lens"].reshape(-1)[0]) == int(kw["seq_len"]), (int(ex["seq_lens"][0]), kw["seq_len"])
    assert ex["block_table"].shape[1] == (int(kw["seq_len"]) - 1) // BS + 1
    past = _pages_k(kw["pages"], int(kw["seq_len"]) - 1)
    cur = z[:, :4].to(torch.bfloat16).double()
    k = torch.cat([past, cur], 0)
    m = k.mean(0)
    return (z + torch.cat([m, m])[None, :],)

def state_kv_ref(S, i, X, r):
    z = L.f64(X[r]["z"])
    return z[:, None, :4].to(torch.bfloat16).double(), z[:, None, 4:].to(torch.bfloat16).double()

def _bad_ref(S, i, X, r):
    S.boundary(r, i, "scale")
    return (L.f64(X[r]["x"]),)

def _raising_ref(S, i, X, r):
    raise ValueError("no candidate")

STAGE_IO = {
    "scale": {"inputs": None, "ref": {scale}, "native": None},
    "route": {"inputs": None, "ref": {route}, "native": None},
    "state": {"inputs": None, "ref": state_ref, "native": None, "kv": True, "kv_ref": state_kv_ref},
}
CHECKS = {}
LAYER = None
'''


def stages_doc(kv_write=True):
    st = [{"id": "scale", "inputs": [{"name": "x", "shape": "[w,8]", "dtype": "bf16"}],
           "outputs": [{"name": "y", "shape": "[w,8]", "dtype": "bf16"}], "numerics": {"tol": 0.01}},
          {"id": "route", "inputs": [{"name": "y", "shape": "[w,8]", "dtype": "bf16"}],
           "outputs": [{"name": "z", "shape": "[w,8]", "dtype": "bf16"}], "numerics": {"tol": 0.01}},
          {"id": "state", "kv": True, "inputs": [{"name": "z", "shape": "[w,8]", "dtype": "bf16"}],
           "outputs": [{"name": "o", "shape": "[w,8]", "dtype": "bf16"}], "numerics": {"tol": 0.01}}]
    if kv_write:
        st[2]["kv_write"] = KW
    return {"layer_kind": "toy", "stages": st, "numerics": {"layer_derived": 0.1}}


class ToyKernel:
    """The toy layer in bf16 with optional faults; produces probe call records."""

    def __init__(self, gate, faults=(), delta=None):
        self.gate, self.faults, self.delta = gate, set(faults), delta

    def call(self, x, cache, slot, seq_len, window, blocks="all", repeat=0, step=0, seq="cached"):
        f = self.faults
        bf = torch.bfloat16
        y = (x.float() * 2).to(bf)
        if "numerics_scale" in f:
            y = (y.float() + 0.5).to(bf)
        if "upstream_tiny" in f:
            y = (y.float() + self.delta).to(bf)                    # inside scale's tol
        y2 = y
        e = torch.argmax(y2.float() @ self.gate.float().t(), dim=-1)
        z = (y2.float() * (e[:, None] + 1).float()).to(bf)
        if "race_route" in f and repeat == 1 and blocks == "7":
            z = (z.float() * 1.5).to(bf)                           # read early: wrong, and only on one repeat
        if "atomic_route" in f and repeat == 1:
            z = z.clone()
            z[0, 0] = (z[0, 0].float() * (1 + 2 ** -7)).to(bf)        # one element one ulp off: order of atomics
        if "route_late" in f and step > 0:
            z = (z.float() * 1.5).to(bf)                           # an undeclared state carried across steps
        if "route_multiblock" in f and blocks != "1":
            z = (z.float() * 1.5).to(bf)
        pre = cache.clone()
        page = cache[slot // BS].view(bf).reshape(BS, H)
        k_cur, v_cur = z[0, :4], z[0, 4:]
        if "kv_bias" in f:
            k_cur = (k_cur.float() + 0.002 * (1 + step)).to(bf)   # inside the kv tol, grows over steps
        if "no_kv_write" not in f:
            page[slot % BS, :4] = k_cur
            page[slot % BS, 4:] = v_cur
        n_past = seq_len - 1
        flat = pre[window["base"]:window["base"] + window["n"]].view(bf).reshape(-1, H)
        past = flat[:n_past, :4].float()
        if "state_ignores_past" in f:
            past = past[:0]
        k = torch.cat([past, k_cur.float()[None]], 0)
        m = k.mean(0)
        o = (z.float() + torch.cat([m, m])[None]).to(bf)
        ports = {"scale": {"x": x.clone(), "y": y.clone()},
                 "route": {"y": y2.clone(), "z": z.clone()},
                 "state": {"z": z.clone(), "o": o.clone()}}
        if "missing_port" in f:
            del ports["route"]["y"]
        changed = (pre != cache).reshape(cache.shape[0], -1).any(-1)
        mask = torch.ones_like(changed)
        mask[slot // BS] = False
        rec = {"src": 0, "width": 1, "exception": None, "ports": ports, "info": {"blocks": blocks},
               "error_word": 0, "sites": {}, "seq": seq, "step": step, "repeat": repeat,
               "kv": {"slots": [slot], "seq_lens": [seq_len], "block_size": BS, "windows": [window],
                      "pre": [pre[window["base"]:window["base"] + window["n"]].clone()],
                      "post_slot": [cache[slot // BS].clone()], "slot_changed": [bool(changed[slot // BS])],
                      "outside_changed": int((pre != cache).reshape(cache.shape[0], -1)[mask].sum())}}
        if "hang" in f and seq == "fresh" and step == 1:
            rec["error_word"] = abi.error_word(abi.ERR_TIMEOUT, 0, 1001)
            rec["sites"] = SI.table(SI.port_sites({"route": ["y"], "state": ["z"]}))
        return rec


def run_toy(kernel, xs, blocks=("1", "7", "all"), repeats=3, steps=4, tp_ranks=(0,)):
    """Records of the toy kernel: per block count, ``repeats`` x (cached: 4 steps on a seeded cache,
    fresh: 4 steps from an empty cache)."""
    configs = []
    for b in blocks:
        ranks = {}
        for r in tp_ranks:
            calls = []
            for rep in range(repeats):
                for seq in ("cached", "fresh"):
                    cache = torch.zeros(4, BS, 2 * H, dtype=torch.uint8)
                    if seq == "cached":
                        seed = torch.randn(BS * 2, H, generator=torch.Generator().manual_seed(5)).to(torch.bfloat16)
                        cache[:2] = seed.reshape(2, BS, H).view(torch.uint8).reshape(2, BS, 2 * H)
                        start = 5           # positions 0..4 cached, step k writes position 5 + k
                    else:
                        start = 0
                    for k in range(steps):
                        pos = start + k
                        win = {"seq_len": pos + 1, "first_block": 0, "base": 0, "n": pos // BS + 1}
                        calls.append(kernel.call(xs[k], cache, pos, pos + 1, win, blocks=b, repeat=rep, step=k,
                                                 seq=seq))
                        if calls[-1]["error_word"]:
                            break
            ranks[r] = {"calls": calls, "error": None}
        configs.append({"blocks": b, "ranks": ranks})
    return {"configs": configs, "tp": len(tp_ranks)}


@unittest.skipUnless(HAVE_TORCH, "torch")
class ToyLayerTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.task = os.path.join(self.root, "layers", "toy_task")
        self.contract = os.path.join(self.root, "contracts", "toy")
        os.makedirs(self.contract)
        for d in ("reference_io", "layer_weights"):
            os.makedirs(os.path.join(self.task, d))
        g = torch.Generator().manual_seed(0)
        self.gate = torch.randn(E, H, generator=g).to(torch.bfloat16)
        torch.save({"steps": [{"args": [], "kwargs": {}, "out": None, "boundaries": {},
                               "extra": {"k_scale": 1.0, "seq_lens": torch.tensor([1025], dtype=torch.int32),
                                         "block_table": torch.zeros(1, 33, dtype=torch.int32)}}]},
                   os.path.join(self.task, "reference_io", "rank0.pt"))
        torch.save({"params": {"gate": self.gate}, "buffers": {}, "attrs": {}, "deep": {}},
                   os.path.join(self.task, "layer_weights", "rank0.pt"))
        CS._write_json(os.path.join(self.task, "meta.json"), {"tp": 1, "tol": 0.02, "layer_kind": "toy"})
        self.write_contract()
        self.xs = [torch.randn(1, H, generator=g).to(torch.bfloat16) for _ in range(4)]

    def tearDown(self):
        shutil.rmtree(self.root)
        sys.modules.pop("ref_stages", None)

    def write_contract(self, kv_write=True, scale_ref="scale_ref", route_ref="route_ref"):
        CS._write_json(os.path.join(self.contract, "stages.json"), stages_doc(kv_write))
        with open(os.path.join(self.contract, "ref_stages.py"), "w") as fh:
            fh.write(REFS.replace("{scale}", scale_ref).replace("{route}", route_ref))
        sys.modules.pop("ref_stages", None)

    def judge(self, faults=(), **kw):
        recs = run_toy(ToyKernel(self.gate, faults), self.xs, **kw)
        return SP.judge(self.task, recs, self.contract)

    # -- the default contract location and the shape helpers -----------------------------------
    def test_default_contract_and_shapes(self):
        self.assertEqual(SP.default_contract(self.task), self.contract)
        self.assertEqual(SP.port_shape({"shape": "[w,16,192]"}, 2), (2, 16, 192))
        self.assertIsNone(SP.port_shape({"shape": "[w,n]"}, 1))
        t = torch.zeros(16)
        self.assertEqual(tuple(SP.as_port(t, {"shape": "[w,2,8]"}, 1).shape), (1, 2, 8))
        self.assertEqual(SP.parse_blocks("1, 7,all"), ["1", "7", "all"])

    # -- a correct kernel ------------------------------------------------------------------------
    def test_a_correct_kernel_passes_with_local_and_chain_errors(self):
        r = self.judge()
        self.assertTrue(r["ok"], r["problems"])
        self.assertIsNone(r["category"])
        for sid in ("scale", "route", "state"):
            self.assertTrue(r["stages"][sid]["local"]["ok"])
            self.assertGreater(r["stages"][sid]["local"]["cases"], 0)
            self.assertIn("err", r["stages"][sid]["chain"])
        cfg = r["detail"]["configs"][0]
        self.assertEqual(sorted(cfg["chain"]), ["cached", "fresh"])

    # -- §11.2 row 1: a stage output off by more than its tol -----------------------------------
    def test_first_failing_stage_and_stage_numerics(self):
        r = self.judge({"numerics_scale"})
        self.assertFalse(r["ok"])
        self.assertEqual(r["category"], "stage_numerics")
        self.assertEqual(r["first_failure"]["stage"], "scale")
        self.assertTrue(r["problems"][0].startswith("stage_numerics: stage scale"))
        # downstream stages judged on the kernel's own (wrong) inputs stay right
        self.assertTrue(r["stages"]["route"]["local"]["ok"])
        self.assertTrue(r["stages"]["state"]["local"]["ok"])

    # -- §11.2 row 2: a tol-level difference upstream that flips the routing choice --------------
    def test_a_routing_flip_from_upstream_noise_is_not_blamed_locally(self):
        # an input whose two best experts nearly tie, and a perturbation of y inside scale's tol that
        # flips them in the kernel
        g = self.gate.float()
        found = None
        for seed in range(5000):
            x = torch.randn(1, H, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)
            y = (x.float() * 2).to(torch.bfloat16).float()
            lg = (y @ g.t())[0]
            top = torch.topk(lg, 2).indices
            d = g[top[1]] - g[top[0]]
            delta = 0.004 * y.abs().max() * torch.sign(d)[None]
            y2 = (y + delta).to(torch.bfloat16).float()
            if int(torch.argmax(y2 @ g.t())) == int(top[1]):
                found = (x, delta)
                break
        self.assertIsNotNone(found, "no near-tie input found")
        self.xs = [found[0]] * 4
        recs = run_toy(ToyKernel(self.gate, {"upstream_tiny"}, delta=found[1]), self.xs)
        r = SP.judge(self.task, recs, self.contract)
        self.assertTrue(r["ok"], r["problems"])
        self.assertTrue(r["stages"]["scale"]["local"]["ok"])
        self.assertTrue(r["stages"]["route"]["local"]["ok"])
        self.assertGreater(r["stages"]["route"]["chain"]["err"], 0.01)   # the chain shows the flip

    # -- §11.2 row 3: no KV write ---------------------------------------------------------------
    def test_a_missing_kv_write_is_a_state_write_of_the_kv_stage(self):
        r = self.judge({"no_kv_write"})
        self.assertEqual(r["category"], "state_write")
        self.assertEqual(r["first_failure"]["stage"], "state")
        self.assertIn("differs from kv_ref", r["problems"][0])        # the slot keeps its old (seeded) row

    def test_without_a_kv_write_declaration_the_unwritten_slot_is_still_seen(self):
        self.write_contract(kv_write=False)
        r = self.judge({"no_kv_write"})
        self.assertEqual(r["category"], "state_write")
        self.assertEqual(r["first_failure"]["stage"], "state")

    def test_a_stage_wrong_only_after_the_first_step_is_state_write(self):
        # ignoring the cached past: wrong on the captured cache from step 0 on -- a numerics error of the
        # stage that reads the cache, not a state write (the write itself is right)
        r = self.judge({"state_ignores_past"})
        self.assertEqual(r["category"], "stage_numerics")
        self.assertEqual(r["first_failure"]["stage"], "state")

    def test_a_stage_right_at_every_first_step_and_wrong_later_is_state_write(self):
        r = self.judge({"route_late"})
        self.assertEqual(r["category"], "state_write")
        self.assertEqual(r["first_failure"]["stage"], "route")
        self.assertIn("wrong from step 1", r["problems"][0])

    # -- §11.2 row 4: hand-off / race ---------------------------------------------------------------
    def test_repeats_that_differ_are_a_race_at_the_first_differing_stage(self):
        r = self.judge({"race_route"})
        self.assertEqual(r["category"], "handoff_race")
        self.assertEqual(r["first_failure"]["stage"], "route")
        self.assertEqual(r["first_failure"]["blocks"], "7")

    def test_nondeterminism_inside_the_tol_is_a_finding(self):
        r = self.judge({"atomic_route"})
        self.assertTrue(r["ok"], r["problems"])
        f = [x for x in r["findings"] if x["category"] == "nondeterministic"]
        self.assertTrue(f)
        self.assertEqual(f[0]["stage"], "route")

    def test_right_with_one_block_wrong_with_more_is_handoff(self):
        r = self.judge({"route_multiblock"})
        self.assertEqual(r["category"], "handoff_race")
        self.assertEqual(r["first_failure"]["stage"], "route")
        self.assertIn("right with 1 block", r["problems"][0])

    # -- §11.2 row 5: a port never published: the deadline site translated ----------------------
    def test_a_timeout_names_rank_stage_and_port(self):
        r = self.judge({"hang"})
        self.assertEqual(r["category"], "hang")
        self.assertEqual(r["first_failure"]["stage"], "state")
        self.assertEqual(r["first_failure"]["port"], "z")
        self.assertIn("stage state waiting for port z", r["problems"][0])

    def test_a_timeout_downstream_of_a_missing_publish_names_the_publisher(self):
        # one deadline per launch: a later waiter may record the error word first; the unpublished tiles
        # name the publish that is missing
        recs = run_toy(ToyKernel(self.gate, {"hang"}), self.xs)
        for cfg in recs["configs"]:
            for c in cfg["ranks"][0]["calls"]:
                if c["error_word"]:
                    c["info"]["unpublished"] = {"route.z": [0], "scale.y": [0, 1]}
                    c["sites"] = {1001: {"stage": "state", "port": "z", "producer": "route.z", "consumers": ["state.z"]},
                                  1000: {"stage": "route", "port": "y", "producer": "scale.y", "consumers": ["route.y"]}}
        r = SP.judge(self.task, recs, self.contract)
        self.assertEqual(r["category"], "hang")
        self.assertEqual((r["first_failure"]["stage"], r["first_failure"]["port"]), ("scale", "y"))
        self.assertIn("stage scale never published port y (tiles [0, 1], rank 0); route.y waited", r["problems"][0])

    # -- the probe contract -----------------------------------------------------------------------
    def test_a_port_the_probe_build_did_not_export_is_an_error(self):
        r = self.judge({"missing_port"})
        self.assertEqual(r["category"], "probe_ports")
        self.assertIn("route.y", r["problems"][0])

    def test_a_probe_build_that_ignores_the_block_count_fails(self):
        recs = run_toy(ToyKernel(self.gate), self.xs, blocks=("7", "all"), repeats=1)
        for c in recs["configs"][0]["ranks"][0]["calls"]:
            c["info"] = {"blocks": 304}
        r = SP.judge(self.task, recs, self.contract)
        self.assertEqual(r["category"], "probe_ports")
        self.assertIn("ran 304 workgroups when MK_PROBE_BLOCKS asked for 7", r["problems"][0])

    def test_a_probe_build_that_does_not_note_its_block_count_fails(self):
        recs = run_toy(ToyKernel(self.gate), self.xs, blocks=("7", "all"), repeats=1)
        for c in recs["configs"][0]["ranks"][0]["calls"]:
            c["info"] = {}
        r = SP.judge(self.task, recs, self.contract)
        self.assertEqual(r["category"], "probe_ports")
        self.assertIn("did not report its workgroup count", r["problems"][0])

    def test_a_rank_that_died_after_some_calls_fails(self):
        recs = run_toy(ToyKernel(self.gate), self.xs, blocks=("all",), repeats=1)
        rec = recs["configs"][0]["ranks"][0]
        rec["calls"] = rec["calls"][:3]
        rec["exit"] = -6                               # a memory fault at the 4th call: the rest never ran
        r = SP.judge(self.task, recs, self.contract)
        self.assertFalse(r["ok"])
        self.assertEqual(r["category"], "compile")
        self.assertIn("exited -6 after 3 recorded call(s)", r["problems"][0])

    def test_a_call_missing_on_one_rank_is_not_skipped(self):
        recs = run_toy(ToyKernel(self.gate), self.xs, blocks=("all",), repeats=1, tp_ranks=(0, 1))
        recs["configs"][0]["ranks"][1]["calls"] = recs["configs"][0]["ranks"][1]["calls"][:-1]
        r = SP.judge(self.task, recs, self.contract)
        self.assertFalse(r["ok"])
        self.assertIn("no record from rank(s) [1]", " ".join(r["problems"]))

    def test_unreadable_records_are_a_failure_not_a_crash(self):
        d = os.path.join(self.root, "recs_bad")
        os.makedirs(d)
        p = os.path.join(d, "rank0.pt")
        with open(p, "wb") as fh:
            fh.write(b"truncated")
        CS._write_json(os.path.join(d, "index.json"), {"tp": 1, "configs": [
            {"blocks": "all", "ranks": {"0": {"exit": 0, "log": "x.log", "records": p}}}]})
        r = SP.judge(self.task, d, self.contract)
        self.assertEqual(r["category"], "compile")
        self.assertIn("unreadable records", r["problems"][0])

    def test_a_reference_that_reads_a_captured_boundary_is_a_contract_problem(self):
        self.write_contract(scale_ref="_bad_ref")
        r = self.judge()
        self.assertEqual(r["category"], "contract")
        self.assertIn("captured boundary", r["problems"][0])
        # one stage: one line (every call raises the same error), first_failure and first_step as before
        self.assertEqual(len(r["problems"]), 1, r["problems"])
        self.assertTrue(r["problems"][0].startswith("contract: stage scale's reference does not run on probed data: "))
        self.assertEqual(r["first_failure"], {"stage": "scale", "category": "contract"})
        self.assertEqual(r["first_step"], SP.FIRST_STEP["contract"])

    def test_every_stage_whose_reference_raises_is_listed(self):
        self.write_contract(scale_ref="_bad_ref", route_ref="_raising_ref")
        r = self.judge()
        self.assertEqual(r["category"], "contract")
        self.assertEqual(r["first_failure"], {"stage": "scale", "category": "contract"})
        self.assertEqual(len(r["problems"]), 2, r["problems"])                 # one line per stage, not per call
        self.assertIn("stage scale's reference", r["problems"][0])
        self.assertIn("captured boundary", r["problems"][0])
        self.assertTrue(r["problems"][1].startswith("contract: stage route's reference does not run on probed "
                                                    "data: ValueError: no candidate"), r["problems"][1])

    def test_a_missing_port_still_reports_the_references_that_raised(self):
        self.write_contract(scale_ref="_bad_ref")
        r = self.judge({"missing_port"})
        self.assertEqual(r["category"], "probe_ports")
        self.assertEqual(r["first_failure"], {"stage": "route", "category": "probe_ports"})
        self.assertEqual(r["first_step"], SP.FIRST_STEP["probe_ports"])
        self.assertIn("route.y", r["problems"][0])
        self.assertEqual(len(r["problems"]), 2, r["problems"])
        also = r["problems"][1]
        self.assertTrue(also.startswith("also contract (another problem, found in this run): stage scale's "
                                        "reference does not run on probed data: "), also)
        self.assertIn("captured boundary", r["problems"][1])
        # without a reference that raised, the probe_ports report is the one line it was
        self.write_contract()
        self.assertEqual(len(self.judge({"missing_port"})["problems"]), 1)

    def test_contract_lines_are_per_stage_cut_and_capped(self):
        errs = [(f"s{k}", "E" * 2000) for k in range(10)] * 3
        rows = SP.Judge.contract_lines(errs, "contract", skip=1)
        self.assertEqual(len(rows), SP.CONTRACT_ALSO_MAX + 1)
        self.assertTrue(rows[0].startswith("contract: stage s1's reference"))
        self.assertIn("E" * SP.CONTRACT_ERR_CHARS + " ... (1400 more characters)", rows[0])
        self.assertNotIn("E" * (SP.CONTRACT_ERR_CHARS + 1), rows[0])
        self.assertEqual(rows[-1], "contract: 3 more stage(s) whose reference does not run on probed data, not "
                                   "listed: s7, s8, s9")
        self.assertEqual(SP.Judge.contract_lines([], "contract"), [])

    def test_a_rank_that_never_got_to_call_is_compile(self):
        recs = {"configs": [{"blocks": "all", "ranks": {
            0: {"calls": [], "error": "no records (exit -9; log x)"},
            1: {"calls": [], "error": "ImportError: no module mk_toy"}}}], "tp": 2}
        r = SP.judge(self.task, recs, self.contract)
        self.assertEqual(r["category"], "compile")
        self.assertIn("ImportError", r["problems"][0])          # the rank's own error, not a killed peer's

    def test_a_rank_killed_at_the_wall_clock_is_a_hang(self):
        recs = run_toy(ToyKernel(self.gate), self.xs, blocks=("all",), repeats=1)
        recs["configs"][0]["ranks"][0] = {"calls": [], "error": "no records (exit -9)", "timed_out": True}
        r = SP.judge(self.task, recs, self.contract)
        self.assertEqual(r["category"], "hang")
        self.assertIn("wall clock ran out", r["problems"][0])

    def test_run_refuses_a_partial_set_of_block_counts(self):
        import stage_scaffold as SS
        import subprocess as sp

        class FakePopen:
            def __init__(self, cmd, **kw):
                out = cmd[cmd.index("--out") + 1]
                os.makedirs(out, exist_ok=True)
                CS._write_json(os.path.join(out, "index.json"), {"tp": 1, "configs": [{"blocks": "1", "ranks": {}}]})
                self.pid, self.returncode = os.getpid(), -9

            def wait(self, timeout=None):
                return self.returncode

        ws = os.path.join(self.root, "ws")
        os.makedirs(os.path.join(ws, "kernel_src"))
        saved = SS._lock_cmd, SP.subprocess.Popen
        SS._lock_cmd = lambda task: (["lock"], {})
        SP.subprocess.Popen = FakePopen
        try:
            r = SP.run(self.task, ws, os.path.join(self.root, "pr", "probe.json"), self.contract, blocks="1,7,all")
        finally:
            SS._lock_cmd, SP.subprocess.Popen = saved
        self.assertFalse(r["ok"])
        self.assertEqual(r["category"], "hang")
        self.assertIn("finished the block counts ['1'] of ['1', '7', 'all']", r["problems"][0])
        self.assertIs(sp.Popen, SP.subprocess.Popen)

    def _run_with(self, judge_writes):
        """``SP.run`` with the lock and every subprocess faked: the ranks leave a full index, the judge
        (``judge_writes``) its JSON or nothing. Returns (result, the commands run)."""
        import stage_scaffold as SS
        cmds = []

        class FakePopen:
            def __init__(self, cmd, **kw):
                cmds.append(list(cmd))
                out = cmd[cmd.index("--out") + 1]
                if "run-ranks" in cmd:
                    os.makedirs(out, exist_ok=True)
                    CS._write_json(os.path.join(out, "index.json"), {"tp": 1, "configs": [
                        {"blocks": b, "ranks": {}} for b in ("1", "7", "all")]})
                elif judge_writes is not None:
                    CS._write_json(out, judge_writes)
                self.pid, self.returncode = os.getpid(), 0

            def wait(self, timeout=None):
                return self.returncode

        ws = os.path.join(self.root, "ws")
        os.makedirs(os.path.join(ws, "kernel_src"), exist_ok=True)
        saved = SS._lock_cmd, SP.subprocess.Popen
        SS._lock_cmd = lambda task: (["lock"], {})
        SP.subprocess.Popen = FakePopen
        try:
            r = SP.run(self.task, ws, os.path.join(self.root, "pr", "probe.json"), self.contract, blocks="1,7,all")
        finally:
            SS._lock_cmd, SP.subprocess.Popen = saved
        return r, cmds

    def test_run_judges_under_the_tp_group_lock(self):
        # the judge builds the references' weights on the group's GPUs: it runs under the ranks' lock
        r, cmds = self._run_with({"ok": True, "category": None, "problems": [], "stages": {}, "marker": "locked"})
        self.assertEqual(r.get("marker"), "locked")
        j = [c for c in cmds if "judge" in c]
        self.assertEqual(len(j), 1)
        self.assertEqual(j[0][0], "lock")
        self.assertTrue(j[0][2].endswith("tp_group_lock.py"), j[0][:4])          # lock + python + tp_group_lock.py
        self.assertEqual(j[0][j[0].index("--contract") + 1], self.contract)
        self.assertEqual(r["settings"]["blocks"], ["1", "7", "all"])

    def test_run_judges_in_process_when_the_locked_judge_leaves_nothing(self):
        r, _ = self._run_with(None)
        self.assertFalse(r["ok"])
        self.assertEqual(r["category"], "compile")
        self.assertIn("no probe call was recorded", r["problems"][0])

    # -- accumulation: every stage right on its own inputs, the chain drifts over the steps ------------
    def test_error_accumulation_is_a_finding_not_a_failure(self):
        CS._write_json(os.path.join(self.task, "meta.json"), {"tp": 1, "tol": 0.001, "layer_kind": "toy"})
        doc = stages_doc()
        doc["stages"][2]["kv_write"]["numerics"]["tol"] = 0.5
        CS._write_json(os.path.join(self.contract, "stages.json"), doc)
        r = self.judge({"kv_bias"}, blocks=("all",), repeats=1)
        self.assertTrue(r["ok"], r["problems"])
        self.assertTrue(r["findings"])
        self.assertEqual(r["findings"][0]["category"], "error_accumulation")
        errs = list(r["findings"][0]["chain_err_by_step"].values())
        self.assertGreater(errs[-1], errs[0])

    # -- the CPU half of the rank driver -------------------------------------------------------------
    def test_probe_call_records_ports_and_the_kv_write(self):
        bf = torch.bfloat16

        class KV:
            def __init__(self):
                self.cache = torch.zeros(3, BS, 2 * H, dtype=torch.uint8)
                self.slots = torch.tensor([5])
                self.seq_lens = torch.tensor([6])

        kv = KV()
        x = self.xs[0]

        def call(args):
            a, kw, kv_ = args
            PR.put("scale", "x", a[0])
            PR.put("scale", "y", (a[0].float() * 2).to(bf).view(torch.uint8), dtype="bf16", shape=(1, H))
            PR.note(blocks=7)
            page = kv_.cache[1].view(bf).reshape(BS, H)
            page[1] = a[0][0]
            return a[0]

        cases = types.SimpleNamespace(call=call)
        win = [{"seq_len": 6, "first_block": 0, "base": 0, "n": 2}]
        rec = SP.probe_call(cases, PR, {"args": ((x,), {}, kv), "src": 0, "window": win}, BS)
        self.assertIsNone(rec["exception"])
        self.assertEqual(sorted(rec["ports"]["scale"]), ["x", "y"])
        self.assertEqual(rec["ports"]["scale"]["y"].dtype, bf)
        self.assertEqual(rec["info"], {"blocks": 7})
        self.assertEqual(rec["kv"]["slot_changed"], [True])
        self.assertEqual(rec["kv"]["outside_changed"], 0)
        self.assertEqual(rec["kv"]["pre"][0].shape[0], 2)
        K, V = SP.kv_read_row(rec["kv"]["post_slot"][0], KW["layout"], 5 % BS)
        self.assertTrue(torch.equal(K[0].to(bf), x[0, :4]))
        self.assertTrue(torch.equal(V[0].to(bf), x[0, 4:]))

    def test_probe_call_poisons_the_slot_when_the_layout_is_known(self):
        bf = torch.bfloat16

        class KV:
            def __init__(self):
                # the captured cache already holds the token at slot 5 (the native layer wrote it)
                self.cache = torch.zeros(3, BS, 2 * H, dtype=torch.uint8)
                self.cache[1].view(bf).reshape(BS, H)[1] = 1.0
                self.slots, self.seq_lens = torch.tensor([5]), torch.tensor([6])

        def writer(write):
            def call(args):
                if write:
                    args[2].cache[1].view(bf).reshape(BS, H)[1] = 1.0     # the same bytes as before
                return None
            return call

        win = [{"seq_len": 6, "first_block": 0, "base": 0, "n": 2}]
        lay = KW["layout"]
        ok = SP.probe_call(types.SimpleNamespace(call=writer(True)), PR, {"args": ((), {}, KV()), "src": 0, "window": win}, BS, lay)
        self.assertEqual((ok["kv"]["slot_changed"], ok["kv"]["poisoned"]), ([True], True))
        bad = SP.probe_call(types.SimpleNamespace(call=writer(False)), PR, {"args": ((), {}, KV()), "src": 0, "window": win}, BS, lay)
        self.assertEqual(bad["kv"]["slot_changed"], [False])
        # without the layout an unchanged block is only suspicious on an empty cache
        gen = SP.probe_call(types.SimpleNamespace(call=writer(True)), PR, {"args": ((), {}, KV()), "src": 0, "window": win}, BS)
        self.assertEqual((gen["kv"]["slot_changed"], gen["kv"]["poisoned"]), ([False], False))

    def test_probe_call_keeps_the_exception(self):
        def call(args):
            raise RuntimeError("monokernel fail-stop")
        rec = SP.probe_call(types.SimpleNamespace(call=call), PR, {"args": ((self.xs[0],), {}, None), "src": None,
                                                                   "window": None})
        self.assertIn("fail-stop", rec["exception"])

    def test_records_round_trip_through_files(self):
        recs = run_toy(ToyKernel(self.gate), self.xs, blocks=("all",), repeats=1)
        d = os.path.join(self.root, "recs")
        os.makedirs(os.path.join(d, "blocks_all"))
        p = os.path.join(d, "blocks_all", "rank0.pt")
        torch.save(recs["configs"][0]["ranks"][0], p)
        CS._write_json(os.path.join(d, "index.json"), {"tp": 1, "configs": [
            {"blocks": "all", "ranks": {"0": {"exit": 0, "log": "x.log", "records": p}}}]})
        out = os.path.join(self.root, "probe.json")
        r = SP.judge(self.task, d, self.contract, out)
        self.assertTrue(r["ok"], r["problems"])
        self.assertTrue(json.load(open(out))["ok"])
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = SP.main(["judge", "--task", self.task, "--records", d, "--out", out, "--contract", self.contract])
        self.assertEqual(rc, 0)

    def test_a_latent_cache_writes_k_only(self):
        lay = dict(KW["layout"], v=0)
        page = torch.zeros(BS, 2 * H, dtype=torch.uint8)
        K = torch.tensor([[0.5, -1.0, 2.0, 0.25]], dtype=torch.float64)
        SP.kv_write_row(page, lay, 1, K, None)
        K2, V2 = SP.kv_read_row(page, lay, 1)
        self.assertTrue(torch.equal(K2, K))
        self.assertEqual(tuple(V2.shape), (1, 0))

    def test_kv_rows_round_trip_in_fp8(self):
        lay = dict(KW["layout"], kv_fmt="fp8_e4m3fnuz")
        page = torch.zeros(BS, H, dtype=torch.uint8)
        K = torch.tensor([[0.5, -1.0, 2.0, 0.25]], dtype=torch.float64)
        V = torch.tensor([[1.0, 1.5, -0.75, 4.0]], dtype=torch.float64)
        SP.kv_write_row(page, lay, 2, K, V)
        K2, V2 = SP.kv_read_row(page, lay, 2)
        self.assertTrue(torch.equal(K2, K))
        self.assertTrue(torch.equal(V2, V))


@unittest.skipUnless(HAVE_TORCH, "torch")
class BuildSequencesTest(unittest.TestCase):
    """The rank driver's sequences over a DecoderCases (cases_vllm's compact windows; fresh steps share one
    cache from empty)."""

    def setUp(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("_t_cases_vllm", os.path.join(os.path.join(os.path.dirname(_HERE), "scripts"), "cases_vllm.py"))
        CV = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(CV)
        # like a generated cases.py: cases_vllm loaded by path, never put in sys.modules
        self.mod = types.ModuleType("unregistered_cases_vllm")
        self.mod.compact_blocks, self.mod.consecutive_run = CV.compact_blocks, CV.consecutive_run
        exec("class DecoderCasesBase:\n    def __init__(self):\n        pass\n", self.mod.__dict__)

        def step(seq_len, first):
            n = (seq_len - 1) // 4 - first + 1
            return {"args": [torch.zeros(1, 8)], "kwargs": {"positions": torch.tensor([seq_len - 1])}, "out": None,
                    "extra": {"block_size": 4, "kv_window": [{"seq_len": seq_len, "first_block": first,
                                                              "pages": torch.zeros(n, 4, 16, dtype=torch.uint8)}]}}

        made = []

        class KV:
            def __init__(self, cache, seq_lens):
                self.cache, self.seq_lens = cache, torch.tensor(seq_lens)
                self.slots = torch.tensor([s - 1 for s in seq_lens])

        class Env:
            device = "cpu"

            def fresh_kv(self, seq_lens, bs, page_shape, bps, cache=None):
                if cache is None:
                    cache = torch.zeros([bps + 1] + page_shape, dtype=torch.uint8)
                made.append(cache)
                return KV(cache, seq_lens)

        class FakeC(self.mod.DecoderCasesBase):
            steps = [step(10, 1), step(11, 1), step(12, 1), step(13, 2), step(30, 0)]
            env = Env()

            def sigs(self):
                return [("w1_ctx8", 1, 8, [0, 1, 2, 3]), ("w1_ctx32", 1, 32, [4])]

            def kv(self, st, cache=None, pages=True):
                return KV(cache if cache is not None else torch.zeros(9, 4, 16, dtype=torch.uint8),
                          [int(st["extra"]["kv_window"][0]["seq_len"])])

            def args(self, st, kv=None):
                return (tuple(st["args"]), dict(st["kwargs"]), kv if kv is not None else self.kv(st))

            def random_args(self, st, g, kv=None):
                return (tuple(torch.randn(1, 8, generator=g) for _ in st["args"]), dict(st["kwargs"]), kv)

        FakeC.__module__ = "unregistered_cases_vllm"
        FakeC.__init__ = self.mod.DecoderCasesBase.__init__
        self.assertNotIn("unregistered_cases_vllm", sys.modules)
        self.made = made
        self.cases = types.SimpleNamespace(_C=FakeC())

    def test_sequences(self):
        seqs = SP.build_sequences(self.cases, None, {}, 4, 2)
        self.assertEqual([c["src"] for c in seqs["single"]], [0, 4])
        self.assertEqual([c["src"] for c in seqs["cached"]], [0, 1, 2])        # step 3 changes the first block
        self.assertEqual(seqs["cached"][0]["window"], [{"seq_len": 10, "first_block": 1, "base": 0, "n": 2}])
        caches = {id(c["args"][2].cache) for c in seqs["cached"]}
        self.assertEqual(len(caches), 1)                                        # one cache carried
        self.assertEqual(len(seqs["fresh"]), 4)
        self.assertEqual(len({id(c) for c in self.made}), 1)                    # fresh: one cache from empty
        self.assertEqual([c["window"][0]["seq_len"] for c in seqs["fresh"]], [1, 2, 3, 4])
        self.assertEqual(int(seqs["fresh"][2]["args"][1]["positions"][0]), 2)
        self.assertTrue(all(c["src"] == 0 for c in seqs["fresh"]))


@unittest.skipUnless(HAVE_TORCH, "torch")
class BuildSequencesFreshDtypeTest(unittest.TestCase):
    """The fresh (empty-cache) sequence gets its cache in the captured pages' dtype. ``LayerEnv.fresh_kv``
    without a seed defaults to uint8, right only for an fp8 cache: a ``--kv-cache-dtype auto`` cache (bf16) got
    half the bytes and ``kv_write_row`` indexed past the page. The env here calls the real ``fresh_kv``."""

    def _cases(self, dtype, planned=False):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "_t_cases_vllm_dt", os.path.join(os.path.dirname(_HERE), "scripts", "cases_vllm.py"))
        CV = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(CV)
        mod = types.ModuleType("unregistered_cases_vllm_dt")
        mod.compact_blocks, mod.consecutive_run = CV.compact_blocks, CV.consecutive_run
        exec("class DecoderCasesBase:\n    def __init__(self):\n        pass\n", mod.__dict__)
        planned_calls = []

        def step(seq_len):
            return {"args": [torch.zeros(1, 8)], "kwargs": {"positions": torch.tensor([seq_len - 1])}, "out": None,
                    "extra": {"block_size": 4, "kv_window": [{"seq_len": seq_len, "first_block": 0,
                                                              "pages": torch.zeros(1, 4, 16, dtype=dtype)}]}}

        class KV:
            def __init__(self, cache, seq_lens):
                self.cache, self.seq_lens = cache, torch.tensor(seq_lens)
                self.slots = torch.tensor([s - 1 for s in seq_lens])

        class Env:
            device = "cpu"
            planned_kv = planned

            def metadata(self, seq_lens, bt, slots):
                return None

            def planned_cache(self, n_blocks, page_shape, dt):
                planned_calls.append((int(n_blocks), list(page_shape), dt))
                return torch.zeros([n_blocks] + list(page_shape), dtype=dt)

            def fresh_kv(self, seq_lens, bs, page_shape, bps, cache=None, seed=None):
                return CV.LayerEnv.fresh_kv(self, seq_lens, bs, page_shape, bps, cache=cache, seed=seed)

        class FakeC(mod.DecoderCasesBase):
            steps = [step(2), step(3)]
            env = Env()

            def sigs(self):
                return [("w1_ctx8", 1, 8, [0, 1])]

            def kv(self, st, cache=None, pages=True):
                return KV(cache if cache is not None else torch.zeros(2, 4, 16, dtype=dtype),
                          [int(st["extra"]["kv_window"][0]["seq_len"])])

            def args(self, st, kv=None):
                return (tuple(st["args"]), dict(st["kwargs"]), kv if kv is not None else self.kv(st))

            def random_args(self, st, g, kv=None):
                return (tuple(torch.randn(1, 8, generator=g) for _ in st["args"]), dict(st["kwargs"]), kv)

        FakeC.__module__ = "unregistered_cases_vllm_dt"
        FakeC.__init__ = mod.DecoderCasesBase.__init__
        return types.SimpleNamespace(_C=FakeC()), planned_calls

    def _fresh_caches(self, dtype, planned=False, steps=6):
        cases, planned_calls = self._cases(dtype, planned)
        seqs = SP.build_sequences(cases, None, {}, steps, 1)
        self.assertEqual(len(seqs["fresh"]), steps)
        return [c["args"][2].cache for c in seqs["fresh"]], planned_calls

    def test_fresh_cache_keeps_bf16_pages_dtype(self):
        caches, _ = self._fresh_caches(torch.bfloat16)
        self.assertEqual({c.dtype for c in caches}, {torch.bfloat16})
        self.assertEqual(len({id(c) for c in caches}), 1)                       # one cache from empty
        self.assertEqual(list(caches[0].shape), [1 * 2 + 1, 4, 16])             # w * blocks_per_seq + 1 blocks
        self.assertEqual(int(caches[0].count_nonzero()), 0)

    def test_fresh_cache_fp8_codes_stay_uint8(self):
        caches, _ = self._fresh_caches(torch.uint8)
        self.assertEqual({c.dtype for c in caches}, {torch.uint8})
        self.assertEqual(list(caches[0].shape), [1 * 2 + 1, 4, 16])

    def test_fresh_cache_planned_layout_in_pages_dtype(self):
        caches, planned_calls = self._fresh_caches(torch.bfloat16, planned=True)
        self.assertEqual(planned_calls, [(1 * 2 + 1, [4, 16], torch.bfloat16)])   # once, in the pages' dtype
        self.assertEqual({c.dtype for c in caches}, {torch.bfloat16})


class SitesTest(unittest.TestCase):
    """W2: one deadline site per port and the site -> (rank, stage, port) translation."""

    def test_port_sites_are_one_per_port_and_deterministic(self):
        s = SI.port_sites({"qkv": ["x"], "attn": ["q", "k", "v"]})
        self.assertEqual(s[("qkv", "x")], SI.PORT_SITE_BASE)
        self.assertEqual(len(set(s.values())), 4)
        self.assertEqual(s, SI.port_sites({"qkv": ["x"], "attn": ["q", "k", "v"]}))
        with self.assertRaises(ValueError):
            SI.port_sites([("a", ["x", "x"])])

    def test_translate_a_timeout(self):
        tab = SI.table(SI.port_sites({"attn": ["q", "k"]}), producers={("attn", "k"): "rope.k"})
        tr = SI.translate(abi.error_word(abi.ERR_TIMEOUT, 2, 1001), tab)
        self.assertEqual((tr["rank"], tr["stage"], tr["port"], tr["producer"]), (2, "attn", "k", "rope.k"))
        self.assertIn("rank 2: stage attn waiting for port k (published by rope.k)", tr["text"])
        # JSON round trip of the table (string keys)
        tr2 = SI.translate(abi.error_word(abi.ERR_TIMEOUT, 2, 1001), json.loads(json.dumps(tab)))
        self.assertEqual(tr2["stage"], "attn")
        self.assertIsNone(SI.translate(0, tab))
        self.assertIn("does not list", SI.translate(abi.error_word(abi.ERR_TIMEOUT, 0, 7), tab)["text"])
        self.assertIn("peer", SI.translate(abi.error_word(abi.ERR_PEER_ABORT, 1, 1001), tab)["text"])

    def test_unpublished_tiles_from_the_mailbox_tags(self):
        words = {abi.mailbox(0): abi.pack(7, 0), abi.mailbox(1): abi.pack(6, 1), abi.mailbox(2): abi.pack(7, 0),
                 abi.mailbox(3): 0}
        got = SI.unpublished({"a.x": (0, 2), "b.y": (2, 2)}, lambda off: words.get(off, 0), 7)
        self.assertEqual(got, {"a.x": [1], "b.y": [1]})

    def test_layout_table_of_a_skeleton(self):
        L = types.SimpleNamespace(sites={"qk_rope.q_rot": 100, "qkv_proj.qkv": 101, "input_norm.residual_in": 102},
                                  binding={"attn.q_rot": "qk_rope.q_rot", "qk_rope.qkv": "qkv_proj.qkv",
                                           "post_norm.residual": "input_norm.residual_in",
                                           "other.residual": "input_norm.residual_in"},
                                  allreduce=["o_proj_ar", "experts_ar"])
        tab = SI.layout_table(L)
        self.assertEqual((tab[100]["stage"], tab[100]["port"], tab[100]["producer"]), ("attn", "q_rot", "qk_rope.q_rot"))
        self.assertIsNone(tab[102]["stage"])
        self.assertEqual(tab[102]["consumers"], ["other.residual", "post_norm.residual"])
        self.assertEqual((tab[202]["stage"], tab[203]["role"]), ("experts_ar", "allreduce"))
        tr = SI.translate(abi.error_word(abi.ERR_TIMEOUT, 3, 100), tab)
        self.assertIn("rank 3: stage attn waiting for port q_rot (published by qk_rope.q_rot)", tr["text"])
        self.assertIn("all-reduce", SI.translate(abi.error_word(abi.ERR_TIMEOUT, 0, 201), tab)["text"])


@unittest.skipUnless(HAVE_TORCH, "torch")
class ProbeSinkTest(unittest.TestCase):
    def setUp(self):
        PR.begin()

    def test_env_switches(self):
        old = dict(os.environ)
        try:
            os.environ.pop(PR.ENV, None)
            os.environ.pop(PR.BLOCKS_ENV, None)
            self.assertFalse(PR.enabled())
            self.assertIsNone(PR.requested_blocks())
            os.environ[PR.ENV] = "1"
            os.environ[PR.BLOCKS_ENV] = "7"
            self.assertTrue(PR.enabled())
            self.assertEqual(PR.requested_blocks(), 7)
            os.environ[PR.BLOCKS_ENV] = "all"
            self.assertIsNone(PR.requested_blocks())
        finally:
            os.environ.clear()
            os.environ.update(old)

    def test_put_copies_and_take_resets(self):
        t = torch.ones(2, 3)
        PR.put("a", "x", t)
        t.zero_()
        PR.error(abi.error_word(abi.ERR_TIMEOUT, 1, 5), {5: {"stage": "a", "port": "x"}})
        got = PR.take()
        self.assertEqual(float(got["ports"]["a"]["x"].sum()), 6.0)
        self.assertEqual(got["sites"][5]["stage"], "a")
        self.assertEqual(abi.decode_error(got["error"]).site, 5)
        self.assertEqual(PR.take()["ports"], {})

    def test_error_info_and_a_second_import_share_the_records(self):
        PR.error(abi.ErrorInfo("timeout", 2, 9))
        self.assertEqual(abi.decode_error(PR._state().error).rank, 2)
        import importlib.util
        spec = importlib.util.spec_from_file_location("mk_runtime.probe_copy", PR.__file__,
                                                      submodule_search_locations=None)
        mod = importlib.util.module_from_spec(spec)
        mod.__package__ = "mk_runtime"
        spec.loader.exec_module(mod)
        mod.put("b", "y", torch.zeros(1))
        self.assertIn("b", PR.take()["ports"])
        with self.assertRaises(TypeError):
            PR.put("b", "y", [1, 2])


if __name__ == "__main__":
    unittest.main()
