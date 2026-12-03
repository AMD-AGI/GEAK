"""CPU tests of stage_probe.py on an SGLang-shaped harness (route=direct on SGLang, docs/direct_layer.md §5.1).

SGLang keeps a layer's KV in two token-row pools (K ``[rows, H, qk]``, V ``[rows, H, v]``, page size 1) addressed
through ``req_to_token``; ``cases_sglang.DecodeKV`` has no packed ``cache``. The probe builds its sequences with the
harness's ``decode_kv(spare=)`` / ``advance`` and records every call in the single-cache format the judge reads
(vLLM-shaped pages ``[n, H, 1, qk + v]``, compact slots). Here a fake ``LayerEnv`` / ``DecodeKV`` on CPU tensors
(pool rows deliberately unlike positions, an optional sliding-window row mapping) and the three-stage toy layer of
test_stage_probe.py at block size 1 (``state`` writes K = z[:4], V = z[4:] into the split pools) run through
``build_sequences`` -> ``probe_call`` -> ``Judge``; faults are injected into the toy kernel.
"""

import importlib.util
import os
import shutil
import sys
import tempfile
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
sys.path.insert(0, _SCRIPTS)
_RT = os.path.join(os.path.dirname(_SCRIPTS), "runtime")
if _RT not in sys.path:
    sys.path.insert(0, _RT)

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

import contract_stage as CS  # noqa: E402
import stage_probe as SP  # noqa: E402
from mk_runtime import probe as PR  # noqa: E402

H, E = 8, 4                       # hidden (K 4 + V 4 per token), experts
N_ROWS = 512                      # pool rows
KW_SPLIT = {"numerics": {"tol": 0.01},
            "layout": {"kv_strides": {"page": 4, "head": 4, "pos": 0, "v_offset": 0},
                       "v_strides": {"page": 4, "head": 4, "pos": 0},
                       "kv_fmt": "bf16", "kv_heads": 1, "qk": 4, "v": 4, "block_size": 1}}
STALE_SPLITS = 99                 # the captured step's num_kv_splits: never the probe call's


def splits_of(seq_len):
    """The fake backend's per-batch split count (SGLang's triton backend: from the batch's seq_lens)."""
    return 1 + int(seq_len) // 4


REFS = '''
import torch
import ref_stage_lib as L

H = 8

def _splits_of(seq_len):
    return 1 + int(seq_len) // 4

def _pages_k(pages, n):
    """K rows of the first n positions of the window (bf16, vLLM-shaped SGLang pages [n, 1, 1, 2H] bytes)."""
    if n <= 0:
        return torch.zeros(0, 4, dtype=torch.float64)
    return pages.contiguous().reshape(-1, 2 * H).view(torch.bfloat16)[:n, :4].double()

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
    L_, f = int(kw["seq_len"]), int(kw.get("first_block") or 0)
    assert int(ex["seq_lens"].reshape(-1)[0]) == L_, (ex["seq_lens"], L_)
    assert ex["block_table"].shape[1] == L_
    assert kw["pages"].shape[0] == L_ - f, (tuple(kw["pages"].shape), L_, f)
    # like the SGLang attention reference (_splits): the call's own split count
    assert int(ex["num_kv_splits"].reshape(-1)[0]) == _splits_of(L_), (ex["num_kv_splits"], L_)
    past = _pages_k(kw["pages"], L_ - 1 - f)
    cur = z[:, :4].to(torch.bfloat16).double()
    k = torch.cat([past, cur], 0)
    m = k.mean(0)
    return (z + torch.cat([m, m])[None, :],)

def state_kv_ref(S, i, X, r):
    z = L.f64(X[r]["z"])
    return z[:, None, :4].to(torch.bfloat16).double(), z[:, None, 4:].to(torch.bfloat16).double()

STAGE_IO = {
    "scale": {"inputs": None, "ref": scale_ref, "native": None},
    "route": {"inputs": None, "ref": route_ref, "native": None},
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
        st[2]["kv_write"] = KW_SPLIT
    return {"layer_kind": "toy", "stages": st, "numerics": {"layer_derived": 0.1}}


# ---------------------------------------------------------------------------
# a fake SGLang harness (cases_sglang.LayerEnv / DecodeKV / DecoderCases, CPU tensors)
# ---------------------------------------------------------------------------

class FakeAlloc:
    def __init__(self):
        self.freed = []

    def free(self, ids):
        self.freed.append(ids.clone())


class FakeKV:
    """``cases_sglang.DecodeKV``: no packed cache; this layer's K / V pools; per sequence the full-pool ids of every
    position and this layer's rows of them; the current tokens' rows (``slots``)."""

    def __init__(self, env, token_ids, rows, req_rows, seq_lens):
        self.env, self.token_ids, self.rows, self.req_rows = env, token_ids, rows, req_rows
        self.seq_lens = torch.tensor(seq_lens, dtype=torch.int64)
        self.slots = torch.stack([r[int(L) - 1] for r, L in zip(rows, seq_lens)])
        self.positions = self.seq_lens - 1
        self.cache = None
        self.k_cache, self.v_cache = env.k_buffer, env.v_buffer
        self.kv_buffers = (env.k_bytes, env.v_bytes)
        self.md = types.SimpleNamespace(num_kv_splits=torch.tensor([splits_of(L) for L in seq_lens], dtype=torch.int32))


class FakeEnv:
    """``cases_sglang.LayerEnv``'s KV half: ids allocated two apart (so pool rows are never positions), a request row
    per sequence, the captured pages seeded into the window rows; ``window`` > 0: a sliding-window layer whose rows
    are a different numbering of the ids (``full_to_swa_index_mapping``)."""

    device = "cpu"

    def __init__(self, window=0):
        bf = torch.bfloat16
        self.k_buffer = torch.zeros(N_ROWS, 1, 4, dtype=bf)
        self.v_buffer = torch.zeros(N_ROWS, 1, 4, dtype=bf)
        self.k_bytes, self.v_bytes = self.k_buffer.view(torch.uint8), self.v_buffer.view(torch.uint8)
        self.alloc = FakeAlloc()
        self.window = int(window)
        self.is_swa = self.window > 0
        self._next = 5
        self._free_req = list(range(1, 64))
        self.released = []
        self.made = []

    def _layer_rows(self, ids):
        return ids.clone() if not self.is_swa else (N_ROWS - 1 - ids)

    def _seed(self, rows, pages):
        p = pages.reshape(pages.shape[0], pages.shape[1], -1).to(torch.uint8)
        self.k_bytes.index_copy_(0, rows, p[..., :8].contiguous())
        self.v_bytes.index_copy_(0, rows, p[..., 8:].contiguous())

    def _kv(self, token_ids, req_rows, lens):
        kv = FakeKV(self, token_ids, [self._layer_rows(t) for t in token_ids], req_rows, lens)
        self.made.append(kv)
        return kv

    def decode_kv(self, kv_windows, *, spare=0):
        token_ids, req_rows, lens = [], [], []
        for kw in kv_windows:
            L, p0 = int(kw["seq_len"]), int(kw["first_block"])
            n = L + int(spare)
            ids = self._next + 2 * torch.arange(n, dtype=torch.int64)
            self._next += 2 * n
            if kw.get("pages") is not None:
                self._seed(self._layer_rows(ids[p0:L]), kw["pages"])
            token_ids.append(ids)
            req_rows.append(self._free_req.pop(0))
            lens.append(L)
        return self._kv(token_ids, req_rows, lens)

    def advance(self, kv, k=1):
        lens = [int(x) + int(k) for x in kv.seq_lens.tolist()]
        for t, L in zip(kv.token_ids, lens):
            if L > t.shape[0]:
                raise RuntimeError(f"advance past the allocated tokens ({L} > {t.shape[0]})")
        return self._kv(kv.token_ids, kv.req_rows, lens)

    def fresh_kv(self, seq_lens, seed=None):
        raise AssertionError("the probe must not build its fresh sequence from fresh_kv (each step seeded anew)")

    def release_req_rows(self, rows):
        self.released += [int(r) for r in rows]
        self._free_req += [int(r) for r in rows]


def _cv():
    spec = importlib.util.spec_from_file_location("_t_sgl_cases_vllm", os.path.join(_SCRIPTS, "cases_vllm.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    sys.modules["_t_sgl_cases_vllm"] = m
    return m


def captured_steps(gen, lens=(10, 11, 12, 13), long_len=30, window=0):
    """Captured steps as layer_capture_sglang.kv_window_extra records them (block size 1, vLLM-shaped pages of the
    window rows, slot_mapping = out_cache_loc); ``num_kv_splits`` is the captured batch's."""
    out = []
    for L in list(lens) + [long_len]:
        f = max(0, L - window) if window else 0
        pages = torch.randn(L - f, H, generator=gen).to(torch.bfloat16).view(torch.uint8).reshape(L - f, 1, 1, 2 * H)
        x = torch.randn(1, H, generator=gen).to(torch.bfloat16)
        out.append({"args": [torch.tensor([L - 1]), x], "kwargs": {}, "out": None, "boundaries": {},
                    "extra": {"framework": "sglang", "block_size": 1, "page_size": 1, "kv_block_dim": 0,
                              "seq_lens": torch.tensor([L]), "positions": torch.tensor([L - 1]),
                              "out_cache_loc": torch.tensor([1000 + L]), "slot_mapping": torch.tensor([1000 + L]),
                              "req_pool_indices": torch.tensor([7]), "is_swa": bool(window), "window": window,
                              "num_kv_splits": torch.tensor([STALE_SPLITS], dtype=torch.int32),
                              "kv_window": [{"seq_len": L, "first_block": f, "pages": pages,
                                             "rows": torch.arange(f, L), "block_ids": torch.arange(f, L)}]}})
    return out


def make_cases(steps, env, kernel):
    m = _cv()

    class FakeC:
        def __init__(self):
            self.env = env
            self.steps = steps
            self._memo = {}

        def sigs(self):
            n = len(self.steps) - 1
            return [("w1_ctx8", 1, 8, list(range(n))), ("w1_ctx32", 1, 32, [n])]

        def kv(self, st, cache=None, pages=True):     # cases_sglang: the memoized batch of a captured step
            if id(st) not in self._memo:
                self._memo[id(st)] = self.env.decode_kv(st["extra"]["kv_window"])
            return self._memo[id(st)]

        def args(self, st, kv=None):
            return (tuple(st["args"]), dict(st["kwargs"]), self.kv(st) if kv is None else kv)

        def random_args(self, st, g, kv=None):
            def draw(t):
                return (torch.randn(tuple(t.shape), generator=g) * 1.0).to(t.dtype) if t.is_floating_point() else t
            return (tuple(draw(t) for t in st["args"]), dict(st["kwargs"]), self.kv(st) if kv is None else kv)

        def kv_format(self):
            return "bf16"

        @staticmethod
        def _follows(prev, step):      # cases_sglang.DecoderCases._follows
            a = (prev.get("extra") or {}).get("kv_window") or []
            b = (step.get("extra") or {}).get("kv_window") or []
            if not a or len(a) != len(b):
                return False
            return all(int(y["seq_len"]) == int(x["seq_len"]) + 1 for x, y in zip(a, b))

    FakeC.__module__ = "_t_sgl_cases_vllm"     # _cases_vllm_of: the module with compact_blocks / consecutive_run
    assert hasattr(m, "compact_blocks")
    C = FakeC()
    return types.SimpleNamespace(_C=C, call=kernel.call)


class SglToyKernel:
    """The toy layer on the split pools, through ``kv.rows`` / ``kv.slots``; exports every port."""

    def __init__(self, env, gate, faults=()):
        self.env, self.gate, self.faults = env, gate, set(faults)
        self.blocks = "all"

    def call(self, args):
        bf = torch.bfloat16
        f = self.faults
        a, _kw, kv = args
        _pos, x = a
        y = (x.float() * 2).to(bf)
        if "numerics_scale" in f:
            y = (y.float() + 0.5).to(bf)
        e = torch.argmax(y.float() @ self.gate.float().t(), dim=-1)
        z = (y.float() * (e[:, None] + 1).float()).to(bf)
        os_ = []
        for j in range(z.shape[0]):
            L = int(kv.seq_lens[j])
            first = max(0, L - self.env.window) if self.env.window else 0
            rows, slot = kv.rows[j], int(kv.slots[j])
            if "read_ids" in f:
                rows = kv.token_ids[j]                     # forgot the sliding-window row mapping
            k_cur, v_cur = z[j, :4], z[j, 4:]
            if "no_kv_write" not in f:
                # kv_bias: the written K is off (its own output uses the right K): later steps read the bias
                self.env.k_buffer[slot, 0] = (k_cur.float() + 1.0).to(bf) if "kv_bias" in f else k_cur
                self.env.v_buffer[slot, 0] = v_cur
            if "stray_write" in f:
                self.env.v_buffer[0, 0] = v_cur               # the reserved row 0
            past = self.env.k_buffer[rows[first:L - 1], 0].float()
            k = torch.cat([past, k_cur.float()[None]], 0)
            m = k.mean(0)
            o_j = z[j].float() + torch.cat([m, m])
            ik = getattr(self.env, "index_k", None)
            if ik is not None:
                # a DSA-like indexer: writes the current token's index key into its own index-K cache (one byte per
                # position) and reads the keys of every earlier position of the sequence from it
                buf, ips, _ = ik
                ids = kv.token_ids[j]
                key = index_key(z[j])
                cur = int(ids[L - 1])
                buf[cur // ips, cur % ips] = key
                keys = [int(buf[int(t) // ips, int(t) % ips]) for t in ids[:L - 1]] + [key]
                o_j = o_j + sum(keys) / len(keys) / 256.0
            os_.append(o_j)
        o = torch.stack(os_).to(bf)
        PR.put("scale", "x", x)
        PR.put("scale", "y", y)
        PR.put("route", "y", y)
        PR.put("route", "z", z)
        PR.put("state", "z", z)
        PR.put("state", "o", o)
        PR.note(blocks=None if self.blocks == "all" else int(self.blocks))
        return o


IPS = 4                           # index-K page size (positions per index page; one key byte per position)


def index_key(z):
    """The toy indexer's key byte of a token (from its bf16 z; identical in kernel and reference)."""
    return int(round(abs(float(z[0])) * 16)) % 251


REFS_INDEX = REFS.replace("""    m = k.mean(0)
    return (z + torch.cat([m, m])[None, :],)
""", """    m = k.mean(0)
    # like the DSA attention reference (_select): the context's index keys from the window's index_k_pages, the
    # current token's from this stage
    keys = kw["index_k_pages"].reshape(-1)[:L_ - 1].double()
    zc = z.to(torch.bfloat16).float()[0]
    cur = float(int(round(abs(float(zc[0])) * 16)) % 251)
    t = (keys.sum() + cur) / L_ / 256.0
    return (z + torch.cat([m, m])[None, :] + t,)
""")
assert REFS_INDEX != REFS


class FakeIndexEnv(FakeEnv):
    """``cases_sglang.LayerEnv`` of a layer with its own index-K cache (``index_k`` = (buffer, page size, layer id)):
    page-aligned token ids, the captured ``index_k_pages`` seeded into the index pages of a seeded window
    (``LayerEnv._seed_index_k``)."""

    def __init__(self, window=0):
        super().__init__(window)
        self.index_k = (torch.zeros(N_ROWS // IPS, IPS, dtype=torch.uint8), IPS, 0)

    def decode_kv(self, kv_windows, *, spare=0):
        buf = self.index_k[0]
        token_ids, req_rows, lens = [], [], []
        for kw in kv_windows:
            L, p0 = int(kw["seq_len"]), int(kw["first_block"])
            n = L + int(spare)
            self._next = -(-self._next // IPS) * IPS
            ids = self._next + torch.arange(n, dtype=torch.int64)
            self._next += n
            if kw.get("pages") is not None:
                self._seed(self._layer_rows(ids[p0:L]), kw["pages"])
                pages = kw["index_k_pages"]
                idx = ids[:L][::IPS] // IPS
                buf.index_copy_(0, idx, pages[:idx.shape[0]])
            token_ids.append(ids)
            req_rows.append(self._free_req.pop(0))
            lens.append(L)
        return self._kv(token_ids, req_rows, lens)


def record(cases, kernel, lay, blocks=("1", "all"), repeats=2, steps=4, n_single=2):
    """The rank driver's loop (``rank_main``) without the harness: records per block count."""
    configs = []
    for b in blocks:
        kernel.blocks = b
        calls = []
        for rep in range(repeats):
            seqs = SP.build_sequences(cases, None, {}, steps, n_single)
            for name in SP.SEQS:
                for k, case in enumerate(seqs[name]):
                    c = SP.probe_call(cases, PR, case, 1, lay)
                    c.update(seq=name, step=k, repeat=rep)
                    calls.append(c)
        configs.append({"blocks": b, "ranks": {0: {"calls": calls, "error": None}}})
    return {"configs": configs, "tp": 1}


@unittest.skipUnless(HAVE_TORCH, "torch")
class SglProbeTest(unittest.TestCase):
    window = 0

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.task = os.path.join(self.root, "layers", "toy_task")
        self.contract = os.path.join(self.root, "contracts", "toy")
        os.makedirs(self.contract)
        for d in ("reference_io", "layer_weights"):
            os.makedirs(os.path.join(self.task, d))
        g = torch.Generator().manual_seed(0)
        self.gate = torch.randn(E, H, generator=g).to(torch.bfloat16)
        self.steps = captured_steps(torch.Generator().manual_seed(1), window=self.window)
        torch.save({"steps": self.steps}, os.path.join(self.task, "reference_io", "rank0.pt"))
        torch.save({"params": {"gate": self.gate}, "buffers": {}, "attrs": {}, "deep": {}},
                   os.path.join(self.task, "layer_weights", "rank0.pt"))
        CS._write_json(os.path.join(self.task, "meta.json"), {"tp": 1, "tol": 0.02, "layer_kind": "toy"})
        self.write_contract()

    def tearDown(self):
        shutil.rmtree(self.root)
        sys.modules.pop("ref_stages", None)
        sys.modules.pop("_t_sgl_cases_vllm", None)

    def write_contract(self, kv_write=True):
        CS._write_json(os.path.join(self.contract, "stages.json"), stages_doc(kv_write))
        with open(os.path.join(self.contract, "ref_stages.py"), "w") as fh:
            fh.write(REFS)
        sys.modules.pop("ref_stages", None)

    def lay(self):
        return CS.kv_write_layout(KW_SPLIT)

    def fixture(self, faults=()):
        env = FakeEnv(self.window)
        kern = SglToyKernel(env, self.gate, faults)
        return env, kern, make_cases(self.steps, env, kern)

    def judge(self, faults=(), kv_write=True, **kw):
        if not kv_write:
            self.write_contract(kv_write=False)
        _, kern, cases = self.fixture(faults)
        recs = record(cases, kern, self.lay() if kv_write else None, **kw)
        return SP.judge(self.task, recs, self.contract), recs


class SglSequencesTest(SglProbeTest):
    def test_the_harness_is_recognised(self):
        env, _, cases = self.fixture()
        self.assertTrue(SP._sgl_env(cases._C))
        self.assertTrue(SP._is_sgl_kv(cases._C.kv(self.steps[0])))
        self.assertFalse(SP._sgl_env(types.SimpleNamespace(env=types.SimpleNamespace(fresh_kv=lambda *a: None))))

    def test_cached_steps_chain_on_one_set_of_rows(self):
        env, _, cases = self.fixture()
        seqs = SP.build_sequences(cases, None, {}, 4, 2)
        self.assertEqual([c["src"] for c in seqs["single"]], [0, 4])
        cached = seqs["cached"]
        self.assertEqual([c["src"] for c in cached], [0, 1, 2, 3])           # block size 1: no block boundary
        kvs = [c["args"][2] for c in cached]
        self.assertEqual([int(k.seq_lens[0]) for k in kvs], [10, 11, 12, 13])
        self.assertEqual(len({id(k.token_ids[0]) for k in kvs}), 1)          # advance: the same tokens / rows
        self.assertEqual(len({k.req_rows[0] for k in kvs}), 1)
        self.assertEqual(int(kvs[0].token_ids[0].shape[0]), 13)              # spare tokens for the later steps
        self.assertEqual([int(k.slots[0]) for k in kvs], [int(kvs[0].rows[0][L - 1]) for L in (10, 11, 12, 13)])
        f = cached[0]["window"][0]["first_block"]
        self.assertEqual(cached[0]["window"], [{"seq_len": 10, "first_block": f, "base": 0, "n": 10 - f}])
        # the window rows were seeded from the first step's pages
        pages = self.steps[0]["extra"]["kv_window"][0]["pages"]
        got = SP._sgl_pages(env.k_bytes, env.v_bytes, kvs[0].rows[0][f:10])
        self.assertTrue(torch.equal(got, pages))

    def test_fresh_steps_write_from_position_zero_on_one_set_of_rows(self):
        env, _, cases = self.fixture()
        seqs = SP.build_sequences(cases, None, {}, 4, 2)
        fresh = seqs["fresh"]
        kvs = [c["args"][2] for c in fresh]
        self.assertEqual([int(k.seq_lens[0]) for k in kvs], [1, 2, 3, 4])
        self.assertEqual(len({id(k.token_ids[0]) for k in kvs}), 1)
        self.assertEqual([int(c["args"][0][0][0]) for c in fresh], [0, 1, 2, 3])   # positions = t - 1
        self.assertEqual([c["window"] for c in fresh][2], [{"seq_len": 3, "first_block": 0, "base": 0, "n": 3}])
        self.assertTrue(all(c["src"] == 0 for c in fresh))
        self.assertTrue(all(c["args"][1] == {} for c in fresh))

    def test_a_second_build_gives_back_the_first_builds_rows(self):
        env, _, cases = self.fixture()
        SP.build_sequences(cases, None, {}, 4, 2)
        self.assertEqual(env.released, [])
        first = list(cases._C._probe_kvs)
        SP.build_sequences(cases, None, {}, 4, 2)
        self.assertEqual(sorted(env.released), sorted(r for kv in first for r in kv.req_rows))
        self.assertEqual(len(env.alloc.freed), sum(len(kv.token_ids) for kv in first))


class SglProbeCallTest(SglProbeTest):
    def _one(self, faults=(), lay=True, seq="fresh", k=2):
        env, kern, cases = self.fixture(faults)
        seqs = SP.build_sequences(cases, None, {}, 4, 2)
        rec = None
        for j, case in enumerate(seqs[seq][:k + 1]):
            rec = SP.probe_call(cases, PR, case, 1, self.lay() if lay else None)
        return env, rec, seqs[seq][k]

    def test_a_call_is_recorded_in_the_single_cache_format(self):
        env, rec, case = self._one()
        self.assertIsNone(rec["exception"])
        kv = rec["kv"]
        kvo = case["args"][2]
        self.assertEqual(kv["slots"], [2])                         # compact: base 0 + seq_len 3 - 1
        self.assertEqual(kv["pool_slots"], [int(kvo.slots[0])])
        self.assertNotEqual(kv["pool_slots"], kv["slots"])
        self.assertEqual(kv["block_size"], 1)
        self.assertEqual(tuple(kv["pre"][0].shape), (3, 1, 1, 2 * H))
        self.assertEqual((kv["slot_changed"], kv["poisoned"], kv["outside_changed"]), ([True], True, 0))
        self.assertEqual(kv["page_layout"]["kv_strides"], {"page": 8, "head": 8, "pos": 8, "v_offset": 4})
        self.assertEqual(int(kv["num_kv_splits"][0]), splits_of(3))
        # pre: the current row is the probe's NaN, the earlier positions are what the kernel wrote before
        Kc, _ = SP.kv_read_row(kv["pre"][0][2], kv["page_layout"], 0)
        self.assertTrue(bool(torch.isnan(Kc).all()))
        K0, _ = SP.kv_read_row(kv["pre"][0][0], kv["page_layout"], 0)
        self.assertFalse(bool(torch.isnan(K0).any()))
        # post: the written row decodes to z
        z = rec["ports"]["state"]["z"]
        K, V = SP.kv_read_row(kv["post_slot"][0], kv["page_layout"], 0)
        self.assertTrue(torch.equal(K[0].to(torch.bfloat16), z[0, :4]))
        self.assertTrue(torch.equal(V[0].to(torch.bfloat16), z[0, 4:]))

    def test_the_poison_uses_the_stage_harness_split_addressing(self):
        import stage_cases as SC
        env, rec, case = self._one({"no_kv_write"})
        s = int(case["args"][2].slots[0])
        self.assertTrue(bool((env.k_bytes[s] == SC.POISON["bf16"]).all()))
        self.assertTrue(bool((env.v_bytes[s] == SC.POISON["bf16"]).all()))
        self.assertEqual(rec["kv"]["slot_changed"], [False])
        self.assertEqual(rec["kv"]["outside_changed"], 0)

    def test_without_a_layout_an_unchanged_row_is_seen(self):
        _, rec, _ = self._one({"no_kv_write"}, lay=False)
        self.assertEqual((rec["kv"]["slot_changed"], rec["kv"]["poisoned"]), ([False], False))
        _, rec, _ = self._one((), lay=False)
        self.assertEqual(rec["kv"]["slot_changed"], [True])

    def test_writes_outside_the_current_rows_are_counted(self):
        _, rec, _ = self._one({"stray_write"})
        self.assertGreater(rec["kv"]["outside_changed"], 0)

    def test_a_contract_layout_that_is_not_this_pool_is_an_error(self):
        env, kern, cases = self.fixture()
        seqs = SP.build_sequences(cases, None, {}, 4, 2)
        bad = dict(self.lay(), kv_heads=2)
        with self.assertRaises(ValueError):
            SP.probe_call(cases, PR, seqs["single"][0], 1, bad)


def _chain_state(r, seq):
    """{step: chain err of the state stage} of the first block count's ``seq`` sequence."""
    return {int(k): v["state"] for k, v in r["detail"]["configs"][0]["chain"][seq].items()}


class SglJudgeTest(SglProbeTest):
    def test_the_chain_reads_its_own_kv_writes_of_the_earlier_steps(self):
        # the kernel writes a wrong K (a state_write) but computes its own output on the right one; locally every
        # later step reads that wrong row as the kernel did; the chain puts its own (right) K there instead
        r, _ = self.judge({"kv_bias"})
        self.assertEqual(r["category"], "state_write")
        for seq in ("cached", "fresh"):
            ch = _chain_state(r, seq)
            self.assertLess(ch[0], 0.01, (seq, ch))
            self.assertTrue(all(ch[k] > 0.01 for k in (1, 2, 3)), (seq, ch))

    def test_a_correct_kernel_passes_on_every_sequence(self):
        r, recs = self.judge()
        self.assertTrue(r["ok"], r["problems"])
        self.assertIsNone(r["category"])
        for sid in ("scale", "route", "state"):
            self.assertTrue(r["stages"][sid]["local"]["ok"])
            self.assertGreater(r["stages"][sid]["local"]["cases"], 0)
        seqs = {c["seq"] for c in recs["configs"][0]["ranks"][0]["calls"]}
        self.assertEqual(seqs, {"single", "cached", "fresh"})
        ch = r["detail"]["configs"][0]["chain"]
        self.assertEqual(sorted(ch), ["cached", "fresh"])
        self.assertEqual(len(ch["cached"]), 4)
        self.assertEqual(len(ch["fresh"]), 4)
        self.assertTrue(all(e is not None for st in ch["fresh"].values() for e in st.values()), r["warnings"])

    def test_a_missing_kv_write_is_a_state_write_of_the_kv_stage(self):
        r, _ = self.judge({"no_kv_write"})
        self.assertEqual(r["category"], "state_write")
        self.assertEqual(r["first_failure"]["stage"], "state")
        self.assertIn("NaN the probe put there", r["problems"][0])

    def test_a_missing_kv_write_without_a_declaration_is_seen_on_the_empty_cache(self):
        r, _ = self.judge({"no_kv_write"}, kv_write=False)
        self.assertEqual(r["category"], "state_write")
        self.assertIn("an empty cache", r["problems"][0])

    def test_a_write_outside_the_current_rows_is_a_state_write(self):
        r, _ = self.judge({"stray_write"})
        self.assertEqual(r["category"], "state_write")
        self.assertIn("outside the current tokens' blocks", r["problems"][0])

    def test_a_stage_off_by_more_than_its_tol_is_named(self):
        r, _ = self.judge({"numerics_scale"})
        self.assertEqual(r["category"], "stage_numerics")
        self.assertEqual(r["first_failure"]["stage"], "scale")
        self.assertTrue(r["stages"]["route"]["local"]["ok"])
        self.assertTrue(r["stages"]["state"]["local"]["ok"])

    def test_the_reference_sees_the_calls_own_split_count(self):
        # the ref asserts num_kv_splits of the call; the captured value (99) would be a contract error
        _, recs = self.judge()
        call = recs["configs"][0]["ranks"][0]["calls"][-1]
        ex = SP._extra(SP.ProbeSession(self.task), call, 0)
        self.assertEqual(int(ex["num_kv_splits"][0]), splits_of(call["kv"]["seq_lens"][0]))
        del call["kv"]["num_kv_splits"]
        ex = SP._extra(SP.ProbeSession(self.task), call, 0)
        self.assertEqual(int(ex["num_kv_splits"][0]), STALE_SPLITS)


@unittest.skipUnless(HAVE_TORCH, "torch")
class SglSlidingWindowTest(SglProbeTest):
    """A sliding-window layer: the layer's rows are a mapping of the ids, the captured windows start past 0."""
    window = 6

    def test_a_correct_kernel_passes(self):
        r, recs = self.judge()
        self.assertTrue(r["ok"], r["problems"])
        single = [c for c in recs["configs"][0]["ranks"][0]["calls"] if c["seq"] == "single"]
        self.assertEqual(single[0]["kv"]["windows"][0]["first_block"], 4)       # seq_len 10, window 6
        self.assertEqual(tuple(single[0]["kv"]["pre"][0].shape), (6, 1, 1, 2 * H))

    def test_the_chain_follows_the_window_that_slides_every_step(self):
        # cached steps: seq_len 10..13 with the window starting at 4..7 (one row later every step)
        r, recs = self.judge({"kv_bias"})
        cached = [c for c in recs["configs"][0]["ranks"][0]["calls"] if c["seq"] == "cached" and c["repeat"] == 0]
        self.assertEqual([c["kv"]["windows"][0]["first_block"] for c in cached], [4, 5, 6, 7])
        ch = _chain_state(r, "cached")
        self.assertLess(ch[0], 0.01, ch)
        self.assertTrue(all(ch[k] > 0.01 for k in (1, 2, 3)), ch)

    def test_reading_unmapped_rows_is_caught(self):
        r, _ = self.judge({"read_ids"})
        self.assertFalse(r["ok"])
        self.assertEqual(r["first_failure"]["stage"], "state")


@unittest.skipUnless(HAVE_TORCH, "torch")
class SglIndexKTest(SglProbeTest):
    """A layer with its own index-K cache (an SGLang DSA indexer): the capture records each window's
    ``index_k_pages`` next to its KV pages and the attention reference reads them (contracts/<kind>/ref_stages.py
    ``_select``); the probe must give the reference the index pages of the call's own sequence."""

    def setUp(self):
        super().setUp()
        g = torch.Generator().manual_seed(2)
        for st in self.steps:
            for kw in st["extra"]["kv_window"]:
                n = -(-int(kw["seq_len"]) // IPS)
                kw["index_k_pages"] = torch.randint(0, 251, (n, IPS), generator=g, dtype=torch.uint8)
        torch.save({"steps": self.steps}, os.path.join(self.task, "reference_io", "rank0.pt"))

    def write_contract(self, kv_write=True):
        CS._write_json(os.path.join(self.contract, "stages.json"), stages_doc(kv_write))
        with open(os.path.join(self.contract, "ref_stages.py"), "w") as fh:
            fh.write(REFS_INDEX)
        sys.modules.pop("ref_stages", None)

    def fixture(self, faults=()):
        env = FakeIndexEnv(self.window)
        kern = SglToyKernel(env, self.gate, faults)
        return env, kern, make_cases(self.steps, env, kern)

    def test_every_call_records_the_index_pages_of_its_own_sequence(self):
        env, kern, cases = self.fixture()
        seqs = SP.build_sequences(cases, None, {}, 4, 2)
        for name in SP.SEQS:
            for case in seqs[name]:
                kvo = case["args"][2]
                before = env.index_k[0].clone()
                rec = SP.probe_call(cases, PR, case, 1, self.lay())
                wf = rec["kv"]["window_fields"]
                self.assertEqual(len(wf), 1)
                L = int(kvo.seq_lens[0])
                ids = kvo.token_ids[0][:L]
                want = before[ids[::IPS] // IPS]             # the pages before the call (what the kernel read)
                self.assertTrue(torch.equal(wf[0]["index_k_pages"], want), (name, L))
                self.assertEqual(int(wf[0]["index_k_pages"].shape[0]), -(-L // IPS))

    def test_a_correct_kernel_passes_with_the_reference_reading_index_pages(self):
        r, recs = self.judge()
        self.assertTrue(r["ok"], r["problems"])
        calls = recs["configs"][0]["ranks"][0]["calls"]
        self.assertTrue(all("index_k_pages" in (c["kv"]["window_fields"][0]) for c in calls))
        # every call's attention reference ran (none dropped as a contract error)
        self.assertEqual(r["stages"]["state"]["local"]["cases"], r["stages"]["scale"]["local"]["cases"])
        self.assertGreater(r["stages"]["state"]["local"]["cases"], 0)

    def test_records_without_the_index_pages_cannot_be_judged(self):
        # the dense GLM-5.3 probe's failure before the fix: the records carried only the KV pages, so the attention
        # reference raised KeyError 'index_k_pages' (category contract)
        _, kern, cases = self.fixture()
        recs = record(cases, kern, self.lay())
        for c in recs["configs"]:
            for rr in c["ranks"].values():
                for call in rr["calls"]:
                    call["kv"].pop("window_fields", None)
        r = SP.judge(self.task, recs, self.contract)
        self.assertFalse(r["ok"])
        self.assertEqual(r["category"], "contract")
        self.assertTrue(any("index_k_pages" in p for p in r["problems"]), r["problems"])

    def test_the_captured_steps_index_pages_are_not_used(self):
        # the cached steps' index keys at positions written by the kernel differ from the capture: a judge that fell
        # back to the captured pages would fail the correct kernel
        _, kern, cases = self.fixture()
        recs = record(cases, kern, self.lay())
        cached = [c for c in recs["configs"][0]["ranks"][0]["calls"] if c["seq"] == "cached" and c["step"] == 2]
        live = cached[0]["kv"]["window_fields"][0]["index_k_pages"]
        cap = self.steps[cached[0]["src"]]["extra"]["kv_window"][0]["index_k_pages"]
        self.assertFalse(torch.equal(live, cap))
        ex = SP._extra(SP.ProbeSession(self.task), cached[0], 0)
        self.assertTrue(torch.equal(ex["kv_window"][0]["index_k_pages"], live))

    def test_the_memo_key_covers_the_index_pages(self):
        a = {"kv_window": [{"pages": torch.zeros(2), "index_k_pages": torch.zeros(2, dtype=torch.uint8)}]}
        b = {"kv_window": [{"pages": torch.zeros(2), "index_k_pages": torch.ones(2, dtype=torch.uint8)}]}
        self.assertNotEqual(SP._hash(*SP._kv_tensors(a)), SP._hash(*SP._kv_tensors(b)))

    def test_a_windowed_index_k_layer_is_refused(self):
        env, _, cases = self.fixture()
        kvo = env.decode_kv([{"seq_len": 6, "first_block": 0, "pages": None}])
        with self.assertRaises(ValueError):
            SP._sgl_window_fields(cases._C, kvo, [{"seq_len": 6, "first_block": 2, "base": 0, "n": 4}])


if __name__ == "__main__":
    unittest.main()
