"""CPU tests of the O2 runnable draft of the sparse latent attention stage (contract_ref_emit_attn) on synthetic
facts and tensors (hidden 128, head 80 = 64 nope + 16 rope, 2 local heads, TP 2, window 8; compress ratio 8
without / 4 with an indexer of 4 heads x 32, top-4): the generated stage function equals the direct
``ref_stage_lib`` chain (window only, compressor only, compressor + indexer; group end and not), the rows the
current token writes are the reference's own (the captured bytes there are garbage), the split count follows
the backend heuristic (a test-local statement of the rule, on the device's recorded CU count; no per-arch
default), missing facts / table parameters keep the stub, the indexer adopts the captured native rows only for
ties (never as the selection), the selected entries are walked in ascending order, the step's own index key is
read in the reader's fp8 flavour, the head weights are folded in fp32, and the numerics terms have their
stated values. Backend table names come from the recipe's native list (no model name in this file)."""

import copy
import json
import math
import os
import shutil
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import torch  # noqa: E402

import contract_ref_emit as RE  # noqa: E402
import contract_ref_emit_attn as RA  # noqa: E402  (registers the family)
import layer_capture as LC  # noqa: E402
import ref_stage_lib as L  # noqa: E402

HID, NOPE, ROPE, QB, NH, QL, TP, WIN, OL = 128, 64, 16, 32, 2, 128, 2, 8, 128
HD = NOPE + ROPE
ROW = NOPE + 2 * ROPE + 8            # 2 UE8M0 scale bytes padded to 8
IH, ID, TOPK = 4, 32, 4
EPS = 1e-6
FNUZ, OCP = "fp8_e4m3fnuz", "fp8_e4m3"
RECIPE = json.load(open(os.path.join(os.path.dirname(os.path.join(os.path.dirname(_HERE), "scripts")), "knowledge", "contract_recipes",
                                     "attn_sparse_latent.json")))


def _ref_weights(variant):
    for st in RECIPE["stages"]:
        w = st.get("when")
        w = [w] if isinstance(w, str) else list(w or [])
        if (variant == "swa" and w == ["!has_compressor"]) or (variant == "hca" and w == ["has_compressor", "!has_indexer"]) \
                or (variant == "csa" and w == ["has_compressor", "has_indexer"]):
            return {k: ("attn.attn_sink" if v == "$sink_weight" else v) for k, v in st["ref_weights"].items()}
    raise KeyError(variant)


def _recipe_native():
    """[[backend table, op], ...] of the indexer variant (the widest native list) as the recipe names them."""
    for st in RECIPE["stages"]:
        if st.get("when") == ["has_compressor", "has_indexer"]:
            return [[n["backend"], n["op"]] for n in st["native"]]
    raise KeyError("indexer variant")


NATIVE = _recipe_native()
TABLE_OF = {op: be for be, op in NATIVE}          # op -> backend table name


def _tables(tmp, edit=None, tile=None):
    """The real backend tables with the record layout scaled to the synthetic head (64 + 16, blocks of 32);
    ``tile``: a smaller decode tile (more splits, so the walk order matters)."""
    os.makedirs(os.path.join(tmp, "vllm"), exist_ok=True)
    for name in sorted(set(TABLE_OF.values())):
        t = json.load(open(os.path.join(RE.TABLES_ROOT, "vllm", f"{name}.json")))
        if name == TABLE_OF["sparse_mla_decode"]:
            ref = t["ops"]["sparse_mla_decode"]["ref"]
            ref["record"]["value"] = {"nope": NOPE, "rope": ROPE, "quant_block": QB, "row_bytes": ROW}
            if tile:
                ref["tile"]["value"] = tile
        if edit:
            edit(name, t)
        json.dump(t, open(os.path.join(tmp, "vllm", f"{name}.json"), "w"))
    return tmp


def _rule_splits(base, main, extra, cu=304, tile=32, top=16, mu=0.04):
    """The split rule as the backend table's split_heuristic fact states it (written here independently)."""
    def waves(s):
        return math.ceil(base * s / cu)

    def iters(s):
        return sum(math.ceil(math.ceil(n / s) / tile) for n in (main, extra) if n > 0)
    costs = {s: waves(s) * (1 / s + mu) for s in range(1, top + 1)}
    low = min(costs.values())
    best = next(s for s in sorted(costs) if costs[s] <= low + 1e-9)       # the first minimum
    if best > 1 and (main > 0 or extra > 0):
        for s in range(1, best):
            if waves(s) == waves(best) and iters(s) == iters(best):
                return s
    return best


def _extra_width(variant):
    return TOPK if variant == "csa" else 128 * math.ceil(math.ceil(1000 / 8) / 128) if variant == "hca" else 0


# ---------------------------------------------------------------------------
# synthetic layer
# ---------------------------------------------------------------------------

def _fp8(shape, g, scale=1.0):
    return (torch.randn(*shape, generator=g) * scale).clamp(-200, 200).to(torch.float8_e4m3fnuz)


def _weights(variant, ratio, r):
    g = torch.Generator().manual_seed(100 + r)
    w = {"attn.fused_wqa_wkv.weight": L.shuffle_bpreshuffle(_fp8([QL + HD, HID], g, 8)),
         "attn._wqa_wkv_scale": torch.full([2, 1], 2.0 ** -9),
         "attn.q_norm.weight": (torch.rand(QL, generator=g) + 0.5).to(torch.bfloat16),
         "attn.kv_norm.weight": (torch.rand(HD, generator=g) + 0.5).to(torch.bfloat16),
         "attn.wq_b.weight": _fp8([NH * HD, QL], g, 8), "attn.wq_b.weight_scale_inv": torch.full([2, 1], 2.0 ** -8),
         "attn.wo_a.weight": _fp8([OL, NH * HD], g, 8), "attn.wo_a.weight_scale_inv": torch.full([1, 2], 2.0 ** -8),
         "attn.wo_b.weight": L.shuffle_bpreshuffle(_fp8([HID, OL], g, 8)), "attn._wo_b_scale": torch.full([1, 1], 2.0 ** -8),
         "attn.attn_sink": torch.randn(NH, generator=g),
         "attn.rotary_emb.cos_sin_cache": _cos_sin()}
    if ratio:
        coff = 2 if ratio == 4 else 1
        for m, d in (("attn.compressor", HD),) + ((("attn.indexer.compressor", ID),) if variant == "csa" else ()):
            w[f"{m}.fused_wkv_wgate.weight"] = (torch.randn(2 * coff * d, HID, generator=g) * 0.05).to(torch.bfloat16)
            w[f"{m}.ape"] = torch.randn(ratio, coff * d, generator=g)
            w[f"{m}.norm.weight"] = (torch.rand(d, generator=g) + 0.5).to(torch.bfloat16)
    if variant == "csa":
        w["attn.indexer.wq_b.weight"] = _fp8([IH * ID, QL], g, 8)
        w["attn.indexer.wq_b.weight_scale_inv"] = torch.full([1, 1], 2.0 ** -8)
        w["attn.indexer.weights_proj.weight"] = (torch.randn(IH, HID, generator=g) * 0.1).to(torch.bfloat16)
    return w


def _cos_sin(n=64):
    pos = torch.arange(n, dtype=torch.float64)[:, None]
    inv = 1.0 / (10000 ** (torch.arange(0, ROPE, 2, dtype=torch.float64) / ROPE))
    ang = pos * inv[None]
    return torch.cat([ang.cos(), ang.sin()], -1).float()


def _block_pages(records, bs, data_bytes):
    """Token-layout records [n, R] -> block-layout pages [n / bs, bs, R] (all data, then all scales)."""
    n, R = records.shape
    pages = []
    for b in range(n // bs):
        rec = records[b * bs:(b + 1) * bs]
        flat = torch.cat([rec[:, :data_bytes].reshape(-1), rec[:, data_bytes:].reshape(-1)])
        pages.append(flat.reshape(bs, R))
    return torch.stack(pages)


def _mla_records(n, g, fmt, fp8_max):
    return L.ds_mla_encode(torch.randn(n, HD, generator=g), nope=NOPE, rope=ROPE, quant_block=QB, fmt=fmt,
                           fp8_max=fp8_max)


def _key_records(n, g):
    """Index keys as the writer stores them: e4m3fn bytes (some 0x80: NaN when read as e4m3fnuz), fp32 scale."""
    v = torch.randn(n, ID, generator=g).clamp(-3, 3).to(torch.float8_e4m3fn).view(torch.uint8)
    v[1, 3] = 0x80
    s = torch.full([n], 2.0 ** -3, dtype=torch.float32).view(torch.uint8).reshape(n, 4)
    return torch.cat([v, s], -1)


class Session:
    """contract_stage.Session's surface: per-rank weights and per-step extras."""

    def __init__(self, variant, ratio, p, native_ids=None):
        self.tp, self.ranks, self.meta = TP, list(range(TP)), {}
        self._w = {r: _weights(variant, ratio, r) for r in self.ranks}
        g = torch.Generator().manual_seed(7)
        caches = []
        bs = 4
        nwin = -(-(p + 1) // bs) * bs
        recs = _mla_records(nwin, g, FNUZ, 224.0)
        recs[p] = 0x55                                   # the captured row of the current token: garbage
        first = (max(0, p - WIN + 1)) // bs
        caches.append({"key": "l.attn.swa_cache", "path": "attn.swa_cache_layer", "entries_per_block": bs,
                       "kv_window": [{"pages": _block_pages(recs, bs, NOPE + 2 * ROPE)[first:], "first_block": first,
                                      "seq_len": p + 1}]})
        if ratio:
            n = (p + 1) // ratio
            ne = max(4, -(-n // 4) * 4)
            crec = _mla_records(ne, g, OCP, 448.0)
            if (p + 1) % ratio == 0:
                crec[n - 1] = 0x33                       # this step's own entry: garbage in the capture
            caches.append({"key": "l.attn", "path": "attn", "entries_per_block": 4,
                           "kv_window": [{"pages": _block_pages(crec, 4, NOPE + 2 * ROPE), "first_block": 0,
                                          "seq_len": p + 1}]})
            coff = 2 if ratio == 4 else 1
            mods = [("attn.compressor", HD)] + ([("attn.indexer.compressor", ID)] if variant == "csa" else [])
            for m, d in mods:
                sbs = 4
                ns = -(-(p + 1) // sbs) * sbs
                rows = torch.randn(ns, 2 * coff * d, generator=g)
                rows[p] = float("nan")                   # the captured state row of p: never read
                f0 = max(0, p - ratio * coff + 1) // sbs
                caches.append({"key": f"l.{m}.state_cache", "path": f"{m}.state_cache", "entries_per_block": sbs,
                               "kv_window": [{"pages": rows.reshape(-1, sbs, 2 * coff * d)[f0:], "first_block": f0,
                                              "seq_len": p + 1}]})
            if variant == "csa":
                krec = _key_records(ne, g)
                caches.append({"key": "l.attn.indexer.k_cache", "path": "attn.indexer.k_cache", "entries_per_block": 4,
                               "kv_window": [{"pages": _block_pages(krec, 4, ID), "first_block": 0, "seq_len": p + 1}]})
        self._extra = {"kv_caches": caches}
        if native_ids is not None:
            self._extra["index_sets"] = {"topk_indices_buffer": {"ids": native_ids}}

    def w(self, r, name):
        return self._w[r][name]

    def extra(self, r, i):
        return self._extra


def _summary(variant, ratio):
    kv = [{"key": "l.attn.swa_cache", "path": "attn.swa_cache_layer", "block_size": 4, "tokens_per_entry": 1,
           "window": WIN, "dtype": "uint8", "record_fmt": None, "page_shape": [4, ROW]}]
    if ratio:
        coff = 2 if ratio == 4 else 1
        kv.append({"key": "l.attn", "path": "attn", "block_size": 4 * ratio, "tokens_per_entry": ratio, "window": None,
                   "dtype": "uint8", "record_fmt": "fp8_ds_mla", "page_shape": [4, ROW]})
        kv.append({"key": "l.attn.compressor.state_cache", "path": "attn.compressor.state_cache", "block_size": 4,
                   "tokens_per_entry": 1, "window": max(8, ratio * coff), "dtype": "float32", "record_fmt": None,
                   "page_shape": [4, 2 * coff * HD]})
        if variant == "csa":
            kv.append({"key": "l.attn.indexer.k_cache", "path": "attn.indexer.k_cache", "block_size": 16,
                       "tokens_per_entry": ratio, "window": None, "dtype": "uint8", "record_fmt": None,
                       "page_shape": [4, ID + 4]})
            kv.append({"key": "l.attn.indexer.compressor.state_cache", "path": "attn.indexer.compressor.state_cache",
                       "block_size": 4, "tokens_per_entry": 1, "window": 8, "dtype": "float32", "record_fmt": None,
                       "page_shape": [4, 2 * coff * ID]})
    return kv


def _setup(variant="csa", ratio=4, **over):
    w = _weights(variant, ratio, 0)
    wi = {n: [list(t.shape), str(t.dtype).replace("torch.", ""), []] for n, t in w.items()}
    call = {"args": [{"shape": [1], "dtype": "int64"}, {"shape": [1, HID], "dtype": "bfloat16"}, None], "kwargs": {},
            "out": {"shape": [1, HID], "dtype": "bfloat16"}}
    F = {"hidden": HID, "hd": HD, "rope_dim": ROPE, "nh": NH, "eps": EPS, "attn_scale": HD ** -0.5, "tp": TP,
         "widths": [1], "gfx": "gfx942", "model_dtype": "bf16", "has_compressor": bool(ratio),
         "has_indexer": variant == "csa", "compress_ratio": ratio, "index_topk": TOPK, "max_model_len": 1000,
         "cu_count": None, "device_cu_count": 304, "sliding_window": WIN, "ar_round": "trunc",
         "kv_caches": _summary(variant, ratio), "weight_index": wi,
         "meta": {"index_sets": {"topk_indices_buffer": {"writers": ["attn.indexer.indexer_op"], "width": TOPK}}},
         "capture_args": {"attn": [call]},
         "_captured_boundary": lambda role: "attn" if role == "self_attn" else role}
    F.update(over)
    st = {"id": "attn", "tp": TP, "native_op": "sparse latent attention",
          "inputs": [{"name": "positions", "dtype": "int64"}, {"name": "ln1_out", "dtype": "bf16"}],
          "outputs": [{"name": "attn_out", "dtype": "bf16"}], "weights": sorted(w), "kv": True,
          "allreduce": {"round": "trunc"}}
    specs = {"attn": {"recipe": "attn_sparse_latent", "native": NATIVE, "ref_weights": _ref_weights(variant)}}
    checks = [{"name": "self_attn", "stages": ["attn"], "boundary": "self_attn"}]
    return F, st, specs, checks


def _emit(variant="csa", ratio=4, tables=None, **over):
    F, st, specs, checks = _setup(variant, ratio, **over)
    ctx = RE.Ctx(F, [st], checks, specs, tables_root=tables)
    return RE.emit_stage(ctx, "attn")


def _exec(code):
    ns = {"L": L, "torch": torch, "LC": LC, "REPORT": {}, "_W": lambda S, r: (lambda n: S.w(r, n))}
    exec(compile(code, "<draft>", "exec"), ns)
    return ns


def _inputs(p):
    g = torch.Generator().manual_seed(3)
    return {r: {"positions": torch.tensor([p]), "ln1_out": torch.randn(1, HID, generator=g).to(torch.bfloat16)}
            for r in range(TP)}


# ---------------------------------------------------------------------------
# the direct ref_stage_lib chain (written out, independent of the generated text)
# ---------------------------------------------------------------------------

def _bpre(x, w_shuffled, s):
    return L.round_to(L.fp8_block_linear(x, L.unshuffle_bpreshuffle(w_shuffled), s, (128, 128), fmt=FNUZ,
                                         act_group=128, scale_op="mul_recip", q_op="mul_recip", eps=1e-10), "bf16")


def _decode_block(pages, fmt):
    return L.ds_mla_decode(pages, nope=NOPE, rope=ROPE, quant_block=QB, fmt=fmt).reshape(-1, HD)


def _pool(S, r, x, p, m, ratio, d, cs):
    W = S._w[r]
    coff = 2 if ratio == 4 else 1
    ks = L.round_to(L.linear(x, W[f"{m}.fused_wkv_wgate.weight"]), "fp32")[0]
    own = torch.cat([ks[:coff * d], L.round_to(ks[coff * d:] + W[f"{m}.ape"].double()[p % ratio], "fp32")])
    e = next(c for c in S._extra["kv_caches"] if c["path"] == f"{m}.state_cache")["kv_window"][0]
    rows = e["pages"].double().reshape(-1, 2 * coff * d)
    e0 = e["first_block"] * 4
    first = max(0, p - ratio * coff + 1)
    grp = torch.cat([rows[first - e0:p - e0], own[None]])
    pooled = L.compress_pool(grp[:, :coff * d], grp[:, coff * d:], ratio=ratio, overlap=coff == 2)
    normed = L.rmsnorm(pooled[None], W[f"{m}.norm.weight"], EPS)
    return L.round_to(L.rope_tail(normed, torch.tensor([(p // ratio) * ratio]), cs, ROPE), "fp32")[0]


def _own_key(S, r, x, p, ratio, cs):
    """The step's own index key at a group end: (e4m3fn bytes [ID] as written, fp32 scale)."""
    e = L.round_to(_pool(S, r, x, p, "attn.indexer.compressor", ratio, ID, cs), "bf16")
    qv, ex = L.ue8m0_quant(e, OCP, fp8_max=448.0)
    return qv.float().to(torch.float8_e4m3fn).view(torch.uint8), 2.0 ** float(ex[0])


def _index_q_and_weights(W, x, qr_q, pos, cs):
    iq = L.round_to(qr_q @ L.dequant_block(W["attn.indexer.wq_b.weight"],
                                           W["attn.indexer.wq_b.weight_scale_inv"]).t(), "bf16")
    iq = L.round_to(L.rope_tail(iq.reshape(1, IH, ID), pos, cs, ROPE), "bf16")[0]
    qv, qe = L.ue8m0_quant(iq, FNUZ, fp8_max=224.0)
    wts = L.round_to(L.linear(x, W["attn.indexer.weights_proj.weight"]), "bf16")[0]
    wts = L.round_to(L.round_to(L.round_to(wts * 2.0 ** qe[..., 0].double(), "fp32") * float(torch.tensor(
        ID ** -0.5, dtype=torch.float32)), "fp32") * float(torch.tensor(IH ** -0.5, dtype=torch.float32)), "fp32")
    return qv, wts


def _direct(S, X, variant, ratio, splits, adopted=None, tile=32, order="ascending", picks=None):
    parts = []
    for r in S.ranks:
        W, x, pos = S._w[r], X[r]["ln1_out"], X[r]["positions"]
        p = int(pos[0])
        cs = W["attn.rotary_emb.cos_sin_cache"]
        qrkv = _bpre(x, W["attn.fused_wqa_wkv.weight"], W["attn._wqa_wkv_scale"])
        qr, kv = qrkv[:, :QL], qrkv[:, QL:]
        qr_q = L.act_quant_fp8(L.rmsnorm(qr, W["attn.q_norm.weight"], EPS), 128, FNUZ, scale_op="mul_recip",
                               q_op="mul_recip")
        q = L.round_to(qr_q @ L.dequant_block(W["attn.wq_b.weight"], W["attn.wq_b.weight_scale_inv"]).t(), "bf16")
        q = q.reshape(1, NH, HD)
        q = L.round_to(L.rope_tail(q * (q.pow(2).mean(-1, keepdim=True) + EPS).rsqrt(), pos, cs, ROPE), "bf16")[0]
        kr = L.round_to(L.rope_tail(L.round_to(L.rmsnorm(kv, W["attn.kv_norm.weight"], EPS), "bf16"), pos, cs, ROPE),
                        "bf16")
        own = L.ds_mla_decode(L.ds_mla_encode(kr, nope=NOPE, rope=ROPE, quant_block=QB, fmt=FNUZ, fp8_max=224.0),
                              nope=NOPE, rope=ROPE, quant_block=QB, fmt=FNUZ, layout="token")[0]
        sw = S._extra["kv_caches"][0]["kv_window"][0]
        rows = _decode_block(sw["pages"], FNUZ)
        s0 = sw["first_block"] * 4
        segs = [torch.cat([rows[max(0, p - WIN + 1) - s0:p - s0], own[None]])]
        if ratio:
            n = (p + 1) // ratio
            ce = next(c for c in S._extra["kv_caches"] if c["path"] == "attn")["kv_window"][0]
            comp = _decode_block(ce["pages"], OCP)[:n].clone()
            ikey = None
            if (p + 1) % ratio == 0:
                ent = _pool(S, r, x, p, "attn.compressor", ratio, HD, cs)
                rec = L.ds_mla_encode(ent[None], nope=NOPE, rope=ROPE, quant_block=QB, fmt=OCP, fp8_max=448.0)
                comp[n - 1] = L.ds_mla_decode(rec, nope=NOPE, rope=ROPE, quant_block=QB, fmt=OCP, layout="token")[0]
                if variant == "csa":
                    kb, ks = _own_key(S, r, x, p, ratio, cs)
                    ikey = kb.view(torch.float8_e4m3fnuz).double() * ks       # read as the reader does
            if variant == "csa" and n > TOPK:
                qv, wts = _index_q_and_weights(W, x, qr_q, pos, cs)
                ke = next(c for c in S._extra["kv_caches"] if c["path"] == "attn.indexer.k_cache")["kv_window"][0]
                keys = L.fp8_rows_decode(ke["pages"], dim=ID, fmt=FNUZ)[0].reshape(-1, ID)[:n].clone()
                if ikey is not None:
                    keys[n - 1] = ikey
                sc = L.indexer_scores(qv, keys, wts, relu_nan="maxnum")
                nat = L.native_index_rows(S._extra, "topk_indices_buffer")
                ids, ad = L.topk_ties(sc, TOPK, tie_rel=0.0, native_ids=None if nat is None else nat[:1])
                if adopted is not None:
                    adopted[r] = int(ad.sum())
                sel = ids.reshape(-1).sort(descending=order != "ascending").values
                if picks is not None:
                    picks[r] = sorted(sel.tolist())
                comp = comp[sel]
            segs.append(comp)
        o = L.split_decode_attention(q, [(s[:, None], s[:, None]) for s in segs], scale=HD ** -0.5,
                                     sinks=W["attn.attn_sink"][:NH], p_fmt="bf16", tile=tile, splits=splits,
                                     nan_keys_zero=True)
        o = L.round_to(L.inverse_rope(o[None], pos, cs, ROPE), "bf16")
        woa = L.round_to(L.dequant_block(W["attn.wo_a.weight"], W["attn.wo_a.weight_scale_inv"]), "bf16")
        z = L.round_to(L.grouped_linear(o.reshape(1, -1), woa, 1), "bf16")
        parts.append(_bpre(z, W["attn.wo_b.weight"], W["attn._wo_b_scale"]))
    return L.round_to(L.allreduce(parts, partial_fmt="bf16"), "bf16", "trunc")


class AttnFamilyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        _tables(cls.tmp)
        cls.tmp2 = tempfile.mkdtemp()
        _tables(cls.tmp2, tile=2)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)
        shutil.rmtree(cls.tmp2, ignore_errors=True)

    def _run(self, variant, ratio, p, native_ids=None, tables=None, S=None):
        code = _emit(variant, ratio, tables=tables or self.tmp)
        ns = _exec(code.defs)
        S = S or Session(variant, ratio, p, native_ids)
        X = _inputs(p)
        got = eval(code.ref, ns, {"S": S, "i": 0, "X": X, "r": 0})
        return code, ns, S, X, got

    def test_generated_chain_equals_the_direct_helper_calls(self):
        cases = [("swa", 0, 20), ("hca", 8, 21), ("hca", 8, 23), ("csa", 4, 21), ("csa", 4, 23), ("csa", 4, 11)]
        for variant, ratio, p in cases:
            with self.subTest(variant=variant, p=p):
                code, ns, S, X, got = self._run(variant, ratio, p)
                splits = _rule_splits(1, WIN, _extra_width(variant))
                self.assertEqual(ns["_attn_C"]["dec"]["splits"], splits)
                want = _direct(S, X, variant, ratio, splits)
                self.assertEqual(len(got), 1)
                self.assertTrue(torch.equal(got[0], want), float((got[0] - want).abs().max()))
                self.assertTrue(bool(torch.isfinite(got[0]).all()))
                self.assertEqual(code.ref, "attn(S, i, X)")

    def test_rows_the_step_writes_are_the_references_own(self):
        # the captured bytes of the current window row / the closing compressed entry are garbage: the result
        # does not depend on them
        for variant, ratio, p in (("swa", 0, 20), ("hca", 8, 23), ("csa", 4, 23)):
            with self.subTest(variant=variant):
                code, ns, S, X, got = self._run(variant, ratio, p)
                S2 = Session(variant, ratio, p)
                for c in S2._extra["kv_caches"]:
                    if c["path"] in ("attn.swa_cache_layer", "attn"):
                        c["kv_window"][0]["pages"] = c["kv_window"][0]["pages"].clone()
                sw = S2._extra["kv_caches"][0]["kv_window"][0]
                bs = 4
                b, j = p // bs - sw["first_block"], p % bs
                flat = sw["pages"][b].reshape(-1)
                flat[j * (NOPE + 2 * ROPE):(j + 1) * (NOPE + 2 * ROPE)] = 0x7E
                again = eval(code.ref, _exec(code.defs), {"S": S2, "i": 0, "X": X, "r": 0})
                self.assertTrue(torch.equal(got[0], again[0]))

    def test_split_count_follows_the_backend_heuristic(self):
        h = dict(cu=304, block_k=32, max_splits=16, wave_cost=0.04)
        self.assertEqual(RA.decode_num_splits(1, 1, 128, 0, **h), 4)          # window only: 128 / 4 = one tile
        self.assertEqual(RA.decode_num_splits(1, 1, 128, 512, **h), 16)       # + a 512-wide index buffer
        self.assertEqual(RA.decode_num_splits(1, 1, 128, 1152, **h), 12)      # + the c128a graph buffer: snapped
        self.assertEqual(RA.decode_num_splits(224, 1, 128, 0, cu=256, block_k=32, max_splits=16, wave_cost=0.04), 1)
        self.assertEqual(RA.decode_num_splits(304, 1, 128, 0, **h), 1)
        # the module against the test's own statement of the rule, over a grid
        for cu in (8, 80, 228, 304):
            for base in (1, 2, 3, 7, 24, 40, 100, 300):
                for m, e in ((128, 0), (128, 512), (64, 300), (8, 4), (0, 0), (128, 1152), (33, 0)):
                    self.assertEqual(RA.decode_num_splits(base, 1, m, e, cu=cu, block_k=32, max_splits=16,
                                                          wave_cost=0.04), _rule_splits(base, m, e, cu=cu),
                                     (cu, base, m, e))
        # the emitted constant: window 8 and the variant's extra buffer width on the device's CU count
        for variant, ratio in (("swa", 0), ("csa", 4), ("hca", 8)):
            code = _emit(variant, ratio, tables=self.tmp)
            self.assertEqual(code.report["splits"], _rule_splits(1, WIN, _extra_width(variant)))
            self.assertEqual(_exec(code.defs)["_attn_C"]["dec"]["splits"], code.report["splits"])
            self.assertEqual((code.report["cu_count"], code.report["cu_count_source"]), (304, "fact device_cu_count"))
        # meta.cu_count wins over the plan's device count
        r = _emit("swa", 0, tables=self.tmp, cu_count=8).report
        self.assertEqual((r["splits"], r["cu_count_source"]), (_rule_splits(1, WIN, 0, cu=8), "fact cu_count"))
        # a different part of the same arch (another CU count) gets its own split count, not an arch default
        self.assertEqual(_emit("csa", 4, tables=self.tmp, device_cu_count=1).report["splits"],
                         _rule_splits(1, WIN, TOPK, cu=1))

    def test_no_cu_count_keeps_the_stub(self):
        # the CU count is a device property: without a recorded one there is no split count (no per-arch value)
        with self.assertRaisesRegex(RE.Gap, "CU count"):
            _emit("swa", 0, tables=self.tmp, cu_count=None, device_cu_count=None)
        t = json.load(open(os.path.join(RE.TABLES_ROOT, "vllm", TABLE_OF["sparse_mla_decode"] + ".json")))
        self.assertNotIn("cu_count", t["ops"]["sparse_mla_decode"]["ref"])

    def test_missing_or_disagreeing_facts_keep_the_stub(self):
        F, _, _, _ = _setup()
        wi_bad = dict(F["weight_index"], **{"attn.wo_a.weight": [[OL, NH * HD - 16], "float8_e4m3fnuz", []]})
        wi_ix = dict(F["weight_index"], **{"attn.indexer.weights_proj.weight": [[IH + 1, HID], "bfloat16", []]})
        cases = {
            "hd": dict(hd=None), "widths": dict(widths=[1, 2]), "attn_scale": dict(attn_scale=0.1),
            "o_a shape": dict(weight_index=wi_bad), "index heads": dict(weight_index=wi_ix),
            "no index set": dict(meta={}), "window": dict(sliding_window=16),
            "no window cache": dict(kv_caches=[c for c in F["kv_caches"] if c["path"] != "attn.swa_cache_layer"]),
            "no state cache": dict(kv_caches=[c for c in F["kv_caches"] if "compressor" not in c["path"]]),
            "key row bytes": dict(kv_caches=[dict(c, page_shape=[4, ID + 8]) if c["path"] == "attn.indexer.k_cache"
                                             else c for c in F["kv_caches"]]),
            "compress_ratio": dict(compress_ratio=None), "gfx": dict(gfx="gfx950"), "tp": dict(tp=4),
            "no call": dict(capture_args={}),
            "model dtype": dict(model_dtype="fp16"),
        }
        for what, over in cases.items():
            with self.subTest(what):
                with self.assertRaises(RE.Gap):
                    _emit("csa", 4, tables=self.tmp, **over)

    def test_sizes_come_from_weight_shapes_and_roles_not_config_keys(self):
        # no model config at all: groups / o rank from the o_a / o_b shapes, index heads / dim from the indexer's
        # weights_proj and compressor norm, the rotary cache from the recipe role
        F, st, specs, checks = _setup("csa", 4)
        self.assertNotIn("cfg", F)
        code = RE.emit_stage(RE.Ctx(F, [st], checks, specs, tables_root=self.tmp), "attn")
        C = _exec(code.defs)["_attn_C"]
        self.assertEqual((C["groups"], C["o_b_k"], C["sel"]["heads"], C["sel"]["dim"]), (1, OL, IH, ID))
        self.assertEqual(C["names"]["rotary"], "attn.rotary_emb.cos_sin_cache")
        # without the recipe's rotary role the stage stays a stub
        specs2 = copy.deepcopy(specs)
        del specs2["attn"]["ref_weights"]["rotary"]
        with self.assertRaisesRegex(RE.Gap, "rotary"):
            RE.emit_stage(RE.Ctx(F, [st], checks, specs2, tables_root=self.tmp), "attn")
        src = open(RA.__file__).read()
        for key in ("o_groups", "o_lora_rank", "index_n_heads", "index_head_dim", "cos_sin_cache", '"cfg"'):
            self.assertNotIn(key, src)

    def test_missing_table_parameters_keep_the_stub(self):
        drops = [("sparse_mla_decode", "tile"), ("sparse_mla_decode", "swa_fp8_max"),
                 ("sparse_mla_decode", "extra_width"), ("sparse_mla_decode", "q_b_out_fmt"),
                 ("compress", "overlap_ratios"), ("index_topk", "relu_nan"), ("index_topk", "tie_rel"),
                 ("linear", "act_q_op")]
        for op, key in drops:
            with self.subTest(key):
                tmp = tempfile.mkdtemp()
                self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)

                def edit(n, t, op=op, key=key):
                    if n == TABLE_OF[op]:
                        del t["ops"][op]["ref"][key]
                _tables(tmp, edit)
                with self.assertRaisesRegex(RE.Gap, key):
                    _emit("csa", 4, tables=tmp)

    def test_table_ref_citations_resolve_in_their_op(self):
        for name in sorted(set(TABLE_OF.values())):
            t = json.load(open(os.path.join(RE.TABLES_ROOT, "vllm", f"{name}.json")))
            for op, body in t["ops"].items():
                ids = {f["id"] for f in body.get("facts") or []}
                for k, v in (body.get("ref") or {}).items():
                    if isinstance(v, dict) and "facts" in v:
                        with self.subTest(table=name, op=op, param=k):
                            self.assertTrue(v["facts"])
                            self.assertEqual([f for f in v["facts"] if f not in ids], [])

    def test_q_b_output_format_is_its_own_parameter(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        _tables(tmp, lambda n, t: t["ops"]["sparse_mla_decode"]["ref"]["q_b_out_fmt"].update(value="fp32")
                if n == TABLE_OF["sparse_mla_decode"] else None)
        C = _exec(_emit("csa", 4, tables=tmp).defs)["_attn_C"]
        self.assertEqual((C["mats"]["q_b"]["out"], C["mats"]["index_q_b"]["out"]), ("fp32", "fp32"))
        self.assertEqual((C["mats"]["qkv"]["out"], C["mats"]["o_b"]["out"]), ("bf16", "bf16"))

    def test_selected_entries_are_walked_in_ascending_order(self):
        # with a 2-key tile the decode splits (4 splits, one selected entry each): which entry shares a split
        # with which window rows changes the bf16 P roundings, so the walk order shows in the output
        p = 21
        code, ns, S, X, got = self._run("csa", 4, p, tables=self.tmp2)
        splits = _rule_splits(1, WIN, TOPK, tile=2)
        self.assertGreater(splits, 1)
        self.assertEqual(ns["_attn_C"]["dec"]["splits"], splits)
        up = _direct(S, X, "csa", 4, splits, tile=2)
        down = _direct(S, X, "csa", 4, splits, tile=2, order="descending")
        self.assertFalse(torch.equal(up, down))
        self.assertTrue(torch.equal(got[0], up))

    def test_own_index_key_is_read_in_the_readers_flavour(self):
        # at a group end the step's own key is recomputed: written e4m3fn, READ e4m3fnuz (half the value), like
        # every captured key. The other keys are copies of its bytes with scales f * s: the own key sits just
        # outside the top-4 when read correctly and inside it when read as written (twice the value).
        p, ratio = 23, 4                                  # 6 entries, the 6th closes now
        S = Session("csa", ratio, p)
        X = _inputs(p)
        W, x = S._w[0], X[0]["ln1_out"]
        cs = W["attn.rotary_emb.cos_sin_cache"]
        kb, ks = _own_key(S, 0, x, p, ratio, cs)
        self.assertFalse(bool((kb == 0x80).any()))        # precondition: no NaN byte in the own key
        qrkv = _bpre(x, W["attn.fused_wqa_wkv.weight"], W["attn._wqa_wkv_scale"])
        qr_q = L.act_quant_fp8(L.rmsnorm(qrkv[:, :QL], W["attn.q_norm.weight"], EPS), 128, FNUZ, scale_op="mul_recip",
                               q_op="mul_recip")
        qv, wts = _index_q_and_weights(W, x, qr_q, X[0]["positions"], cs)
        own = float(L.indexer_scores(qv, (kb.view(torch.float8_e4m3fnuz).double() * ks)[None], wts,
                                     relu_nan="maxnum")[0])
        self.assertNotEqual(own, 0.0)
        f = [0.6, 1.2, 1.5, 1.6, 1.7] if own > 0 else [1.7, 0.8, 0.6, 0.55, 0.5]
        kc = next(c for c in S._extra["kv_caches"] if c["path"] == "attn.indexer.k_cache")["kv_window"][0]
        recs = []
        for j in range(6):
            sc = torch.tensor([ks * (f[j] if j < 5 else 1.0)], dtype=torch.float32).view(torch.uint8)
            recs.append(torch.cat([kb, sc]))
        recs += [recs[0]] * 2
        kc["pages"] = _block_pages(torch.stack(recs), 4, ID)
        picks = {}
        code, ns, _, _, got = self._run("csa", ratio, p, S=S)
        want = _direct(S, X, "csa", ratio, _rule_splits(1, WIN, TOPK), picks=picks)
        self.assertTrue(torch.equal(got[0], want))
        self.assertNotIn(5, picks[0])                      # read as the reader does: the own key is out
        # sensitivity: read as written (x2) the own key would be selected
        scores = [own * fj for fj in f] + [2 * own]
        self.assertIn(5, sorted(range(6), key=lambda j: -scores[j])[:TOPK])

    def test_head_weights_are_folded_in_fp32(self):
        p = 21
        S = Session("csa", 4, p)
        X = _inputs(p)
        ns = _exec(_emit("csa", 4, tables=self.tmp).defs)
        W, x, pos = S._w[0], X[0]["ln1_out"], X[0]["positions"]
        cs = W["attn.rotary_emb.cos_sin_cache"]
        qrkv = _bpre(x, W["attn.fused_wqa_wkv.weight"], W["attn._wqa_wkv_scale"])
        qr_q = L.act_quant_fp8(L.rmsnorm(qrkv[:, :QL], W["attn.q_norm.weight"], EPS), 128, FNUZ, scale_op="mul_recip",
                               q_op="mul_recip")
        qv, hw = ns["_attn_index_query"](S, 0, x, pos, qr_q, cs)
        qv2, hw2 = _index_q_and_weights(W, x, qr_q, pos, cs)
        self.assertTrue(torch.equal(qv, qv2))
        self.assertTrue(torch.equal(hw, hw2))
        self.assertTrue(torch.equal(hw, hw.float().double()))          # every fold stored fp32

    def test_adoption_only_on_ties_and_never_the_native_rows(self):
        p = 21                                     # 5 entries, top 4, no group end
        splits = _rule_splits(1, WIN, TOPK)
        code, ns, S, X, own = self._run("csa", 4, p)
        adopted = {}
        _direct(S, X, "csa", 4, splits, adopted)
        self.assertEqual(adopted, {0: 0, 1: 0})
        # a native selection that differs from the reference's own ranking (no tie): not adopted
        for bogus in (torch.tensor([[0, 1, 2, 3]]), torch.tensor([[1, 2, 3, 4]]), torch.tensor([[-1, -1, -1, -1]])):
            _, ns2, _, _, got = self._run("csa", 4, p, native_ids=bogus)
            self.assertTrue(torch.equal(got[0], own[0]))
            self.assertEqual(ns2["REPORT"]["attn"][0], 0)
        # an exact tie at the k-th place (all five keys identical): the kernel's choice is adopted and counted
        S3 = Session("csa", 4, p, native_ids=torch.tensor([[0, 1, 2, 4]]))
        kc = next(c for c in S3._extra["kv_caches"] if c["path"] == "attn.indexer.k_cache")["kv_window"][0]
        pages = kc["pages"]
        for e in range(1, 5):
            pages[e // 4].reshape(-1)[(e % 4) * ID:(e % 4 + 1) * ID] = pages[0].reshape(-1)[:ID]
        ns3 = _exec(code.defs)
        got3 = eval(code.ref, ns3, {"S": S3, "i": 0, "X": X, "r": 0})
        ad = {}
        want3 = _direct(S3, X, "csa", 4, splits, ad)
        self.assertTrue(torch.equal(got3[0], want3))
        self.assertEqual(ad, {0: 1, 1: 1})
        self.assertEqual(ns3["REPORT"]["attn"][0], 2)
        # the reference's own tie order (lower ids) differs from the adopted one: the output follows the kernel
        S4 = Session("csa", 4, p, native_ids=torch.tensor([[0, 1, 2, 3]]))
        kc4 = next(c for c in S4._extra["kv_caches"] if c["path"] == "attn.indexer.k_cache")["kv_window"][0]
        kc4["pages"] = pages.clone()
        got4 = eval(code.ref, _exec(code.defs), {"S": S4, "i": 0, "X": X, "r": 0})
        self.assertFalse(torch.equal(got3[0], got4[0]))

    def test_nan_index_keys_score_zero_with_the_maxnum_relu(self):
        # key 1 holds an 0x80 byte (e4m3fn -0.0): read as e4m3fnuz it is NaN; the maxNum relu makes its logit 0
        S = Session("csa", 4, 21)
        kc = next(c for c in S._extra["kv_caches"] if c["path"] == "attn.indexer.k_cache")["kv_window"][0]
        keys = L.fp8_rows_decode(kc["pages"], dim=ID, fmt=FNUZ)[0].reshape(-1, ID)
        self.assertTrue(bool(torch.isnan(keys[1]).any()))
        q = torch.randn(IH, ID, dtype=torch.float64)
        sc = L.indexer_scores(q, keys[:5], torch.ones(IH, dtype=torch.float64), relu_nan="maxnum")
        self.assertEqual(float(sc[1]), 0.0)
        code = _emit("csa", 4, tables=self.tmp)
        self.assertIn("relu_nan", code.defs)
        self.assertIn("'relu_nan': 'maxnum'", code.defs)

    def test_native_replays_the_captured_call(self):
        code = _emit("csa", 4, tables=self.tmp)
        seen = {}

        class Attn:
            def __call__(self, *a, **kw):
                seen.update(args=a, kw=kw)
                return "out"

        class Layer:
            attn = Attn()

        ns = {"_attr": lambda o, d: getattr(o, d)}
        exec(code.native, ns)
        self.assertEqual(ns["_native_attn"](Layer(), "P", "X"), "out")
        self.assertEqual(seen["args"], ("P", "X", None))
        self.assertEqual(ns["_native_attn"](Layer(), "P", "X", kv=object()), "out")

    def test_numerics_are_derived(self):
        for variant, ratio in (("swa", 0), ("hca", 8), ("csa", 4)):
            with self.subTest(variant):
                code = _emit(variant, ratio, tables=self.tmp)
                n = code.numerics
                self.assertGreater(n["tol"], 0)
                text = " ".join(n["derivation"])
                for word in ("crossing", "max over", "safety", "fp8 group quant of z", "window record",
                             "|logit|", "block scale flips"):
                    self.assertIn(word, text)
                if ratio:
                    self.assertIn("compressed record", text)
                self.assertIn("does not tell those apart", code.defs)
        # the last store: trunc vs rne output rounding moves the tol by exactly 2 x (2u - u) of bf16 (x2 safety)
        C = _exec(_emit("csa", 4, tables=self.tmp).defs)["_attn_C"]
        t_trunc = RA.derive_numerics(C, hidden=HID, tp=TP, n_keys=WIN + TOPK, out_fmt="bf16")["tol"]
        t_rne = RA.derive_numerics(dict(C, ar_round="rne"), hidden=HID, tp=TP, n_keys=WIN + TOPK, out_fmt="bf16")["tol"]
        self.assertAlmostEqual(t_trunc - t_rne, 2 * 2.0 ** -8, places=12)

    def test_err_store_and_sum_terms(self):
        u = 2.0 ** -8
        # a dense difference below u: crossing fraction d / u, each off by one step 2u
        e = RA._Err(d=u / 4).store("bf16", "x")
        self.assertEqual((e.f, e.s, e.d), (0.25, 2 * u, 0.0))
        self.assertAlmostEqual(e.rms, 0.5 * 2 * u, places=15)
        # a sum spreads the crossings: dense sqrt(f) * s plus the sum's own term
        s = e.sum(L.Bound(1e-6, []), "dot")
        self.assertAlmostEqual(s.d, 0.5 * 2 * u + 1e-6, places=15)
        self.assertEqual(s.f, 0.0)
        # a dense difference at or above u: carried; with carried_rounding plus both sides' own rounding in
        # quadrature, and the stage tol states how much that would add
        self.assertEqual(RA._Err(d=2 * u).store("bf16", "y").d, 2 * u)
        c = RA._Err(d=2 * u, carried_rounding=True).store("bf16", "y")
        self.assertAlmostEqual(c.d, math.sqrt(4 * u * u + 2 * u * u / 3), places=15)
        self.assertIn("quadrature", " ".join(c.why))
        self.assertTrue(c.add(L.Bound(0.0, [])).sum(L.Bound(0.0, []), "s").cr)
        C = _exec(_emit("csa", 4, tables=self.tmp).defs)["_attn_C"]
        n = RA.derive_numerics(C, hidden=HID, tp=TP, n_keys=WIN + TOPK, out_fmt="bf16")
        alt = RA.derive_numerics(C, hidden=HID, tp=TP, n_keys=WIN + TOPK, out_fmt="bf16", carried_rounding=True)
        self.assertGreaterEqual(alt["tol"], n["tol"])
        self.assertIn(f"{alt['tol']:.4g}", n["derivation"][-1])
        # earlier crossings of a finer grid re-cross a coarser store with probability s / u
        f = RA._Err(f=0.5, s=u / 8).store("bf16", "z")
        self.assertAlmostEqual(f.f, 0.5 / 8, places=15)

    def test_hca_docstring_flags_the_unvalidated_group_end(self):
        self.assertIn("UNVALIDATED BRANCH", _emit("hca", 8, tables=self.tmp).defs)
        self.assertNotIn("UNVALIDATED BRANCH", _emit("csa", 4, tables=self.tmp).defs)

    def test_no_model_names_in_the_module_or_these_tests(self):
        import re
        v, f = "v", "4"
        pat = re.compile("deep" + "seek|ds" + v + f + r"|\b" + v + f + r"\b", re.I)
        for path in (RA.__file__, os.path.abspath(__file__)):
            hits = [ln for ln in open(path).read().splitlines() if pat.search(ln)]
            self.assertEqual(hits, [], path)


class DeviceCuCountFactTest(unittest.TestCase):
    """The CU count fact (contract_draft) and the gold fixture copies that keep the plan next to layers/."""

    def test_device_cu_count_from_meta_or_the_plan(self):
        import contract_draft as CD
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        task = os.path.join(tmp, "eval", "layers", "t")
        os.makedirs(task)
        self.assertIsNone(CD._device_cu_count(task, {}))
        json.dump({"device": {"gfx": "gfx942", "physical_cu_count": 228}},
                  open(os.path.join(tmp, "eval", "plan_draft.json"), "w"))
        self.assertEqual(CD._device_cu_count(task, {}), 228)
        self.assertEqual(CD._device_cu_count(task, {"cu_count": 80}), 80)
        json.dump({"device": {"physical_cu_count": 0}}, open(os.path.join(tmp, "eval", "plan_draft.json"), "w"))
        self.assertIsNone(CD._device_cu_count(task, {}))


if __name__ == "__main__":
    unittest.main()
