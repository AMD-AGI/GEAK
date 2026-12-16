"""CPU tests of the O2-G runnable draft of the GQA / MoE cut (contract_ref_emit_gqa, the generic additions of
contract_ref_emit and ref_stage_lib, contract_draft.emit_ref_stages) on a synthetic layer (hidden 256, 4 q / 2 kv
heads of 32, v 16, rotary 16, TP 2, 8 experts top-2, paged cache of block 4):

  * L.gather_strided_kv reads a sequence's K / V back through the backend table's kv_strides, for a
    [blocks, heads, block, qk + v] row layout (fp8 bytes) and an x-packed K half / dim-major V half (bf16);
  * every generated stage function equals the direct ref_stage_lib calls its template op_params describe:
    RMSNorm (fused add, sum stored bf16), the qkv / row-parallel GEMMs (partials stored, all-reduce rounded per
    the stage's round), the per-head q / k norm + neox rope + v multiply, paged decode attention (context from
    the pages, the current position from the stage's own write; never the captured row), the score router and
    the routed experts; an unvalidated variant keeps the stub (Gap);
  * the core binds a check's keyword-passed inputs, the name_edges contains rule (residual -> residual_in) and a
    decoder_residual LAYER without a Freeze io record (residual None -> the hidden input);
  * contract_draft.emit_ref_stages drafts the cut runnable only when the whole layer is, else the old seed
    exactly (the gap recorded); the assembled file runs its checks, LAYER and STAGE_IO (kv_ref) on a fake
    session."""

import copy
import os
import sys
import unittest
import unittest.mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import torch  # noqa: E402

import contract_draft as CD  # noqa: E402
import contract_ref_emit as RE  # noqa: E402
import ref_stage_lib as L  # noqa: E402

RE._load_families()
import contract_ref_emit_gqa as G  # noqa: E402

H, NH, NKV, HD, VHD, RD, TP, BS = 256, 4, 2, 32, 16, 16, 2, 4
E, K, MI = 8, 2, 32
AR = "rne"
QKV = NH * HD + NKV * HD + NKV * VHD
SCALE = HD ** -0.5
FP8 = "fp8_e4m3fnuz"
W_LN1, W_LN2 = "input_layernorm.weight", "post_attention_layernorm.weight"
W_QKV, W_O, W_CS = "self_attn.qkv_proj.weight", "self_attn.o_proj.weight", "self_attn.rotary_emb.cos_sin_cache"
W_QN, W_KN, W_SINK = "self_attn.q_norm.weight", "self_attn.k_norm.weight", "self_attn.attention_sink_bias"
W_GATE, W_BIAS = "mlp.gate.weight", "mlp.gate.e_score_correction_bias"
W13, W2 = "mlp.experts.routed_experts.w13_weight", "mlp.experts.routed_experts.w2_weight"
ROW = {"page": NKV * BS * (HD + VHD), "head": BS * (HD + VHD), "pos": HD + VHD, "v_offset": HD}
XPK = {"page": 2 * NKV * HD * BS, "head": HD * BS, "pos": 8, "v_offset": NKV * HD * BS, "x": 8, "x_stride": BS * 8,
       "v_pos": 1, "v_dim": BS}


def _p(name, dtype, shape):
    return {"name": name, "dtype": dtype, "shape": shape}


def _t(shape, dtype):
    return {"shape": list(shape), "dtype": dtype}


def _norm_tmpl(residual):
    return {"op": "rmsnorm", "backend": "vllm/ir_rms_norm", "resolve_ok": True, "deploy": {"residual": residual},
            "op_params": {"eps": 1e-6, "unit_offset": False, "weight_fmt": "bf16", "sum_fmt": "bf16", "norm_fmt": ""}}


def _lin_tmpl(**kw):
    op = {"weight_fmt": "bf16", "w_preshuffle": False, "bias_fmt": "", "acc": "fp32", "epilogue": ""}
    op.update(kw)
    return {"op": "linear", "backend": "vllm/unquantized_linear", "resolve_ok": True, "deploy": {"out_dtype": "bf16"},
            "op_params": op}


def _attn_op(fp8):
    return {"n_kv_heads": NKV, "kv_fmt": FP8 if fp8 else "bf16", "block_size": BS, "kv_strides": ROW if fp8 else XPK,
            "scale": SCALE, "tile": 4 if fp8 else 8, "segments": 2 if fp8 else 1, "window": 6 if fp8 else 0,
            "q_fmt": FP8 if fp8 else "", "p_fmt": FP8 if fp8 else "bf16", "sinks": fp8, "kv_write": "fold",
            "kv_scale": "div" if fp8 else "", "o_gate": "", "o_norm": "", "sink_fmt": "bf16" if fp8 else ""}


def _stages(fp8=True, first_layer=False, sigmoid=True):
    w = "[w,%d]"
    st = []
    if first_layer:
        st.append({"id": "input_norm", "tp": 1, "inputs": [_p("hidden", "bf16", w % H)],
                   "outputs": [_p("ln1_out", "bf16", w % H)], "weights": [W_LN1], "template": _norm_tmpl(False)})
    else:
        st.append({"id": "input_norm", "tp": 1, "inputs": [_p("hidden", "bf16", w % H), _p("residual", "bf16", w % H)],
                   "outputs": [_p("ln1_out", "bf16", w % H), _p("residual_in", "bf16", w % H)], "weights": [W_LN1],
                   "template": _norm_tmpl(True)})
    rope_op = {"rotary_dim": RD, "rope_style": "neox", "cos_sin_fmt": "bf16", "rope_math": "fp32", "kv_write": "none",
               "v_mul": 0.5 if fp8 else 1.0, "qkv_layout": "q|k|v", "pre_norm": "" if fp8 else "rms_per_head",
               "pre_norm_eps": None if fp8 else 1e-6, "pre_norm_weight": None if fp8 else "bf16",
               "pre_norm_fmt": "", "pre_norm_round": "" if fp8 else "bf16"}
    lay = {"kv_strides": ROW if fp8 else XPK, "kv_fmt": FP8 if fp8 else "bf16", "kv_heads": NKV, "qk": HD, "v": VHD,
           "block_size": BS}
    st += [
        {"id": "qkv_proj", "tp": 1, "inputs": [_p("ln1_out", "bf16", w % H)], "outputs": [_p("qkv", "bf16", w % QKV)],
         "weights": [W_QKV], "template": _lin_tmpl()},
        {"id": "qk_rope", "tp": 1, "inputs": [_p("qkv", "bf16", w % QKV), _p("positions", "int64", "[w]")],
         "outputs": [_p("q_rot", "bf16", f"[w,{NH},{HD}]"), _p("k_rot", "bf16", f"[w,{NKV},{HD}]"),
                     _p("v", "bf16", f"[w,{NKV},{VHD}]")],
         "weights": [W_CS] + ([] if fp8 else [W_QN, W_KN]),
         "template": {"op": "rope_kv", "backend": "vllm/X", "resolve_ok": True, "deploy": {}, "op_params": rope_op}},
        {"id": "attn", "tp": 1, "kv": True,
         "inputs": [_p("q_rot", "bf16", f"[w,{NH},{HD}]"), _p("k_rot", "bf16", f"[w,{NKV},{HD}]"),
                    _p("v", "bf16", f"[w,{NKV},{VHD}]")],
         "outputs": [_p("attn", "bf16", w % (NH * VHD))], "weights": [W_SINK] if fp8 else [],
         "kv_write": {"numerics": {"tol": 0.1}, "layout": lay},
         "template": {"op": "decode_attention", "backend": "vllm/X", "resolve_ok": True, "deploy": {},
                      "op_params": _attn_op(fp8)}},
        {"id": "o_proj_ar", "tp": TP, "allreduce": {"round": AR}, "inputs": [_p("attn", "bf16", w % (NH * VHD))],
         "outputs": [_p("attn_out", "bf16", w % H)], "weights": [W_O], "template": _lin_tmpl()},
        {"id": "post_norm", "tp": 1, "inputs": [_p("attn_out", "bf16", w % H), _p("residual", "bf16", w % H)],
         "outputs": [_p("ln2_out", "bf16", w % H), _p("residual_out", "bf16", w % H)], "weights": [W_LN2],
         "template": _norm_tmpl(True)},
        {"id": "router", "tp": 1, "inputs": [_p("ln2_out", "bf16", w % H)],
         "outputs": [_p("topk_ids", "int32", f"[w,{K}]"), _p("topk_weights", "fp32", f"[w,{K}]")],
         "weights": [W_GATE] + ([W_BIAS] if sigmoid else []),
         "template": {"op": "router_topk", "backend": "vllm/X", "resolve_ok": True,
                      "deploy": {"correction_bias": sigmoid},
                      "op_params": {"n_experts": E, "scoring": "sigmoid" if sigmoid else "softmax",
                                    "logits_fmt": "" if sigmoid else "bf16", "weight_fmt": "bf16",
                                    "bias_fmt": "fp32" if sigmoid else "", "n_group": 1, "topk_group": 1,
                                    "group_score": "", "renormalize": True, "routed_scale": 1.0,
                                    "tie_break": "higher_id" if sigmoid else "lower_id",
                                    "id_order": "expert_asc" if sigmoid else "score_desc",
                                    "unbias": "fp32_sub" if sigmoid else "", "renorm_eps": 1e-20 if sigmoid else 0.0,
                                    "weight_out_fmt": "fp32"}}},
        {"id": "experts_ar", "tp": TP, "allreduce": {"round": AR},
         "inputs": [_p("ln2_out", "bf16", w % H), _p("topk_ids", "int32", f"[w,{K}]"),
                    _p("topk_weights", "fp32", f"[w,{K}]")],
         "outputs": [_p("mlp_out", "bf16", w % H)], "weights": [W13, W2],
         "template": {"op": "moe_experts", "backend": "vllm/X", "resolve_ok": True, "deploy": {"expert_parallel": False},
                      "op_params": {"n_experts": E, "inter": MI, "w_fmt": "bf16", "gu_fmt": "bf16",
                                    "gate_act_fmt": "bf16", "gate_up": "concat", "act": "silu", "act_beta": 0.0,
                                    "act_linear_beta": None, "act_alpha": 1.0, "act_limit": None,
                                    "act_residual": False, "acc": "fp32", "bias_fmt": "", "inter_fmt": "bf16",
                                    "gamma_at": "gemm2_out", "expert_out_fmt": "bf16", "combine_fmt": "fp32",
                                    "out_fmt": "bf16", "out_scale": 1.0, "addend": ""}}},
    ]
    return st


SPECS = {"input_norm": "attn_qkv_paged", "qkv_proj": "attn_qkv_paged", "qk_rope": "attn_qkv_paged",
         "attn": "attn_qkv_paged", "o_proj_ar": "attn_qkv_paged", "post_norm": "moe_routed", "router": "moe_routed",
         "experts_ar": "moe_routed"}
CHECKS = [{"name": "input_layernorm", "stages": ["input_norm"], "boundary": "input_layernorm"},
          {"name": "self_attn", "stages": ["qkv_proj", "qk_rope", "attn", "o_proj_ar"], "boundary": "self_attn"},
          {"name": "post_attention_layernorm", "stages": ["post_norm"], "boundary": "post_attention_layernorm"},
          {"name": "mlp", "stages": ["router", "experts_ar"], "boundary": "mlp"}]


_RECIPES = os.path.join(os.path.dirname(os.path.join(os.path.dirname(_HERE), "scripts")), "knowledge", "contract_recipes")


def _recipe_ref_weights(rid, sid):
    """The recipe's ref_weights of stage ``sid`` (the union over its variants): the emitter reads every
    weight through them."""
    import json
    with open(os.path.join(_RECIPES, rid + ".json")) as fh:
        rec = json.load(fh)
    out = {}
    for st in rec.get("stages") or []:
        if st.get("id") == sid:
            out.update(st.get("ref_weights") or {})
    return out


def _specs(fp8=True, attn_table=None):
    sp = {sid: {"recipe": rid, "native": [], "ref_weights": _recipe_ref_weights(rid, sid)}
          for sid, rid in SPECS.items()}
    sp["attn"]["native"] = [[attn_table or ("TRITON_ATTN_DIFFKV" if fp8 else "ROCM_ATTN"), "decode_attention"]]
    return sp


def _windex(fp8=True, sigmoid=True):
    w = {W_LN1: [[H], "bfloat16", [1]], W_LN2: [[H], "bfloat16", [1]], W_QKV: [[QKV, H], "bfloat16", [H, 1]],
         W_O: [[H, NH * VHD], "bfloat16", [NH * VHD, 1]], W_CS: [[64, RD], "bfloat16", [RD, 1]],
         W_GATE: [[E, H], "bfloat16", [H, 1]], W13: [[E, 2 * MI, H], "bfloat16", [1, 1, 1]],
         W2: [[E, H, MI], "bfloat16", [1, 1, 1]]}
    if fp8:
        w[W_SINK] = [[NH], "bfloat16", [1]]
    else:
        w[W_QN], w[W_KN] = [[HD], "bfloat16", [1]], [[HD], "bfloat16", [1]]
    if sigmoid:
        w[W_BIAS] = [[E], "float32", [1]]
    return w


def _facts(fp8=True, first_layer=False, sigmoid=True, **kw):
    hs = _t([1, H], "bfloat16")
    f = {"hidden": H, "eps": 1e-6, "tp": TP, "ar_round": AR, "nh": NH, "nkv": NKV, "hd": HD, "vhd": VHD,
         "rotary_dim": RD, "attn_scale": SCALE, "sliding_window": 6 if fp8 else 0, "has_sinks": fp8,
         "kv_caches": [{"key": "l.self_attn.attn", "path": "self_attn.attn", "block_size": BS, "tokens_per_entry": 1}],
         "max_model_len": 64, "weight_index": _windex(fp8, sigmoid), "topk": K, "n_experts": E,
         "moe_inter_per_rank": MI, "router_scoring": "sigmoid" if sigmoid else "softmax", "norm_topk_prob": True,
         "moe_routed_scaling_factor": 1.0, "moe_apply_routed_scale_to_output": False, "router_bias": sigmoid,
         "expert_parallel": False, "gfx": "gfx942", "layer_out_arity": 2,
         "capture_args": {
             "input_layernorm": [{"args": [hs] if first_layer else [hs, hs], "kwargs": {},
                                  "out": hs if first_layer else [hs, hs]}],
             "self_attn": [{"args": [], "kwargs": {"positions": _t([1], "int64"), "hidden_states": hs}, "out": hs}],
             "post_attention_layernorm": [{"args": [hs, hs], "kwargs": {}, "out": [hs, hs]}],
             "mlp": [{"args": [hs], "kwargs": {}, "out": hs}]},
         "layer_call_args": {"args": [_t([1], "int64"), hs, None if first_layer else hs], "kwargs": {}, "out": [hs, hs]},
         "meta": {"compare": {"form": "decoder_residual", "hidden_arg": 1, "residual_arg": 2}}}
    f.update(kw)
    return f


def _exec(code):
    ns = {"L": L, "torch": torch, "F64": torch.float64, "LC": __import__("layer_capture")}
    exec(compile(code, "<draft>", "exec"), ns)
    return ns


def _weights(r, fp8=True, sigmoid=True, seed=0):
    g = torch.Generator().manual_seed(seed + 31 * r)
    bf = torch.bfloat16
    w = {W_LN1: (1 + 0.1 * torch.randn(H, generator=g)).to(bf), W_LN2: (1 + 0.1 * torch.randn(H, generator=g)).to(bf),
         W_QKV: (torch.randn(QKV, H, generator=g) * 0.06).to(bf), W_O: (torch.randn(H, NH * VHD, generator=g) * 0.1).to(bf),
         W_GATE: (torch.randn(E, H, generator=g) * 0.06).to(bf),
         W13: (torch.randn(E, 2 * MI, H, generator=g) * 0.06).to(bf), W2: (torch.randn(E, H, MI, generator=g) * 0.1).to(bf)}
    ang = torch.arange(64, dtype=torch.float64)[:, None] * (1.0 / 10000 ** (torch.arange(0, RD, 2) / RD))[None, :]
    w[W_CS] = torch.cat([ang.cos(), ang.sin()], -1).to(bf)
    if fp8:
        w[W_SINK] = torch.randn(NH, generator=g).to(bf)
    else:
        w[W_QN], w[W_KN] = (1 + 0.1 * torch.randn(HD, generator=g)).to(bf), (1 + 0.1 * torch.randn(HD, generator=g)).to(bf)
    if sigmoid:
        w[W_BIAS] = torch.randn(E, generator=g) * 0.05
    return w


def _write_pages(K_, V_, strides, nb, fmt):
    """Pages [nb, page] holding positions 0 .. len(K_) - 1 (block-relative) through ``strides``, written with
    explicit loops (an independent path from the gather); every other byte random."""
    g = torch.Generator().manual_seed(9)
    page = int(strides["page"])
    if fmt == FP8:
        flat = torch.randint(0, 256, (nb, page), generator=g, dtype=torch.uint8)
        kb, vb = K_.to(torch.float32).to(torch.float8_e4m3fnuz).view(torch.uint8), \
            V_.to(torch.float32).to(torch.float8_e4m3fnuz).view(torch.uint8)
    else:
        flat = torch.randn(nb, page, generator=g).to(torch.bfloat16)
        kb, vb = K_.to(torch.bfloat16), V_.to(torch.bfloat16)
    x = int(strides.get("x") or 0)
    for pos in range(K_.shape[0]):
        b, p = divmod(pos, BS)
        for h in range(NKV):
            for d in range(HD):
                off = h * strides["head"] + ((d // x) * strides["x_stride"] + p * strides["pos"] + d % x if x
                                             else p * strides["pos"] + d)
                flat[b, off] = kb[pos, h, d]
            for d in range(VHD):
                off = strides["v_offset"] + h * strides["head"] + p * int(strides.get("v_pos") or strides["pos"]) \
                    + d * int(strides.get("v_dim") or 1)
                flat[b, off] = vb[pos, h, d]
    return flat


class GatherTest(unittest.TestCase):
    def test_row_and_x_packed_layouts_read_back(self):
        g = torch.Generator().manual_seed(1)
        n = 10
        K_, V_ = torch.randn(n, NKV, HD, generator=g), torch.randn(n, NKV, VHD, generator=g)
        for strides, fmt in ((ROW, FP8), (XPK, "bf16")):
            with self.subTest(fmt=fmt):
                pages = _write_pages(K_, V_, strides, 3, fmt)
                k, v = L.gather_strided_kv(pages, n, block_size=BS, kv_heads=NKV, k_dim=HD, v_dim=VHD, strides=strides,
                                           fmt=fmt if fmt == FP8 else None)
                want_k = L.round_to(K_, fmt)
                want_v = L.round_to(V_, fmt)
                self.assertEqual(k.dtype, torch.float64)
                self.assertTrue(torch.equal(k, want_k))
                self.assertTrue(torch.equal(v, want_v))
                # a window capture: blocks from first_block, positions first_block * BS .. end - 1
                k2, _ = L.gather_strided_kv(pages[1:], n, block_size=BS, kv_heads=NKV, k_dim=HD, v_dim=VHD,
                                            strides=strides, first_block=1, fmt=fmt if fmt == FP8 else None)
                self.assertTrue(torch.equal(k2, want_k[BS:]))

    def test_strides_past_the_page_are_an_error(self):
        bad = dict(ROW, v_offset=ROW["page"])
        with self.assertRaisesRegex(ValueError, "past"):
            L.gather_strided_kv(torch.zeros(2, ROW["page"], dtype=torch.uint8), 4, block_size=BS, kv_heads=NKV,
                                k_dim=HD, v_dim=VHD, strides=bad, fmt=FP8)


class Base(unittest.TestCase):
    def code(self, sid, stages=None, facts=None, specs=None, **kw):
        sts = stages or _stages(**kw)
        ctx = RE.Ctx(facts or _facts(**kw), sts, CHECKS, specs or _specs(kw.get("fp8", True)))
        return RE.emit_stage(ctx, sid)


class StageTest(Base):
    def test_norm_fused_add_and_first_layer(self):
        w = _weights(0)
        g = torch.Generator().manual_seed(3)
        x, res = torch.randn(1, H, generator=g).to(torch.bfloat16), torch.randn(1, H, generator=g).to(torch.bfloat16)
        c = self.code("input_norm")
        y, h = _exec(c.defs)["input_norm"](x, res, lambda n: w[n])
        wy, wh = L.add_rmsnorm(x, res, w[W_LN1], 1e-6, sum_fmt="bf16")
        self.assertTrue(torch.equal(y, wy) and torch.equal(h, wh))
        self.assertTrue(torch.equal(h, L.round_to(L.f64(x) + L.f64(res), "bf16")))   # the sum stored bf16
        self.assertEqual(sorted(c.numerics), ["ln1_out", "residual_in"])
        c1 = self.code("input_norm", first_layer=True)
        (y1,) = _exec(c1.defs)["input_norm"](x, lambda n: w[n])
        self.assertTrue(torch.equal(y1, L.rmsnorm(x, w[W_LN1], 1e-6)))

    def test_unvalidated_norm_variant_keeps_the_stub(self):
        st = _stages()
        st[0]["template"]["op_params"]["sum_fmt"] = ""
        with self.assertRaisesRegex(RE.Gap, "not validated"):
            self.code("input_norm", stages=st)
        st = _stages()
        st[0]["template"]["deploy"]["residual"] = False
        with self.assertRaisesRegex(RE.Gap, "deploy residual"):
            self.code("input_norm", stages=st)

    def test_qkv_and_row_parallel_all_reduce(self):
        ws = {q: _weights(q) for q in range(TP)}
        g = torch.Generator().manual_seed(4)
        x = torch.randn(1, H, generator=g).to(torch.bfloat16)
        (qkv,) = _exec(self.code("qkv_proj").defs)["qkv_proj"](x, lambda n: ws[0][n])
        self.assertTrue(torch.equal(qkv, L.linear(x, ws[0][W_QKV])))
        X = {q: {"attn": torch.randn(1, NH * VHD, generator=g).to(torch.bfloat16)} for q in range(TP)}
        parts = [L.round_to(L.linear(X[q]["attn"], ws[q][W_O]), "bf16") for q in range(TP)]
        for rnd in ("trunc", "rne"):
            st = _stages()
            st[4]["allreduce"]["round"] = rnd
            c = self.code("o_proj_ar", stages=st, facts=_facts(ar_round=rnd))
            (y,) = _exec(c.defs)["o_proj_ar"](X, lambda q: (lambda n: ws[q][n]))
            self.assertTrue(torch.equal(y, L.round_to(parts[0] + parts[1], "bf16", rnd)))
            self.assertEqual(c.ref, "o_proj_ar(X, lambda q: _W(S, q))")
            self.assertEqual(any("truncated" in d for d in c.numerics["derivation"]), rnd == "trunc")

    def test_fp8_block_qkv_reads_the_template_act_quant(self):
        st, f = _stages(), _facts()
        st[1]["weights"] = [W_QKV, "self_attn.qkv_proj.weight_scale_inv"]
        st[1]["template"]["op_params"].update(weight_fmt=FP8, block={"n": 128, "k": 128}, act_fmt=FP8, act_group=128,
                                              act_scale_op="mul_recip", act_q_op="mul_recip", act_eps=1e-10)
        f["weight_index"] = dict(f["weight_index"], **{W_QKV: [[QKV, H], "float8_e4m3fnuz", [H, 1]],
                                                      "self_attn.qkv_proj.weight_scale_inv": [[2, 2], "float32", [2, 1]]})
        c = self.code("qkv_proj", stages=st, facts=f)
        self.assertIn("L.fp8_block_linear(ln1_out, W('self_attn.qkv_proj.weight'), "
                      "W('self_attn.qkv_proj.weight_scale_inv'), (128, 128), fmt='fp8_e4m3fnuz', act_group=128, "
                      "scale_op='mul_recip', q_op='mul_recip', eps=1e-10)", c.defs)
        st[1]["template"]["op_params"]["act_q_op"] = "div"
        with self.assertRaisesRegex(RE.Gap, "not validated"):
            self.code("qkv_proj", stages=st, facts=f)

    def test_qk_rope_per_head_norm_rope_and_v_mul(self):
        w = _weights(0, fp8=False)
        g = torch.Generator().manual_seed(5)
        qkv = torch.randn(1, QKV, generator=g).to(torch.bfloat16)
        pos = torch.tensor([37])
        got = _exec(self.code("qk_rope", fp8=False).defs)["qk_rope"](qkv, pos, lambda n: w[n])
        q, k, v = L.f64(qkv).split([NH * HD, NKV * HD, NKV * VHD], -1)
        q = L.round_to(L.rmsnorm(q.reshape(1, NH, HD), w[W_QN], 1e-6), "bf16")
        k = L.round_to(L.rmsnorm(k.reshape(1, NKV, HD), w[W_KN], 1e-6), "bf16")
        wq, wk = L.rope(q, k, pos, rotary_dim=RD, is_neox=True, cos_sin_cache=w[W_CS])
        self.assertTrue(torch.equal(got[0], wq) and torch.equal(got[1], wk))
        self.assertTrue(torch.equal(got[2], v.reshape(1, NKV, VHD)))
        w8 = _weights(0)
        got8 = _exec(self.code("qk_rope").defs)["qk_rope"](qkv, pos, lambda n: w8[n])
        self.assertTrue(torch.equal(got8[2], v.reshape(1, NKV, VHD) * 0.5))      # v_mul
        st = _stages()
        st[2]["template"]["op_params"]["rope_style"] = "gptj"
        with self.assertRaisesRegex(RE.Gap, "not validated"):
            self.code("qk_rope", stages=st)

    def test_pre_norm_fmt_is_read_and_only_its_validated_value_drafts(self):
        st = _stages(fp8=False)
        st[2]["template"]["op_params"]["pre_norm_fmt"] = "bf16"     # the native q / k norm rounds before the weight
        with self.assertRaisesRegex(RE.Gap, "pre_norm_fmt"):
            self.code("qk_rope", stages=st, fp8=False)
        st = _stages(fp8=False)
        del st[2]["template"]["op_params"]["pre_norm_fmt"]
        with self.assertRaisesRegex(RE.Gap, "pre_norm_fmt"):
            self.code("qk_rope", stages=st, fp8=False)
        self.assertIn("pre_norm_fmt=''", self.code("qk_rope", fp8=False).defs)

    def test_weights_come_from_the_recipe_ref_weights(self):
        sp = _specs()
        sp["qk_rope"]["ref_weights"] = dict(sp["qk_rope"]["ref_weights"], cos_sin="self_attn.rotary_emb.other")
        with self.assertRaisesRegex(RE.Gap, "rotary_emb.other"):
            self.code("qk_rope", specs=sp)
        st = _stages()
        st[7]["weights"] = [W2, W13]          # not the backend's (w13, w2) order: the shapes disagree
        with self.assertRaisesRegex(RE.Gap, r"\[E, 2I, H\]"):
            G._experts_gqa(RE.Ctx(_facts(), st, CHECKS, _specs()), "experts_ar")
        sp = _specs()
        sp["router"]["ref_weights"] = dict(sp["router"]["ref_weights"], bias="mlp.router|other_bias")
        with self.assertRaisesRegex(RE.Gap, "other_bias"):
            G._router_gqa(RE.Ctx(_facts(), _stages(), CHECKS, sp), "router")
        for sid in ("qkv_proj", "o_proj_ar", "qk_rope", "router", "experts_ar"):
            self.assertTrue(_specs()[sid]["ref_weights"], sid)


class AttnTest(Base):
    def _case(self, fp8, seq_len=11):
        g = torch.Generator().manual_seed(6)
        ctxk, ctxv = torch.randn(seq_len, NKV, HD, generator=g), torch.randn(seq_len, NKV, VHD, generator=g)
        nb = -(-seq_len // BS)
        fb = 1 if fp8 else 0          # a window capture keeps blocks from first_block
        pages = _write_pages(ctxk, ctxv, ROW if fp8 else XPK, nb, FP8 if fp8 else "bf16")[fb:]
        q = torch.randn(1, NH, HD, generator=g).to(torch.bfloat16)
        k = torch.randn(1, NKV, HD, generator=g).to(torch.bfloat16)
        v = torch.randn(1, NKV, VHD, generator=g).to(torch.bfloat16)
        extra = {"kv_window": [{"seq_len": seq_len, "first_block": fb, "pages": pages}], "block_size": BS}
        if fp8:
            extra.update(q_scale=torch.tensor(1.0), k_scale=torch.tensor(1.0), v_scale=torch.tensor(1.0))
        return ctxk, ctxv, q, k, v, extra, fb

    def test_context_from_pages_current_row_from_the_own_write(self):
        for fp8 in (True, False):
            with self.subTest(fp8=fp8):
                w = _weights(0, fp8=fp8)
                ctxk, ctxv, q, k, v, extra, fb = self._case(fp8)
                c = self.code("attn", fp8=fp8)
                ns = _exec(c.defs)
                (got,) = ns["attn"](q, k, v, extra, lambda n: w[n])
                fmt = FP8 if fp8 else "bf16"
                p0 = fb * BS
                K_ = torch.cat([L.round_to(ctxk[p0:-1], fmt), L.round_to(L.f64(k), fmt)], 0)
                V_ = torch.cat([L.round_to(ctxv[p0:-1], fmt), L.round_to(L.f64(v), fmt)], 0)
                qq = L.round_to(L.f64(q), FP8) if fp8 else L.f64(q)
                want = L.decode_attention(qq, [K_], [V_], scale=SCALE, window=6 if fp8 else None,
                                          sinks=L.f64(w[W_SINK]) if fp8 else None, p_fmt=fmt,
                                          p_tile=4 if fp8 else 8, p_segments=2 if fp8 else None, first_pos=p0)
                self.assertTrue(torch.equal(got, want.reshape(1, NH * VHD)))
                kw, vw = ns["_attn_kv"](k, v, extra)
                self.assertTrue(torch.equal(kw, L.round_to(L.f64(k), fmt)))
                self.assertIsNotNone(c.kv_ref)
                self.assertIn("_attn_kv(X[r]['k_rot'], X[r]['v'], S.extra(r, i))", c.kv_ref)

    def test_the_captured_current_row_is_not_read(self):
        w = _weights(0)
        ctxk, ctxv, q, k, v, extra, fb = self._case(True)
        ns = _exec(self.code("attn").defs)
        (a,) = ns["attn"](q, k, v, extra, lambda n: w[n])
        win = extra["kv_window"][0]
        pages = win["pages"].clone()
        pages[-1] = (pages[-1].to(torch.int32) ^ 0x11).to(torch.uint8)    # scramble the last block's bytes
        lastpos = (win["seq_len"] - 1) % BS
        # restore every context row of the last block: only the current position's bytes differ
        for pos in range(win["seq_len"] - 1 - lastpos, win["seq_len"] - 1):
            p = pos % BS
            for h in range(NKV):
                for d in list(range(HD)) + [ROW["v_offset"] + j for j in range(VHD)]:
                    off = h * ROW["head"] + p * ROW["pos"] + d
                    pages[-1, off] = win["pages"][-1, off]
        extra2 = dict(extra, kv_window=[dict(win, pages=pages)])
        (b,) = ns["attn"](q, k, v, extra2, lambda n: w[n])
        self.assertTrue(torch.equal(a, b))

    def test_unvalidated_or_inconsistent_attention_keeps_the_stub(self):
        cases = {"o_gate": ("o_gate", "sigmoid"), "p_fmt": ("p_fmt", "fp16"), "kv write": ("kv_write", "none")}
        for what, (key, val) in cases.items():
            st = _stages()
            st[3]["template"]["op_params"][key] = val
            with self.subTest(what), self.assertRaises(RE.Gap):
                self.code("attn", stages=st)
        with self.assertRaisesRegex(RE.Gap, "sliding_window"):
            self.code("attn", facts=_facts(sliding_window=0))
        st = _stages()
        st[3]["kv_write"]["layout"]["kv_strides"] = XPK
        with self.assertRaisesRegex(RE.Gap, "kv_write layout"):
            self.code("attn", stages=st)
        with self.assertRaisesRegex(RE.Gap, "caches"):
            self.code("attn", facts=_facts(kv_caches=[]))

    def test_cross_products_never_run_on_gold_keep_the_stub(self):
        # an fp8 cache in the x-packed page layout (each value occurs on gold, never together)
        st, f = _stages(), _facts()
        st[3]["template"]["op_params"]["kv_strides"] = XPK
        st[3]["kv_write"]["layout"]["kv_strides"] = XPK
        with self.assertRaisesRegex(RE.Gap, "x_packed"):
            self.code("attn", stages=st, facts=f)
        # an fp8 query with a bf16 P
        st = _stages()
        st[3]["template"]["op_params"]["p_fmt"] = "bf16"
        with self.assertRaisesRegex(RE.Gap, "p_fmt"):
            self.code("attn", stages=st)

    def test_fp8_cache_with_a_cast_scaled_kernel_keeps_the_stub(self):
        # a table whose kernel rounds (x * scale) to the query dtype before the dots (kv_dequant cast_scaled)
        with self.assertRaisesRegex(RE.Gap, "cast_scaled"):
            self.code("attn", specs=_specs(attn_table="ROCM_ATTN"))
        # a table without the ref parameter: no fp8-cache reference either
        with self.assertRaisesRegex(RE.Gap, "kv_dequant None"):
            self.code("attn", specs=_specs(attn_table="TRITON_MLA"))

    def test_non_unit_scales_write_quant_descale_and_one_v_scale(self):
        """q / k / v scales 0.37 / 1.9 / 0.6 (not powers of two): the write stores k / ks and v / vs in fp8, the
        query is clamp(q * fp32(1 / qs)) in fp8, the logits are descaled by qs * ks and the output by vs ONCE.
        Expected from dequantised operands through the plain decode_attention (scale = the softmax scale)."""
        qs, ks, vs = 0.37, 1.9, 0.6
        w = _weights(0)
        ctxk, ctxv, q, k, v, extra, fb = self._case(True)
        q = q.clone()
        q[0, 0, 0] = 100.0                      # 100 / 0.37 = 270 > the fp8 max 240: the quant clamps
        extra = dict(extra, q_scale=torch.tensor(qs), k_scale=torch.tensor(ks), v_scale=torch.tensor(vs))
        ns = _exec(self.code("attn").defs)
        (got,) = ns["attn"](q, k, v, extra, lambda n: w[n])
        f32 = torch.float32
        p0 = fb * BS
        # the pages hold cache units (fp8 bytes of ctxk / ctxv): the context dequantises to x * scale
        Kc = L.round_to(ctxk[p0:-1], FP8) * float(torch.tensor(ks, dtype=f32))
        Vc = L.round_to(ctxv[p0:-1], FP8) * float(torch.tensor(vs, dtype=f32))
        kq = (k.to(f32) / torch.tensor(ks, dtype=f32)).to(torch.float8_e4m3fnuz).double() * float(torch.tensor(ks, dtype=f32))
        vq = (v.to(f32) / torch.tensor(vs, dtype=f32)).to(torch.float8_e4m3fnuz).double() * float(torch.tensor(vs, dtype=f32))
        rq = torch.ones((), dtype=f32) / torch.tensor(qs, dtype=f32)
        qq = (q.to(f32) * rq).clamp(-240.0, 240.0).to(torch.float8_e4m3fnuz).double() * float(torch.tensor(qs, dtype=f32))
        want = L.decode_attention(qq, [torch.cat([Kc, kq], 0)], [torch.cat([Vc, vq], 0)], scale=SCALE, window=6,
                                  sinks=L.f64(w[W_SINK]), p_fmt=FP8, p_tile=4, p_segments=2, first_pos=p0)
        self.assertFalse(torch.isnan(got).any())
        self.assertLess(float((got - want.reshape(1, NH * VHD)).abs().max()), 1e-9)
        kw, vw = ns["_attn_kv"](k, v, extra)
        self.assertTrue(torch.equal(kw * float(torch.tensor(ks, dtype=f32)), kq))

    def test_numerics_follow_the_p_format(self):
        t8 = self.code("attn").numerics["attn"]["tol"]
        tb = self.code("attn", fp8=False).numerics["attn"]["tol"]
        self.assertGreater(t8, 2 * 2 * 2 ** -4)          # the fp8 P step dominates
        self.assertLess(tb, 0.05)
        self.assertGreater(tb, 2 * 2 * 2 ** -8)


class MoeTest(Base):
    def test_router_variants_through_the_shared_key(self):
        g = torch.Generator().manual_seed(7)
        x = torch.randn(1, H, generator=g).to(torch.bfloat16)
        for sigmoid in (True, False):
            with self.subTest(sigmoid=sigmoid):
                w = _weights(0, sigmoid=sigmoid)
                c = self.code("router", sigmoid=sigmoid)
                ids, wt = _exec(c.defs)["router"](x, lambda n: w[n])
                logits = L.f64(x) @ L.f64(w[W_GATE]).t()
                if sigmoid:
                    ww, ii = L.topk_route(logits, K, scoring="sigmoid", bias=w[W_BIAS], tie="higher_id",
                                          unbias="fp32_sub", renorm_eps=1e-20, id_order="expert_asc")
                else:
                    ww, ii = L.topk_route(L.round_to(logits, "bf16"), K, scoring="softmax", tie="lower_id")
                self.assertTrue(torch.equal(ids, ii.to(torch.float64)))
                self.assertTrue(torch.equal(wt, L.round_to(ww, "fp32")))
                self.assertEqual(c.numerics["topk_ids"]["max_abs"], 0.0)

    def test_the_moe_family_message_is_kept_when_neither_drafts(self):
        st = _stages()
        st[6]["template"]["op_params"]["scoring"] = "sqrtsoftplus"
        f = _facts(router_scoring="sqrtsoftplus")
        with self.assertRaises(RE.Gap) as cm:
            self.code("router", stages=st, facts=f)
        self.assertIn("ref parameter", str(cm.exception))            # contract_ref_emit_moe's own reason
        self.assertNotIn("sqrtsoftplus", str(cm.exception))
        with self.assertRaisesRegex(RE.Gap, "not validated"):
            G._router_gqa(RE.Ctx(f, st, CHECKS, _specs()), "router")

    def test_router_cross_product_keeps_the_stub(self):
        # softmax scoring with a correction bias: each occurs on gold, never together
        st = _stages(sigmoid=True)
        st[6]["template"]["op_params"].update(scoring="softmax", tie_break="lower_id", id_order="score_desc",
                                              logits_fmt="bf16")
        with self.assertRaisesRegex(RE.Gap, "not validated"):
            G._router_gqa(RE.Ctx(_facts(router_scoring="softmax"), st, CHECKS, _specs()), "router")

    def test_experts_bf16_with_every_store(self):
        ws = {q: _weights(q) for q in range(TP)}
        g = torch.Generator().manual_seed(8)
        x = torch.randn(1, H, generator=g).to(torch.bfloat16)
        ids = torch.tensor([[1, 6]], dtype=torch.int32)
        wt = torch.tensor([[0.3, 0.7]], dtype=torch.float32)
        X = {q: {"ln2_out": x, "topk_ids": ids, "topk_weights": wt} for q in range(TP)}
        c = self.code("experts_ar")
        (y,) = _exec(c.defs)["experts_ar"](X, lambda q: (lambda n: ws[q][n]))
        parts = []
        for q in range(TP):
            m = L.moe(x, ws[q][W13], ws[q][W2], wt, ids.long(), act="silu", gate_up="concat", gu_round="bf16",
                      act_inner_round="bf16", act_round="bf16", out_round="bf16")
            parts.append(L.round_to(m, "bf16"))
        self.assertTrue(torch.equal(y, L.round_to(parts[0] + parts[1], "bf16", AR)))
        st = _stages()
        st[7]["template"]["op_params"]["act_limit"] = 7.0
        with self.assertRaises(RE.Gap):
            self.code("experts_ar", stages=st)
        # the bf16 experts are validated with their own all-reduce round only
        st = _stages()
        st[7]["allreduce"]["round"] = st[4]["allreduce"]["round"] = "trunc"
        with self.assertRaisesRegex(RE.Gap, "not validated"):
            G._experts_gqa(RE.Ctx(_facts(ar_round="trunc"), st, CHECKS, _specs()), "experts_ar")

    def test_experts_mxfp4_strided_storage_interleaved(self):
        """mxfp4 w13 / w2 in the strided [E, K/2, N] uint8 storage with e8m0 scales per 32, gate | up
        interleaved; expected from dense weights written into that storage by explicit loops and an explicit
        per-expert silu / store sequence."""
        tbl = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
        g = torch.Generator().manual_seed(21)
        names = {"w13": "mlp.experts.routed_experts|w13_weight.storage.data",
                 "w13_scale": "mlp.experts.routed_experts|q._w1.scale.b_mx_scale.storage.data",
                 "w2": "mlp.experts.routed_experts|w2_weight.storage.data",
                 "w2_scale": "mlp.experts.routed_experts|q._w2.scale.b_mx_scale.storage.data"}

        def enc(n, kdim):
            """(dense [E, n, kdim] float64, storage [E, kdim/2, n] uint8, scales [E, kdim/32, n] uint8)."""
            code = torch.randint(0, 16, (E, n, kdim), generator=g)
            sc = torch.randint(122, 130, (E, kdim // 32, n), generator=g)
            mag = torch.tensor(tbl, dtype=torch.float64)[code & 7] * torch.where(code >= 8, -1.0, 1.0)
            dense = mag * torch.exp2(sc.double() - 127.0).repeat_interleave(32, 1).transpose(1, 2)
            data = torch.zeros(E, kdim // 2, n, dtype=torch.uint8)
            for e in range(E):
                for j in range(n):
                    for kk in range(0, kdim, 2):
                        data[e, kk // 2, j] = int(code[e, j, kk]) | (int(code[e, j, kk + 1]) << 4)
            return dense, data, sc.to(torch.uint8)

        d13, s13, c13 = enc(2 * MI, H)
        d2, s2, c2 = enc(H, MI)
        st, f = _stages(), _facts(ar_round="trunc")
        st[7]["allreduce"]["round"] = "trunc"
        st[7]["weights"] = list(names.values())
        st[7]["template"]["op_params"] = dict(st[7]["template"]["op_params"], w_fmt="mxfp4", gate_up="interleaved",
                                              w_group=32, scale_fmt="e8m0", scale_swizzle="")
        for key in ("gu_fmt", "gate_act_fmt"):
            st[7]["template"]["op_params"].pop(key)
        f["weight_index"] = dict(f["weight_index"], **{
            names["w13"]: [[E, H // 2, 2 * MI], "uint8", [1, 1, 1]], names["w13_scale"]: [[E, H // 32, 2 * MI], "uint8", [1, 1, 1]],
            names["w2"]: [[E, MI // 2, H], "uint8", [1, 1, 1]], names["w2_scale"]: [[E, MI // 32, H], "uint8", [1, 1, 1]]})
        c = RE.emit_stage(RE.Ctx(f, st, CHECKS, _specs()), "experts_ar")
        wsd = {names["w13"]: s13, names["w13_scale"]: c13, names["w2"]: s2, names["w2_scale"]: c2}
        x = torch.randn(1, H, generator=g).to(torch.bfloat16)
        ids = torch.tensor([[2, 5]], dtype=torch.int32)
        wt = torch.tensor([[0.4, 0.6]], dtype=torch.float32)
        X = {q: {"ln2_out": x, "topk_ids": ids, "topk_weights": wt} for q in range(TP)}
        (y,) = _exec(c.defs)["experts_ar"](X, lambda q: (lambda n: wsd[n]))
        acc = torch.zeros(H, dtype=torch.float64)
        for j, e in enumerate([2, 5]):
            gu = L.f64(x)[0] @ d13[e].t()
            gate, up = gu[0::2], gu[1::2]                      # interleaved rows g0, u0, g1, u1, ...
            h = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16).double()
            acc += (float(wt[0, j]) * (h @ d2[e].t())).to(torch.bfloat16).double()
        part = acc.to(torch.bfloat16).double()
        want = L.round_to((part + part).reshape(1, H), "bf16", "trunc")
        self.assertLess(float((y - want).abs().max() / want.abs().max()), 1e-2)
        self.assertTrue(torch.equal(y, want), float((y - want).abs().max()))
        self.assertIn("L.dequant_mxfp4(W(" + repr(names["w13"]) + "), W(" + repr(names["w13_scale"]) + "), e)", c.defs)
        st[7]["template"]["op_params"]["gate_up"] = "concat"     # mxfp4 with concat gate | up: never on gold
        with self.assertRaisesRegex(RE.Gap, "not validated"):
            G._experts_gqa(RE.Ctx(f, st, CHECKS, _specs()), "experts_ar")


class DenseMlpTest(Base):
    W_GU, W_GUS = "mlp.gate_up_proj.weight", "mlp.gate_up_proj.weight_scale_inv"

    def _gate_up(self, **op):
        p = {"weight_fmt": FP8, "w_preshuffle": False, "bias_fmt": "", "acc": "fp32", "epilogue": "silu_mul",
             "gate_up_layout": "concat", "epi_in_fmt": "bf16", "epi_act_fmt": "bf16", "epi_alpha": 0.0,
             "epi_limit": 0.0, "epi_beta": 0.0, "epi_linear_beta": None, "block": {"n": 128, "k": 128},
             "act_fmt": FP8, "act_group": 128, "act_scale_op": "mul_recip", "act_q_op": "mul_recip", "act_eps": 1e-10}
        p.update(op)
        st = [{"id": "gate_up", "tp": 1, "inputs": [_p("ln2_out", "bf16", "[w,%d]" % H)],
               "outputs": [_p("act", "bf16", "[w,%d]" % MI)], "weights": [self.W_GU, self.W_GUS],
               "template": {"op": "linear", "backend": "vllm/X", "resolve_ok": True, "deploy": {"out_dtype": "bf16"},
                            "op_params": p}}]
        f = _facts()
        f["weight_index"] = {self.W_GU: [[2 * MI, H], "float8_e4m3fnuz", [H, 1]],
                             self.W_GUS: [[1, 2], "float32", [2, 1]]}
        sp = {"gate_up": {"recipe": "dense_mlp", "native": [], "ref_weights": _recipe_ref_weights("dense_mlp", "gate_up")}}
        return RE.emit_stage(RE.Ctx(f, st, [], sp), "gate_up")

    def test_gate_up_epilogue_stores(self):
        """fp8 block GEMM (the template's act quant), [gate | up] stored bf16 (epi_in_fmt), silu(gate) stored
        bf16 (epi_act_fmt) times up, stored bf16: expected by an explicit silu / round sequence."""
        g = torch.Generator().manual_seed(22)
        wq = (torch.randn(2 * MI, H, generator=g) * 4).to(torch.float8_e4m3fnuz)
        ws = torch.rand(1, 2, generator=g) * 0.01 + 0.001
        x = (torch.randn(1, H, generator=g) * 3).to(torch.bfloat16)
        c = self._gate_up()
        (y,) = _exec(c.defs)["gate_up"](x, lambda n: {self.W_GU: wq, self.W_GUS: ws}[n])
        gu = L.fp8_block_linear(x, wq, ws, (128, 128), fmt=FP8, act_group=128, scale_op="mul_recip",
                                q_op="mul_recip", eps=1e-10)
        gu = gu.to(torch.float32).to(torch.bfloat16).double()
        gate, up = gu[..., :MI], gu[..., MI:]
        s = torch.nn.functional.silu(gate).to(torch.bfloat16).double()
        want = s * up                       # the port's bf16 store is the core's (_port), not the stage's
        self.assertTrue(torch.equal(y, want))
        self.assertIn("L.gated_act(", c.defs)
        self.assertNotIn("L._gated_act(", c.defs)
        with self.assertRaisesRegex(RE.Gap, "not validated"):
            self._gate_up(epi_act_fmt="")                        # silu(gate) unrounded: not on gold
        with self.assertRaisesRegex(RE.Gap, "not validated"):
            self._gate_up(act_q_op="div")


class CoreTest(Base):
    def test_bind_ports_contains_rule(self):
        by = {s["id"]: s for s in _stages()}
        ext, outs, src = RE.bind_ports(by, list(by))
        self.assertEqual(ext, ["hidden", "residual", "positions"])
        self.assertEqual(src, {"post_norm.residual": "residual_in"})
        self.assertEqual(outs, ["residual_out", "mlp_out"])
        ext, outs, src = RE.bind_ports(by, ["post_norm"])
        self.assertEqual((ext, src), (["attn_out", "residual"], {}))
        by1 = {s["id"]: s for s in _stages(first_layer=True)}
        ext, _, src = RE.bind_ports(by1, list(by1))
        self.assertEqual((ext, src), (["hidden", "positions", "residual"], {}))

    def test_keyword_boundary_inputs(self):
        sts = _stages()
        ctx = RE.Ctx(_facts(), sts, CHECKS, _specs())
        plan = RE.plan_check(ctx, CHECKS[1], "self_attn")
        self.assertEqual(plan["kw"], {"positions": "positions", "ln1_out": "hidden_states"})
        f = _facts()
        f["capture_args"]["self_attn"][0]["kwargs"]["extra"] = _t([1, H], "bfloat16")
        with self.assertRaisesRegex(RE.Gap, "by keyword"):
            RE.plan_check(RE.Ctx(f, sts, CHECKS, _specs()), CHECKS[1], "self_attn")

    def test_decoder_residual_layer_plan(self):
        p = RE.plan_layer(RE.Ctx(_facts(), _stages(), CHECKS, _specs()), ["out0", "out1"])
        self.assertEqual(p["ext"], {"hidden": 1, "residual": 2, "positions": 0})
        self.assertEqual(p["outs"], ["mlp_out", "residual_out"])
        self.assertEqual(p["src"], {"post_norm.residual": "residual_in"})
        p1 = RE.plan_layer(RE.Ctx(_facts(first_layer=True), _stages(first_layer=True), CHECKS, _specs()),
                           ["out0", "out1"])
        self.assertEqual((p1["ext"]["residual"], p1["alt"]), (2, {"residual": 1}))
        f = _facts(meta={"compare": {"form": "carried"}})
        with self.assertRaisesRegex(RE.Gap, "decoder_residual"):
            RE.plan_layer(RE.Ctx(f, _stages(), CHECKS, _specs()), ["out0", "out1"])


class FakeSession:
    """contract_stage.Session's surface over one synthetic decode step on TP ranks."""

    def __init__(self, ws, step_args, extra, bnd, step_out):
        self.tp, self.ranks, self.meta = TP, list(range(TP)), {}
        self._w, self._a, self._x, self._b, self._o = ws, step_args, extra, bnd, step_out

    def w(self, r, name):
        return self._w[r][name]

    def step(self, r, i):
        return {"args": self._a[r], "kwargs": {}, "out": self._o.get(r)}

    def boundary(self, r, i, name, call=0):
        return self._b[r][name]

    def extra(self, r, i):
        return self._x[r]


class DraftTest(unittest.TestCase):
    def _facts(self, **kw):
        f = _facts(**kw)
        f.update(_recipes=["attn_qkv_paged", "moe_routed"], _ref_specs=_specs(), _ref_emit_report={}, task="",
                 qkv_dtype="bf16", mlp_weight_dtype="bf16", v_scale=None, block=None, input_norm_residual=True,
                 inter=None, n_group=0, topk_group=0)
        return f

    def _text(self, stages, **kw):
        f = self._facts(**kw)
        with unittest.mock.patch.object(CD, "_captured_boundary", lambda F, role: role):
            text = CD.emit_ref_stages(f, stages, CHECKS, {})
        return text, f["_ref_emit_report"]

    def test_runnable_only_for_the_whole_layer_else_the_old_seed(self):
        text, rep = self._text(_stages())
        self.assertEqual(rep["layer"], "runnable")
        self.assertIn("STAGE_IO = {", text)
        self.assertIn('"kv_ref": lambda S, i, X, r: _attn_kv(', text)
        self.assertNotIn("placeholder zeros", text)
        st = _stages()
        st[2]["template"]["op_params"]["rope_style"] = "gptj"          # one unvalidated stage
        text2, rep2 = self._text(st)
        f = self._facts()
        f.pop("_ref_specs")
        with unittest.mock.patch.object(CD, "_captured_boundary", lambda F, role: role):
            seed = CD.emit_ref_stages(f, st, CHECKS, {})
        self.assertEqual(text2, seed)
        self.assertIn("placeholder zeros", text2)
        self.assertIn("qk_rope", rep2["seed"]["stubs"])

    def test_assembled_file_runs_checks_layer_and_stage_io(self):
        for first in (False, True):
            with self.subTest(first_layer=first):
                self._run(first)

    def _run(self, first):
        sts = _stages(first_layer=first)
        text, rep = self._text(sts, first_layer=first)
        num = {"numerics": RE.numerics_for(sts, CHECKS, rep["_codes"], {})}
        ns = _exec(text.replace("_STAGES = json.load(open(os.path.join(os.path.dirname(__file__), \"stages.json\")))",
                                "_STAGES = " + repr(num)))
        ws = {q: _weights(q) for q in range(TP)}
        g = torch.Generator().manual_seed(12)
        hid = torch.randn(1, H, generator=g).to(torch.bfloat16)
        res = None if first else torch.randn(1, H, generator=g).to(torch.bfloat16)
        pos = torch.tensor([10])
        extra = {}
        for q in range(TP):
            _, _, _, _, _, ex, _ = AttnTest()._case(True, seq_len=11)
            extra[q] = ex
        args = {q: [pos, hid, res] for q in range(TP)}
        S0 = FakeSession(ws, args, extra, {}, {})
        lay = ns["_LAYER"]
        ext = {q: {n: ns["_layer_arg_alt"](S0, q, 0, j, lay.get("alt", {}).get(n)) for n, j in lay["ext"].items()}
               for q in range(TP)}
        refs, vals = ns["_chain"](S0, 0, lay["ids"], ext, lay.get("src"))
        # the capture = the reference's own chain stored (a self-consistent fake)
        bnd, out = {}, {}
        for q in range(TP):
            v = vals[q]
            first_args = [hid] if first else [hid, res]
            in_out = v["ln1_out"] if first else [v["ln1_out"], v["residual_in"]]
            resid = hid if first else v["residual_in"]
            bnd[q] = {"input_layernorm": {"args": first_args, "kwargs": {}, "out": in_out},
                      "self_attn": {"args": [], "kwargs": {"positions": pos, "hidden_states": v["ln1_out"]},
                                    "out": v["attn_out"]},
                      "post_attention_layernorm": {"args": [v["attn_out"], resid], "kwargs": {},
                                                   "out": [v["ln2_out"], v["residual_out"]]},
                      "mlp": {"args": [v["ln2_out"]], "kwargs": {}, "out": v["mlp_out"]}}
            out[q] = [v["mlp_out"], v["residual_out"]]
        S = FakeSession(ws, args, extra, bnd, out)
        for name, c in ns["CHECKS"].items():
            for r, n, ref, cap in c["run"](S, 0):
                self.assertLess(L.max_rel_err(cap, ref), 1e-2, f"{name} {n}")
        items = ns["LAYER"](S, 0)
        self.assertEqual([(it[0], it[1]) for it in items[:2]], [(0, "out0"), (0, "out1")])
        self.assertTrue(torch.equal(items[0][2], refs[0]["mlp_out"]))
        # the residual stream: hidden + residual (or hidden alone on the first layer) + attn_out
        want_res = L.round_to(L.f64(vals[0]["attn_out"]) + L.f64(hid if first else vals[0]["residual_in"]), "bf16")
        self.assertTrue(torch.equal(items[1][2], want_res))
        io = ns["STAGE_IO"]
        k, v = io["attn"]["kv_ref"](S, 0, {0: io["attn"]["inputs"](S, 0, 0)}, 0)
        self.assertEqual((tuple(k.shape), k.dtype), ((1, NKV, HD), torch.float64))
        inp = io["post_norm"]["inputs"](S, 0, 1)
        self.assertEqual(sorted(inp), ["attn_out", "residual"])


class NoModelNamesTest(unittest.TestCase):
    PAT = r"(?i)deepseek|dsv4|\bv4\b|mimo|qwen"

    def test_no_model_names_in_code(self):
        import re
        for f in ("contract_ref_emit_gqa.py", "contract_ref_emit.py"):
            with open(os.path.join(os.path.join(os.path.dirname(_HERE), "scripts"), f)) as fh:
                src = fh.read()
            code = "\n".join(ln for ln in src.splitlines() if not ln.strip().startswith("#"))
            self.assertIsNone(re.search(self.PAT, code), f)

    def test_no_model_names_in_the_changed_shared_functions(self):
        import inspect
        import re
        for fn in (CD.emit_ref_stages, L.gather_strided_kv, L.gated_act):
            code = "\n".join(ln for ln in inspect.getsource(fn).splitlines() if not ln.strip().startswith("#"))
            self.assertIsNone(re.search(self.PAT, code), fn.__name__)


if __name__ == "__main__":
    unittest.main()
