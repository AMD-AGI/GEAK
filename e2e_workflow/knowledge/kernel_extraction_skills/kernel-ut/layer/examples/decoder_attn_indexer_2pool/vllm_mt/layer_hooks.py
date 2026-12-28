# ported from: kernel_workflow/layer/scripts/freeze_layer.py:render_cases:1015 @044c6464 -- the cases.py it rendered for OLD row T11
# (frozen task w300_eval/dev_t0fix/p3j/mk/la_glm_51vnt_moec/eval/layers/la_glm_51vnt_moec_moe_tp2_task/cases.py); changes: harness files load from <task>/hooks/; SPEC values are T11's (T19's in a comment); the prefix top-k guard install is gated by PREFIX_TOPK (T11 True, T19 False: T19's cases.py had no such block); new entries kv_rows (every cache) / locate / probe_sequences appended.
"""layer_hooks.py EXAMPLE for family decoder_attn_indexer_2pool on vllm.

WRITTEN FOR vLLM 0.32.1rc1.dev602+g5d35ce393 (commit 5d35ce393: MKUT8 T19 / T19n, T16 / T16n linear state) and
0.34.1rc1.dev173+g5aea30579 (commit 5aea30579: T11; T03 DeepSeek-V4 = this shim + RECORD_KV_FORMAT, see
dsv4_hc_vllm/README.md). EXAMPLE, NOT A DEPENDENCY (fixed code never imports it); another version:
references/layer-framework.md §3.

OLD rows: T11 (vLLM nightly GLM-5.1 DSA MoE), T19 (vLLM 0.32 MiniMax-M3 sparse MoE). Method, not judge: copy it to <task>/layer_hooks.py, vendor <task>/hooks/ (layer/tools/vendor_hooks.py --fw vllm) (+ layer/tools/prune_checkpoint.py into
<task>/hooks/), fill SPEC, then adapt the framework-interface code in hooks/ (fw_vllm*.py, layer_capture*.py) to the
installed version. The judge (<task>/mk_ut/) loads this module as the OLD cases.py protocol and never imports
layer/examples.

Every protocol hook is cases_vllm_mt.DecoderCases (OLD freeze_layer.render_cases output): the layer runs with the args
it was captured with, on a compact KV cache seeded from the captured pages; see that class for which steps make
which case.

SPEC (the agent fills it; OLD render_cases wrote it from freeze_spec.json):
  target    "module:Class" of the native decoder layer (meta.candidate_bind.target)
  prefix    the module prefix the vehicle constructs layer L with ("model.layers.<L>", VL wrappers
            "language_model.model.layers.<L>"; facts/prefix_rank*.json "prefix")
  contexts  the uniform decode grid's context buckets (meta.context_buckets)
  widths    decode widths (requests per step; meta.widths)
  PREFIX_TOPK  True when meta.prefix_topk is declared (GLM-I11: the DSA indexer top-k of the prefix layers
            below L rewritten to one tie rule while the live reference is generated; T11 True, T19 False)

quant_scheme_guard and forward_exc_guard blocks: verbatim from the OLD rows' cases.py (render_cases appended
them for meta.quant_scheme_guard / meta.forward_exc_guard; both rows declared both). Method: keep or drop per layer.
"""

import importlib.util
import os

_D = os.path.dirname(os.path.abspath(__file__))     # the task root (OLD: cases.py and every harness file sat here)
_H = os.path.join(_D, "hooks")                       # PORT: the method package (layer/tools/vendor_hooks.py --fw vllm)
_S = importlib.util.spec_from_file_location("cases_vllm_mt", os.path.join(_H, "cases_vllm_mt.py"))
cv = importlib.util.module_from_spec(_S)
_S.loader.exec_module(cv)


# -- quant scheme guard (GLM-I17; freeze_layer render_cases, meta.quant_scheme_guard) -------------------------------
# configure_quant_for_model takes packed_modules_mapping from the model CLASS; a model whose __init__ extends a copy
# (vLLM nightly DeepseekV2ForCausalLM: fused_qkv_a_proj) leaves a fused module on the global quant scheme. The mapping
# the prefix vehicle's quant config holds after vLLM built it is merged in, and a strict restore that replaced a
# parameter / buffer by one of another dtype, or left a module of layer L on another quant method class than the
# vehicle's layer L (a scheme mismatch) raises. Verbatim from quant_scheme_guard.GUARD_SRC (version 2; verify_freeze
# checks it).
def _qsg_vehicle_record(veh):
    """What the prefix vehicle's model was built with: its architectures, quant config class and mapping."""
    vcfg = getattr(veh, "vcfg", None)
    qc = getattr(vcfg, "quant_config", None)
    pm = getattr(qc, "packed_modules_mapping", None)
    return {"arch": list(getattr(getattr(vcfg, "model_config", None), "architectures", None) or []),
            "qc": type(qc).__name__ if qc is not None else None,
            "packed": {str(k): list(v) for k, v in pm.items()} if isinstance(pm, dict) else {},
            "qm": _qsg_quant_methods(getattr(veh, "layer", None))}


def _qsg_quant_methods(layer):
    """``{module path inside layer L: MRO class names (module.qualname) of its quant_method}`` for every module of ``layer`` that holds
    one (LinearBase, the fused-MoE experts, Attention, ...), as vLLM built and post-processed it; None without a
    layer. A quant method that is itself a module (a CustomOp) sits in ``_modules``."""
    nm = getattr(layer, "named_modules", None)
    if not callable(nm):
        return None
    out = {}
    for path, mod in nm():
        d = getattr(mod, "__dict__", None) or {}
        qm = d.get("quant_method")
        if qm is None:
            qm = (d.get("_modules") or {}).get("quant_method")
        if qm is None:
            continue
        if isinstance(qm, (str, bytes, int, float, bool)):
            out[str(path)] = ["=" + repr(qm)]
        else:
            out[str(path)] = [c.__module__ + "." + c.__qualname__ for c in type(qm).__mro__ if c is not object]
    return out


def _qsg_qm_compare(vehicle_qm, layer):
    """(mismatches, compared, rebuilt-only, vehicle-only) of the rebuilt ``layer``'s quant methods against the prefix
    vehicle's layer L, module by module (the same path inside layer L). A mismatch: the rebuilt class is neither the
    vehicle's class nor a subclass of it (a candidate / control adapter may subclass the native method; a rebuilt
    layer on a BASE of the vehicle's class runs another, more generic method)."""
    mine = _qsg_quant_methods(layer) or {}
    bad, same = [], 0
    for path in sorted(set(mine) & set(vehicle_qm)):
        r, v = list(mine[path]), list(vehicle_qm[path] or [])
        if r and v and r[0] != v[0] and v[0] not in r:
            bad.append((path or "<layer>") + ": rebuilt " + r[0] + ", vehicle " + v[0])
        else:
            same += 1
    return bad, same, len(set(mine) - set(vehicle_qm)), len(set(vehicle_qm) - set(mine))


# a change between plain float dtypes is the served model dtype (e.g. an fp16-served AWQ / GPTQ model's norm weights
# vs the harness's bf16 default), not a quantization scheme: only a change that involves a quantized storage dtype
# (fp8 / int / uint8 / packed) is a scheme mismatch
_QSG_PLAIN_FLOATS = ("torch.bfloat16", "torch.float16", "torch.float32", "torch.float64")


def _qsg_restore(restore, lc, state=None):
    """``lc.restore_layer_weights`` that raises on a dtype-changing replacement of a parameter / buffer, and (with the
    harness module's guard ``state``) on a module of layer L whose quant method is not the prefix vehicle's."""
    def restore_weights(layer, path_or_payload, *, strict=True, postprocess=None, ctor_supplied=False):
        if not strict:
            return restore(layer, path_or_payload, strict=strict, postprocess=postprocess, ctor_supplied=ctor_supplied)
        before = {}

        def snap(lay):
            t = lc.layer_tensors(lay)
            for kind in ("params", "buffers"):
                for n, v in (t.get(kind) or {}).items():
                    before[kind + ":" + n] = (v.dtype, list(v.shape))
        if postprocess is None:
            snap(layer)
            pp = None
        else:
            def pp(lay):
                postprocess(lay)
                snap(lay)
        res = restore(layer, path_or_payload, strict=strict, postprocess=pp, ctor_supplied=ctor_supplied)
        after = lc.layer_tensors(layer)
        bad = []
        for tag in (res or {}).get("replaced") or ():
            kind, _, name = str(tag).partition(":")
            if kind not in ("params", "buffers") or tag not in before:
                continue
            t = (after.get(kind) or {}).get(name)
            if (t is not None and t.dtype != before[tag][0]
                    and not (str(t.dtype) in _QSG_PLAIN_FLOATS and str(before[tag][0]) in _QSG_PLAIN_FLOATS)):
                bad.append(tag + ": rebuilt " + str(before[tag][0]).replace("torch.", "") + " " + str(before[tag][1])
                           + ", checkpoint " + str(t.dtype).replace("torch.", "") + " " + str(list(t.shape)))
        if bad:
            raise RuntimeError("quant scheme guard (GLM-I17): the rebuilt layer's quantization scheme is not the served "
                               "model's: restore_layer_weights replaced " + str(len(bad)) + " tensor(s) with a "
                               "different dtype instead of copying into them (" + "; ".join(bad[:8]) + "). The rebuilt "
                               "layer's quant config picked another quant method for these modules than the vehicle "
                               "(vLLM's own loader) did: a packed_modules_mapping / quant-config name mapping the "
                               "harness does not reproduce.")
        rec = (state or {}).get("vehicle")
        vqm = rec.get("qm") if isinstance(rec, dict) else None
        if not isinstance(vqm, dict):
            qnote = "; quant methods not compared (no prefix vehicle record of layer L's modules)"
        else:
            qbad, same, only_r, only_v = _qsg_qm_compare(vqm, layer)
            if qbad:
                raise RuntimeError("quant scheme guard (GLM-I17): the rebuilt layer's quantization scheme is not the "
                                   "served model's: " + str(len(qbad)) + " module(s) of layer L run another quant "
                                   "method than the prefix vehicle's layer L (" + "; ".join(qbad[:8]) + "). The "
                                   "rebuilt layer's quant config picked another quant method for these modules than "
                                   "the vehicle (vLLM's own loader) did: a packed_modules_mapping / quant-config name "
                                   "mapping the harness does not reproduce.")
            if only_v:
                # a module of the vehicle's layer L with a quant method and no rebuilt counterpart at its path is a
                # malformed comparison (another layer / path layout), never a pass; it also covers comparing nothing
                # against a vehicle that holds quant methods (no shared path: every vehicle module is vehicle-only)
                raise RuntimeError("quant scheme guard (GLM-I17): the quant methods of the rebuilt layer L could not "
                                   "be compared with the prefix vehicle's layer L: " + str(same) + " module(s) "
                                   "compared, " + str(only_v) + " vehicle module(s) with a quant method have no "
                                   "rebuilt counterpart (" + ", ".join(sorted(set(vqm) - set(
                                       _qsg_quant_methods(layer) or {})))[:400] + "), " + str(only_r)
                                   + " rebuilt-only.")
            qnote = ("; quant method of " + str(same) + " module(s) as the prefix vehicle's layer L"
                     + (" (not compared: " + str(only_r) + " rebuilt-only, " + str(only_v) + " vehicle-only)"
                        if only_r or only_v else ""))
        rep = [str(t) for t in (res or {}).get("replaced") or ()]
        print("[quant_scheme_guard] strict restore: " + str(len(rep)) + " tensor(s) replaced, none with another quantized-storage dtype"
              + (" (" + ", ".join(rep[:8]) + (", ..." if len(rep) > 8 else "") + ")" if rep else "") + qnote, flush=True)
        return res
    restore_weights._mk_qsg = True
    return restore_weights


def _qsg_install(m):
    """Wrap ``m._load`` (prefix_live.build_vehicle records the vehicle; layer_capture.restore_layer_weights checks
    dtypes and quant methods) and ``m.configure_quant_for_model`` (merges the vehicle's mapping) on the harness module ``m``."""
    state = {"vehicle": None}
    load, configure = m._load, m.configure_quant_for_model

    def _load(task_dir, name):
        mod = load(task_dir, name)
        if name == "prefix_live":
            # each LayerEnv.build loads prefix_live right before it builds its vehicle: a record left by an earlier
            # build in this process (another task / stage leg on the same harness module) never applies to this one
            state["vehicle"] = None
            vb = getattr(mod, "build_vehicle", None)
            if callable(vb) and not getattr(vb, "_mk_qsg", False):
                def build_vehicle(*a, **kw):
                    state["vehicle"] = None
                    veh = vb(*a, **kw)
                    state["vehicle"] = _qsg_vehicle_record(veh)
                    return veh
                build_vehicle._mk_qsg = True
                mod.build_vehicle = build_vehicle
        elif name == "layer_capture":
            rst = getattr(mod, "restore_layer_weights", None)
            if callable(rst) and not getattr(rst, "_mk_qsg", False):
                mod.restore_layer_weights = _qsg_restore(rst, mod, state)
        return mod

    def configure_quant_for_model(vllm_config):
        configure(vllm_config)
        qc = getattr(vllm_config, "quant_config", None)
        rec = state["vehicle"]
        if rec is None:
            print("[quant_scheme_guard] no prefix vehicle record for this build: architecture / quant config check and "
                  "packed_modules_mapping merge skipped (the strict restore dtype check still applies; quant methods "
                  "are not compared)", flush=True)
            return
        arch = list(getattr(getattr(vllm_config, "model_config", None), "architectures", None) or [])
        qname = type(qc).__name__ if qc is not None else None
        if rec["arch"] != arch or rec["qc"] != qname:
            raise RuntimeError("quant scheme guard (GLM-I17): the prefix vehicle (" + str(rec["arch"]) + ", quant config "
                               + str(rec["qc"]) + ") is not the rebuilt layer's model (" + str(arch) + ", quant config "
                               + str(qname) + ")")
        if qc is None:
            return
        cur = getattr(qc, "packed_modules_mapping", None)
        add = {k: list(v) for k, v in rec["packed"].items() if not isinstance(cur, dict) or cur.get(k) != v}
        if not add:
            return
        if isinstance(cur, dict):
            cur.update(add)
        else:
            qc.packed_modules_mapping = dict(rec["packed"])
        print("[quant_scheme_guard] packed_modules_mapping from the prefix vehicle's quant config: "
              + ", ".join(sorted(add)), flush=True)

    _load._mk_mt = getattr(load, "_mk_mt", False)      # cases_vllm_mt.wrap_loader: already routed, keep it so
    m._load = _load
    m.configure_quant_for_model = configure_quant_for_model
    m._mk_qsg = state


def _mk_quant_scheme_guard(mod):
    """Install the guard on the harness module(s) that build the layer: ``mod`` (cases_vllm) or ``mod.cv``
    (cases_vllm_mt's private cases_vllm). RuntimeError when there is none: the declared guard cannot act."""
    done = 0
    for m in (mod, getattr(mod, "cv", None)):
        if m is None or not callable(getattr(m, "configure_quant_for_model", None)) \
                or not callable(getattr(m, "_load", None)):
            continue
        if not getattr(m, "_mk_qsg", None):
            _qsg_install(m)
        done += 1
    if not done:
        raise RuntimeError("quant scheme guard (GLM-I17): " + getattr(mod, "__name__", "?") + " has no harness module "
                           "with configure_quant_for_model and _load (meta.quant_scheme_guard is declared)")


_mk_quant_scheme_guard(cv)

# ---- SPEC (agent fills; T11 values) ----
SPEC = {"target": "vllm.models.deepseek_v32.amd.model:DeepseekV32DecoderLayer", "prefix": "model.layers.3", "contexts": [1024, 8192], "widths": [1, 4]}
# T19: SPEC = {"target": "vllm.models.minimax_m3.amd.model:MiniMaxM3DecoderLayer", "prefix": "language_model.model.layers.3", "contexts": [1024, 20480, 131072], "widths": [1, 4]}
PREFIX_TOPK = True        # T19: False
# PORT (MKUT8 T16n): linear_state_decoder sets the state cache's module path ("linear_attn" for T16): setup records the
# in-page layout of its state views for facts/kv.json caches[0].state_layout (family facts_required)
STATE_LAYOUT_PATH = None  # T16: "linear_attn"
_C = cv.DecoderCases(_D, **SPEC)


# -- prefix top-k guard (GLM-I11; freeze_layer render_cases, meta.prefix_topk) --------------------------------------
# The live reference's prefix layers below L run vLLM's DSA indexer top-k (torch.ops._C.top_k_per_row_prefill /
# _decode), free to pick any of the values tied at the k-th place. While prefix_live generates on the prefix vehicle,
# a call made inside a decoder layer below L runs the native op, its selection is checked (fail closed) and rewritten
# to the one rule logit_desc_index_asc gives: every logit above the k-th value, then the lowest columns among its ties.
# Layer L and every other call stay native. Verbatim from prefix_topk_guard.GUARD_SRC (verify_freeze checks it).
_PTK_RULE = "logit_desc_index_asc"
_PTK_VERSION = 1
_PTK_KEY = "prefix_topk"
_PTK_STAMP = "mk_prefix_topk"
_PTK_OPS = ("top_k_per_row_prefill", "top_k_per_row_decode")
_PTK_BLOCK = 1 << 24        # logits elements per row block (bounds the temporaries)


def _ptk_fail(msg):
    raise RuntimeError("prefix_topk: " + msg)


def _ptk_rows(x, start, end, out, k, relative, row_block=None):
    """Rewrite the native selection ``out[:R, :k]`` of the logits rows ``x`` [R, N] (windows ``[start, end)``, int64
    [R], already clamped to [0, N] with end >= start) in place to the rule's selection, ascending, -1 padded; values
    ``col - start`` when ``relative`` else ``col``. RuntimeError unless the native selection is a valid exact top-k of
    every window. Returns (rows longer than k, of them rows with a tie at the k-th value)."""
    import torch
    R, N, k = int(x.shape[0]), int(x.shape[1]), int(k)
    if R <= 0 or k <= 0:
        return 0, 0
    dev = x.device
    blk = int(row_block or max(1, _PTK_BLOCK // max(N, 1)))
    col = torch.arange(N, device=dev, dtype=torch.int64)
    n_long = n_tie = 0
    for r0 in range(0, R, blk):
        r1 = min(R, r0 + blk)
        B = r1 - r0
        s = start[r0:r1].to(torch.int64).reshape(B, 1)
        e = end[r0:r1].to(torch.int64).reshape(B, 1)
        v = x[r0:r1]
        win = (col[None, :] >= s) & (col[None, :] < e)
        valid = (e - s).clamp(min=0).reshape(B)
        if bool((torch.isnan(v) & win).any()):
            _ptk_fail("a NaN logit inside a row's window")
        nat = out[r0:r1, :k].to(torch.int64)
        pos = nat >= 0
        if bool(((~pos) & (nat != -1)).any()):
            _ptk_fail("the native top-k wrote a negative entry other than the -1 padding")
        ab = (nat + s) if relative else nat
        inside = pos & (ab >= s) & (ab < e)
        if bool((pos & ~inside).any()):
            _ptk_fail("the native top-k selected a column outside its row's window"
                      + (" (entries are relative to the row start)" if relative else ""))
        if bool((pos.sum(1) != torch.clamp(valid, max=k)).any()):
            _ptk_fail("the native top-k did not select min(k, window length) columns of a row")
        hit = torch.zeros((B, N + 1), dtype=torch.int32, device=dev)
        hit.scatter_add_(1, torch.where(pos, ab, torch.full_like(ab, N)), torch.ones_like(ab, dtype=torch.int32))
        hit = hit[:, :N]
        if bool((hit > 1).any()):
            _ptk_fail("the native top-k selected a column twice in a row")
        chosen = hit > 0
        lng = valid > k
        vk = torch.where(chosen, v, torch.full_like(v, float("inf"))).amin(1, keepdim=True)
        gt = (v > vk) & win
        eq = (v == vk) & win
        n_gt = gt.sum(1)
        n_ge = n_gt + eq.sum(1)
        bad = lng & ((n_gt >= k) | (n_ge < k) | ((chosen & gt).sum(1) != n_gt))
        if bool(bad.any()):
            _ptk_fail("the native top-k is not an exact top-k of a row (a column above the k-th value left out)")
        take = gt | (eq & (torch.cumsum(eq, 1, dtype=torch.int32) <= (k - n_gt).reshape(B, 1)))
        sel = torch.where(lng.reshape(B, 1), take, win)
        slot = torch.where(sel, torch.cumsum(sel, 1, dtype=torch.int64) - 1, torch.full_like(col, k).expand(B, N))
        val = (col[None, :] - s) if relative else col[None, :].expand(B, N)
        buf = torch.full((B, k + 1), -1, dtype=torch.int64, device=dev)
        buf.scatter_(1, slot, val)      # column k is the dump slot of every unselected column (discarded)
        out[r0:r1, :k].copy_(buf[:, :k].to(out.dtype))
        n_long += int(lng.sum())
        n_tie += int((lng & (n_ge > k)).sum())
    return n_long, n_tie


def _ptk_decode_ends(seq_lens, next_n, rows):
    """top_k_per_row_decode's row ends (vLLM indexer_topk._row_ends): seq_lens per row when it has one entry per row,
    else seq_lens[r // next_n] - next_n + r % next_n + 1, clamped at 0."""
    import torch
    sl = seq_lens.reshape(-1).to(torch.int64)
    if int(sl.numel()) == int(rows):
        return sl
    n = max(int(next_n), 1)
    r = torch.arange(int(rows), device=sl.device, dtype=torch.int64)
    return (sl[r // n] - n + (r % n) + 1).clamp(min=0)


def _ptk_prefill(orig, st):
    def top_k_per_row_prefill(logits, rowStarts, rowEnds, indices, numRows, stride0, stride1, topK):
        res = orig(logits, rowStarts, rowEnds, indices, numRows, stride0, stride1, topK)
        if st["on"]:
            import torch
            n, N = int(numRows), int(logits.shape[1])
            if n > 0:
                x = torch.as_strided(logits, (n, N), (int(stride0), int(stride1)), logits.storage_offset())
                s = rowStarts[:n].to(torch.int64).clamp(0, N)
                e = torch.maximum(rowEnds[:n].to(torch.int64).clamp(0, N), s)
                _ptk_count(st, "prefill", n, _ptk_rows(x, s, e, indices[:n, :int(topK)], int(topK), True))
        return res
    return top_k_per_row_prefill


def _ptk_decode(orig, st):
    def top_k_per_row_decode(logits, next_n, seq_lens, indices, numRows, stride0, stride1, topK):
        res = orig(logits, next_n, seq_lens, indices, numRows, stride0, stride1, topK)
        if st["on"]:
            import torch
            n, N = int(numRows), int(logits.shape[1])
            if n > 0:
                x = torch.as_strided(logits, (n, N), (int(stride0), int(stride1)), logits.storage_offset())
                e = _ptk_decode_ends(seq_lens, next_n, n).clamp(0, N)
                _ptk_count(st, "decode", n, _ptk_rows(x, torch.zeros_like(e), e, indices[:n, :int(topK)], int(topK),
                                                      False))
        return res
    return top_k_per_row_decode


def _ptk_count(st, op, rows, got):
    c = st["counts"].setdefault(str(st["layer"]), {}).setdefault(op, {"calls": 0, "rows": 0, "long_rows": 0,
                                                                        "tie_rows": 0})
    c["calls"] += 1
    c["rows"] += int(rows)
    c["long_rows"] += int(got[0])
    c["tie_rows"] += int(got[1])


def _ptk_layers(model, L):
    """{i: decoder layer i} for i in 0..L, found as prefix_live's Engine finds them."""
    out = {}
    for i in range(int(L) + 1):
        lay = next((m for p, m in model.named_modules() if p.endswith("layers." + str(i))
                    and type(m).__name__ != "PPMissingLayer"), None)
        if lay is not None:
            out[i] = lay
    return out


def _ptk_index_topk(veh):
    mc = getattr(getattr(veh, "vcfg", None), "model_config", None)
    hf = getattr(mc, "hf_config", None)
    for c in (getattr(mc, "hf_text_config", None), hf, getattr(hf, "text_config", None)):
        k = getattr(c, "index_topk", None)
        if isinstance(k, int) and k > 0:
            return k
    _ptk_fail("the prefix vehicle's model config has no index_topk (meta.prefix_topk is declared)")


def _ptk_case_ctx(case):
    vals = [case.get("ctx")] + list(case.get("ctx_list") or [])
    return max([int(c) for c in vals if isinstance(c, int)] or [0])


def _ptk_need_long(man, k):
    """{op: the sigs of the manifest cases that make the op see a row longer than k in every indexer layer below L}: a
    case whose context exceeds k prefills a history row with a window of its whole context (prefill), and each of its
    decode steps has a row of seq_len > k (decode, when it has steps)."""
    need = {"prefill": [], "decode": []}
    for c in (man or {}).get("layer_cases") or []:
        if isinstance(c, dict) and _ptk_case_ctx(c) > k:
            need["prefill"].append(c.get("sig"))
            if isinstance(c.get("steps"), int) and c["steps"] > 0:
                need["decode"].append(c.get("sig"))
    return need


def _ptk_generate(gen):
    """``prefix_live.generate`` (or prefix_live_mt's router) with the rule applied to the prefix layers below L."""
    def generate(veh, meta, man, *a, **kw):
        decl = meta.get(_PTK_KEY) if isinstance(meta, dict) else None
        if decl is None or getattr(veh, "mode", None) != "prefix" or generate._mk_ptk_active:
            return gen(veh, meta, man, *a, **kw)
        if decl != {"rule": _PTK_RULE, "version": _PTK_VERSION}:
            _ptk_fail("meta.prefix_topk " + repr(decl) + " is not this block's rule "
                      + _PTK_RULE + " version " + str(_PTK_VERSION))
        stamp = ((man or {}).get("generator") or {}).get(_PTK_KEY)
        if not isinstance(stamp, dict) or stamp.get("rule") != _PTK_RULE or stamp.get("version") != _PTK_VERSION \
                or not stamp.get("src_sha256"):
            _ptk_fail("ut_manifest.json generator.prefix_topk does not stamp rule " + _PTK_RULE + " version "
                      + str(_PTK_VERSION) + ": the reference cache key would not name the rule")
        import sys
        import torch
        L = int(veh.L)
        k_cfg = _ptk_index_topk(veh)
        layers = _ptk_layers(veh.model, L)
        owners = sorted(i for i in layers if i < L and any(n.rsplit(".", 1)[-1] == "indexer"
                                                           for n, _ in layers[i].named_modules()))
        st = {"on": False, "layer": None, "counts": {}}
        ns = torch.ops._C
        saved = {}
        for name in _PTK_OPS:
            try:
                saved[name] = getattr(ns, name)
            except (AttributeError, RuntimeError):
                _ptk_fail("torch.ops._C." + name + " is not available (the vLLM build the rule was made for has it)")
        aops = None
        am = sys.modules.get("vllm._aiter_ops")
        if am is None and "vllm" in sys.modules:
            try:
                import importlib
                am = importlib.import_module("vllm._aiter_ops")
            except Exception:  # noqa: BLE001  (no aiter: nothing to gate)
                am = None
        cls = getattr(am, "rocm_aiter_ops", None)
        if cls is not None and callable(getattr(cls, "is_indexer_top_k_supported", None)):
            aops = (cls, cls.__dict__.get("is_indexer_top_k_supported"), getattr(cls, "is_indexer_top_k_supported"))
        handles = []

        def pre(i):
            def hook(*_a):
                st["on"], st["layer"] = i < L, i
            return hook

        def post(*_a):
            st["on"], st["layer"] = False, None
        generate._mk_ptk_active = True
        try:
            for i, lay in layers.items():
                handles.append(lay.register_forward_pre_hook(pre(i)))
                handles.append(lay.register_forward_hook(post))
            setattr(ns, _PTK_OPS[0], _ptk_prefill(saved[_PTK_OPS[0]], st))
            setattr(ns, _PTK_OPS[1], _ptk_decode(saved[_PTK_OPS[1]], st))
            if aops is not None:
                supported = aops[2]
                setattr(aops[0], "is_indexer_top_k_supported",
                        staticmethod(lambda *x, **y: False if st["on"] else supported(*x, **y)))
            ref = gen(veh, meta, man, *a, **kw)
        finally:
            generate._mk_ptk_active = False
            st["on"], st["layer"] = False, None
            for h in handles:
                h.remove()
            for name, p in saved.items():
                setattr(ns, name, p)
            if aops is not None:
                if aops[1] is None:
                    delattr(aops[0], "is_indexer_top_k_supported")
                else:
                    setattr(aops[0], "is_indexer_top_k_supported", aops[1])
        if not owners:
            _ptk_fail("no decoder layer below " + str(L) + " owns an indexer: the declared rule cannot act")
        def _ptk_sum(i, field, ops=_PTK_OPS):
            got = st["counts"].get(str(i)) or {}
            return sum(int((got.get(o.rsplit("_", 1)[-1]) or {}).get(field, 0)) for o in ops)
        idle = [i for i in owners if not _ptk_sum(i, "calls")]
        if idle:
            _ptk_fail("the rule never ran in the indexer layers " + str(idle) + " below " + str(L) + ": no call of "
                      "torch.ops._C.top_k_per_row_* inside them (another top-k path ran: aiter, a fused op?)")
        for op, long_ctx in _ptk_need_long(man, k_cfg).items():
            short = [i for i in owners if not _ptk_sum(i, "long_rows", ("top_k_per_row_" + op,))]
            if long_ctx and short:
                _ptk_fail("the rule never ran on a long row: cases " + str(long_ctx[:4]) + " have contexts above "
                          "index_topk " + str(k_cfg) + " but no call of torch.ops._C.top_k_per_row_" + op + " inside "
                          "the indexer layers " + str(short) + " saw a row longer than k (another " + op + " top-k "
                          "path ran: aiter, a fused op?)")
        ref[_PTK_STAMP] = {"rule": _PTK_RULE, "version": _PTK_VERSION, "src_sha256": stamp["src_sha256"],
                           "index_topk": k_cfg, "owners": owners,
                           "layers": {i: st["counts"][i] for i in sorted(st["counts"], key=int)}}
        return ref
    generate._mk_ptk = True
    generate._mk_ptk_active = False
    return generate


def _ptk_loader(load):
    """The harness's ``_load`` with the loaded prefix_live's ``generate`` wrapped (``_ptk_generate``); every attribute
    of the wrapped loader kept (cases_vllm_mt's ``_mk_mt``)."""
    def _load(task_dir, name):
        m = load(task_dir, name)
        if name == "prefix_live":
            g = getattr(m, "generate", None)
            if callable(g) and not getattr(g, "_mk_ptk", False):
                m.generate = _ptk_generate(g)
        return m
    for a, x in vars(load).items():
        setattr(_load, a, x)
    _load._mk_ptk = True
    return _load


def _mk_prefix_topk(mod):
    """Wrap ``_load`` (outermost, once) on the harness module(s) that build the layer: ``mod`` (cases_vllm) or
    ``mod.cv`` (cases_vllm_mt's private cases_vllm). RuntimeError when there is none."""
    done = 0
    for h in (mod, getattr(mod, "cv", None)):
        if h is None or not callable(getattr(h, "_load", None)):
            continue
        if not getattr(h._load, "_mk_ptk", False):
            h._load = _ptk_loader(h._load)
        done += 1
    if not done:
        _ptk_fail(getattr(mod, "__name__", "?") + " has no harness module with _load (meta.prefix_topk is declared)")


if PREFIX_TOPK:
    _mk_prefix_topk(cv)


def setup(h, meta, rank, world):
    # PORT (MKUT8): the capture (`mkut run --step capture` = synth_ref build, generation mode) writes facts/*.json and
    # layer_weights/ (OLD freeze_layer capture -> facts.migrate); never in the cold verify / repro / preflight builds
    fw = _hook_module("facts_writer")
    capture = fw.capture_writes_facts(_D)
    _C.setup(h, meta, rank, world)
    if STATE_LAYOUT_PATH and os.environ.get("MK_UT_LITE_GENERATE") == "1" and int(rank) == 0:   # PORT (MKUT8 T16n)
        _record_state_layout(STATE_LAYOUT_PATH)
    if capture:
        fw.write_capture_facts(_D, rank, world)


# PORT (MKUT8 T16n): the in-page layout of a state cache's views, read from a one-block page bound to the rebuilt
# module (linear_state_decoder/README.md); written to the cache dir, never to facts/ (the facts writer merges it)
def _record_state_layout(path):
    import json
    import torch
    env = _C.env
    slot = next((c for c in (getattr(env, "caches", None) or []) if str(c.path) == path), None)
    if slot is None:
        raise RuntimeError(f"state_layout: no {path} cache slot in the rebuilt layer (UNKNOWN_INTERFACE)")
    keep = slot.module.kv_cache
    try:
        env._alloc(slot, 1)
        views = slot.module.kv_cache
        raw = getattr(views, "_mk_raw", None)
        if not isinstance(views, tuple) or not views or not all(torch.is_tensor(v) for v in views):
            raise RuntimeError(f"state_layout: UNKNOWN_INTERFACE {path}.kv_cache {type(views).__name__}")
        base = views[0].data_ptr()
        states = [{"dtype": str(v.dtype), "shape": list(v.shape[1:]), "offset": int(v.data_ptr() - base),
                   "bytes": int(v[0].numel() * v.element_size())} for v in views]
        rec = {"states": states, "path": path,
               "raw": None if raw is None else {"dtype": str(raw.dtype), "shape": list(raw.shape[1:])}}
    finally:
        slot.module.kv_cache = keep
    d = os.environ.get("MK_UT_LITE_CACHE_DIR") or os.path.join(_D, "cache")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "state_layout.rank0.json"), "w") as f:
        json.dump(rec, f, indent=1)


def teardown():
    _C.teardown()


def call(args):
    return _C.call(args)


def compare_call(args):
    return _C.compare_call(args)


def capture_context():
    return _C.capture_context()


def eager_cases(h, meta):
    return _C.eager_cases(h, meta)


def sequence_cases(h, meta):
    return _C.sequence_cases(h, meta)


def kv_write_cases(h, meta):
    return _C.kv_write_cases(h, meta)


def kv_written(args):
    return _C.kv_written(args)


def kv_format():
    return _C.kv_format()


def timing_cases(h, meta):
    return _C.timing_cases(h, meta)


def random_shapes(h, meta):
    return _C.random_shapes(h, meta)


def independence_pair(h, meta):
    return _C.independence_pair(h, meta)


def replay(h, meta):
    return _C.replay(h, meta)


def informative(out, with_alt=True):
    return _C.informative(out, with_alt)


def screen_note():
    return _C.screen_note()


def replay_draws_spec(h, meta):
    return _C.replay_draws_spec(h, meta)


def set_draw_seeds(replay=None):
    _C.set_draw_seeds(replay)


# ---------------------------------------------------------------------------------------------------------------------
# new entries (INTERFACE.md section 3; used by the judge outside the rank protocol)
# ---------------------------------------------------------------------------------------------------------------------
_MK_SIB = {}


def _hook_module(name):
    """``hooks/<name>.py`` by path, loaded once under a private name (never the instance the harness loaded)."""
    if name not in _MK_SIB:
        spec = importlib.util.spec_from_file_location(f"_mk_lh_{name}", os.path.join(_H, f"{name}.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _MK_SIB[name] = m
    return _MK_SIB[name]


# port of: kernel_workflow/layer/scripts/verify_freeze.py:_KV_CACHES_MULTI:4229 @044c6464 (_kv_caches(layer) +
# _has_metadata(), template braces unescaped; the @<name> selection is controls_rt's; layer_capture loaded once)
def kv_rows(layer, args, kwargs):
    """``{registry name: (cache, 0, arange(cache.shape[0]))}`` for EVERY live KV cache bound to the layer: OLD's
    multi-cache skip_kv_write snapshot each whole cache before the call and restored it after (format- and
    layout-agnostic; compact replay caches are small). ``{}`` for a call without attention metadata (the worker's
    profile run writes no KV). Names = facts/kv.json ``caches[].key`` (``skip_kv_write@<name>``)."""
    import torch
    from vllm.forward_context import get_forward_context, is_forward_context_available
    if not (is_forward_context_available() and get_forward_context().attn_metadata is not None):
        return {}
    m = _hook_module("layer_capture")
    reg = getattr(get_forward_context(), "no_compile_layers", None)
    out = {}
    for name, _, mod in m.kv_cache_layers(layer, reg):
        # PORT (MKUT8 T16n): a state cache is bound as a tuple of state views (conv, ssm) plus the raw page view
        # cases_vllm.bind_cache keeps as _mk_raw: snapshot the raw page, or every state would not be restored
        kvc = getattr(mod.kv_cache, "_mk_raw", None)
        if kvc is None:
            kvc = mod.kv_cache[0] if isinstance(mod.kv_cache, (list, tuple)) else mod.kv_cache
            if isinstance(kvc, (list, tuple)):
                raise RuntimeError(f"skip_kv_write: {name} is bound as a tuple of state views without the raw page "
                                   "view (_mk_raw): UNKNOWN_INTERFACE (restoring one view would weaken the control)")
        if torch.is_tensor(kvc) and kvc.numel():
            out[name] = (kvc, 0, torch.arange(kvc.shape[0], device=kvc.device))
    if not out:
        raise RuntimeError("skip_kv_write: layer has no KV cache")
    return out


# new: J-W (record-only in S1); body = OLD prefix_live.find_layer(model, native_class(target), index)
def locate(model, layer_index):
    """The decoder layer instance the deployment calls at ``layer_index``: the one instance of the native
    ``SPEC["target"]`` class whose module path ends in ``layers.<i>`` (or whose layer index is i)."""
    pl = _hook_module("prefix_live")
    _mod, _name, cls = pl.native_class(SPEC["target"])
    return pl.find_layer(model, cls, int(layer_index))[1]


def probe_sequences(env, kind, phase, steps):
    """Module B probe sequences: single / cached / fresh (+ tv_* for target_verify), built by
    hooks/probe_seq.py (copy of layer/examples/probe_sequences/probe_seq.py: OLD stage_probe build_sequences:1381 /
    _build_sglang:1505 / _build_sglang_verify:1590 / _build_multi:1669 @044c6464, bodies unchanged). Never re-seed
    state per step, never poison slots here (the judge does). A phase this harness has no builder for raises
    NotImplementedError: Module B then blocks the Direct stage for it."""
    return _hook_module("probe_seq").probe_sequences_for(_ProbeCases, env, kind, phase, steps)


class _ProbeCases:
    """build_sequences' cases argument (OLD: the generated cases.py module, whose _C is the DecoderCases)."""
    _C = _C
    eager_cases = staticmethod(lambda h, meta: eager_cases(h, meta))
    sequence_cases = staticmethod(lambda h, meta: sequence_cases(h, meta))


# -- forward exception guard (GLM-I13; freeze_layer render_cases, meta.forward_exc_guard) ---------------------------
# vLLM's MoE SharedExperts sets its output slot (_output[idx]) before the routed experts run and only clears it when the
# runner reads it back: a layer forward that raises in between leaves it set and every later forward asserts. The
# harness swallows some forward exceptions and goes on, where (TP > 1) the ranks' collectives may be unpaired. Around
# _C.env.forward (every leg forward): a raise with a slot left set clears it and raises _MkPoolTainted (a BaseException:
# the rank stops, verify re-runs the pool alone); a raise without one is re-raised as it is; a slot set at the start of
# a forward (left by one that returned normally) raises '[forward_exc_guard] stale slot', never reset. Verbatim from
# forward_exc_guard.GUARD_SRC (verify_freeze checks it).
class _MkPoolTainted(BaseException):
    """A layer forward raised with a MoE shared-experts output slot left set: this rank's pool cannot go on."""


def _feg_shared_experts(env):
    """Every vLLM MoE ``SharedExperts`` (an ``_output`` list) reachable from the env's layer modules or from its vLLM
    config's forward registry (every MoE runner of the process), per root whether it could be read, and the class
    names of the shared experts a module holds (a MoE runner's ``_shared_experts``) that are not such a slot owner."""
    found, seen, roots, held = [], set(), {}, []
    reg = getattr(getattr(getattr(env, "vllm_config", None), "compilation_config", None), "static_forward_context",
                  None)
    walk = [("layer", [getattr(env, "layer", None)])]
    if isinstance(reg, dict):
        walk.append(("forward registry", list(reg.values())))
    else:
        roots["forward registry"] = "not a dict: " + type(reg).__name__
    for name, objs in walk:
        try:
            n = 0
            for o in objs:
                mods = getattr(o, "modules", None)
                if not callable(mods):
                    continue
                n += 1
                for m in mods():
                    if id(m) in seen:
                        continue
                    seen.add(id(m))
                    if type(m).__name__ == "SharedExperts" and isinstance(getattr(m, "_output", None), list):
                        found.append(m)
                    try:
                        h = getattr(m, "_shared_experts", None)
                    except Exception:
                        h = None
                    if h is not None:
                        held.append(h)
            roots[name] = True if n or name != "layer" else "no modules()"
        except Exception as exc:
            roots[name] = repr(exc)[:200]
    ids = {id(m) for m in found}
    return found, roots, sorted({type(h).__name__ for h in held if id(h) not in ids})


def _feg_install(c):
    """Wrap ``c.env.forward`` (an instance attribute; the class and the harness bytes are untouched)."""
    import sys
    env = c.env
    fwd = env.forward
    ses, roots, unknown = _feg_shared_experts(env)
    if not any(v is True for v in roots.values()):
        raise RuntimeError("[forward_exc_guard] neither the layer's modules nor the vLLM forward registry can be read "
                           "(" + repr(roots) + "): the declared guard (meta.forward_exc_guard) cannot find the MoE "
                           "shared-experts slots")
    if unknown:
        raise RuntimeError("[forward_exc_guard] a MoE runner holds shared experts that are not a SharedExperts with an "
                           "_output slot list (" + ", ".join(unknown) + "): vLLM's slot protocol changed and the "
                           "declared guard (meta.forward_exc_guard) cannot find the slots")
    st = c._mk_feg
    print("[forward_exc_guard] installed: " + str(len(ses)) + " MoE shared-experts slot owner(s); roots "
          + ", ".join(k + ("" if v is True else " (" + str(v) + ")") for k, v in roots.items()),
          file=sys.stderr, flush=True)

    def left_set():
        return sum(1 for m in ses for x in m._output if x is not None)

    def forward(kv, *a, **kw):
        if st["tainted"] is not None:
            st["exc"] = _MkPoolTainted(st["tainted"])
            raise st["exc"] from st["cause"]
        if st["stale"] is not None:
            raise RuntimeError(st["stale"])
        n = left_set()
        if n:
            st["stale"] = ("[forward_exc_guard] stale slot: " + str(n) + " MoE shared-experts output slot(s) set at "
                           "the start of a layer forward: an earlier forward returned normally without consuming them "
                           "(a layer / adapter bug; never reset)")
            print(st["stale"], file=sys.stderr, flush=True)
            raise RuntimeError(st["stale"])
        try:
            return fwd(kv, *a, **kw)
        except BaseException as exc:
            try:
                n = left_set()
            except Exception:
                n = -1
            print("[forward_exc_guard] layer forward raised " + type(exc).__name__ + ": " + repr(exc)[:300]
                  + "; slots_left_set=" + (str(n) if n >= 0 else "unknown"), file=sys.stderr, flush=True)
            if n == 0:
                raise
            for m in ses:
                try:
                    for i in range(len(m._output)):
                        m._output[i] = None
                except Exception:
                    pass
            st["cause"] = exc
            st["tainted"] = ("[forward_exc_guard] pool tainted: a layer forward raised " + type(exc).__name__
                             + " with " + (str(n) if n >= 0 else "an unknown number of") + " MoE shared-experts output "
                             "slot(s) left set (cleared): this rank stops (its peers' collectives may be unpaired)")
            st["exc"] = _MkPoolTainted(st["tainted"])
            raise st["exc"] from exc

    forward._mk_feg = True
    env.forward = forward


def _mk_forward_exc_guard(c):
    """Install the guard on the DecoderCases instance ``c``: ``c.setup`` wraps the env's forward once it is built;
    ``c.teardown`` of a tainted rank prints the fatal traceback and exits without the teardown barrier."""
    c_setup, c_teardown = c.setup, c.teardown
    c._mk_feg = {"stale": None, "tainted": None, "cause": None, "exc": None}

    def guarded_setup(h, meta, rank, world):
        c_setup(h, meta, rank, world)
        _feg_install(c)

    def guarded_teardown():
        st = c._mk_feg
        if st["tainted"] is None:
            return c_teardown()
        import os
        import sys
        import traceback
        e = st["exc"]
        traceback.print_exception(type(e), e, e.__traceback__, file=sys.stderr)
        print(st["tainted"] + " (exit 1 without the teardown barrier)", file=sys.stderr, flush=True)
        sys.stdout.flush()
        os._exit(1)

    c.setup, c.teardown = guarded_setup, guarded_teardown


_mk_forward_exc_guard(_C)
