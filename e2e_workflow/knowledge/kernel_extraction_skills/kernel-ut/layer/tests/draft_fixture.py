"""MKDRAFT-3 test helper: a drafter task's meta (mk.mt/2) and the facts its capture records (facts/draft.json,
facts/steps.json), shaped like the first target (GLM-5.3 NextN on SGLang ca4bedfffa, DRAFTER_DESIGN 9 / 11).
Values are the design's / the source's; nothing here is read by fixed code."""
import copy
import importlib.util
import os

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MT_PATH = os.path.join(LAYER, "judge", "mt_cases.py")
# MKDRAFT5-1: the seq_lens rules ca4 runs (observed): extend P + Q, every chain step P + a (chain_base)
SEQ_LENS = {"draft_extend": "prefix_plus_q", "draft_decode": "chain_base"}


def load_mt(name="_draft_fixture_mt"):
    spec = importlib.util.spec_from_file_location(name, MT_PATH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def spec(**kw):
    s = {"phases": ["draft_extend", "draft_decode"], "q_per_req": 6, "draft_chain": 4, "draft_num_reqs": [1, 4],
         "draft_contexts": [1024, 8192], "draft_ctx_mix": [[1024, 8192, 2048, 4096]],
         "draft_seed": {"reuse": True, "width": 2048}, "speculative": {"algorithm": "EAGLE", "topk": 1}}
    s.update(kw)
    return {k: v for k, v in s.items() if v is not None}


def meta(M=None, **kw):
    M = M or load_mt()
    mt = M.mt_meta(spec(**kw))
    m = {"context_buckets": [1024, 8192], "mt": mt, "phases": list(mt["phases"]),
         "framework": {"name": "sglang"}}
    m["widths"] = sorted({e["T"] for e in M.deploy_grid(m)})
    return m


def facts(meta_, M=None):
    """facts/draft.json of ``meta_`` (consistent with it)."""
    M = M or load_mt()
    d = meta_["mt"]["draft"]
    grid = M.deploy_grid(meta_)
    reuse = bool(d["seed"]["reuse"])
    return {
        "schema": "mk.facts/1", "phase": "draft", "framework": "sglang", "spec_algorithm": "EAGLE",
        "draft_class": "sglang.srt.models.deepseek_nextn:DeepseekModelNextN", "draft_layer_ids": [78],
        "target_num_hidden_layers": 78, "q_per_req": d["q_per_req"], "chain": d["chain"],
        "num_steps": d["chain"] + 1, "topk": 1, "ragged": "static", "seq_lens_semantics": dict(SEQ_LENS),
        "extend_rows_rule": "verify_rows",
        "entry": {"form": "eh_proj(cat(enorm(e), hnorm(h)))", "concat_order": ["e", "h"],
                  "eps": {"enorm": 1e-5, "hnorm": 1e-5}, "eps_shared": False, "pos0_mask": False,
                  "eh_proj": {"dtype": "bfloat16", "shape": [6144, 12288], "tp": "replicated", "quantized": False},
                  "embed_source": "target_shared", "norm_weights_rel": 0.37},
        "hidden": {"extend_source": "target hidden states of the verify rows (spec_info.hidden_states)",
                   "recycle": "post_final_norm"},
        "seed": ({"reuse": True, "mechanism": "index_share_for_mtp_iteration", "width": d["seed"]["width"],
                  "width_rule": "index_topk + index_kpool - 1", "index_kpool": 1, "dtype": "int32", "pad": -1,
                  "row_map": "last_accepted_row", "select": "dsa_seed_topk_select",
                  "count_rule": "valid_entries", "attends_own_row": False, "chain_reuse": "every_decode_step"}
                 if reuse else {"reuse": False, "mechanism": None, "width": None}),
        "logits_rows": {"draft_extend": "selected_per_request", "draft_decode": "all"},
        "layer": {"class": "sglang.srt.models.deepseek_v2:DeepseekV2DecoderLayer", "n_routed_experts": 256,
                  "experts_per_tok": 8, "n_shared": 1, "scoring": "sigmoid", "routed_scaling": 2.5,
                  "swa_width": None, "index_topk": 2048, "own_indexer": True, "residual_in": None},
        "kv": {"pool": "draft", "separate_from_target": True, "caches": [{"key": "attn_mqa"}, {"key": "index_k"}]},
        "sampling": {"greedy_only": True, "rejection_sampling": False},
        "tail": {"norm": "shared_head.norm", "where": "inside the entry owner's forward (native)"},
        "num_reqs": sorted({e["R"] for e in grid}),
        "widths": {ph: sorted({e["T"] for e in grid if e["phase"] == ph}) for ph in M.DRAFT_PHASES
                   if any(e["phase"] == ph for e in grid)},
        "source": {"meta_mt_draft": copy.deepcopy(d)},
        # MKDRAFT3 G3: what the capture harness saw (== the steps(meta_) below: one cycle per deployed extend case)
        "observed": observed(meta_, M),
    }


def observed(meta_, M=None):
    """facts/draft.json ``observed`` of a capture whose recorded steps are ``steps(meta_)`` (every check made)."""
    M = M or load_mt()
    st = steps(meta_, M)["steps"]
    ne = sum(1 for s in st if s["phase"] == M.DRAFT_EXTEND)
    nd = sum(1 for s in st if s["phase"] == M.DRAFT_DECODE)
    reuse = bool(meta_["mt"]["draft"]["seed"]["reuse"])
    return {"draft_calls": ne + nd, "graph_capture_calls": 0, "extend_steps": ne, "decode_steps": nd,
            "checked": {"seq_lens_semantics": ne + nd, "extend_rows_rule": ne, "recycle": nd,
                        "row_map": nd if reuse else 0, "seed": nd if reuse else 0, "count_rule": nd if reuse else 0},
            "script": "draft_capture_sglang.py", "version": "1"}


def steps(meta_, M=None, *, informative=True, sem=None):
    """facts/steps.json of a capture of ``meta_``: one extend + chain decode sub-steps per deployed (R, ctx) pair,
    with the informativeness evidence fields. ``informative`` False: every evidence field at its uninformative value
    (one distinct seed row, no pad, every context <= index_topk, one distinct hidden row). MKDRAFT5-1: every step
    carries its positions and chain_step, its seq_lens by ``sem`` (per phase; default ``SEQ_LENS``)."""
    M = M or load_mt()
    sem = M.draft_seq_lens_rules(sem or SEQ_LENS)
    d = meta_["mt"]["draft"]
    Q, chain = d["q_per_req"], d["chain"]
    out, i = [], 0
    for e in M.deploy_grid(meta_):
        if e["phase"] != M.DRAFT_EXTEND:
            continue
        R, cl = e["R"], e["ctx_list"]
        if not informative:
            cl = [min(c, 1024) for c in cl]
        lay = M.draft_step_layout(cl, Q, chain, cl, [Q] * R)
        for s in lay["subs"]:
            st = {"index": i, "case": e["sig"] if s["phase"] == M.DRAFT_EXTEND else
                  M.sig_for(M.DRAFT_DECODE, R, 1, e["ctx_list"]),
                  "phase": s["phase"], "width": R, "num_reqs": R, "q_per_req": s["Q"], "tokens": s["T"],
                  "positions": list(s["positions"]), "chain_step": int(s.get("step") or 0),
                  "seq_lens": M.draft_seq_lens(s["phase"], sem[s["phase"]], s["positions"], s["R"], s.get("step")),
                  "hidden_distinct_rows": (s["T"] if informative else 1)}
            if s["phase"] == M.DRAFT_DECODE and d["seed"]["reuse"]:      # G3: seed evidence only with reuse
                st["seed_distinct_rows"] = R if informative else 1
                w = d["seed"]["width"] or 0
                st["seed_rows_with_pad"] = sum(1 for c in cl if c < w) if informative else 0
            out.append(st)
            i += 1
    return {"schema": "mk.facts/1", "n_steps": len(out), "steps": out}
