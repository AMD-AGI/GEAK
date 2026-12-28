#!/usr/bin/env python3
"""EXAMPLE (MKSLIM3 WP-T2): WRITTEN FOR vLLM 0.32.1rc1.dev602+g5d35ce393 and 0.34.1rc1.dev173+g5aea30579 (sources
read at f09d5e30c; MKE2E T13/T16/T19/T26 and T03/T11). The vLLM half of the Contract draft's facts, moved verbatim
out of the neutral ``tools/contract_draft.py`` (``_golden``, the serve-flag / server-log readings of
``_deploy_facts``, the speculative-config / DCP / aiter-bmm readings of ``_mla_gdn_facts``, the QuickReduce env of
the all-reduce deploy, the linear / norm / all-reduce table names and the recipes' symbolic backends).

Loaded through ``tools/fw_examples.py`` (role ``draft_facts``; ``fw_examples.reading``): the draft asks the task's
framework example first and falls back to THIS one for a name the other example does not define (the draft applied
these readings to every task before they moved here; ``draft_facts_sglang.py`` overrides what SGLang records
differently). What it encodes about vLLM (adapt a copy for another build: ``references/framework_internals.md``):

* the engine core's ``compilation_config={...}`` log line (``CompilationMode`` / ``CUDAGraphMode`` enum reprs,
  ``custom_ops``, ``pass_config`` fusion flags; vllm/config/compilation.py) and the ``enforce_eager`` engine arg;
* the KV-cache log lines (``kv cache group sizes (...)``, ``Using <X> KV cache layout``) and the serve flags /
  engine args ``--dtype``, ``--max-model-len`` / ``max_model_len``, ``--enable-expert-parallel``,
  ``--speculative-config`` / ``speculative_config``, ``--decode-context-parallel-size`` / ``-dcp``;
* the env switches ``VLLM_ROCM_USE_AITER{,_FP8BMM,_FP4BMM}`` (vllm/_aiter_ops.py:2580-2589, defaults
  vllm/envs.py:1271, 1373, 1378) and ``VLLM_ROCM_QUICK_REDUCE_{QUANTIZATION,MIN_SIZE_BYTES_MB}``;
* the knowledge/backends/vllm table names the draft fills in (fp8 block / unquantized linear, ir_rms_norm,
  tp_all_reduce) and the backend-selection log prefixes (``Using X ...``, ROCm's ``Overriding with X``).

Verify an adapted copy: the draft's ``golden`` / ``kv_block_sizes_logged`` / ``spec_decode`` facts against the
task's server.log and meta.regime (``contract_tool.py inspect``). A log line this example cannot read is reported as
``UNKNOWN_INTERFACE`` (:func:`framework_facts`), never guessed.
"""
from __future__ import annotations

import json
import re

import contract_aliases as CA

WRITTEN_FOR = {"vllm": "0.32.1rc1.dev602+g5d35ce393, 0.34.1rc1.dev173+g5aea30579 (sources f09d5e30c)"}

# the knowledge/backends/<dir> the table names below live in (a backend path is "<TABLE_FW>/<table>")
TABLE_FW = "vllm"
NORM_TABLE = "ir_rms_norm"
AR_TABLE = "tp_all_reduce"
LINEAR_TABLES = ("fp8_block_linear", "unquantized_linear")
# server-log lines that select a backend: "Using X ..." and vLLM ROCm's "... Overriding with X out of potential
# backends" (the attention backend when incompatible ones are dropped, T2 Qwen3)
SELECTION_LOG_HINTS = ("Using ", "Overriding with ")


def linear_backend_path(fmt):
    """The linear table of a weight of format ``fmt`` (``fp8*`` -> block fp8, else unquantized), as a backend path."""
    return f"{TABLE_FW}/{LINEAR_TABLES[0] if 'fp8' in str(fmt or '') else LINEAR_TABLES[1]}"


# golden key (contract_draft.GOLDEN_PASS_KEYS) -> compilation_config.pass_config field (vllm/config/compilation.py
# PassConfig)
GOLDEN_PASS_FIELDS = (("qk_norm_rope_fusion", "enable_qk_norm_rope_fusion"),
                      ("fuse_qk_norm_rope_kvcache", "fuse_qk_norm_rope_kvcache"),
                      ("fuse_rope_kvcache", "fuse_rope_kvcache"))
_MODE_RE = r"'mode':\s*<CompilationMode\.(\w+)"
_CG_RE = r"'cudagraph_mode':\s*<CUDAGraphMode\.(\w+)"


def golden(regime, log_text):
    """Compilation state of the process that produced the golden capture.

    From the capture server's ``compilation_config={...}`` log line (the last one: the engine
    core's); without a log, an ``enforce_eager`` capture engine means no compile and no graphs.
    Unknown fields stay None."""
    g = {"inductor": None, "cudagraph": None, "full_decode_cudagraph": None, "capture_sizes": None,
         "custom_ops": None, "source": None}
    lines = [ln for ln in log_text.splitlines() if "compilation_config=" in ln]
    if lines:
        ln = lines[-1]
        mode = re.search(_MODE_RE, ln)
        backend = re.search(r"'backend':\s*'(\w*)'", ln)
        cg = re.search(_CG_RE, ln)
        sizes = re.search(r"'cudagraph_capture_sizes':\s*\[([^\]]*)\]", ln)
        ops = re.search(r"'custom_ops':\s*\[([^\]]*)\]", ln)
        if mode:
            g["inductor"] = mode.group(1) != "NONE" and bool(backend) and backend.group(1) == "inductor"
        if cg:
            g["cudagraph"] = cg.group(1) != "NONE"
            g["full_decode_cudagraph"] = cg.group(1) in ("FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE")
        if sizes:
            g["capture_sizes"] = [int(x) for x in re.findall(r"\d+", sizes.group(1))]
        if ops:
            g["custom_ops"] = re.findall(r"'([^']*)'", ops.group(1))
        # pass_config.fuse_norm_quant as logged; without Inductor no compile pass runs (False)
        fnq = re.search(r"'fuse_norm_quant':\s*(True|False)", ln)
        g["fuse_norm_quant"] = (fnq.group(1) == "True") if fnq else (False if g["inductor"] is False else None)
        # V6 (additive): the rope / qk-norm fusion passes of pass_config, the same way (logged value;
        # without Inductor no compile pass runs, so False)
        for key, field in GOLDEN_PASS_FIELDS:
            m = re.search(rf"'{field}':\s*(True|False)", ln)
            g[key] = (m.group(1) == "True") if m else (False if g["inductor"] is False else None)
        g["source"] = "server.log compilation_config"
        return g
    engine = (regime or {}).get("engine") or {}
    if engine.get("enforce_eager") is True:
        g.update(inductor=False, cudagraph=False, full_decode_cudagraph=False, capture_sizes=[],
                 fuse_norm_quant=False, source="regime.engine.enforce_eager",
                 **{key: False for key, _ in GOLDEN_PASS_FIELDS})
    return g


def _flag(flags, *names):
    for n in names:
        if n in flags and flags.index(n) + 1 < len(flags):
            return flags[flags.index(n) + 1]
    return None


def serve_facts(regime, log_text):
    """The deploy facts vLLM's serve flags / engine args / server log record: ``dtype`` (``--dtype``, None for
    ``auto`` / absent: the config decides), ``kv_block_sizes_logged`` (the KV-cache group sizes line),
    ``kv_cache_layout_logged``, ``expert_parallel``, ``max_model_len`` (deployed engine, engine, ``--max-model-len``)."""
    engine = regime.get("engine") if isinstance(regime.get("engine"), dict) else {}
    flags = [str(x) for x in regime.get("serve_flags") or []]
    dtype = _flag(flags, "--dtype")
    groups = re.search(r"kv cache group sizes \(([^)]*)\)", log_text)
    layout = re.search(r"Using (\w+) KV cache layout", log_text)
    mml = next((int(x["max_model_len"]) for x in (regime.get("deployed_engine") or {}, engine)
                if x.get("max_model_len")), None)
    if mml is None and "--max-model-len" in flags and flags.index("--max-model-len") + 1 < len(flags):
        mml = int(flags[flags.index("--max-model-len") + 1])
    return {"dtype": dtype if dtype and dtype != "auto" else None,
            "kv_block_sizes_logged": sorted({int(x) for x in re.findall(r"\d+", groups.group(1))}) if groups else [],
            "kv_cache_layout_logged": layout.group(1) if layout else None,
            "expert_parallel": "--enable-expert-parallel" in flags or bool(engine.get("enable_expert_parallel")),
            "max_model_len": mml}


def speculative_config(flags, engines):
    """The deployment's ``speculative_config`` (engine args, else ``--speculative-config`` JSON; ``{"unparsed":
    text}`` when that is not JSON); None when neither sets one. Recorded engine args without the key mean the vLLM
    default (no speculative config)."""
    spec_cfg = next((e.get("speculative_config") for e in engines if e.get("speculative_config")), None)
    if spec_cfg is None and _flag(flags, "--speculative-config"):
        try:
            spec_cfg = json.loads(_flag(flags, "--speculative-config"))
        except ValueError:
            spec_cfg = {"unparsed": _flag(flags, "--speculative-config")}
    return spec_cfg


def decode_context_parallel(flags, engines):
    """The decode context parallel size (engine args, else ``--decode-context-parallel-size`` / ``-dcp``); None."""
    return next((e.get("decode_context_parallel_size") for e in engines
                 if e.get("decode_context_parallel_size") is not None), None) \
        or _flag(flags, "--decode-context-parallel-size", "-dcp")


def _env_flag(env, key, default):
    """A boolean vLLM env var as vLLM parses it (``"1"`` / ``"true"``); ``default`` is vLLM's own."""
    raw = (env or {}).get(key)
    return default if raw in (None, "") else str(raw).strip().lower() in ("1", "true")


def aiter_mla_bmm(env, gfx):
    """rocm_aiter_ops.is_fp8bmm_enabled() or is_fp4bmm_enabled() (vllm/_aiter_ops.py:2580-2589, env defaults
    vllm/envs.py:1271, 1373, 1378: all False; fp4 bmm needs CDNA 4 = gfx950)."""
    return _env_flag(env, "VLLM_ROCM_USE_AITER", False) and (
        _env_flag(env, "VLLM_ROCM_USE_AITER_FP8BMM", False)
        or (_env_flag(env, "VLLM_ROCM_USE_AITER_FP4BMM", False) and gfx == "gfx950"))


def ar_deploy(env):
    """The QuickReduce inputs of the all-reduce table: ``(qr_quant, qr_min_bytes)``. The default QuickReduce floor
    is large (16 MiB); the env may lower it."""
    qr = env.get("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION") or "NONE"
    qr_min = None
    if qr != "NONE":
        mb = env.get("VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB")
        qr_min = int(float(mb) * 1024 * 1024) if mb not in (None, "") else 16 * 1024 * 1024
    return qr, qr_min


# Symbolic backends of the recipes -> the tables collect_facts can resolve them to (contract_draft.lint_recipes).
_LIN = LINEAR_TABLES
SYMBOLIC_BACKENDS = {
    "$qkv_backend_path": _LIN,
    "$o_proj_backend_path": _LIN,
    "$mlp_linear_backend_path": _LIN,
    "$moe_backend_path": tuple(sorted(set(CA.MOE_BACKEND_TO_TABLE.values()))),
    "$attn_backend_path": tuple(sorted(set(CA.ATTN_BACKEND_TO_TABLE.values()) - set(CA.MLA_ATTN_TABLES))),
    # an MLA layer's attention (collect_facts mla_backend_path: the attention table when it is an MLA one)
    "$mla_backend_path": tuple(sorted(CA.MLA_ATTN_TABLES)),
    # a gated-delta-rule layer's projections (collect_facts gdn_*_backend_path, by the weight's dtype)
    "$gdn_qkvz_backend_path": _LIN,
    "$gdn_ba_backend_path": _LIN,
    "$gdn_out_backend_path": _LIN,
    # a MoE block's shared expert projections (collect_facts shared_linear_backend_path, by the weight's dtype)
    "$shared_linear_backend_path": _LIN,
    # the norm stages (collect_facts norm_backend_path)
    "$norm_backend_path": (NORM_TABLE,),
    # I4: a sparse MLA layer's projections (collect_facts dsa_*_backend_path, by the weight's dtype), its indexer
    # (collect_facts indexer_backend_path) and its index-list MLA decode (sparse_mla_backend_path)
    "$dsa_qkv_a_backend_path": _LIN,
    "$dsa_q_b_backend_path": _LIN,
    "$dsa_index_q_backend_path": _LIN,
    "$dsa_index_kw_backend_path": _LIN,
    "$indexer_backend_path": tuple(sorted(set(CA.SPARSE_INDEXER_TO_TABLE[TABLE_FW].values()))),
    "$sparse_mla_backend_path": ("ROCM_AITER_MLA_SPARSE",),
}


def framework_facts(cd, facts, task, meta, cfg, reference_pt=None):
    """``collect_facts``' vLLM half: the readings above already ran inside ``collect_facts`` (they are the default
    framework's); here only the interface check -- a ``compilation_config=`` log line whose compile / graph mode
    this example cannot read is ``UNKNOWN_INTERFACE`` (a draft problem naming this example), never a silent None."""
    lines = [ln for ln in cd._server_log_text(task).splitlines() if "compilation_config=" in ln]
    if lines and not (re.search(_MODE_RE, lines[-1]) and re.search(_CG_RE, lines[-1])):
        facts["framework_example_problems"] = list(facts.get("framework_example_problems") or []) + [
            f"UNKNOWN_INTERFACE golden: {__file__} (written for vllm {WRITTEN_FOR['vllm']}) reads no compile / "
            f"cudagraph mode from the server.log compilation_config line ({lines[-1].strip()[:160]!r}); adapt a copy "
            "(references/framework_internals.md)"]
    return facts
