"""Skill / role text of Module B (S3.3): files present, named paths exist (or are produced by another package /
at run time and listed here), no judge number restated (PRINCIPLES P2 / V5 R6), role inputs = the driver's keys."""
import glob
import os
import re

import pytest

LA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEAK = os.path.abspath(os.path.join(LA, "..", ".."))
KUT = os.path.join(GEAK, "e2e_workflow", "knowledge", "kernel_extraction_skills", "kernel-ut")
SKILLS = ("layer-contract", "layer-direct", "layer-optimize")

TEXT = (["SKILL.md", "PRINCIPLES.md", "roles/architect.md", "roles/fusion_engineer.md", "roles/optimize.md"]
        + [f"skills/{s}/{f}" for s in SKILLS for f in ("SKILL.md", "pitfalls.md")])
REFERENCES = {
    "layer-contract": ("draft_and_identify", "stage_graph", "references_f64", "numerics", "fit_params",
                       "resource_plan", "probe_points", "backend_tables", "framework_internals"),
    "layer-direct": ("adapter", "probe_build", "census", "kv_layout", "topk_out", "op_templates"),
    "layer-optimize": ("optimize_task", "handback"),
}
# written by other work packages (INTERFACE.md §1) or at run time; existence is not this package's to check
PRODUCED = {
    "judge/cold_verify.py", "judge/CONSTANTS.md", "judge/CONSTANTS.json", "judge/manifest.json", "judge/tol_rule.py",
    "judge/ref_lib.py", "judge/contract_finish.py", "judge/direct_gate.py", "judge/probe.py", "judge/walkback.py",
    "judge/handback_check.py",
    "skills/layer-contract/tools/contract_tool.py", "skills/layer-contract/tools/ref_stage_lib.py",
    "skills/layer-contract/tools/contract_draft.py", "skills/layer-contract/tools/contract_fit.py",
    "skills/layer-contract/tools/contract_identify.py", "skills/layer-contract/tools/stage_templates.py",
    "skills/layer-contract/tools/contract_ref_emit_gqa.py", "skills/layer-contract/tools/",
    "skills/layer-direct/tools/prepare_direct.py", "skills/layer-direct/tools/isa_resources.py",
    "skills/layer-direct/tools/reference_filter.py", "skills/layer-direct/tools/",
    "skills/layer-optimize/tools/optimize_task.py", "skills/layer-optimize/tools/pack_handback.py",
    "skills/layer-optimize/tools/final_report.py", "skills/layer-optimize/tools/",
    "layer_author.js",
}
PATH_RE = re.compile(r"`((?:skills|roles|knowledge|runtime|judge|tools|references)/[\w./-]*)`")


def _read(rel):
    with open(os.path.join(LA, rel)) as fh:
        return fh.read()


def _all_text_files():
    out = list(TEXT)
    for s, refs in REFERENCES.items():
        out += [f"skills/{s}/references/{r}.md" for r in refs]
    return out


def test_files_present():
    missing = [f for f in _all_text_files() if not os.path.isfile(os.path.join(LA, f))]
    assert not missing, missing


def test_frontmatter_names():
    assert _read("SKILL.md").startswith("---\nname: scratch-to-monokernel\n")
    for s in SKILLS:
        assert _read(f"skills/{s}/SKILL.md").startswith(f"---\nname: {s}\n"), s


def _resolve(src_rel, token):
    """Where a path named in ``src_rel`` lives: skill-local ``tools/`` / ``references/`` resolve to that skill."""
    m = re.match(r"skills/([\w-]+)/", src_rel)
    if m and token.split("/")[0] in ("tools", "references"):
        return f"skills/{m.group(1)}/{token}"
    return token


def test_named_paths_exist():
    bad = []
    for rel in _all_text_files():
        for line in _read(rel).splitlines():
            for m in PATH_RE.finditer(line):
                tok = m.group(1)
                if any(c in tok for c in "<*$") or tok.endswith("/...") or "OLD" in line[:m.start()]:
                    continue      # a placeholder, or a path of the OLD tree cited as a source
                path = _resolve(rel, tok.rstrip("."))
                if path in PRODUCED or path.rstrip("/") + "/" in PRODUCED:
                    continue
                if not os.path.exists(os.path.join(LA, path)):
                    bad.append(f"{rel}: `{tok}` -> {path}")
    assert not bad, "\n".join(bad)


def test_kut_paths_exist():
    for p in ("SKILL.md", "references/layer-ut.md", "layer/mkut.py"):
        assert os.path.exists(os.path.join(KUT, p)), p


# judge numbers (judge/CONSTANTS.json) phrased so that a reader could act on them; the text names them instead
FORBIDDEN = [
    (r"\b512\b", "DIRECT_LIMITS vgpr"), (r"65536|64\s?KiB", "DIRECT_LIMITS lds"), (r"\b1\.25\b", "ACCUM_GROWTH"),
    (r"(?<![\w.])0\.05\b", "SLOW_SPEEDUP"), (r"1e-12|1e-9", "FALLBACK_TOL / F9_TOL"), (r"(?<![\w.])1\.5\b", "WEAK_DERIVED_OVER_MECH"),
    (r"\b[34](\.0)?\s?[x×*]\s?(layer_tol|measured|noise|tol\b)", "tol rule / margin multipliers"),
    (r"1,\s?7,\s?all", "PROBE_BLOCKS"), (r"\bFRESH_STRIDE\s?=\s?\d|\bstride (of )?17\b|\b17\b", "FRESH_STRIDE"),
    (r"(steps|repeats)\s?=?\s?[34]\b", "PROBE_STEPS / PROBE_REPEATS"), (r"\bCENSUS_(REPLAYS|WARMUP)\s?=", "census counts"),
]


def test_no_judge_number_restated():
    bad = []
    for rel in _all_text_files():
        for i, line in enumerate(_read(rel).splitlines(), 1):
            for pat, what in FORBIDDEN:
                if re.search(pat, line):
                    bad.append(f"{rel}:{i}: {what}: {line.strip()[:120]}")
    assert not bad, "\n".join(bad)


# the driver's agent inputs (design 20_layer_author/layer_author_js.md §5, A2 / A3 / A4)
A2 = ["LAYER_TASK_DIR", "TASK_SNAPSHOT", "CONTRACT_DIR", "FAMILY", "LAYER_IFACE", "KNOW", "RECIPES", "BACKEND_TABLES",
      "CONTRACT_TOOLS", "CV", "DEVICE_GFX", "PHYSICAL_CU_COUNT", "WIDTHS", "PHASES", "CASES", "FIT_PARAMS",
      "FRAMEWORK_SRC", "GPU_IDS", "GPU_LOCK", "CONTRACT_VERDICT", "WORK_DIR", "W", "TASK", "LA"]
A3 = ["LAYER_TASK_DIR", "TASK_SNAPSHOT", "CONTRACT_DIR", "STAGES_JSON", "REF_STAGES", "NATIVE_SOURCES", "NUMERICS",
      "LAYER_TOL", "CU_PLAN", "WIDTHS", "PHASES", "CASES", "FUSE_DIR", "FUSE_WORKSPACE", "PREPARE_JSON",
      "TEMPLATE_FILLS", "GUARD_JSON", "RUNTIME_DIR", "PRIMITIVES", "MK_SKILLS", "STAGE_TIMELINE", "BACKEND_TABLES",
      "REFERENCE_FILTER", "MODEL_CONFIG", "ISA_RESOURCES", "CV", "DEVICE_GFX", "PHYSICAL_CU_COUNT", "DIRECT_MINUTES",
      "GPU_IDS", "GPU_LOCK", "GATE_FEEDBACK", "PREVIOUS_VERDICT", "WORK_DIR", "W", "TASK", "LA"]
A4 = A3 + ["SPEED_ROUND", "SPEED_TARGET", "BEST_SPEEDUP", "BEST_VERDICT", "LAST_SPEED_ROUND"]


def _inputs_keys(rel):
    text = _read(rel)
    sec = text.split("## Inputs", 1)[1].split("\n## ", 1)[0]
    rows = [ln for ln in sec.splitlines() if ln.startswith("| `")]
    return {k for ln in rows for k in re.findall(r"`([A-Z][A-Z0-9_]*)`", ln.split("|")[1])}


@pytest.mark.parametrize("rel,keys", [("roles/architect.md", A2), ("roles/fusion_engineer.md", A4)])
def test_role_inputs_equal_driver_keys(rel, keys):
    got = _inputs_keys(rel)
    assert got == set(keys), f"missing {sorted(set(keys) - got)}, extra {sorted(got - set(keys))}"


def test_decisions_reflected():
    contract = _read("skills/layer-contract/SKILL.md")
    for needle in ("N-4", "N-5", "N-6", "N-7", "weak_controls"):
        assert needle in contract, needle
    assert "blocked" in _read("skills/layer-direct/SKILL.md")
    assert "route=direct only" in _read("SKILL.md")
    assert "frozen TP group" in _read("skills/layer-optimize/SKILL.md")


def test_cold_verify_verbs_known():
    """Every `CV <verb>` / `cold_verify.py <verb>` in the text is a verb of the cold_verify CLI (INTERFACE.md §6)."""
    verbs = {"selfcheck", "lock", "verify", "dry", "accept", "explain"}
    bad = []
    for rel in _all_text_files():
        for m in re.finditer(r"(?:\$CV|cold_verify\.py|`CV)\s+([a-z][\w-]*)", _read(rel)):
            if m.group(1) not in verbs:
                bad.append(f"{rel}: {m.group(0)}")
    assert not bad, bad


def test_no_pycache_in_copies():
    for d in ("knowledge", "runtime", "skills"):
        assert not glob.glob(os.path.join(LA, d, "**", "__pycache__"), recursive=True), d


# ---- MKREV text review (reviewA_commands / reviewA_content): checks that would have caught the findings ----

def _md_files():
    """Every agent-facing *.md of this module (the pinned judge/ is not agent text)."""
    out = []
    for d, ds, fs in os.walk(LA):
        rel = os.path.relpath(d, LA)
        ds[:] = sorted(x for x in ds if x not in ("judge", "tests", "__pycache__", ".git", "node_modules"))
        out += [os.path.normpath(os.path.join(rel, f)) for f in sorted(fs) if f.endswith(".md")]
    return out


def _js_keys(fn):
    body = _read("layer_author.js").split(f"function {fn}(")[1].split("\n}\n")[0].split("return", 1)[1]
    return (set(re.findall(r"\b([A-Z][A-Z0-9_]*)\s*:(?!\s*\$)", body))
            | set(re.findall(r"(?<!\$)[{,]\s*([A-Z][A-Z0-9_]*)\s*(?=[,}])", body)))


@pytest.mark.parametrize("fn,keys", [("contractInputs", A2), ("directInputs", A3)])
def test_driver_keys_listed_in_role(fn, keys):
    """Every key the driver passes (layer_author.js) is in the role's Inputs table (LA / W / TASK included)."""
    missing = _js_keys(fn) - set(keys)
    assert not missing, f"{fn}: driver keys not in the role table: {sorted(missing)}"


def _commands(text, verbs, tools=r"\$CV|`CV|\bCV|cold_verify\.py|contract_tool\.py"):
    """(line no, command text) of every `<tool> <verb>` command in ``text``: a code-block command with its ``\\``
    continuation lines, or an inline command up to its closing backtick (inline code may wrap lines). A bare mention
    without any ``--`` flag is not a command."""
    out = []
    lines = text.splitlines()
    for m in re.finditer(rf"(?:{tools})\s+({verbs})\b", text):
        i = text.count("\n", 0, m.start())
        line = lines[i]
        col = m.start() - (text.rfind("\n", 0, m.start()) + 1)
        if re.match(r"\s{4,}", line) and "`" not in line[:col]:
            seg, j = line[col:], i
            while lines[j].rstrip().endswith("\\") and j + 1 < len(lines):
                j += 1
                seg += " " + lines[j].strip()
        else:
            end = text.find("`", m.end())
            seg = text[m.start(): end if end >= 0 else m.end() + 400].replace("\n", " ")
        if "--" in seg:
            out.append((i + 1, seg))
    return out


def test_lock_and_dry_commands_carry_gpu_ids():
    """cold_verify.py lock / dry REQUIRE --gpu-ids (argparse exits 2 without it); every written command has it."""
    bad = []
    for rel in _md_files():
        for ln, cmd in _commands(_read(rel), "lock|dry"):
            if "--gpu-ids" not in cmd:
                bad.append(f"{rel}:{ln}: {cmd[:140]}")
    assert not bad, "\n".join(bad)


def test_command_scanner_sees_the_commands():
    """The scanner above finds the commands it guards (no vacuous pass)."""
    found = {rel: _commands(_read(rel), "lock|dry") for rel in
             ("roles/architect.md", "roles/fusion_engineer.md", "roles/optimize.md", "skills/layer-direct/SKILL.md",
              "skills/layer-contract/SKILL.md", "skills/layer-optimize/SKILL.md")}
    assert all(found.values()), {k: len(v) for k, v in found.items()}
    assert _commands("    $CV lock final --work $W --task $T", "lock|dry")
    assert not [c for _, c in _commands("x `$CV dry direct --work $W\n--only probe` y", "lock|dry") if "--gpu-ids" in c]


def test_no_tool_without_cli():
    """contract_fit.py has no __main__ (a silent no-op); isa_resources.py runs with -B."""
    bad = []
    for rel in _md_files():
        t = _read(rel)
        if re.search(r"contract_fit\.py\s+fit-params", t):
            bad.append(f"{rel}: contract_fit.py fit-params (use contract_tool.py fit-params)")
        if re.search(r"python3\s+(\$ISA_RESOURCES|\S*isa_resources\.py)", t):
            bad.append(f"{rel}: isa_resources without python3 -B")
    assert not bad, bad
    for f in ("skills/layer-contract/SKILL.md", "skills/layer-contract/references/fit_params.md"):
        assert "contract_tool.py fit-params" in _read(f), f


def _inputs_rows(rel):
    sec = _read(rel).split("## Inputs", 1)[1].split("\n## ", 1)[0]
    return {k: ln for ln in sec.splitlines() if ln.startswith("| `")
            for k in re.findall(r"`([A-Z][A-Z0-9_]+)`", ln.split("|")[1])}


def test_direct_reads_the_judged_contract_snapshot():
    """PHASE=direct reads the judged, read-only Contract snapshot, never the live W/contract."""
    rows = _inputs_rows("roles/fusion_engineer.md")
    for k in ("CONTRACT_DIR", "STAGES_JSON", "REF_STAGES", "NATIVE_SOURCES", "CU_PLAN"):
        assert not re.search(r"\$?W/contract\b(?!\.)", rows[k].split("not the live")[0]), (k, rows[k])
    assert "contract.snapshot/contract" in rows["CONTRACT_DIR"]
    assert "kernel_src/mk_guard.json" in rows["GUARD_JSON"]
    direct = _read("skills/layer-direct/SKILL.md")
    assert "--contract $W/contract " not in direct and "--contract $W/verdict/contract.snapshot/contract" in direct
    assert "contract.snapshot" in _read("skills/layer-optimize/references/handback.md")


def test_native_check_recorded():
    """N-5 is a recorded artefact (native_check.py record / check), named where the architect works."""
    for rel in ("skills/layer-contract/SKILL.md", "roles/architect.md",
                "skills/layer-contract/references/references_f64.md", "skills/layer-contract/pitfalls.md",
                "skills/layer-contract/tools/README.md"):
        assert "native_check.py" in _read(rel), rel
    t = _read("skills/layer-contract/SKILL.md")
    assert "native_check.py record --contract" in t and "native_check.py check --contract" in t
    assert "drawn_inputs" in t
    assert os.path.isfile(os.path.join(LA, "skills/layer-contract/tools/native_check.py"))


STALE = [r"fuse_gate check", r"tp_group_lock\.py", r"scripts/stage_probe\.py", r"stage_probe\.py",
         r"monokernel_optimize_addendum\.md", r"HIP_VISIBLE_DEVICES=", r"\(AUTHORING\)"]


def test_no_stale_tool_references():
    """OLD tools / files are named only in history / provenance lines (lines that say OLD)."""
    bad = []
    for rel in _md_files():
        if rel == "knowledge/PROVENANCE.md":
            continue
        for i, line in enumerate(_read(rel).splitlines(), 1):
            if "OLD" in line:
                continue
            for pat in STALE:
                if re.search(pat, line):
                    bad.append(f"{rel}:{i}: {pat}: {line.strip()[:120]}")
    assert not bad, "\n".join(bad)


def test_n6_remedy_is_carry_delta():
    """N-6 (judge contract_finish, DECISIONS MKDEV2-6): carry delta / RMS upstream and re-derive, not refuse."""
    for rel in ("skills/layer-contract/SKILL.md", "roles/architect.md", "skills/layer-contract/references/numerics.md",
                "skills/layer-contract/pitfalls.md"):
        t = re.sub(r"\s+", " ", _read(rel)).lower()
        assert "carry delta" in t, rel
        assert "rms upstream" in t, rel
        assert "cannot derive is refused" not in t and "otherwise refuse the configuration" not in t, rel


def test_walkback_rules_stated():
    """Walkback: newest passing candidate wins (working tree first), no speed criterion; --max capped by the judge."""
    for rel in ("roles/optimize.md", "skills/layer-optimize/pitfalls.md"):
        t = re.sub(r"\s+", " ", _read(rel))
        assert "no speed criterion" in t, rel
        assert "working tree" in t and "best commit" in t, rel
    t = re.sub(r"\s+", " ", _read("skills/layer-optimize/SKILL.md"))
    assert "at most `--max`" in t and "bounded by" not in t
    opt = _read("roles/optimize.md")
    assert "`LA` = `kernel_workflow/layer_author`" not in opt, "relative LA in the lane addendum"
    assert "shape rule checks them" not in opt


def test_judge_facts_in_text():
    """Facts the judge / runtime enforce that the text must state."""
    assert "MK_TOPK_ORDER_INDEPENDENT" in _read("runtime/mk_runtime/guard.py")
    assert "MK_TOPK_ORDER_INDEPENDENT" in _read("skills/layer-direct/references/adapter.md")
    fe = re.sub(r"\s+", " ", _read("roles/fusion_engineer.md"))
    assert "only when L1 fails" in fe                      # error_accumulation is a warning otherwise
    assert "allreduce_sum(" in fe and "order=" in fe       # in-kernel TP all-reduce numerics from stages.json
    assert "verify_rows.md" in fe
    assert "AUTHORING.md" in fe and "REF_STAGES" in fe     # the stage_numerics feedback's old name explained
    d = re.sub(r"\s+", " ", _read("skills/layer-direct/SKILL.md"))
    assert "AUTHORING.md" in d and "ref_stages.py" in d
    assert "keep --restore" not in fe
    for rel in ("skills/layer-optimize/references/handback.md", "skills/layer-contract/references/resource_plan.md",
                "roles/architect.md"):
        assert "M2-H3, closed by MKMTP" in _read(rel), rel  # handback checks target_verify support (MKMTP)
        assert "cannot be handed back" not in _read(rel) and "M2-H3, open" not in _read(rel), rel
    assert "target_verify control is judged by the checks of its UT plan" in re.sub(
        r"\s+", " ", _read("skills/layer-contract/references/numerics.md"))
    assert "check-refs --task" in _read("skills/layer-contract/SKILL.md")   # the few-step iteration command
    assert "as often as you like" not in _read("skills/layer-contract/SKILL.md")


def test_no_unproduced_artefact_claims():
    """No tool writes mk_desc.json; dry writes the paths cold_verify.dry writes."""
    assert "`mk_desc.json` when the descriptor path applies" not in _read("skills/layer-direct/SKILL.md")
    assert "When prepare wrote" not in _read("skills/layer-direct/references/adapter.md")
    top = _read("SKILL.md")
    assert "W/<stage>/dry_<stage>.json" not in top
    for p in ("W/dry_final.json", "dry_direct_probe.json", "dry_direct_static.json"):
        assert p in top, p


def test_keep_commands_have_workspace():
    bad = []
    for rel in _md_files():
        for m in re.finditer(r"prepare_direct\.py keep([^`\n]*)", _read(rel)):
            if "--" in m.group(1) and "--workspace" not in m.group(1):
                bad.append(f"{rel}: {m.group(0)}")
    assert not bad, bad


def test_edited_knowledge_copies_recorded():
    """A knowledge copy edited after the byte copy is listed in PROVENANCE.md with its current sha."""
    import hashlib
    text = _read("knowledge/PROVENANCE.md")
    sec = text.split("## Edited after the copy", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| `([^`]+)` \| `[^`]+` \| .* \| `([0-9a-f]{64})` \|$", sec, re.M)
    assert rows
    for copy, sha in rows:
        with open(os.path.join(LA, copy), "rb") as fh:
            assert hashlib.sha256(fh.read()).hexdigest() == sha, copy
