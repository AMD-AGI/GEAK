"""Skill-text invariants of the layer UT module (CPU only, no torch).

(a) kernel-ut/SKILL.md minus the three layer insertions == upstream/main's text;
(b) the 10 upstream references are byte-identical to upstream/main;
(c) no judge number is restated in the new skill text (numbers live in judge/CONSTANTS.json, named by key);
(d) every `layer/...` / `references/...` path the new text mentions exists (or is owned by a package still
    being written: explicit list below).
"""
import json
import os
import re
import subprocess

import pytest

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KUT = os.path.dirname(LAYER)
REPO = os.path.abspath(os.path.join(KUT, "..", "..", "..", ".."))
KUT_REL = os.path.relpath(KUT, REPO)
UPSTREAM = os.environ.get("MK_UPSTREAM_REF", "upstream/main")

SKILL = os.path.join(KUT, "SKILL.md")
LAYER_UT = os.path.join(KUT, "references", "layer-ut.md")
PITFALLS = os.path.join(LAYER, "pitfalls.md")
README = os.path.join(LAYER, "README.md")
AUTHOR_README = os.path.join(REPO, "kernel_workflow", "layer_author", "README.md")

UPSTREAM_REFERENCES = (
    "candidate-gates.md", "collective-ut.md", "delivery-contract.md", "glm-agentx-example.md",
    "joint-indexer-ut.md", "setup.md", "source-delivery-records.md", "source-extraction.md",
    "task-authoring.md", "workflow-handoff.md",
)
MAX_INSERTED_LINES = 90

# Insertion markers (first line of each inserted block).
INS1_START = "> Branch note (feat/mk_skills"
INS2_START = "A whole decoder layer (`level=L4`"
INS3_START = "## 5. Layer tasks (L4, one decoder layer)"


def _read(p):
    with open(p, encoding="utf-8") as fh:
        return fh.read()


def _upstream(rel):
    try:
        return subprocess.run(["git", "-C", REPO, "show", f"{UPSTREAM}:{rel}"], check=True,
                              capture_output=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        pytest.skip(f"{UPSTREAM}:{rel} not readable ({e}); fetch the upstream remote")


def _split_skill(text):
    """-> (base_text, [inserted blocks]). Each insertion is removed together with the one blank line that
    separates it from the upstream text."""
    blocks = []
    i = text.index(INS1_START)
    j = text.index("\n\n", i) + 2
    blocks.append(text[i:j])
    assert text[i - 1] == "\n" and text[i - 2] == "\n", "branch note must follow a blank line"
    text = text[:i - 1] + text[j - 1:]
    i = text.index(INS2_START)
    j = text.index("\n\n", i) + 2
    blocks.append(text[i:j])
    text = text[:i] + text[j:]
    i = text.index("\n" + INS3_START)
    blocks.append(text[i + 1:])
    text = text[:i]
    return text, blocks


def _section5():
    return _split_skill(_read(SKILL))[1][2]


def _new_text_files():
    return {"SKILL.md insertions": "".join(_split_skill(_read(SKILL))[1]),
            "references/layer-ut.md": _read(LAYER_UT),
            "layer/pitfalls.md": _read(PITFALLS)}


# -- (a) / (b) -------------------------------------------------------------------------------------------------
def test_skill_md_is_upstream_plus_three_insertions():
    base, blocks = _split_skill(_read(SKILL))
    want = _upstream(f"{KUT_REL}/SKILL.md").decode("utf-8")
    assert base == want, "SKILL.md differs from upstream outside the three layer insertions"
    assert blocks[2].startswith(INS3_START)
    n = sum(b.count("\n") for b in blocks) + 3        # + the separating blank lines
    assert n <= MAX_INSERTED_LINES, f"{n} inserted lines > {MAX_INSERTED_LINES}"


@pytest.mark.parametrize("name", UPSTREAM_REFERENCES)
def test_upstream_references_untouched(name):
    with open(os.path.join(KUT, "references", name), "rb") as fh:
        got = fh.read()
    assert got == _upstream(f"{KUT_REL}/references/{name}"), f"references/{name} differs from {UPSTREAM}"


# -- (c) no judge number restated --------------------------------------------------------------------------------
# Literals that are always a restated criterion in this skill text (tol default, band, ratio forms).
FORBIDDEN_LITERALS = ("0.02", "0.1·tol", "0.1 * tol", "0.1 x tol", "0.1×tol", "1.25", "(0.90, 1.10)",
                      "(0.9, 1.1)", "12 x", "12×", "12 ×")
# Integers that are not criteria but appear next to criterion words (keep explicit and small).
ALLOWED_INT_CONTEXT = {"1-ulp"}
NOT_CRITERIA_KEYS = ("EXIT_", "CONTROL_SET", "schema", "_doc")


def _constant_keys():
    with open(os.path.join(LAYER, "judge", "CONSTANTS.json")) as fh:
        return [k for k in json.load(fh) if not k.startswith(NOT_CRITERIA_KEYS)] + ["FREEZE_TOL", "RANDOM_DRAWS_LITE"]


def _constant_values():
    with open(os.path.join(LAYER, "judge", "CONSTANTS.json")) as fh:
        c = json.load(fh)
    vals = set()

    def walk(v):
        if isinstance(v, bool):
            return
        if isinstance(v, (int, float)):
            vals.add(float(v))
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)

    for k, v in c.items():
        if not k.startswith(NOT_CRITERIA_KEYS):
            walk(v)
    return vals


DECIMAL = re.compile(r"(?<![\w.§])(\d+\.\d+(?:e[-+]?\d+)?|\d+e[-+]?\d+)(?![\w.]*\d)")
CRITERION_INT = [
    re.compile(r"(?<![\w.])(\d+)\s*(?:x|×|\*|·)\s*(?:the\s+)?(?:tol|floor|noise|layer_tol|band|margin)\b"),
    re.compile(r"\b(?:tol|floor|noise|margin)\s*(?:x|×|\*|·)\s*(\d+)(?![\w.])"),
    re.compile(r"(?:≥|>=|≤|<=|at least|at most)\s*(\d+)\s*(?:redraws|draws|pairs|steps|cases per sig)\b"),
]


def _strip_allowed(text):
    for a in ALLOWED_INT_CONTEXT:
        text = text.replace(a, "")
    return text


@pytest.mark.parametrize("label", ["SKILL.md §5", "references/layer-ut.md", "layer/pitfalls.md"])
def test_no_judge_number_restated(label):
    text = {"SKILL.md §5": _section5(), "references/layer-ut.md": _read(LAYER_UT),
            "layer/pitfalls.md": _read(PITFALLS)}[label]
    text = _strip_allowed(text)
    vals = _constant_values()
    bad = [lit for lit in FORBIDDEN_LITERALS if lit in text]
    for m in DECIMAL.finditer(text):
        try:
            if float(m.group(1)) in vals:
                bad.append(m.group(0))
        except ValueError:
            pass
    for rx in CRITERION_INT:
        bad += [m.group(0) for m in rx.finditer(text)]
    keys = "|".join(sorted(_constant_keys(), key=len, reverse=True))      # `KEY = value` restated
    bad += [m.group(0) for m in re.finditer(rf"\b(?:{keys})\b`?\s*(?:=|:|is)\s*-?[\d(\[]", text)]
    assert not bad, f"{label} restates judge numbers (name the CONSTANTS.json key instead): {sorted(set(bad))}"


def test_named_constants_exist():
    """Every CONSTANTS-style key the new text names is a key of judge/CONSTANTS.json (or listed as pending)."""
    with open(os.path.join(LAYER, "judge", "CONSTANTS.json")) as fh:
        keys = set(json.load(fh))
    pending = {"FREEZE_TOL", "RANDOM_DRAWS_LITE"}          # DESIGN_DELTAS D-10, added by the judge package
    other_owner = {"FRESH_STRIDE", "MK_SYNTH_REF_TIMEOUT", "UNKNOWN_INTERFACE", "SYNTH_REF_TIMEOUT", "NO_EFFECT",
                   "ALREADY_JUDGED", "ALREADY_LOCKED", "ENV_CHANGED", "JUDGE_TAMPERED", "UNSIGNED_DEV",
                   "MKUT_VERDICT", "FREEZE_VERIFY", "JUDGE_BUG", "TOOL_BUG", "CORRECTNESS"}
    text = _section5() + _read(LAYER_UT) + _read(PITFALLS)
    named = set(re.findall(r"`([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)`", text))
    named |= set(re.findall(r"CONSTANTS\s+`([A-Z][A-Z0-9_]+)`", text))
    unknown = {n for n in named if n not in keys and n not in pending and n not in other_owner
               and not n.startswith(("MK_", "VLLM_", "SGLANG_", "HIP_", "AITER_", "TVM_"))}
    assert not unknown, f"named constants not in judge/CONSTANTS.json: {sorted(unknown)}"


# -- (d) mentioned paths exist ------------------------------------------------------------------------------------
# Files other S1 packages are still writing; mentioned by the skill text before they land.
PENDING = (
    re.compile(r"^layer/judge/[\w.]+$"),
    re.compile(r"^layer/judge/?$"),
    re.compile(r"^layer/mkut\.py$"),
    re.compile(r"^layer/task_template/[\w.]*$"),
    re.compile(r"^layer/families/(README\.md|[\w]+\.json)?$"),
    re.compile(r"^layer/tools/plan_controls\.py$"),
    re.compile(r"^layer/examples/?$"),
)
PATH_RX = re.compile(r"(?<![\w.-])((?:layer|references)/[\w./-]*)")


def _mentioned_paths(text):
    out = set()
    for m in PATH_RX.finditer(text):
        p = m.group(1).rstrip(".,;:)")
        if "<" in text[m.end():m.end() + 1] or "*" in p:     # templated (`layer/examples/<family>/`) or glob
            continue
        out.add(p)
    return out


def test_mentioned_paths_exist():
    texts = _new_text_files()
    texts["layer/README.md"] = _read(README)
    texts["layer_author/README.md"] = _read(AUTHOR_README)
    missing = []
    for label, text in texts.items():
        for p in sorted(_mentioned_paths(text)):
            if os.path.exists(os.path.join(KUT, p)) or any(rx.match(p) for rx in PENDING):
                continue
            missing.append(f"{label}: {p}")
    for rel in ("kernel_workflow/scripts/gpu_lock.sh", "kernel_workflow/layer_author/README.md",
                "e2e_workflow/scripts/seam_trace.py", "e2e_workflow/knowledge/kernel_extraction_skills/"
                "kernel-extract/SKILL.md"):
        if not os.path.exists(os.path.join(REPO, rel)):
            missing.append(f"repo: {rel}")
    assert not missing, f"paths named by the skill text do not exist: {missing}"


def test_line_budgets():
    for p, n in ((LAYER_UT, 450), (PITFALLS, 120), (README, 80), (AUTHOR_README, 40)):
        got = _read(p).count("\n")
        assert got <= n, f"{os.path.relpath(p, REPO)}: {got} lines > {n}"
