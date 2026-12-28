"""CPU smoke test of layer/examples (ported OLD method code; reading material, never imported by the judge).

* every .py under examples/ compiles (``compile``; no bytecode written);
* every ported file carries the ``# ported from: <OLD path> @044c6464; changes:`` header, and (OLD tree present) its
  body differs from the OLD file only on PORT-marked plumbing lines;
* every family shim (``layer_hooks.py``) defines the OLD cases.py protocol + the new entries (AST);
* no ported file joins a task-root path to a vendored OLD file that no longer exists there (``cases.py``,
  ``harness_lib.py``, ``mp_harness.py``, ``layer_compare.py``, ``ut_manifest.json``, ``tp_group_lock.py``);
* the judge / mkut never reference layer/examples.
"""
import ast
import difflib
import os
import re

import pytest

import example_hooks

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(LAYER, "examples")
OLDS_REL = os.path.join("kernel_workflow", "layer", "scripts")

PROTOCOL = ("setup", "teardown", "call", "compare_call", "capture_context", "eager_cases", "sequence_cases",
            "kv_write_cases", "kv_written", "kv_format", "timing_cases", "random_shapes", "independence_pair",
            "replay", "informative", "screen_note", "replay_draws_spec", "set_draw_seeds")
NEW = ("kv_rows", "locate", "probe_sequences")
SHIMS = {
    "decoder_residual_1pool/vllm_mt/layer_hooks.py": (),
    "decoder_residual_1pool/sglang_mt/layer_hooks.py": ("split_out", "join_out"),
    "decoder_attn_indexer_2pool/vllm_mt/layer_hooks.py": (),
    "decoder_attn_indexer_2pool/vllm_tv/layer_hooks.py": (),
    "dsv4_hc_vllm/vllm_mt/layer_hooks.py": (),
    "sglang_dsa_decoder/sglang_mt/layer_hooks.py": ("split_out", "join_out"),
}
# the vLLM target_verify shim installs tv1 at import: its meta must declare it (cases_vllm_tv.install)
TV_META = {"framework": {"name": "vllm"}, "layer_harness": "cases_vllm_mt",
           "vllm_tv": {"schema": "mk.vllm_tv/1", "generation": "tv1", "version": "1", "fixes": ["VLLM-TV"]},
           "mt": {"schema": "mk.mt/1", "phases": ["decode", "target_verify"],
                  "verify": {"q_per_req": 4, "num_reqs": [1, 4], "algorithm": "mtp", "topk": 1, "ragged": "static"}}}
GONE = ("cases.py", "harness_lib.py", "mp_harness.py", "layer_compare.py", "ut_manifest.json", "tp_group_lock.py")
HEADER_RE = re.compile(r"^# ported from: (\S+) @(?:044c6464|efb9aa57)[;:,]? .*changes: ")     # hooks/ files: one line
ORIGIN_RE = re.compile(r"^# ported from: \S+ @(?:044c6464|efb9aa57)\b")
# MKSYNC: a header naming @efb9aa57 (the vLLM target_verify sync) is compared against the OLD efb9aa57 tree
# MKUT8 T05 (separate statement: sibling ports add their own shims to the dict above)
SHIMS["dsv4_hc_unfused_sglang/sglang_mt/layer_hooks.py"] = ("control_applies",)
# MKSLIM2 WP-D1: the variant harnesses (vLLM tv1, SGLang DeepSeek-V4) and their shims (+ the near-duplicate vLLM DSv4
# shim) are retired from the tree; the same checks run on their proven bytes (vendor_hooks.PROVEN_REV, git objects).
VH = example_hooks.vh()
PROVEN = example_hooks.proven_available()
_RETIRED_SHIM = {s + "/layer_hooks.py" for s in VH.RETIRED_SHIMS}
if not PROVEN:
    SHIMS = {k: v for k, v in SHIMS.items() if k not in _RETIRED_SHIM}
_RET = {}          # rel (as it was in the tree) -> path of the proven copy
if PROVEN:
    for _fw, _names in VH.RETIRED.items():
        _RET.update({f"{_fw}/hooks/{f}": os.path.join(example_hooks.proven_dir(_fw), f) for f in _names})
    _RET.update({s: example_hooks.shim(s) for s in _RETIRED_SHIM})
_REL = {v: k for k, v in _RET.items()}


def _shim(rel):
    return _RET[rel] if rel in _RET else os.path.join(EX, rel)


def _py_files():
    out = []
    for root, dirs, files in os.walk(EX):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        out += [os.path.join(root, f) for f in sorted(files) if f.endswith(".py")]
    return sorted(out) + sorted(_RET.values(), key=_REL.get)


# MKDRAFT-3: hooks/ files that are NEW examples (no OLD original): a "# WRITTEN FOR <fw> <build> (commit ..." first
# line instead of the port header; test_new_hook_examples_are_labelled checks them
NEW_HOOK_RE = re.compile(r"^# WRITTEN FOR (vLLM|SGLang) \S+ \(commit [0-9a-f]{7,}")


def _is_new_example(p):
    with open(p) as fh:
        return bool(NEW_HOOK_RE.match(fh.readline()))


def _ported():
    """The hooks/ package files (ported OLD scripts)."""
    return [p for p in _py_files() if (os.path.basename(os.path.dirname(p)) == "hooks" or _REL.get(p, "").count("/hooks/"))
            and os.path.basename(p) not in ("__init__.py", "probe_seq.py")    # probe_seq: per-function ports
            and not _is_new_example(p)]


def _new_hook_examples():
    return [p for p in _py_files() if os.path.basename(os.path.dirname(p)) == "hooks" and _is_new_example(p)]


def test_new_hook_examples_are_labelled():
    """A new (non-ported) hooks/ example: labelled EXAMPLE + WRITTEN FOR, imports no framework / torch at module
    level, and is listed in references/layer-framework.md §4 (test_examples_framework_drift)."""
    news = _new_hook_examples()
    assert [os.path.relpath(p, EX) for p in news] == ["sglang/hooks/draft_capture_sglang.py",
                                                      "sglang/hooks/draft_harness_sglang.py",
                                                      "sglang/hooks/draft_replay_sglang.py",
                                                      "sglang/hooks/fw_sglang_draft.py"]     # + MKDRAFT3 G3, MKDRAFT5
    for p in news:
        head = " ".join(open(p).read(3000).split())
        assert "EXAMPLE, NOT A DEPENDENCY" in head, p
        tree = ast.parse(open(p).read())
        for n in tree.body:
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in n.names] + [getattr(n, "module", None) or ""]
                assert not any(x.split(".")[0] in ("sglang", "vllm", "aiter", "torch") for x in names), (p, names)


def _rel(p):
    return _REL.get(p) or os.path.relpath(p, EX)


def test_examples_tree_present():
    assert os.path.isfile(os.path.join(EX, "README.md"))
    assert os.path.isfile(os.path.join(EX, "shared", "hooks", "cases_vllm.py"))
    for fw in ("vllm", "sglang"):
        assert os.path.isfile(os.path.join(EX, fw, "hooks", "__init__.py")), fw
    for s in SHIMS:
        assert os.path.isfile(os.path.join(EX, s)) or s in _RETIRED_SHIM, s
    for fw, names in VH.RETIRED.items():               # retired: gone from the tree, listed, never half-present
        assert not any(os.path.exists(os.path.join(EX, fw, "hooks", f)) for f in names), fw
    for d in ("linear_state_decoder", "dsv4_hc_vllm", "dsv4_hc_unfused_sglang", "sglang_dsa_decoder", "tools"):
        assert os.path.isfile(os.path.join(EX, d, "README.md")), d


@pytest.mark.parametrize("path", _py_files(), ids=_rel)
def test_compiles(path):
    with open(path) as fh:
        src = fh.read()
    compile(src, path, "exec", dont_inherit=True)


@pytest.mark.parametrize("path", _ported() + [_shim(s) for s in SHIMS]
                         + [os.path.join(EX, "tools", "generate_meta.py")], ids=_rel)
def test_port_header(path):
    with open(path) as fh:
        head = fh.read().splitlines()[:6]
    assert any(ORIGIN_RE.match(ln) for ln in head[:2]) and any("changes:" in ln for ln in head), \
        f"{_rel(path)}: no '# ported from: <OLD> @044c6464 ... changes:' header"


@pytest.mark.parametrize("rel", sorted(SHIMS))
def test_shim_protocol(rel):
    with open(_shim(rel)) as fh:
        tree = ast.parse(fh.read())
    defs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    missing = [n for n in PROTOCOL + NEW + SHIMS[rel] if n not in defs]
    assert not missing, f"{rel}: missing hook entries {missing}"
    spec = [n for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "SPEC"
                                                                       for t in n.targets)]
    assert spec, f"{rel}: no SPEC block"
    keys = {k.value for k in spec[0].value.keys}
    assert {"target", "prefix", "contexts", "widths"} <= keys, keys


def _joined_gone(tree):
    """String constants naming a vanished task-root file that are arguments of an ``os.path.join`` call."""
    bad = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "join":
            for a in n.args:
                if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value in GONE:
                    bad.append((n.lineno, a.value))
                if isinstance(a, ast.JoinedStr) and any(isinstance(v, ast.Constant) and v.value in GONE
                                                        for v in a.values):
                    bad.append((n.lineno, "f-string"))
    return bad


@pytest.mark.parametrize("path", _py_files(), ids=_rel)
def test_no_vanished_task_root_paths(path):
    with open(path) as fh:
        tree = ast.parse(fh.read())
    assert not _joined_gone(tree), f"{_rel(path)}: joins a path to a file no longer in the task root: {_joined_gone(tree)}"


def test_judge_never_references_examples():
    hits = []
    for d in (os.path.join(LAYER, "judge"), LAYER):
        for f in sorted(os.listdir(d)):
            if f.endswith(".py"):
                with open(os.path.join(d, f)) as fh:
                    if re.search(r"""["'/]examples\b|import\s+examples|from\s+examples""", fh.read()):
                        hits.append(os.path.relpath(os.path.join(d, f), LAYER))
    assert not hits, f"judge / mkut reference layer/examples: {hits}"


def test_r1_known_sha_matches_ported_files():
    """cases_sglang_r1.install refuses modules whose sha256 is not in KNOWN_SHA: it must list the ported bytes."""
    import hashlib
    d = example_hooks.proven_dir("sglang")      # incl. the retired cases_sglang_dsv4_mt.py (r1 composes with it)
    with open(os.path.join(d, "cases_sglang_r1.py")) as fh:
        src = fh.read()
    for f in ("cases_sglang.py", "fw_sglang.py", "prefix_live_sglang.py", "layer_capture_sglang.py",
              "cases_sglang_topk.py", "cases_sglang_mt.py", "cases_sglang_dsv4_mt.py"):
        with open(os.path.join(d, f), "rb") as fh:
            h = hashlib.sha256(fh.read()).hexdigest()
        assert h in src, f"KNOWN_SHA has no entry for the ported {f} ({h})"


def _near_port(lines, j0, j1, before=4):
    """A PORT marker inside new lines [j0, j1) or in the ``before`` lines above them."""
    return any("PORT" in ln for ln in lines[max(0, j0 - before):max(j1, j0 + 1)])


@pytest.mark.parametrize("path", _ported(), ids=_rel)
def test_body_identical_to_old_except_port_lines(path, request):
    with open(path) as fh:
        new = fh.read().splitlines()
    m = next((HEADER_RE.match(ln) for ln in new[:2] if HEADER_RE.match(ln)), None)
    assert m, _rel(path)
    old_tree = request.getfixturevalue("old_tree_efb" if "@efb9aa57" in m.group(0) else "old_tree")
    old_path = os.path.join(old_tree, m.group(1))
    assert os.path.isfile(old_path), old_path
    with open(old_path) as fh:
        old = fh.read().splitlines()
    sha_line = re.compile(r'^\s+"[a-z_0-9]+\.py": \{"[0-9a-f]{64}"\},')
    bad = []
    for tag, i0, i1, j0, j1 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        seg = new[j0:j1]
        if all(HEADER_RE.match(ln) for ln in seg) and seg:
            continue
        if seg and all(sha_line.match(ln) or "PORT" in ln or ln.startswith("KNOWN_SHA = {") for ln in seg):
            continue
        if _near_port(new, j0, j1):
            continue
        bad.append((tag, i0 + 1, old[i0:i1][:2], seg[:2]))
    assert not bad, f"{_rel(path)}: changes outside PORT-marked plumbing: {bad[:4]}"


@pytest.mark.parametrize("rel", sorted(SHIMS))
def test_adopted_example_passes_hook_lint(rel, tmp_path):
    """An adopted example (shim + its framework's hooks/ + tools/prune_checkpoint.py, every file pinned) passes the
    judge's static hook lint (family.lint_hooks: U-L1..U-L4, U-L6)."""
    import importlib.util
    import json
    import shutil
    import sys
    fam_py = os.path.join(LAYER, "judge", "family.py")
    prune = os.path.join(LAYER, "tools", "prune_checkpoint.py")
    if not (os.path.isfile(fam_py) and os.path.isfile(prune)):
        pytest.skip("judge/family.py or tools/prune_checkpoint.py not present")
    spec = importlib.util.spec_from_file_location("_mk_test_examples_family", fam_py)
    F = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = F      # dataclasses need the module registered while it executes
    spec.loader.exec_module(F)
    if not callable(getattr(F, "lint_hooks", None)):
        pytest.skip("family.lint_hooks not present")
    fam_id, sub = rel.split("/")[:2]
    fw = sub.split("_")[0]
    task = tmp_path / "task"
    example_hooks.copy(fw, task / "hooks", proven=rel in _RETIRED_SHIM)
    shutil.copy(prune, task / "hooks")
    shutil.copy(_shim(rel), task / "layer_hooks.py")
    (task / "mk_ut").mkdir()
    integ = {f"hooks/{f}": "0" * 64 for f in os.listdir(task / "hooks")}
    integ["layer_hooks.py"] = "0" * 64
    meta = {"framework": {"name": fw}, "compare": {"form": "decoder_residual"}, "integrity": integ, "tp": 2}
    with open(os.path.join(LAYER, "families", fam_id + ".json")) as fh:
        fam = json.load(fh)
    probs = F.lint_hooks(str(task), meta, fam)
    assert not probs, f"{rel}: {probs[:6]}"


@pytest.mark.parametrize("rel", sorted(SHIMS))
def test_adopted_example_imports_on_cpu(rel, tmp_path):
    """The adopted shim imports on CPU (no framework import at module level): its hooks/ loaders resolve, the
    harness classes build, the SGLang r1 install accepts the ported bytes (KNOWN_SHA), probe_sequences goes through
    hooks/probe_seq.py (the OLD builders, Module B's ProbeStep contract)."""
    import importlib.util
    import json
    import shutil
    import sys
    fam_id, sub = rel.split("/")[:2]
    fw = sub.split("_")[0]
    task = tmp_path / "task"
    example_hooks.copy(fw, task / "hooks", proven=rel in _RETIRED_SHIM)
    shutil.copy(_shim(rel), task / "layer_hooks.py")
    (task / "mk_ut").mkdir()
    meta = {"tp": 2}
    if "vllm_tv" in rel:
        meta.update(TV_META)
    if fw == "sglang":
        meta.update(layer_harness="cases_sglang_mt", sgl_fix={"schema": "mk.sgl_fix/1", "generation": "r1",
                                                              "version": "3"})
    if fam_id == "dsv4_hc_unfused_sglang":      # the DSv4 harness module-level classes_for(meta, task)
        meta.update(layer_harness="cases_sglang_dsv4_mt", sgl_dsv4={
            "schema": "mk.sgl_dsv4/1", "model_type": "deepseek_v4", "compress_ratio_of_layer": {"2": 4},
            "kv_format": "sglang_dsv4_unified_bf16", "gfx": "gfx942"},
            mt={"schema": "mk.mt/1", "phases": ["decode"], "ctx_mix": [[1020, 2048]]})
    (task / "meta.json").write_text(json.dumps(meta))
    before = set(sys.modules)
    try:
        spec = importlib.util.spec_from_file_location("_mk_test_examples_lh", str(task / "layer_hooks.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        assert type(m._C).__name__.endswith("DecoderCases")
        assert m._ProbeCases._C is m._C
        ps = m._hook_module("probe_seq")
        assert callable(ps.probe_sequences_for) and ps.FRESH_STRIDE == 17
    finally:
        for k in set(sys.modules) - before:
            sys.modules.pop(k, None)


def test_probe_seq_one_source():
    """examples/probe_sequences/probe_seq.py is the one source; tools/vendor_hooks.py puts it in every hooks/."""
    src = open(os.path.join(EX, "probe_sequences", "probe_seq.py"), "rb").read()
    for fw in ("vllm", "sglang"):
        assert not os.path.exists(os.path.join(EX, fw, "hooks", "probe_seq.py")), fw
        assert open(os.path.join(example_hooks.hooks_dir(fw), "probe_seq.py"), "rb").read() == src, fw


def test_probe_seq_bodies_match_old(old_tree):
    """probe_seq.py ports single functions of OLD stage_probe.py (# ported from: <file>:<fn>:<line> above each):
    AST-identical except build_sequences, whose verify_probe_supported refusal is cut (the judge blocks instead) and
    whose fail-closed verify error is a NotImplementedError (a blocked phase, OLD: RuntimeError)."""
    tag = re.compile(r"^# ported from: (\S+):(\w+):(\d+) @044c6464")
    path = os.path.join(EX, "probe_sequences", "probe_seq.py")
    src = open(path).read()
    lines, tree = src.splitlines(), ast.parse(src)
    old = ast.parse(open(os.path.join(old_tree, OLDS_REL, "stage_probe.py")).read())
    olddefs = {n.name: n for n in old.body if isinstance(n, ast.FunctionDef)}
    seen = 0
    for n in tree.body:
        if not isinstance(n, ast.FunctionDef):
            continue
        m = tag.match(lines[n.lineno - 2]) if n.lineno >= 2 else None
        if not m:
            continue
        seen += 1
        o = olddefs[m.group(2)]
        assert o.lineno == int(m.group(3)), m.group(2)
        if m.group(2) != "build_sequences":
            assert ast.unparse(o) == ast.unparse(n), m.group(2)
    assert seen >= 15
