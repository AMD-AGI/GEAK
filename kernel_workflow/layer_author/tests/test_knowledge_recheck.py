"""knowledge_recheck.py (MKSLIM3-T3): deploy_map / recipes / reference_sources against fake framework checkouts in
tmp_path (CPU, git only), and the data the loaders read is unchanged by the evidence keys (vs c3832199)."""
import json
import os
import subprocess
import sys

import pytest

LA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(LA))
TOOLS = os.path.join(LA, "skills", "layer-contract", "tools")
sys.path.insert(0, TOOLS)
import backend_table as BT  # noqa: E402
import knowledge_recheck as KR  # noqa: E402

BASE = "c3832199"


def _git(d, *args):
    return subprocess.run(["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@t"] + list(args),
                          check=True, capture_output=True, text=True).stdout.strip()


def _commit(d, files):
    for rel, text in files.items():
        p = os.path.join(d, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as fh:
            fh.write(text)
    _git(d, "add", "-A")
    _git(d, "commit", "-q", "-m", "x")
    return _git(d, "rev-parse", "HEAD")


ENVS = 'import os\n"VLLM_FOO": lambda: os.getenv("VLLM_FOO"),\n'
LAYER = "class FusedMoE:\n    def __init__(self,\n                 activation='silu'):\n        pass\n"
RULES = {"op": {"use": {"from": "env", "key": "VLLM_FOO", "type": "bool"},
                "other": {"from": "env", "key": "TORCH_BAR", "type": "bool"},
                "act": {"from": "model_kw", "kw": "activation", "absent": "silu",
                        "absent_source": "vllm/layer.py:3 (FusedMoE.__init__ activation default)"}}}


@pytest.fixture
def fake(tmp_path, monkeypatch):
    src = tmp_path / "vllm"
    src.mkdir()
    _git(src, "init", "-q")
    c1 = _commit(src, {"vllm/envs.py": ENVS, "vllm/layer.py": LAYER})
    table = {"framework": "vllm", "backend": "tbl", "source": {"commit": c1[:10]}, "ops": {}}
    monkeypatch.setattr(KR, "_table_index", lambda: {"tbl": "vllm"})
    monkeypatch.setattr(BT, "load", lambda be, fw="vllm": dict(table))
    return src, c1


def test_evidence_then_current(fake):
    src, c1 = fake
    dmap = {"tables": {"tbl": RULES}}
    got, skipped = KR.evidence("vllm", str(src), dmap=dmap)
    assert not skipped
    env = got["tbl"]["env"]
    assert env["VLLM_FOO"] == f"vllm/envs.py:2@{c1[:10]}"
    assert env["TORCH_BAR"].startswith("unverified")
    dmap["provenance"] = {"tables": got}
    rep = KR.recheck_deploy_map("vllm", str(src), dmap=dmap)
    row = rep["tables"][0]
    assert row["verdict"] == "unverified" and not row["reasons"]          # TORCH_BAR has no file:line
    assert row["env"]["VLLM_FOO"]["state"] == "ok" and row["defaults"][0]["state"] == "ok"
    got["tbl"]["env"]["TORCH_BAR"] = f"vllm/envs.py:1@{c1[:10]}"           # pretend it is cited: all ok
    assert KR.recheck_deploy_map("vllm", str(src), dmap=dmap)["tables"][0]["verdict"] == "current"


def test_no_provenance_is_unverified(fake):
    src, _ = fake
    row = KR.recheck_deploy_map("vllm", str(src), dmap={"tables": {"tbl": RULES}})["tables"][0]
    assert row["verdict"] == "unverified" and any("provenance" in u for u in row["unverified"])


def test_moved_and_changed_after_a_bump(fake):
    src, c1 = fake
    dmap = {"tables": {"tbl": RULES}}
    got, _ = KR.evidence("vllm", str(src), dmap=dmap)
    dmap["provenance"] = {"tables": got}
    _commit(src, {"vllm/envs.py": "# new header\n" + ENVS,
                  "vllm/layer.py": LAYER.replace("activation='silu'", "activation='gelu'")})
    row = KR.recheck_deploy_map("vllm", str(src), dmap=dmap)["tables"][0]
    assert row["verdict"] == "needs_rederive"
    assert row["env"]["VLLM_FOO"]["state"] == "moved" and row["env"]["VLLM_FOO"]["now"] == "vllm/envs.py:3-3"
    assert row["defaults"][0]["state"] == "changed"
    assert any(r.startswith("backend table: version mismatch") for r in row["reasons"])
    # evidence is never written for a table whose commit is not the checkout's
    got2, skipped = KR.evidence("vllm", str(src), dmap=dmap)
    assert not got2 and "tbl" in skipped


def test_recipes(fake, tmp_path, monkeypatch):
    src, c1 = fake
    rd = tmp_path / "recipes"
    rd.mkdir()
    for name, r in {"neutral": {"id": "neutral", "stages": [{"template": {"backend": "$moe_backend"}}]},
                    "named": {"id": "named", "frameworks": ["vllm"], "stages": [{"native": {"backend": "tbl"}}]},
                    "labelled": {"id": "labelled", "frameworks": ["vllm"], "written_for": {"framework": "vllm",
                                                                                          "commit": c1[:10]}},
                    "other": {"id": "other", "frameworks": ["sglang"]}}.items():
        (rd / f"{name}.json").write_text(json.dumps(r))
    (rd / "deploy_map.json").write_text("{}")
    monkeypatch.setattr(KR, "RECIPES", str(rd))
    rep = KR.recheck_recipes("vllm", str(src))
    v = {r["recipe"]: r["verdict"] for r in rep["recipes"]}
    assert v == {"labelled": "current", "named": "current", "neutral": "neutral"}
    _commit(src, {"vllm/other.py": "x = 1\n"})
    v = {r["recipe"]: r["verdict"] for r in KR.recheck_recipes("vllm", str(src))["recipes"]}
    assert v == {"labelled": "needs_rederive", "named": "needs_rederive", "neutral": "neutral"}


def test_reference_sources(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    _git(root, "init", "-q")
    head = _commit(root, {"kernels/a.py": "", "kernels/b/c.py": ""})
    table = {"roots": {"LIB": "x", "FW": "y"}, "sources": [
        {"id": "pinned", "root": "LIB", "commit": head, "paths": ["kernels/a.py", "kernels/b"]},
        {"id": "old", "root": "LIB", "commit": "0" * 40, "paths": ["kernels/a.py"]},
        {"id": "gone", "root": "LIB", "commit": head, "paths": ["kernels/z"]},
        {"id": "nocommit", "root": "LIB", "paths": ["kernels/a.py"], "evidence": "unverified: how"},
        {"id": "sgl", "root": "LIB", "framework": "sglang", "paths": ["kernels/a.py"]},
        {"id": "noroot", "root": "FW", "paths": ["p"]}]}
    p = tmp_path / "rs.json"
    p.write_text(json.dumps(table))
    rep = KR.recheck_reference_sources({"LIB": str(root)}, str(p), framework="vllm")
    v = {r["id"]: r["verdict"] for r in rep["sources"]}
    assert v == {"pinned": "current", "old": "needs_rederive", "gone": "needs_rederive", "nocommit": "unverified",
                 "sgl": "not_checked", "noroot": "not_checked"}


# -- the loaders read the same data as before the evidence keys (c3832199) ------------------------------------------

def _at_base(rel):
    try:
        return subprocess.run(["git", "-C", REPO, "show", f"{BASE}:{rel}"], check=True, capture_output=True,
                              text=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        pytest.skip(f"{BASE}:{rel} not readable ({e})")


def test_recipes_and_deploy_map_unchanged_but_evidence():
    rel = "kernel_workflow/layer_author/knowledge/contract_recipes"
    names = sorted(n for n in os.listdir(KR.RECIPES) if n.endswith(".json"))
    listed = subprocess.run(["git", "-C", REPO, "ls-tree", "--name-only", f"{BASE}:{rel}"], capture_output=True,
                            text=True).stdout.split()
    assert names == sorted(n for n in listed if n.endswith(".json"))
    for n in names:
        with open(os.path.join(KR.RECIPES, n)) as fh:
            now = json.load(fh)
        old = json.loads(_at_base(f"{rel}/{n}"))
        now.pop("provenance" if n == "deploy_map.json" else "written_for", None)
        assert now == old, n


def test_reference_sources_select_unchanged():
    sys.path.insert(0, os.path.join(LA, "skills", "layer-direct", "tools"))
    import reference_filter as RF
    old = json.loads(_at_base("kernel_workflow/layer_author/knowledge/reference_sources.json"))
    with open(KR.REFERENCE_SOURCES) as fh:
        now = json.load(fh)
    assert RF.validate(now) == []
    for s in now["sources"]:
        s.pop("evidence", None)
    assert now == old
    with open(KR.REFERENCE_SOURCES) as fh:
        now = json.load(fh)
    target = RF.target_identity({"architectures": ["GlmMoeDsaForCausalLM"], "model_type": "glm_moe_dsa"})
    for role in (None, "optimize"):
        assert RF.select(now, target, role=role, roots={"FLYDSL_SRC": "/x"}) == \
            RF.select(old, target, role=role, roots={"FLYDSL_SRC": "/x"})


def test_handback_template_keys_unchanged():
    old = json.loads(_at_base("kernel_workflow/layer_author/knowledge/handback_template/support.json"))
    d = os.path.join(LA, "knowledge", "handback_template")
    with open(os.path.join(d, "support.json")) as fh:
        assert list(json.load(fh)) == list(old)          # handback_check reads the template's keys only
    with open(os.path.join(d, "examples", "sglang_dsv4_5d9c956f8e", "support.json")) as fh:
        assert json.load(fh) == old                      # the KF example values, kept as the labelled example
    with open(os.path.join(d, "examples", "sglang_dsv4_5d9c956f8e", "kernel_src", "mk_adapter.py")) as fh:
        assert fh.readline().startswith("# WRITTEN FOR: SGLang 5d9c956f8e")
    assert not os.path.exists(os.path.join(d, "kernel_src"))
