"""CONSTANTS.json == CONSTANTS.md table; judge env reads limited to execution knobs (S-7)."""
import ast
import json
import os
import re

from conftest import JUDGE

ENV_WHITELIST = re.compile(r"^(MK_[A-Z0-9_]+|FLYDSL_DUMP_[A-Z_]+|HIP_VISIBLE_DEVICES|GEAK_GPU_[A-Z_]+|RANK|"
                           r"WORLD_SIZE|LOCAL_RANK|PYTHONPATH|IMAGE_DIGEST|PATH|HOME|TMPDIR)$")
# OLD opt-in switches that changed a verdict: they must be judge_options now, never env
FORBIDDEN_ENV = ("MK_CONTRACT_PER_OUTPUT_TOL", "MK_CONTRACT_GATE_CONSISTENCY", "MK_CONTRACT_TV_PLAN",
                 "MK_CONTRACT_DERIVED_CHECKED", "MK_OPTIMIZE_FULL_GATE", "MK_T0FIX_PROFILE")


def _table():
    rows = {}
    for line in open(os.path.join(JUDGE, "CONSTANTS.md")):
        m = re.match(r"^\| `([A-Z0-9_]+)` \| (.+?) \| ", line)
        if m:
            rows[m.group(1)] = json.loads(m.group(2))
    return rows


def test_constants_json_equals_md():
    js = json.load(open(os.path.join(JUDGE, "CONSTANTS.json")))
    md = _table()
    assert set(js) == set(md), (set(js) ^ set(md))
    for k, v in js.items():
        assert md[k] == v, k


def _env_keys(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = ast.unparse(f)
            if name in ("os.environ.get", "os.getenv", "os.environ.setdefault", "os.environ.pop") and node.args:
                a = node.args[0]
                yield a.value if isinstance(a, ast.Constant) else None
        if isinstance(node, ast.Subscript) and ast.unparse(node.value) == "os.environ":
            s = node.slice
            yield s.value if isinstance(s, ast.Constant) else None


def test_no_env_reads():
    bad = []
    for n in sorted(os.listdir(JUDGE)):
        if not n.endswith(".py"):
            continue
        tree = ast.parse(open(os.path.join(JUDGE, n)).read())
        for key in _env_keys(tree):
            if key is None:
                continue
            if key in FORBIDDEN_ENV or not ENV_WHITELIST.match(str(key)):
                bad.append(f"{n}: {key}")
    assert not bad, bad
