"""MKSYNC judge: the ring KV-write rule (MKSYNC-J1) and the family category env (MKSYNC-J2), CPU.

MKSYNC-J1: ``ut_gates._kv_entry_problems`` takes OLD efb9aa57's ring branch (verify_freeze._kv_entry_problems:2859)
for a cache named in ``extra.verify.rings`` on a prefix_plus_q verify step, plus OLD's record rule for the marker
(vllm_tv_guard.rings_record_problems:1449; OLD ran it in the judge through verify_record_problems, the branch has no
tree guard in the judge). Differential against OLD: on every record below the branch refuses iff OLD's judge rule OR
OLD's guard record rule refuses (never looser), and passes the records both pass.
MKSYNC-J2: ``category_problems`` sees the task: a family category ``when: "'target_verify' in task.phases"`` is
required at verify (it was silently False without ``task`` in the env).
"""
import json
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(LAYER, "judge"))
import ut_gates as U  # noqa: E402
import controls as C  # noqa: E402
import family as F  # noqa: E402

RING = "model.layers.3.self_attn.indexer.raw_key_cache"
GOOD = [41 * 8 + p % 8 for p in range(1029, 1033)] + [7 * 8 + p % 8 for p in range(2046, 2050)]


def _ents(slots, **over):
    e = {"key": RING, "block_size": 8, "entries_per_block": 8, "tokens_per_entry": 1, "window": None,
         "kv_block_dim": 0, "slot_mapping": slots,
         "kv_window": [{"seq_len": 1033, "first_block": 0, "block_ids": [41, 42]},
                       {"seq_len": 2050, "first_block": 0, "block_ids": [7, 8]}]}
    e.update(over)
    return [e]


def _bad_slot():
    s = list(GOOD)
    s[5] = 7 * 8
    return s


# (name, entry overrides, slots, rings) -- slots / rings as JSON-able data, the entry built on both sides
CASES = [
    ("good", {}, GOOD, [RING]),
    ("bad_slot", {}, _bad_slot(), [RING]),
    ("short", {}, GOOD[:4], [RING]),
    ("unmarked", {}, GOOD, None),           # no extra.verify.rings key (every record but a QSA ring's)
    ("empty", {}, GOOD, []),                # the key present but empty (OLD's generator never writes it)
    ("unsorted_dup", {}, GOOD, [RING, RING]),
    ("not_recorded", {}, GOOD, ["model.layers.3.self_attn.other_cache", RING]),
    ("tpe4", {"tokens_per_entry": 4}, GOOD, [RING]),
    ("window", {"window": 128}, GOOD, [RING]),
    ("first_block", {"kv_window": [{"seq_len": 1033, "first_block": 1, "block_ids": [41, 42]},
                                   {"seq_len": 2050, "first_block": 0, "block_ids": [7, 8]}]}, GOOD, [RING]),
    ("bs_mismatch", {"block_size": 16}, GOOD, [RING]),
]

OLD_SCRIPT = r'''
import json, sys, importlib.util, os
S = sys.argv[1]
sys.path.insert(0, S)
import torch
def _load(name):
    spec = importlib.util.spec_from_file_location("_old_" + name, os.path.join(S, name + ".py"))
    m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m); return m
VF, G = _load("verify_freeze"), _load("vllm_tv_guard")
out = {}
for name, over, slots, rings in json.loads(sys.stdin.read()):
    e = {"key": over.get("key", %(ring)r), "block_size": 8, "entries_per_block": 8, "tokens_per_entry": 1,
         "window": None, "kv_block_dim": 0,
         "kv_window": [{"seq_len": 1033, "first_block": 0, "block_ids": [41, 42]},
                       {"seq_len": 2050, "first_block": 0, "block_ids": [7, 8]}]}
    e.update(over)
    e["slot_mapping"] = torch.tensor(slots)
    e["kv_window"] = [dict(w, block_ids=torch.tensor(w["block_ids"])) for w in e["kv_window"]]
    verify = dict({"q_per_req": 4, "windows": {}}, **({} if rings is None else {"rings": rings}))
    judge = VF._kv_entry_problems([e], True, verify=verify, semantics=VF.VLLM_TV_SEMANTICS)
    guard = []
    if rings is not None:                   # OLD verify_record_problems: ``if RINGS_KEY in v``
        T, Q = len(slots), 4
        pos = [p for w in (1033, 2050) for p in range(w - 4, w)][:T]
        lay = {"T": T, "Q": Q, "positions": pos, "row_req": [i // Q for i in range(T)]}
        prim = {e["key"]: dict(e, slot_mapping=list(slots))}
        guard = G.rings_record_problems(rings, prim, lay)
    out[name] = {"judge": list(judge), "guard": list(guard)}
print(json.dumps(out))
''' % {"ring": RING}


def _new(name, over, slots, rings):
    ents = _ents(torch.tensor(slots), **over)
    ents[0]["kv_window"] = [dict(w, block_ids=torch.tensor(w["block_ids"])) for w in ents[0]["kv_window"]]
    verify = dict({"q_per_req": 4, "windows": {}}, **({} if rings is None else {"rings": rings}))
    return U._kv_entry_problems(ents, True, verify=verify, semantics=U.PREFIX_PLUS_Q)


@pytest.fixture(scope="module")
def old_results(old_tree_efb):
    scripts = os.path.join(old_tree_efb, "kernel_workflow", "layer", "scripts")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-B", "-c", OLD_SCRIPT, scripts], input=json.dumps(CASES),
                       capture_output=True, text=True, env=env, timeout=300, cwd=scripts)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_ring_rule_never_looser_than_old(case, old_results):
    name, over, slots, rings = case
    new = _new(name, over, slots, rings)
    old = old_results[name]
    old_refuses = bool(old["judge"]) or bool(old["guard"])
    assert bool(new) == old_refuses, (name, new, old)


def test_ring_rule_texts():
    assert _new("good", {}, GOOD, [RING]) == []
    assert any("ring verify request 1" in p for p in _new("b", {}, _bad_slot(), [RING]))
    assert any("written slots != 2 requests" in p for p in _new("s", {}, GOOD[:4], [RING]))
    assert _new("u", {}, GOOD, None)                                    # unmarked: the window rule refuses it
    assert any("sorted list" in p for p in _new("e", {}, GOOD, []))
    assert any("not a recorded cache" in p for p in _new("n", {}, GOOD, ["a_cache", RING]))
    assert any("sorted list" in p for p in _new("d", {}, GOOD, [RING, RING]))
    assert any("one-token cache without a window" in p for p in _new("t", {"tokens_per_entry": 4}, GOOD, [RING]))


def test_ring_rule_only_on_prefix_plus_q_verify_steps():
    ents = _ents(torch.tensor(GOOD))
    ents[0]["kv_window"] = [dict(w, block_ids=torch.tensor(w["block_ids"])) for w in ents[0]["kv_window"]]
    # another semantics: the marker is not honoured (OLD: the ring branch sits under VLLM_TV_SEMANTICS)
    assert U._kv_entry_problems(ents, True, verify={"q_per_req": 4, "rings": [RING]}, semantics=None)


# ---------------------------------------------------------------------------------------------------------------
# MKSYNC-J2: the category env carries the task
# ---------------------------------------------------------------------------------------------------------------

def _fam(name):
    return F.load_family(os.path.join(LAYER, "families", f"{name}.json"))


def test_tv_state_category_required_on_a_hybrid_verify_task():
    lin = _fam("linear_state_decoder")
    iface = {"tp": 1, "norms": 0, "router": None}
    gen = {"skip_kv_write": {"verdict": "ok"}}
    task = {"phases": ["target_verify"], "vllm_tv": {"hybrid": {"schema": "mk.vllm_tv.hybrid/1"}}}
    env = {"iface": iface, "task": task}
    probs = C.category_problems(lin, iface, {}, {}, gen, env=env)
    assert any(p.startswith("category tv:") for p in probs) and any(p.startswith("category tv_state:") for p in probs)
    caught = {n: {"verdict": "ok"} for n in ("tv_decode_metadata", "tv_state_accepted")}
    assert C.category_problems(lin, iface, caught, {}, gen, env=env) == []
    # a decode-only task of the same family: neither is required
    assert C.category_problems(lin, iface, {}, {}, gen, env={"iface": iface, "task": {"phases": ["decode"]}}) == []
    # without the task in the env (the pre-MKSYNC call) the tv categories were silently not required
    assert C.category_problems(lin, iface, {}, {}, gen) == []


def test_1pool_tv_category_only_for_a_vllm_tv_task():
    fam = _fam("decoder_residual_1pool")
    iface = {"tp": 1, "norms": 0}
    tv = {"iface": iface, "task": {"phases": ["decode", "target_verify"], "vllm_tv": {"generation": "tv1"}}}
    assert any(p.startswith("category tv:") for p in C.category_problems(fam, iface, {}, {}, {}, env=tv))
    sgl = {"iface": iface, "task": {"phases": ["decode", "target_verify"]}}      # an SGLang verify task: no tv1
    assert not any(p.startswith("category tv:") for p in C.category_problems(fam, iface, {}, {}, {}, env=sgl))


def test_run_gpu_passes_the_task_env():
    with open(os.path.join(LAYER, "judge", "ut_gates.py")) as fh:
        src = fh.read()
    assert "C_.category_problems(fam, iface, task_results, cj, results, env=cenv)" in src
    # MKMTP review F1: the env is family.family_env (task = meta + family.task_phases, + cfg / facts / steps)
    assert "cenv = F_.family_env(task, meta, fam if isinstance(fam, dict) else {}, iface, cfg=F_.load_cfg(task, meta))" in src
    env = F.family_env("/nonexistent", {"mt": {"phases": ["decode", "target_verify"]}}, {}, {})
    assert env["task"]["phases"] == ["decode", "target_verify"]


def test_tv_state_catalogue_synced():
    import importlib.util            # tv_run_spec / TV_*: tools/plan_controls.py since MKSLIM3-T6-1 (no judge caller)
    pcp = os.path.join(LAYER, "tools", "plan_controls.py")
    spec = importlib.util.spec_from_file_location("_t_tvr_plan_controls", pcp)
    PC = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(PC)
    assert C.CATEGORIES["tv_state"] == PC.VLLM_TV_STATE_CONTROLS == ("tv_state_accepted", "tv_state_columns")
    assert C.CATEGORIES["tv"] + C.CATEGORIES["tv_state"] == PC.TV_CONTROLS
    assert "tv_state" in F.CATALOGUE
    import example_hooks             # tv1: retired from the tree, the proven package (MKSLIM2 WP-D1)
    hooks = os.path.join(example_hooks.proven_dir("vllm"), "cases_vllm_tv.py")
    with open(hooks) as fh:
        src = fh.read()
    assert 'STATE_CONTROL_NAMES = ("tv_state_accepted", "tv_state_columns")' in src
    for n in PC.VLLM_TV_STATE_CONTROLS:
        assert PC.TV_CONTROL_CHECKS[n] == ["eager", "random", "sequence"]
        spec, any_check = PC.tv_run_spec(n, {"checks": []})
        assert spec["checks"] == ["eager", "random", "sequence"] and any_check is False
