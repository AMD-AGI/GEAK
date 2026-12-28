"""MKFIX7 (MKCA4 item 4): the hand-back gate's deployed-mode GPU leg -- the CPU half (judge/deployed_leg.py evaluate /
run orchestration / controls, judge/deployed_census.py raw records) and its wiring into handback_check.

The leg serves the hand-back under the frozen serve flags + env (compiled), counts kernel launches per claimed layer per
rank from RAW census lines (python-run forwards, FULL graph captures, FULL graph replays, >= 2 widths), binds the
evidence to the kernel_src tree sha, and runs two controls that must FAIL in the same leg code. Here the server is
replaced by evidence written the way the real leg writes it."""
import contextlib
import json
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fixtures", "handback"))
TOOLS = os.path.join(os.path.dirname(HERE), "skills", "layer-optimize", "tools")
sys.path.insert(0, TOOLS)

import hb_fixture as FX  # noqa: E402
import handback_check as HC  # noqa: E402
import deployed_leg as DL  # noqa: E402
import deployed_census as DC  # noqa: E402
import pack_handback as PK  # noqa: E402

LAYERS = [1, 2, 4, 5]
WIDTHS = [1, 4]
WORLD = 2
DEPLOYED = {"source": "meta.regime.serve_flags", "compiled": True, "compilation_mode": "VLLM_COMPILE",
            "cudagraph_mode": "FULL_AND_PIECEWISE", "whole_model_compile": False,
            "traced_by": [{"path": "language_model.model", "cls": "vllm.model_executor.models.qwen3_5.Qwen3_5Model"}],
            "unknown": [], "opaque_op_split": True}
EAGER_JUDGED = {"source": "meta.regime.engine", "compiled": False, "compilation_mode": "NONE"}
META = {"model_path": "/models/m", "candidate_bind": {"file": "kernel_src/mk_adapter.py"},
        "regime": {"serve_flags": ["--tensor-parallel-size", "2", "--max-model-len", "8193",
                                   "--no-enable-prefix-caching"],
                   "env": {"MK_SORTED_MOE_TOPK": "1", "VLLM_ROCM_USE_AITER": "1"}}}
CONFIG_LINE = ("(EngineCore pid=99) INFO 12-25 [core.py:1] Initializing a V1 LLM engine with config: model='/models/m', "
               "compilation_config={'mode': <CompilationMode.VLLM_COMPILE: 3>, 'debug_dump_path': None, "
               "'splitting_ops': ['vllm::unified_attention_with_output', 'vllm::linear_attention', 'mk::layer_call', "
               "'vllm::unified_kv_cache_update'], 'compile_sizes': [], 'cudagraph_mode': "
               "<CUDAGraphMode.FULL_AND_PIECEWISE: (2, 1)>, 'cudagraph_capture_sizes': [1, 2, 4, 8]}")


def _w(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        if isinstance(obj, str):
            fh.write(obj)
        else:
            json.dump(obj, fh)


def _jsonl(path, recs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")


def _oid(rank, i):
    return 10000 * (rank + 1) + i


def _rec(pid, rank, **kw):
    return dict(kw, schema=DC.SCHEMA, pid=pid, rank=rank)


def write_leg(leg, *, hb, meta=META, layers=LAYERS, widths=WIDTHS, world=WORLD, gated=None, mutate=None,
              engaged=True, width_off=None, all_off=False, style="v2"):
    """Evidence as serve_leg + the census write it: leg_start / leg_end / server.log / census / guard. ``style`` v2:
    vLLM 0.32's model runner v2 as seen on GPU (run1): per width a NONE warmup and a PIECEWISE capture (the python
    runs; piece graphs hold no launch), a FULL-capture warmup at context 8193 > max_context 8192 (native), the FULL
    capture = a NONE forward run INSIDE torch.cuda.graph (``graph`` gid; the graph's launches at capture_end), then
    replays by gid with no forward context; v1: the CUDAGraphWrapper capture / replay inside the forward context."""
    ks = os.path.join(hb, "kernel_src")
    plan = DL.serve_plan(meta)
    setup = {"VLLM_CACHE_ROOT": leg + "/vllm_cache", "PYTHONPATH": os.path.join(leg, "overlay")}
    om = {"installers": [{"id": "mk_leg_census", "module": "mk_leg_census", "required": True},
                         {"id": "mk_bind", "module": "mk_bind_installer", "required": True}]}
    start = {"schema": DL.START_SCHEMA, "leg": "deployed", "handback_copy": hb, "served_kernel_src": ks,
             "kernel_src_sha256": HC.FG.tree_sha(ks), "gated_kernel_src_sha256": gated, "serve_flags": plan["flags"],
             "regime_env": plan["env"], "setup_env": setup,
             "served_env": dict({"PATH": "/usr/bin", "HOME": "/home/x", "LANG": "C.UTF-8"}, **plan["env"], **setup),
             "cmd": ["vllm", "serve", plan["model"]] + plan["flags"] + ["--host", "127.0.0.1", "--port", "30001"],
             "cache_entries_at_start": 0, "census_sha256": DL._sha_file(DL.CENSUS_SRC), "bind": "add-declared-bind",
             "overlay_setup": "overlay_setup.py", "overlay_setup_sha256": DL._sha_file(DL.OVERLAY_SETUP),
             "overlay_manifest": om, "overlay_steps": [{"args": ["add-installer"], "rc": 0},
                                                       {"args": ["add-declared-bind"], "rc": 0}]}
    end = {"schema": DL.END_SCHEMA, "health": True, "kernel_src_sha256": HC.FG.tree_sha(ks),
           "request_window": [100.0, 200.0],
           "requests": [{"width": w, "round": r, "ok": True, "choices": w} for r in range(2) for w in widths]}
    log = [CONFIG_LINE]
    census, reports = {}, {}
    for r in range(world):
        pid = 1000 + r
        recs = [_rec(pid, r, t="config", compilation_mode="VLLM_COMPILE", cudagraph_mode="FULL_AND_PIECEWISE",
                     splitting_ops=["vllm::linear_attention", "mk::layer_call"])]
        for i in layers:
            recs.append(_rec(pid, r, t="admit", oid=_oid(r, i), owner=f"MkLayer#{_oid(r, i)}", cls="MkLayer",
                             sources={"ints": {"layer_idx": i},
                                      "paths": {"linear_attn.prefix": f"language_model.model.layers.{i}.linear_attn"}},
                             claims_index=i, admitted=engaged))
        seq, gid = 0, 0
        for w in [2] + list(widths):
            on = engaged and not all_off and w in widths and w != width_off
            calls = [_oid(r, i) for i in layers] if on else []
            desc = f"BatchDescriptor(num_tokens={w}, uniform=True)"

            def fwd(mode, cap=False, c=(), cc=(), ctx=100, graph=None, d=desc):
                nonlocal seq
                seq += 1
                recs.append(_rec(pid, r, t="fwd", seq=seq, kind="decode", R=w, T=w, Q=1, ctx=ctx, mode=mode, desc=d,
                                 ntok=w, capture=cap, graph=graph, calls=list(c), cap_calls=list(cc), ts=150.0))
            fwd("NONE", d=None, c=calls)
            if style == "v1":
                fwd("PIECEWISE", cap=True, c=calls)
                fwd("FULL", cap=True, c=calls, cc=calls)
                for _ in range(3):
                    fwd("FULL")
                continue
            fwd("PIECEWISE", cap=True, c=calls)
            gid += 1
            recs.append(_rec(pid, r, t="graph", gid=gid, calls=[]))            # a piece: the op is split out
            fwd("NONE", d=None, ctx=8193)                                       # FULL warmup: above max_context
            gid += 1
            fwd("NONE", d=None, ctx=8193, cap=True, graph=gid, c=calls, cc=calls)
            recs.append(_rec(pid, r, t="graph", gid=gid, calls=calls))
            for _ in range(3):
                recs.append(_rec(pid, r, t="replay", gid=gid, ts=150.0))
        recs.append(_rec(pid, r, t="fwd", seq=99, kind="prefill", R=0, T=128, Q=None, ctx=64, mode="PIECEWISE",
                         desc="P", ntok=128, capture=False, graph=None, calls=[], cap_calls=[]))
        if style == "v2":
            recs.append(_rec(pid, r, t="replay", gid=1, ts=150.0))             # the piece graph of a prefill
        census[pid] = recs
        ev = "engaged" if engaged else "refused"
        log.append(f"(Worker_TP{r} pid={pid}) [mk_guard] " + json.dumps(
            {"event": ev, "rank": r, "pid": pid, "reason": None if engaged else "framework: installed x"}))
        reports[(r, pid)] = {"rank": r, "pid": pid, "decisions": [
            {"owner": f"MkLayer#{_oid(r, i)}", "admitted": engaged, "ks": ks} for i in layers]}
    if not engaged:
        log.append("(Worker_TP0 pid=1000) [mk_guard] REFUSED framework rank 0: installed x -> native")
    ev = {"start": start, "end": end, "log": log, "census": census, "reports": reports}
    if mutate:
        mutate(ev)
    _w(os.path.join(leg, "leg_start.json"), ev["start"])
    if isinstance(ev["start"], dict) and ev["start"].get("overlay_manifest") is not None:
        _w(os.path.join(leg, "overlay", "_overlay_manifest.json"), ev["start"]["overlay_manifest"])
    if ev["end"] is not None:
        _w(os.path.join(leg, "leg_end.json"), ev["end"])
    _w(os.path.join(leg, "server.log"), "\n".join(ev["log"]) + "\n")
    os.makedirs(os.path.join(leg, "census"), exist_ok=True)
    for pid, recs in ev["census"].items():
        _jsonl(os.path.join(leg, "census", f"fwd.{pid}.jsonl"), recs)
    os.makedirs(os.path.join(leg, "guard"), exist_ok=True)
    for (r, pid), rep in ev["reports"].items():
        _w(os.path.join(leg, "guard", f"guard.rank{r}.pid{pid}.json"), rep)
    return leg


ADAPTER = '"""toy adapter"""\nMK_CASES = (("decode", 1, 1), ("decode", 4, 1))\nMK_CLAIMS = {"layers": [1, 2, 4, 5]}\n'


@pytest.fixture
def hb(tmp_path):
    d = str(tmp_path / "hb")
    _w(os.path.join(d, "kernel_src", "mk_adapter.py"), ADAPTER)
    _w(os.path.join(d, "kernel_src", "mk_guard.json"), {"schema": "mk.guard/1", "framework": {
        "name": "vllm", "version": "0.32.1rc1.dev602+g5d35ce393.rocm100"}})
    _w(os.path.join(d, "kernel_src", "mk_bind.json"), {"schema": "mk.bind/1"})
    _w(os.path.join(d, "support.json"), {"layers": LAYERS, "widths": WIDTHS, "tp": [WORLD], "max_context": 8192})
    return d


@pytest.fixture(autouse=True)
def pinned_overlay_setup(tmp_path_factory, monkeypatch):
    """MKFIX7 review M3: the leg holds overlay_setup.py to the judge manifest's pin. The branch manifest is re-pinned
    by the parent later, so these tests judge against a manifest that pins the current overlay_setup.py."""
    p = str(tmp_path_factory.mktemp("pin") / "manifest.json")
    key = os.path.relpath(DL.OVERLAY_SETUP, DL.LA)          # == DL.OVERLAY_SETUP_KEY (test_build_manifest_pins_...)
    _w(p, {"schema": "mk.judge_manifest/1", "files": {key: DL._sha_file(DL.OVERLAY_SETUP)}})
    monkeypatch.setattr(DL, "JUDGE_MANIFEST", p, raising=False)
    return p


def _eval(leg, hb, **kw):
    ks = os.path.join(hb, "kernel_src")
    args = dict(meta=META, layers=LAYERS, widths=WIDTHS, world=WORLD, deployed=DEPLOYED,
                served_sha=HC.FG.tree_sha(ks), served_ks=ks, max_context=8192)
    args.update(kw)
    return DL.evaluate(leg, **args)


def _has(ps, text):
    return any(text in p for p in ps)


# -- serve plan -------------------------------------------------------------------------------------------------------

def test_serve_plan_is_the_frozen_regime_verbatim():
    p = DL.serve_plan(META)
    assert p["flags"] == META["regime"]["serve_flags"] and p["env"] == META["regime"]["env"] and not p["problems"]
    assert p["model"] == "/models/m"


@pytest.mark.parametrize("regime,text", [
    ({"env": {}}, "serve_flags missing"),
    ({"serve_flags": ["--enforce-eager"], "env": {}}, "--enforce-eager"),
    ({"serve_flags": ["--max-model-len", "9"]}, "meta.regime.env missing"),
    ({"serve_flags": ["--max-model-len", "9"], "env": {"VLLM_CACHE_ROOT": "/shared"}}, "setup-only keys"),
])
def test_serve_plan_refuses(regime, text):
    assert _has(DL.serve_plan(dict(META, regime=regime))["problems"], text)


def test_server_config_parse():
    c = DL.server_configs("noise\n" + CONFIG_LINE + "\nmore")
    assert c == [{"compilation_mode": "VLLM_COMPILE", "cudagraph_mode": "FULL_AND_PIECEWISE",
                  "splitting_ops": ["vllm::unified_attention_with_output", "vllm::linear_attention", "mk::layer_call",
                                    "vllm::unified_kv_cache_update"]}]


# -- evaluate: the positive evidence and every way it can be short -----------------------------------------------------

@pytest.mark.parametrize("style", ["v2", "v1"])
def test_evaluate_passes_complete_evidence(tmp_path, hb, style):
    r = _eval(write_leg(str(tmp_path / "leg"), hb=hb, style=style), hb)
    assert r["ok"], r["problems"]
    for rk in range(WORLD):
        for w in WIDTHS:
            c = r["counts"][f"rank{rk}.w{w}"]
            assert c["python"] == 2 and c["capture"] == 1 and c["replay"] == 3 and c["launches_per_forward"] == 4
            assert c["native_above_max"] == (1 if style == "v2" else 0)


def _full_graph_gids(ev, width):
    return {x["graph"] for recs in ev["census"].values() for x in recs
            if x.get("t") == "fwd" and x.get("R") == width and x.get("graph") is not None}


def _drop_calls(width, layer=None):
    """The FULL decode graph of ``width`` lost its launches (all, or one layer's)."""
    def m(ev):
        for recs in ev["census"].values():
            gids = {x["graph"] for x in recs if x.get("t") == "fwd" and x.get("R") == width
                    and x.get("graph") is not None}
            for x in recs:
                if x.get("t") == "graph" and x.get("gid") in gids:
                    x["calls"] = [o for o in x["calls"] if layer is not None and o % 10000 != layer]
    return m


def _set(path, value):
    def m(ev):
        o = ev
        for k in path[:-1]:
            o = o[k]
        o[path[-1]] = value
    return m


def _census_all(fn):
    def m(ev):
        for pid, recs in ev["census"].items():
            ev["census"][pid] = [y for y in (fn(x) for x in recs) if y is not None]
    return m


def _dup_python(ev):
    for recs in ev["census"].values():
        for x in recs:
            if x.get("t") == "fwd" and x.get("mode") == "NONE" and x.get("R") == 4:
                x["calls"] = x["calls"] + x["calls"][:1]


@pytest.mark.parametrize("mutate,text", [
    (_drop_calls(4), "width 4: 4 decode forwards without one kernel launch on every claimed layer"),
    (_drop_calls(1, layer=2), "width 1:"),
    (_dup_python, "1 repeated"),
    (_census_all(lambda x: None if x.get("t") == "graph" and x.get("calls") else x),
     "graph replays of graphs this census did not see captured"),
    (_census_all(lambda x: None if x.get("t") == "graph" and x.get("calls") else x),
     "decode graphs whose captured launches are unknown"),
    (_census_all(lambda x: None if x.get("t") == "replay" and x.get("gid") == 4 else x),
     "width 1: no replay decode forward"),
    (_census_all(lambda x: None if x.get("t") == "fwd" and x.get("graph") is None and x.get("ctx") == 100 else x),
     "no python decode forward"),
    (_census_all(lambda x: None if x.get("t") == "fwd" and x.get("graph") is not None else x),
     "no capture decode forward"),
    (_census_all(lambda x: dict(x, calls=[_oid(x["rank"], i) for i in LAYERS]) if x.get("t") == "fwd"
                 and x.get("ctx") == 8193 and x.get("graph") is None and x.get("R") == 4 else x),
     "eager decode steps above max_context 8192"),
    (_census_all(lambda x: dict(x, calls=[_oid(x["rank"], 1)]) if x.get("t") == "graph" and x.get("gid") == 1 else x),
     "a replayed graph 1 with kernel launches was captured outside any forward"),
    (_census_all(lambda x: dict(x, gid=None) if x.get("t") == "replay" else x), "graph replays of graphs"),
    (_census_all(lambda x: None if x.get("t") == "admit" and x.get("sources", {}).get("ints", {}).get("layer_idx") == 5
                 else x), "claimed layers not admitted by the guard: [5]"),
    (_census_all(lambda x: dict(x, sources={"ints": {"layer_idx": 7}, "paths": x["sources"]["paths"]})
                 if x.get("t") == "admit" else x), "identity sources disagree"),
    (_census_all(lambda x: dict(x, rank=None) if x.get("pid") == 1001 else x), "census ranks [0] != the TP ranks"),
    (_census_all(lambda x: None if x.get("pid") == 1001 else x), "census ranks [0] != the TP ranks [0, 1]"),
    (_census_all(lambda x: None if x.get("t") == "config" else x), "no readable compilation config"),
    (_census_all(lambda x: dict(x, schema="mk.spd_census/1") if x.get("t") == "fwd" else x), "is not a"),
    (_set(["start", "kernel_src_sha256"], "0" * 64), "the evidence is not of this kernel_src"),
    (_set(["start", "serve_flags"], ["--enforce-eager"]), "!= meta.regime.serve_flags"),
    (_set(["start", "regime_env"], {"MK_SORTED_MOE_TOPK": "1"}), "!= meta.regime.env"),
    (_set(["start", "cache_entries_at_start"], 3), "compile cache was not empty"),
    (_set(["start", "census_sha256"], "x"), "not this judge's deployed_census.py"),
    (_set(["start", "bind"], "add-rebind"), "add-declared-bind"),
    (_set(["start", "setup_env"], {"MK_SORTED_MOE_TOPK": "0"}), "setup env"),
    (_set(["start", "cmd"], ["vllm", "serve", "/models/m", "--enforce-eager"]), "verbatim"),
    (_set(["end"], None), "leg_end.json missing"),
    (_set(["end", "kernel_src_sha256"], "1" * 64), "changed during the run"),
    (_set(["end", "requests"], [{"width": 1, "ok": True, "choices": 1}]), "no answered request at widths [4]"),
    (_set(["log"], ["no config"]), "no resolved compilation_config"),
    (_set(["log"], [CONFIG_LINE.replace("FULL_AND_PIECEWISE", "PIECEWISE")]), "server cudagraph mode PIECEWISE"),
    (_set(["log"], [CONFIG_LINE.replace("VLLM_COMPILE", "NONE")]), "server compilation mode NONE"),
    (_set(["log"], [CONFIG_LINE.replace("'mk::layer_call', ", "")]), "splitting ops lack mk::layer_call"),
    (lambda ev: ev["log"].pop(), "rank 1: no [mk_guard] engaged line"),
    (lambda ev: ev["log"].append("[mk_claims] REFUSED graph capture at 9000"), "REFUSED graph capture"),
    (lambda ev: ev["log"].append('x [mk_guard] {"event": "refused", "rank": 1, "pid": 1001, "reason": "r"}'),
     "[mk_guard] refused rank 1"),
    (lambda ev: ev["reports"].pop((0, 1000)), "no guard report guard.rank0.pid1000.json"),
    (lambda ev: ev["reports"][(1, 1001)]["decisions"][0].update(admitted=False), "does not admit every claimed"),
    (lambda ev: ev["reports"][(1, 1001)]["decisions"][0].update(ks="/elsewhere/kernel_src"), "another kernel_src"),
    (lambda ev: ev["census"][1000].append(_rec(1000, 0, t="orphan_call", oid=1, capturing=False)), "outside any"),
])
def test_evaluate_fails_short_or_unbound_evidence(tmp_path, hb, mutate, text):
    r = _eval(write_leg(str(tmp_path / "leg"), hb=hb, mutate=mutate), hb)
    assert not r["ok"] and _has(r["problems"], text), r["problems"]


def test_evaluate_unclaimed_layer_admitted_and_kernel_at_unclaimed_width(tmp_path, hb):
    def m(ev):
        recs = ev["census"][1000]
        recs.append(_rec(1000, 0, t="admit", oid=77, owner="MkLayer#77", cls="MkLayer",
                         sources={"ints": {"layer_idx": 3}, "paths": {}}, claims_index=3, admitted=True))
        recs.append(_rec(1000, 0, t="fwd", seq=500, kind="decode", R=2, T=2, Q=1, mode="NONE", desc=None, ntok=2,
                         capture=False, calls=[_oid(0, 1)], cap_calls=[]))
    r = _eval(write_leg(str(tmp_path / "leg"), hb=hb, mutate=m), hb)
    assert _has(r["problems"], "unclaimed layers admitted") and _has(r["problems"], "outside support.json [1, 4]: [2]")


def test_evaluate_needs_two_widths_and_the_recipe_mode(tmp_path, hb):
    leg = write_leg(str(tmp_path / "leg"), hb=hb, widths=[1])
    assert _has(_eval(leg, hb, widths=[1])["problems"], ">= 2 different batch sizes")
    leg2 = write_leg(str(tmp_path / "leg2"), hb=hb)
    r = _eval(leg2, hb, deployed=dict(DEPLOYED, cudagraph_mode="FULL_DECODE_ONLY"))
    assert _has(r["problems"], "!= the recipe's deployed FULL_DECODE_ONLY")
    assert _has(_eval(leg2, hb, deployed=None)["problems"], "the recipe's deployed")


def test_evaluate_has_no_gated_echo():
    """Review M2: the gated sha came from run()'s own argument and was compared with itself (an echo): evaluate no
    longer takes it; the binding is run()'s check of the hand-back itself against the CPU part's sha."""
    import inspect
    assert "gated_sha" not in inspect.signature(DL.evaluate).parameters


def test_evaluate_never_trusts_a_summary(tmp_path, hb):
    """Only the raw fwd.<pid>.jsonl lines count: an aggregated census (spd_census style) next to them is ignored."""
    def m(ev):
        ev["census"] = {}
    leg = write_leg(str(tmp_path / "leg"), hb=hb, mutate=m)
    _w(os.path.join(leg, "census", "census.1000.jsonl"), json.dumps(
        {"schema": "mk.spd_census/1", "kind": "decode", "R": 1, "graph": "replay", "kernel_calls": 4, "count": 9}))
    _w(os.path.join(leg, "summary.json"), {"ok": True, "counts": {"rank0.w1": {"replay": 9}}})
    r = _eval(leg, hb)
    assert not r["ok"] and _has(r["problems"], "census ranks [] != the TP ranks")


@pytest.mark.parametrize("kw,text", [
    ({"engaged": False}, "claimed layers not admitted"),
    ({"all_off": True}, "no python decode forward"),
    ({"width_off": 4}, "width 4:"),
])
def test_evaluate_control_shapes_fail(tmp_path, hb, kw, text):
    r = _eval(write_leg(str(tmp_path / "leg"), hb=hb, **kw), hb)
    assert not r["ok"] and _has(r["problems"], text), r["problems"]
    if kw.get("width_off"):
        assert not any("width 1:" in p for p in r["problems"])


# -- controls ---------------------------------------------------------------------------------------------------------

def test_control_not_engaged_alters_the_stamp_only_in_the_copy(tmp_path, hb):
    dst = str(tmp_path / "c1")
    assert DL.control_copy(hb, dst, "control_not_engaged", "kernel_src/mk_adapter.py") == []
    g = json.load(open(os.path.join(dst, "kernel_src", "mk_guard.json")))
    assert g["framework"]["version"].endswith(DL.CONTROL_STAMP_SUFFIX)
    assert json.load(open(os.path.join(hb, "kernel_src", "mk_guard.json")))["framework"]["version"] == \
        "0.32.1rc1.dev602+g5d35ce393.rocm100"
    assert os.path.isfile(os.path.join(dst, "support.json"))
    assert HC.FG.tree_sha(os.path.join(dst, "kernel_src")) != HC.FG.tree_sha(os.path.join(hb, "kernel_src"))


def test_control_width_drops_one_case(tmp_path, hb):
    dst = str(tmp_path / "c2")
    assert DL.control_copy(hb, dst, "control_width", "kernel_src/mk_adapter.py", width=4) == []
    ns = {}
    exec(open(os.path.join(dst, "kernel_src", "mk_adapter.py")).read(), ns)   # noqa: S102 -- the toy adapter
    assert ns["MK_CASES"] == (("decode", 1, 1),)
    assert open(os.path.join(hb, "kernel_src", "mk_adapter.py")).read() == ADAPTER


def test_control_width_needs_mk_cases(tmp_path, hb):
    with open(os.path.join(hb, "kernel_src", "mk_adapter.py"), "w") as fh:
        fh.write("CASES = ()\n")
    assert _has(DL.control_copy(hb, str(tmp_path / "c3"), "control_width", "kernel_src/mk_adapter.py", width=4),
                "no module-level MK_CASES")


# -- run: the deployed leg + the controls that must fail --------------------------------------------------------------

BUILD = {"engine_mode": {"judged": EAGER_JUDGED, "deployed": DEPLOYED}}


def _ks_sha(hb):
    return HC.FG.tree_sha(os.path.join(hb, "kernel_src"))
SUPPORT = {"layers": LAYERS, "widths": WIDTHS, "tp": [WORLD], "max_context": 8192}


def fake_serve(shapes):
    """``serve`` stand-in: evidence per leg kind (``shapes[kind]`` = write_leg keyword args)."""
    seen = []

    def serve(hb, leg_dir, meta, widths, gpu_ids, *, kind="deployed"):
        seen.append((kind, hb, widths, gpu_ids))
        write_leg(leg_dir, hb=hb, **shapes.get(kind, {}))
    serve.seen = seen
    return serve


GOOD = {"control_not_engaged": {"engaged": False}, "control_width": {"width_off": 4}}


def test_run_passes_with_failing_controls(tmp_path, hb):
    s = fake_serve(GOOD)
    r = DL.run(hb, META, SUPPORT, BUILD, str(tmp_path / "w"), "2,3", expected_sha=_ks_sha(hb), gated_sha="g" * 64,
               serve=s)
    assert not r["problems"], r["problems"]
    assert r["evidence"] and r["evidence"]["kernel_src_sha256"] == HC.FG.tree_sha(os.path.join(hb, "kernel_src"))
    assert [k for k, *_ in s.seen] == list(DL.LEGS) and all(x[3] == "2,3" for x in s.seen)
    assert r["legs"]["control_width"]["control_width"] == 4
    assert not r["legs"]["control_not_engaged"]["ok"] and not r["legs"]["control_width"]["ok"]


@pytest.mark.parametrize("shapes,text", [
    ({"control_width": {"width_off": 4}}, "control_not_engaged: the control PASSED"),
    ({"control_not_engaged": {"engaged": False}}, "control_width: the control PASSED"),
    ({"control_not_engaged": {"engaged": False}, "control_width": {"width_off": 1}},
     "control_width: inconclusive"),
])
def test_run_fails_when_a_control_passes(tmp_path, hb, shapes, text):
    r = DL.run(hb, META, SUPPORT, BUILD, str(tmp_path / "w"), "2,3", expected_sha=_ks_sha(hb),
               serve=fake_serve(shapes))
    assert _has(r["problems"], text) and r["evidence"] is None, r["problems"]


def test_run_failing_deployed_leg_skips_controls(tmp_path, hb):
    s = fake_serve(dict(GOOD, deployed={"engaged": False}))
    r = DL.run(hb, META, SUPPORT, BUILD, str(tmp_path / "w"), "2,3", expected_sha=_ks_sha(hb), serve=s)
    assert r["evidence"] is None and _has(r["problems"], "deployed: ")
    assert [k for k, *_ in s.seen] == ["deployed"] and r["legs"]["control_width"].get("skipped")


def test_run_refuses_reused_work_dir_and_partial_runs(tmp_path, hb):
    w = tmp_path / "w"
    _w(str(w / "old.txt"), "x")
    assert _has(DL.run(hb, META, SUPPORT, BUILD, str(w), "2,3", expected_sha=_ks_sha(hb),
                       serve=fake_serve(GOOD))["problems"], "not empty")
    r = DL.run(hb, META, SUPPORT, BUILD, str(tmp_path / "w2"), "2,3", expected_sha=_ks_sha(hb),
               serve=fake_serve(GOOD), only=["deployed"])
    assert r["evidence"] is None and _has(r["problems"], "not a complete deployed-mode leg")


def test_run_server_raise_is_missing_evidence(tmp_path, hb):
    def boom(*a, **k):
        raise RuntimeError("no GPU")
    r = DL.run(hb, META, SUPPORT, BUILD, str(tmp_path / "w"), "2,3", expected_sha=_ks_sha(hb), serve=boom)
    assert r["evidence"] is None and _has(r["problems"], "leg_start.json missing")


# -- the census (server side) writes raw lines ------------------------------------------------------------------------

class _Mode:
    def __init__(self, name):
        self.name = name


def _census_env(tmp_path, monkeypatch, rank=1):
    monkeypatch.setenv(DC.OUT_ENV, str(tmp_path))
    for k, v in (("fh", None), ("rank", rank), ("pid", os.getpid()), ("seen", set()), ("config", False), ("gid", 0),
                 ("seq", 0), ("dir", None)):
        monkeypatch.setitem(DC._STATE, k, v)
    monkeypatch.setattr(DC._LOCAL, "graph", None, raising=False)
    monkeypatch.setattr(DC._LOCAL, "frames", [], raising=False)
    cap = {"on": False}
    monkeypatch.setattr(DC, "_capturing", lambda: cap["on"])

    @contextlib.contextmanager
    def sfc(attn_metadata, vllm_config, *a, **kw):
        yield None

    class Graph:
        def capture_begin(self, *a, **k):
            cap["on"] = True

        def capture_end(self):
            cap["on"] = False

        def replay(self):
            return "replayed"

    tg = types.SimpleNamespace(CUDAGraph=Graph)
    DC._patch_torch_graphs(tg)
    guard = types.SimpleNamespace(call=lambda owner, ks, run, native: run(), admit=lambda owner, *a, **k: True)
    DC._patch_guard(guard)
    return guard, DC.wrap_set_forward_context(sfc), Graph


def _census(tmp_path):
    return [json.loads(x) for x in open(tmp_path / f"fwd.{os.getpid()}.jsonl")]


LAYER = types.SimpleNamespace(layer_idx=3, linear_attn=types.SimpleNamespace(prefix="model.layers.3.linear_attn"))


def _md(R, max_seq_len=None):
    gdn = types.SimpleNamespace(num_decodes=R, num_decode_tokens=R, num_prefills=0, num_prefill_tokens=0)
    md = {"model.layers.3.linear_attn": gdn}
    if max_seq_len is not None:
        md["model.layers.7.self_attn.attn"] = types.SimpleNamespace(max_seq_len=max_seq_len, num_decodes=R,
                                                                     num_decode_tokens=R)
    return md


CFG = types.SimpleNamespace(model_config=types.SimpleNamespace(hf_text_config=types.SimpleNamespace(
    num_hidden_layers=8), max_model_len=8193), compilation_config=types.SimpleNamespace(
    mode=_Mode("VLLM_COMPILE"), cudagraph_mode=_Mode("FULL_AND_PIECEWISE"), splitting_ops=["mk::layer_call"]))


def test_census_records_raw_forwards_v1(tmp_path, monkeypatch):
    """v1 runner shape: the graph wrapper captures / replays inside the forward context."""
    guard, fwd, Graph = _census_env(tmp_path, monkeypatch)
    assert guard.admit(LAYER) is True
    with fwd(_md(4, 77), CFG, cudagraph_runtime_mode=_Mode("NONE"), batch_descriptor=None):
        guard.call(LAYER, "/ks", lambda: "k", lambda: "n")
    with fwd(_md(4), CFG, cudagraph_runtime_mode=_Mode("FULL"), batch_descriptor="BD4"):
        g = Graph()
        g.capture_begin()
        guard.call(LAYER, "/ks", lambda: "k", lambda: "n")
        g.capture_end()
    with fwd(_md(4), CFG, cudagraph_runtime_mode=_Mode("FULL"), batch_descriptor="BD4"):
        g.replay()
    guard.call(LAYER, "/ks", lambda: "k", lambda: "n")              # outside any forward
    recs = _census(tmp_path)
    assert [r["t"] for r in recs] == ["admit", "config", "fwd", "graph", "fwd", "replay", "fwd", "orphan_call"]
    assert recs[0]["sources"] == {"ints": {"layer_idx": 3}, "paths": {"linear_attn.prefix": "model.layers.3.linear_attn"}}
    assert recs[1]["splitting_ops"] == ["mk::layer_call"] and recs[1]["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    e, gr, c, rp, f2 = recs[2], recs[3], recs[4], recs[5], recs[6]
    assert (e["kind"], e["R"], e["ctx"], e["mode"], e["capture"], e["graph"], e["calls"], e["cap_calls"]) == \
        ("decode", 4, 77, "NONE", False, None, [id(LAYER)], [])
    assert gr == dict(gr, gid=1, calls=[id(LAYER)])
    assert (c["mode"], c["capture"], c["graph"], c["calls"], c["cap_calls"], c["desc"], c["ctx"]) == \
        ("FULL", True, None, [id(LAYER)], [id(LAYER)], repr("BD4"), None)
    assert rp["gid"] == 1 and (f2["capture"], f2["calls"]) == (False, [])
    assert all(r["rank"] == 1 and r["schema"] == DC.SCHEMA for r in recs)
    assert DL.identity_index(recs[0]["sources"]) == 3


def test_census_model_runner_v2_capture_and_replay(tmp_path, monkeypatch):
    """vLLM 0.32 model runner v2: torch.cuda.graph() AROUND set_forward_context(NONE); replay with no context."""
    guard, fwd, Graph = _census_env(tmp_path, monkeypatch, rank=0)
    g = Graph()
    g.capture_begin()
    with fwd(_md(1, 8193), CFG, cudagraph_runtime_mode=_Mode("NONE"), batch_descriptor=None):
        guard.call(LAYER, "/ks", lambda: "k", lambda: "n")
    g.capture_end()
    g.replay()
    g.replay()
    Graph().replay()                                                # a graph never seen captured
    recs = _census(tmp_path)
    assert [r["t"] for r in recs] == ["config", "fwd", "graph", "replay", "replay", "replay"]
    f = recs[1]
    assert (f["graph"], f["capture"], f["ctx"], f["calls"], f["cap_calls"]) == (1, True, 8193, [id(LAYER)], [id(LAYER)])
    assert recs[2]["gid"] == 1 and recs[2]["calls"] == [id(LAYER)]
    assert [r["gid"] for r in recs[3:]] == [1, 1, None]


def test_census_refusal_is_not_a_kernel_run(tmp_path, monkeypatch):
    """A guard.call whose run() is never reached (the first-call refusal returns native()) records no call."""
    guard, fwd, _ = _census_env(tmp_path, monkeypatch)
    guard.call = DC.wrap_guard_call(lambda owner, ks, run, native: native())
    with fwd(None, None, cudagraph_runtime_mode=_Mode("NONE")):
        assert guard.call(object(), "/ks", lambda: "k", lambda: "n") == "n"
    assert [r["calls"] for r in _census(tmp_path) if r["t"] == "fwd"] == [[]]


# -- handback_check wiring ----------------------------------------------------------------------------------------------

@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(HC, "run_model_build", FX.fake_build)
    monkeypatch.setattr(HC, "reference_reader", lambda fw: FX.READER)
    try:
        import contract_finish  # noqa: F401
        has_cf = hasattr(contract_finish, "load_refusals")
    except ImportError:
        has_cf = False
    if not has_cf:
        monkeypatch.setattr(HC, "_load_refusals", FX.load_refusals)
    task = FX.make_task(str(tmp_path))
    work, sha = FX.make_work(str(tmp_path), task, tree_sha=HC.FG.tree_sha)
    return {"task": task, "work": work, "sha": sha, "out": os.path.join(work, "handback"),
            "contract": os.path.join(work, "contract")}


def _mode_build(deployed):
    def b(h, m):
        r = FX.fake_build(h, m)
        r["engine_mode"] = {"judged": EAGER_JUDGED, "deployed": deployed}
        return r
    return b


def _check(e, **kw):
    r = PK.pack(e["task"], e["work"], e["out"])
    assert r["ok"], r["problems"]
    p = os.path.join(e["work"], "verdict", "direct.json")
    return HC.check(e["out"], e["task"], contract=e["contract"], accepting=FX.r(p), accepting_sha=HC._sha(p), **kw)


def _leg(result):
    calls = []

    def leg(handback, build, **kw):
        calls.append((handback, kw))
        return result
    leg.calls = calls
    return leg


PASSING = {"problems": [], "evidence": {"schema": DL.START_SCHEMA, "counts": {}}}


def test_without_gpu_the_mismatch_refuses_and_no_leg_runs(env):
    leg = _leg(PASSING)
    c = _check(env, build=_mode_build(DEPLOYED), deployed_leg=leg)
    assert not c["ok"] and _has(c["problems"], "deployed-mode leg not run") and leg.calls == []


def test_gpu_runs_the_leg_after_the_other_gpu_legs(env, monkeypatch):
    monkeypatch.setattr(HC, "gpu_check", lambda *a, **k: {"problems": [], "warnings": []})
    leg = _leg(PASSING)
    c = _check(env, build=_mode_build(DEPLOYED), deployed_leg=leg, gpu=True, gpu_ids="2,3",
               work=os.path.join(env["work"], "g"))
    assert c["ok"], c["problems"]
    assert len(leg.calls) == 1 and leg.calls[0][1]["gpu_ids"] == "2,3"
    assert leg.calls[0][1]["gated"] == env["sha"] and leg.calls[0][1]["gpu"] is True
    # review M2: the leg is bound to the delivered tree the CPU part validated (``now``), not recomputed at leg time
    assert leg.calls[0][1]["expected"] == HC.FG.tree_sha(os.path.join(env["out"], "kernel_src"))
    assert "rewrite" in leg.calls[0][1]
    assert c["gpu"]["deployed_mode_leg"]["evidence"]


@pytest.mark.parametrize("result,text", [
    ({"problems": ["deployed: rank 0 width 4: no replay decode forward with 4/4 kernel launches"], "evidence": None},
     "gpu deployed-mode leg: deployed: rank 0 width 4"),
    ({"problems": [], "evidence": None}, "engine mode: the gates judged"),
    (None, "engine mode: the gates judged"),
])
def test_gpu_leg_failure_fails_the_check(env, monkeypatch, result, text):
    monkeypatch.setattr(HC, "gpu_check", lambda *a, **k: {"problems": [], "warnings": []})
    c = _check(env, build=_mode_build(DEPLOYED), deployed_leg=_leg(result), gpu=True,
               work=os.path.join(env["work"], "g"))
    assert not c["ok"] and _has(c["problems"], text), c["problems"]


def test_gpu_leg_not_run_when_the_other_gpu_legs_fail(env, monkeypatch):
    monkeypatch.setattr(HC, "gpu_check", lambda *a, **k: {"problems": ["gpu fallback: boom"], "warnings": []})
    leg = _leg(PASSING)
    c = _check(env, build=_mode_build(DEPLOYED), deployed_leg=leg, gpu=True, work=os.path.join(env["work"], "g"))
    assert not c["ok"] and leg.calls == [] and _has(c["problems"], "deployed-mode leg not run")


def test_gpu_no_leg_for_agreeing_modes(env, monkeypatch):
    monkeypatch.setattr(HC, "gpu_check", lambda *a, **k: {"problems": [], "warnings": []})
    leg = _leg({"problems": ["must not run"], "evidence": None})
    c = _check(env, deployed_leg=leg, gpu=True, work=os.path.join(env["work"], "g"))
    assert c["ok"], c["problems"]
    assert leg.calls == []


def test_deployed_mode_leg_runs_the_real_leg_on_gpu(tmp_path, hb):
    """HC.deployed_mode_leg(gpu=True) is deployed_leg.run on the hand-back (same evaluate, same controls)."""
    r = HC.deployed_mode_leg(hb, BUILD, gpu=True, meta=META, support=SUPPORT, work=str(tmp_path / "w"),
                             gpu_ids="2,3", expected=_ks_sha(hb), gated="g" * 64, serve=fake_serve(GOOD))
    assert not r["problems"] and r["evidence"], r["problems"]
    r = HC.deployed_mode_leg(hb, BUILD, gpu=True, meta=META, support=SUPPORT, work=str(tmp_path / "w2"),
                             gpu_ids="2,3", expected=_ks_sha(hb), serve=fake_serve({}))
    assert r["evidence"] is None and _has(r["problems"], "the control PASSED")
    r = HC.deployed_mode_leg(hb, BUILD)
    assert r["evidence"] is None and _has(r["problems"], "deployed-mode leg not run")



# -- MKFIX7 review fixes (REVIEW_fix7.md M2-M6, m1-m7) ------------------------------------------------------------------

def _no_serve(*a, **k):
    raise AssertionError("the server must not start")


# M2: the leg is bound to the sha the CPU part validated, on the hand-back itself, at start and at end

@pytest.mark.parametrize("expected,text", [
    (None, "no expected kernel_src sha"),
    ("0" * 64, "the hand-back's kernel_src is"),
])
def test_run_refuses_a_hand_back_other_than_the_validated_one(tmp_path, hb, expected, text):
    r = DL.run(hb, META, SUPPORT, BUILD, str(tmp_path / "w"), "2,3", expected_sha=expected, serve=_no_serve)
    assert r["evidence"] is None and _has(r["problems"], text), r["problems"]


def test_run_refuses_when_the_hand_back_changes_during_the_leg(tmp_path, hb):
    """The served copy stays intact; the hand-back itself is rewritten while the legs run: no evidence."""
    s = fake_serve(GOOD)

    def serve(h, leg_dir, meta, widths, gpu_ids, *, kind="deployed"):
        s(h, leg_dir, meta, widths, gpu_ids, kind=kind)
        if kind == "control_width":
            with open(os.path.join(hb, "kernel_src", "mk_adapter.py"), "a") as fh:
                fh.write("# rewritten\n")
    r = DL.run(hb, META, SUPPORT, BUILD, str(tmp_path / "w"), "2,3", expected_sha=_ks_sha(hb), serve=serve)
    assert r["evidence"] is None and _has(r["problems"], "changed during the leg"), r["problems"]


def test_run_evidence_records_delivered_and_gated(tmp_path, hb):
    r = DL.run(hb, META, SUPPORT, BUILD, str(tmp_path / "w"), "2,3", expected_sha=_ks_sha(hb), gated_sha="g" * 64,
               rewrite=True, serve=fake_serve(GOOD))
    e = r["evidence"]
    assert e["delivered_kernel_src_sha256"] == _ks_sha(hb) and e["gated_kernel_src_sha256"] == "g" * 64
    assert e["delivery_rewrite"] is True


def test_deployed_mode_leg_without_expected_sha_refuses(tmp_path, hb):
    r = HC.deployed_mode_leg(hb, BUILD, gpu=True, meta=META, support=SUPPORT, work=str(tmp_path / "w"),
                             gpu_ids="2,3", serve=_no_serve)
    assert r["evidence"] is None and _has(r["problems"], "no expected kernel_src sha"), r["problems"]


# M3: overlay_setup.py pinned; installer order / required; every overlay step rc 0

def test_build_manifest_pins_overlay_setup():
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
    import build_manifest as BM
    assert "e2e_workflow/scripts/overlay_setup.py" in BM.EXTERNAL_PINNED
    files = BM.build()["files"]
    assert files[DL.OVERLAY_SETUP_KEY] == DL._sha_file(DL.OVERLAY_SETUP)
    assert os.path.abspath(os.path.join(DL.LA, DL.OVERLAY_SETUP_KEY)) == os.path.abspath(DL.OVERLAY_SETUP)


def _installers(fn):
    def m(ev):
        fn(ev["start"]["overlay_manifest"]["installers"])
    return m


def _om_file(leg, fn):
    p = os.path.join(leg, "overlay", "_overlay_manifest.json")
    om = json.load(open(p))
    fn(om["installers"])
    _w(p, om)


@pytest.mark.parametrize("mutate,text", [
    (_set(["start", "overlay_setup_sha256"], "e" * 64), "overlay_setup.py sha"),
    (_set(["start", "overlay_steps"], [{"args": ["add-installer"], "rc": 0}, {"args": ["add-declared-bind"], "rc": 1}]),
     "overlay step"),
    (_set(["start", "overlay_steps"], []), "overlay step"),
    (_installers(lambda i: i.reverse()), "census before the bind"),
    (_installers(lambda i: i[0].update(required=False)), "required"),
    (_installers(lambda i: i.pop(0)), "census before the bind"),
])
def test_evaluate_overlay_setup_is_pinned_and_ordered(tmp_path, hb, mutate, text):
    r = _eval(write_leg(str(tmp_path / "leg"), hb=hb, mutate=mutate), hb)
    assert not r["ok"] and _has(r["problems"], text), r["problems"]


def test_evaluate_reads_the_overlay_manifest_file(tmp_path, hb):
    leg = write_leg(str(tmp_path / "leg"), hb=hb)
    _om_file(leg, lambda i: i.reverse())
    assert _has(_eval(leg, hb)["problems"], "overlay manifest")


def test_evaluate_fails_closed_without_a_manifest_pin(tmp_path, hb, monkeypatch):
    p = str(tmp_path / "m.json")
    _w(p, {"schema": "mk.judge_manifest/1", "files": {}})
    monkeypatch.setattr(DL, "JUDGE_MANIFEST", p)
    r = _eval(write_leg(str(tmp_path / "leg"), hb=hb), hb)
    assert not r["ok"] and _has(r["problems"], "not pinned"), r["problems"]


# M4: a kernel run in a forward of an unclaimed phase (or an unknown kind) is a problem

@pytest.mark.parametrize("kind,R,field,text", [
    ("prefill", 0, "calls", "unclaimed prefill step"), ("mixed", 2, "calls", "unclaimed mixed step"),
    ("unknown", None, "calls", "unclaimed unknown step"), ("target_verify", 1, "cap_calls", "unclaimed target_verify"),
    ("draft", 1, "calls", "unclaimed draft step"), ("decode", None, "calls", "decode step of unknown width")])
def test_evaluate_kernel_in_an_unclaimed_phase(tmp_path, hb, kind, R, field, text):
    def m(ev):
        recs = ev["census"][1000]
        x = _rec(1000, 0, t="fwd", seq=777, kind=kind, R=R, T=128, Q=None, ctx=64, mode="PIECEWISE", desc="P",
                 ntok=128, capture=False, graph=None, calls=[], cap_calls=[], ts=150.0)
        x[field] = [_oid(0, 1)]
        recs.append(x)
    r = _eval(write_leg(str(tmp_path / "leg"), hb=hb, mutate=m), hb)
    assert not r["ok"] and _has(r["problems"], text), r["problems"]


# M5: a control fails "as required" only on a healthy, bound server and for its specific reason

def _drop_requests(ev):
    ev["end"]["requests"] = ev["end"]["requests"][:-1]


def _unhealthy(ev):
    ev["end"]["health"] = False


def _engaged_rank1(ev):
    ev["log"] = [ln.replace('"refused", "rank": 1', '"engaged", "rank": 1') for ln in ev["log"]]


def _calls_rank1(ev):
    for x in ev["census"][1001]:
        if x.get("t") == "fwd" and x.get("ctx") == 100:
            x["calls"] = [_oid(1, 1)]
            break


def _no_w4(ev):
    """The server died before width 4 was served: no width-4 forward, graph or replay."""
    for pid in ev["census"]:
        g4 = {x["graph"] for x in ev["census"][pid] if x.get("t") == "fwd" and x.get("R") == 4 and x.get("graph")}
        ev["census"][pid] = [x for x in ev["census"][pid]
                             if not (x.get("t") == "fwd" and x.get("R") == 4) and
                             not (x.get("t") in ("replay", "graph") and x.get("gid") in g4)]


def _w1_short(ev):
    _drop_calls(1, layer=2)(ev)


@pytest.mark.parametrize("ctl,mutate", [
    ("control_not_engaged", _unhealthy),
    ("control_not_engaged", _drop_requests),
    ("control_not_engaged", _set(["start", "cache_entries_at_start"], 2)),
    ("control_not_engaged", _set(["log"], ["no config"])),
    ("control_not_engaged", _engaged_rank1),
    ("control_not_engaged", _calls_rank1),
    ("control_width", _unhealthy),
    ("control_width", _drop_requests),
    ("control_width", _no_w4),
    ("control_width", _w1_short),
    ("control_width", _set(["start", "census_sha256"], "x")),
])
def test_run_inconclusive_control_fails_the_leg(tmp_path, hb, ctl, mutate):
    shapes = {k: dict(v) for k, v in GOOD.items()}
    shapes[ctl]["mutate"] = mutate
    r = DL.run(hb, META, SUPPORT, BUILD, str(tmp_path / "w"), "2,3", expected_sha=_ks_sha(hb),
               serve=fake_serve(shapes))
    assert r["evidence"] is None and _has(r["problems"], f"{ctl}: inconclusive"), r["problems"]


def test_run_controls_failed_for_their_reason(tmp_path, hb):
    r = DL.run(hb, META, SUPPORT, BUILD, str(tmp_path / "w"), "2,3", expected_sha=_ks_sha(hb),
               serve=fake_serve(GOOD))
    assert r["evidence"], r["problems"]
    assert r["legs"]["control_not_engaged"]["failed_as_required"] and r["legs"]["control_width"]["failed_as_required"]
    assert "refused on every rank" in r["evidence"]["controls_failed"]["control_not_engaged"]
    assert "width 4" in r["evidence"]["controls_failed"]["control_width"]


# M6: a hermetic served env

def test_served_env_is_an_allowlist_plus_regime_plus_setup(tmp_path):
    ov = str(tmp_path / "leg" / "overlay")
    environ = {"PATH": "/usr/bin", "HOME": "/h", "USER": "u", "LANG": "C.UTF-8", "LC_ALL": "C", "TMPDIR": "/tmp",
               "VLLM_ATTENTION_BACKEND": "TRITON", "VLLM_USE_V1": "0", "ROCM_FOO": "1", "HSA_NO_SCRATCH_RECLAIM": "1",
               "HIP_FORCE_DEV_KERNARG": "1", "AITER_ROCM_ARCH": "gfx942", "TORCH_COMPILE_DEBUG": "1",
               "PYTORCH_TUNABLEOP_ENABLED": "1", "NCCL_DEBUG": "INFO", "RCCL_X": "1", "LD_PRELOAD": "/x.so",
               "MK_PROBE": "1", "SECRET_TOKEN": "s", "LD_LIBRARY_PATH": "/opt/lib", "ROCM_PATH": "/opt/rocm",
               "PYTHONPATH": f"{DL.LA}/runtime:/usr/local/lib/python3.12/dist-packages/_x/share/amd_smi:/home/x/mine"}
    plan = DL.serve_plan(META)
    env, setup = DL.served_env(environ, plan, ov, {"VLLM_CACHE_ROOT": "/c"})
    for k in ("VLLM_ATTENTION_BACKEND", "VLLM_USE_V1", "ROCM_FOO", "HSA_NO_SCRATCH_RECLAIM", "HIP_FORCE_DEV_KERNARG",
              "AITER_ROCM_ARCH", "TORCH_COMPILE_DEBUG", "PYTORCH_TUNABLEOP_ENABLED", "NCCL_DEBUG", "RCCL_X",
              "LD_PRELOAD", "MK_PROBE", "SECRET_TOKEN"):
        assert k not in env, k
    for k in ("PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "LD_LIBRARY_PATH", "ROCM_PATH"):
        assert env[k] == environ[k], k
    assert env["VLLM_ROCM_USE_AITER"] == "1" and env["MK_SORTED_MOE_TOPK"] == "1"
    assert env["PYTHONPATH"] == ov + ":/usr/local/lib/python3.12/dist-packages/_x/share/amd_smi"
    assert setup["PYTHONPATH"] == env["PYTHONPATH"] and set(setup) <= set(DL.SETUP_ENV_KEYS)


def _served(fn):
    def m(ev):
        fn(ev["start"]["served_env"])
    return m


@pytest.mark.parametrize("mutate,text", [
    (_served(lambda e: e.update(VLLM_ATTENTION_BACKEND="TRITON")), "VLLM_ATTENTION_BACKEND"),
    (_served(lambda e: e.update(HSA_NO_SCRATCH_RECLAIM="1")), "HSA_NO_SCRATCH_RECLAIM"),
    (_served(lambda e: e.update(PYTORCH_TUNABLEOP_ENABLED="1")), "PYTORCH_TUNABLEOP_ENABLED"),
    (_served(lambda e: e.update(SOMETHING="1")), "SOMETHING"),
    (_served(lambda e: e.update(VLLM_ROCM_USE_AITER="0")), "VLLM_ROCM_USE_AITER"),
    (_served(lambda e: e.pop("MK_SORTED_MOE_TOPK")), "MK_SORTED_MOE_TOPK"),
    (_served(lambda e: e.update(PYTHONPATH="/judge/runtime:" + e["PYTHONPATH"])), "PYTHONPATH"),
    (_served(lambda e: e.update(PYTHONPATH=e["PYTHONPATH"] + ":" + DL.LA)), "PYTHONPATH"),
    (_set(["start", "served_env"], None), "served env"),
])
def test_evaluate_refuses_a_leaky_served_env(tmp_path, hb, mutate, text):
    r = _eval(write_leg(str(tmp_path / "leg"), hb=hb, mutate=mutate), hb)
    assert not r["ok"] and _has(r["problems"], text), r["problems"]


# m1: mode checks need non-empty strings on both sides

def test_evaluate_mode_checks_are_not_vacuous(tmp_path, hb):
    def m(ev):
        ev["log"] = [CONFIG_LINE.replace("<CompilationMode.VLLM_COMPILE: 3>", "3")]
        for recs in ev["census"].values():
            for x in recs:
                if x.get("t") == "config":
                    x["compilation_mode"] = None
    r = _eval(write_leg(str(tmp_path / "leg"), hb=hb, mutate=m), hb, deployed=dict(DEPLOYED, compilation_mode=None))
    assert not r["ok"] and _has(r["problems"], "compilation mode"), r["problems"]


# m2: the census context is the reference reader's (the first entry with an int max_seq_len)

def test_census_context_is_the_first_entry_with_max_seq_len():
    gdn = types.SimpleNamespace(num_decodes=1, num_decode_tokens=1)
    a = types.SimpleNamespace(max_seq_len=100)
    b = types.SimpleNamespace(max_seq_len=8193)
    assert DC.max_seq_len({"l.0.linear_attn": gdn, "l.3.attn": a, "l.7.attn": b}) == 100
    assert DC.max_seq_len({"l.0.linear_attn": gdn}) is None
    assert DC.max_seq_len(b) == 8193


# m4: only replays inside the request window count as served

@pytest.mark.parametrize("mutate,text", [
    (_set(["end", "request_window"], [300.0, 400.0]), "no replay decode forward"),
    (_set(["end", "request_window"], None), "request window"),
])
def test_evaluate_replays_count_only_inside_the_request_window(tmp_path, hb, mutate, text):
    r = _eval(write_leg(str(tmp_path / "leg"), hb=hb, mutate=mutate), hb)
    assert not r["ok"] and _has(r["problems"], text), r["problems"]


def test_census_records_carry_a_time(tmp_path, monkeypatch):
    guard, fwd, Graph = _census_env(tmp_path, monkeypatch, rank=0)
    g = Graph()
    g.capture_begin()
    g.capture_end()
    g.replay()
    assert all(isinstance(r.get("ts"), float) for r in _census(tmp_path) if r["t"] == "replay")


# m5: world = the served --tensor-parallel-size, which support.json must claim

@pytest.mark.parametrize("flags,world", [(["--tensor-parallel-size", "2"], 2), (["-tp", "4"], 4),
                                         (["--tensor-parallel-size=8"], 8), (["--max-model-len", "9"], 1)])
def test_serve_world(flags, world):
    assert DL.serve_world(flags) == world


def test_run_refuses_a_world_support_does_not_claim(tmp_path, hb):
    r = DL.run(hb, META, dict(SUPPORT, tp=[4]), BUILD, str(tmp_path / "w"), "2,3,4,5", expected_sha=_ks_sha(hb),
               serve=_no_serve)
    assert r["evidence"] is None and _has(r["problems"], "not in support.json tp"), r["problems"]


# m7: a GPU set for the world

@pytest.mark.parametrize("gpu_ids", ["", "2", " , "])
def test_run_refuses_too_few_gpus(tmp_path, hb, gpu_ids):
    r = DL.run(hb, META, SUPPORT, BUILD, str(tmp_path / "w"), gpu_ids, expected_sha=_ks_sha(hb), serve=_no_serve)
    assert r["evidence"] is None and _has(r["problems"], "GPU ids"), r["problems"]


# m6: the code under test may not name the census

@pytest.mark.parametrize("text", ["os.environ['MK_LEG_CENSUS_OUT']", "'mk.deployed_leg_census/1'",
                                  "import mk_leg_census"])
def test_run_refuses_a_kernel_src_naming_the_census(tmp_path, hb, text):
    with open(os.path.join(hb, "kernel_src", "helper.py"), "w") as fh:
        fh.write(f"x = {text!r}\n")
    r = DL.run(hb, META, SUPPORT, BUILD, str(tmp_path / "w"), "2,3", expected_sha=_ks_sha(hb), serve=_no_serve)
    assert r["evidence"] is None and _has(r["problems"], "names the leg's census"), r["problems"]


def test_census_pops_its_env_and_uses_a_private_path(tmp_path, monkeypatch):
    """The census takes its output dir from a sidecar next to its own module (or pops the env var once), so the served
    processes' env never names it."""
    monkeypatch.setitem(DC._STATE, "dir", None)
    monkeypatch.setenv(DC.OUT_ENV, str(tmp_path))
    assert DC.out_dir() == str(tmp_path) and DC.OUT_ENV not in os.environ
    monkeypatch.setitem(DC._STATE, "dir", None)
    side = tmp_path / "ov"
    side.mkdir()
    _w(str(side / DC.SIDECAR), {"out": str(tmp_path / "c")})
    monkeypatch.setattr(DC, "__file__", str(side / "mk_leg_census.py"))
    assert DC.out_dir() == str(tmp_path / "c")


def test_run_judge_manifest_override_is_recorded(tmp_path, hb, pinned_overlay_setup):
    """The CLI's --judge-manifest (a GPU proof before the parent re-pins) is passed to evaluate and named in the
    evidence; a manifest without the pin fails closed."""
    empty = str(tmp_path / "m.json")
    _w(empty, {"schema": "mk.judge_manifest/1", "files": {}})
    r = DL.run(hb, META, SUPPORT, BUILD, str(tmp_path / "w"), "2,3", expected_sha=_ks_sha(hb), serve=fake_serve(GOOD),
               judge_manifest=empty)
    assert r["evidence"] is None and _has(r["problems"], "not pinned"), r["problems"]
    r = DL.run(hb, META, SUPPORT, BUILD, str(tmp_path / "w2"), "2,3", expected_sha=_ks_sha(hb),
               serve=fake_serve(GOOD), judge_manifest=pinned_overlay_setup)
    assert r["evidence"] and r["evidence"]["judge_manifest"] == pinned_overlay_setup, r["problems"]
    assert _has(r["warnings"], "not the judge's own manifest")
