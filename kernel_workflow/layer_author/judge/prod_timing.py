#!/usr/bin/env python3
"""Production-regime native speed: a REPORT-ONLY timing leg of the direct / optimize verdicts (new: MKPROD).

Every gate leg runs the task's run regime (``meta.regime``, deterministic so the native layer is the oracle). The
deployed native often runs another regime (e.g. vLLM AITER linear / MoE on, ``meta.native_envs`` / ``freeze_overrides``
/ ``deploy_regime``: the same production regime ``handback_check.regimes_of`` hands to the serving A/B), so
``speedup`` (vs native in the run regime) overstates the deployable gain. This module times the native layer AND the
candidate once more under the production regime and records ``prod_timing`` next to the verdict:

  ``status``  ok | contended | no_regime | same_as_run_regime | error | skipped | not_run, + ``why``
  ``prod_regime``  {serve_flags, env, source, run_regime, env_set, env_dropped, flags_differ}
  ``native_prod_s`` / ``candidate_prod_s`` / ``native_run_s`` / ``candidate_run_s``  per timing bucket (seconds)
  ``speedup_vs_native_prod`` (geomean, as ``speedup``) / ``weighted_speedup_vs_native_prod`` (as ``weighted_speedup``)
  ``speedup_vs_native_run`` / ``weighted_speedup_vs_native_run``  (= the verdict's own numbers, side by side)
  ``measured``  which side ran in which regime; ``gpu_seconds``  wall time this module added on the GPU group

Hard rule (DECISIONS MKPROD-1): the record never changes ``ok``, ``problems``, ``warnings``, the exit code, routing,
the walkback choice or any gate. Every failure here is the record's own ``status: error`` (never raised, never a
problem, never no_verdict). No correctness leg ever runs in the production regime (``unittest.py --benchmark`` only).

How the leg runs (same harness, cases, buckets, warmup, pairs and contended detection as the L1 timing; the verify's
GPU group, G-9): a scratch copy of the judged workspace whose ``meta.json`` carries the production env as
``meta.regime.env`` (rank_exec sets it on every rank process, after the caller's env; a run-regime variable the
production regime does not set gets the container's launch value, else is unset) and no ``perf_baseline`` (the
baseline is native). Production serve flags are NOT applied (the harness builds the engine / graph mode from the
frozen ``meta.regime`` fields, never from ``serve_flags``): ``measured.applied`` says so; a flags-only difference is
``not_run``. One deadline bounds prepare + every leg attempt; a bucket is contended when most of its pairs are.
The UT-lite reference is not regenerated under the production regime: the run-regime reference (the one the L1 leg
built, else built once here under the run regime) is linked under the copy's cache key, so both regimes time the same
captured inputs. ``meta.json`` is not in ``meta.integrity`` (it holds it), so the copy passes the integrity check.

Final has no timing leg: its record is the accepting verdict's, carried with that verdict's path / sha.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
THIS = os.path.abspath(__file__)
SCHEMA = "mk.prod_timing/1"
STATUSES = ("ok", "contended", "no_regime", "same_as_run_regime", "error", "skipped", "not_run")
REPORT_ONLY = ("report-only (DECISIONS MKPROD-1): never changes ok / problems / warnings / exit / routing / walkback / "
               "any gate; correctness is judged in the run regime only")
DRY_ENV = "MK_PROD_TIMING_DRY"          # dry runs: "1" times the production leg too (default off)
CACHE_DIR_ENV = "MK_UT_LITE_CACHE_DIR"  # == kernel-ut synth_ref.CACHE_DIR_ENV
DROP_ENV = ("MK_PROBE", "MK_PROBE_BLOCKS", "MK_STAGE_ALLOW_NATIVE", "MK_STAGE_BLOCKS", "MK_GUARD_REPORT",
            "MK_GUARD_RECORD_READS", CACHE_DIR_ENV)
LEG_TIMEOUT_DEFAULT = 1800
TAIL = 600
CASE_RE = re.compile(r"^case (?P<sig>.+?): baseline_ms=(?P<b>\S+) optimized_ms=(?P<o>\S+) speedup=(?P<sp>\S+) "
                     r"reps=(?P<reps>\d+) clean=(?P<clean>\d+) timing=(?P<st>\S+) pair_ratios=(?P<pr>\[[^\]]*\]) "
                     r"contended_pairs=(?P<cp>\[[^\]]*\])", re.M)
SPEED_RE = re.compile(r"^GEAK_GEOMEAN_SPEEDUP[ :=]+([0-9.eE+-]+)\s*$", re.M)       # == direct_gate.SPEED_RE
WEIGHTED_RE = re.compile(r"^GEAK_WEIGHTED_SPEEDUP[ :=]+([0-9.eE+-]+)\s*$", re.M)   # == direct_gate.WEIGHTED_RE
NOTE_RE = re.compile(r"^GEAK_WEIGHTED_NOTE (.*)$", re.M)
PREP_LINE = "PROD_PREPARE: "


# new: MKPROD
def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


# new: MKPROD
def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# new: MKPROD
def _base(status, why="", **kw):
    return dict({"schema": SCHEMA, "status": status, "why": why, "report_only": REPORT_ONLY}, **kw)


# --------------------------------------------------------------------------------------------------------------
# the production regime (the handback's deploy_regime, one definition)
# --------------------------------------------------------------------------------------------------------------

# new: MKPROD
def regimes(task, meta):
    """``(run, prod, source, same, leg_env)``: ``handback_check.regimes_of`` (freeze regime, deploy regime, its source,
    deploy_regime_check) -- the regime the handback tells the serving A/B to run. ``leg_env`` = the production env +
    the harness env pins the production env does not set (handback_check._without_harness_pin: a pin is not a regime
    difference). ``prod`` None when no production regime is recorded. Raises ValueError on disagreeing sources."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import handback_check as HC
    why = HC.regime_problems(task, meta)
    if why:
        raise ValueError(why[0])
    rg = HC.regimes_of(task, meta)
    run, prod, src = rg["freeze_regime"], rg["deploy_regime"], rg["deploy_regime_source"]
    if src.startswith("meta.regime ("):     # regimes_of: no production regime recorded (deploy = freeze)
        return run, None, src, False, None
    same = (rg.get("deploy_regime_check") or {}).get("status") == "same_regime"
    unpinned = HC._without_harness_pin(run, prod, meta)
    pins = {k: v for k, v in run["env"].items() if k not in unpinned["env"]}
    return run, prod, src, same, dict(prod.get("env") or {}, **pins)


# new: MKPROD
def regime_view(run, prod, src, leg_env):
    renv, penv = run.get("env") or {}, leg_env or {}
    return {"serve_flags": list(prod.get("serve_flags") or []), "env": dict(prod.get("env") or {}), "source": src,
            "leg_env": dict(penv), "run_regime": {"serve_flags": list(run.get("serve_flags") or []), "env": dict(renv)},
            "env_set": {k: v for k, v in sorted(penv.items()) if renv.get(k) != v},
            "env_dropped": sorted(k for k in renv if k not in penv),
            "flags_differ": list(prod.get("serve_flags") or []) != list(run.get("serve_flags") or [])}


# new: MKPROD
def leg_meta(meta, prod, leg_env):
    """The meta.json of the production copy: ``meta.regime.env`` = the production env, no ``perf_baseline``. The
    serve flags stay the run regime's: the harness builds the engine / graph mode from the frozen ``meta.regime``
    fields (engine, enforce_eager, cuda_graph), never from ``serve_flags``, so a flag difference is not applied
    (the record says so: ``applied``)."""
    out = json.loads(json.dumps(meta))
    reg = dict(out.get("regime") or {})
    reg.pop("deploy_env", None)
    reg["env"] = dict(leg_env)
    out["regime"] = reg
    out.pop("perf_baseline", None)
    return out


# new: MKPROD
def leg_process_env(base, run_env, leg_env, cache, gpu_ids, tmp, launch=None):
    env = {k: v for k, v in base.items() if k not in DROP_ENV}
    for k in run_env or {}:
        if k not in (leg_env or {}):
            # a run-regime variable the production regime does not set: the container's launch value (what a
            # deployment started in this image sees; child_env laid the run value over it), else unset
            if k in (launch or {}):
                env[k] = str(launch[k])
            else:
                env.pop(k, None)
    env.update({str(k): str(v) for k, v in (leg_env or {}).items()})
    env.update({CACHE_DIR_ENV: cache, "FLYDSL_RUNTIME_CACHE_DIR": tmp, "PYTHONSAFEPATH": "1",
                "PYTHONDONTWRITEBYTECODE": "1"})
    if gpu_ids:
        env["HIP_VISIBLE_DEVICES"] = str(gpu_ids).replace("+", ",")
    return env


# --------------------------------------------------------------------------------------------------------------
# parsing the unittest output (rank_exec.main case lines)
# --------------------------------------------------------------------------------------------------------------

# new: MKPROD
def parse_cases(text):
    """``{bucket: {native_ms, candidate_ms, speedup, reps, clean, timing, contended_pairs}}`` of rank_exec case lines."""
    out = {}
    for m in CASE_RE.finditer(text or ""):
        try:
            cp = json.loads(m.group("cp"))
        except ValueError:
            cp = []
        out[m.group("sig")] = {"native_ms": _num(m.group("b")), "candidate_ms": _num(m.group("o")),
                               "speedup": _num(m.group("sp")), "reps": int(m.group("reps")),
                               "clean": int(m.group("clean")), "timing": m.group("st"),
                               "contended_pairs": cp if isinstance(cp, list) else []}
    return out


# new: MKPROD
def _last(rx, text):
    m = None
    for m in rx.finditer(text or ""):
        pass
    return m.group(1) if m else None


# new: MKPROD
def parse_benchmark(text):
    cases = parse_cases(text)
    return {"cases": cases, "geomean": _num(_last(SPEED_RE, text)), "weighted": _num(_last(WEIGHTED_RE, text)),
            "weighted_note": _last(NOTE_RE, text)}


# new: MKPROD
def _secs(cases, key):
    return {s: (round(c[key] / 1000.0, 9) if c.get(key) is not None else None) for s, c in cases.items()}


# new: MKPROD
def _read(path, cap=64 << 20):
    try:
        with open(path, errors="replace") as fh:
            return fh.read(cap)
    except (OSError, TypeError):
        return ""


# new: MKPROD
def _tail(text):
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    bad = [ln for ln in lines if re.search(r"FAIL|Error|Exception|INCOMPLETE|Traceback", ln)]
    return ((bad[-1] if bad else lines[-1]) if lines else "(no output)")[:TAIL]


# --------------------------------------------------------------------------------------------------------------
# running the leg
# --------------------------------------------------------------------------------------------------------------

# new: MKPROD
def _run_proc(cmd, env, cwd, timeout):
    """``(rc, output, timed_out)``. The leg stays in the judge child's process group (a runner timeout kills it with
    the child, as the L1 legs of direct_gate._run); on its own timeout it is killed (its rank processes die with it)."""
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        out, _ = p.communicate(timeout=max(1, timeout))
        return p.returncode, out or "", False
    except subprocess.TimeoutExpired:
        p.kill()
        out, _ = p.communicate()
        return p.returncode, out or "", True


_RUN = _run_proc        # tests replace it (CPU)


# new: MKPROD
def _env_fault(rc, out):
    try:
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        import direct_gate
        return direct_gate.env_fault(rc, out)
    except Exception:  # noqa: BLE001 -- a report helper never raises
        return None


# new: MKPROD
def _launch_env():
    """The container's launch env (cold_verify.launch_env), {} when unreadable."""
    try:
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        import cold_verify
        return cold_verify.launch_env() or {}
    except Exception:  # noqa: BLE001
        return {}


# new: MKPROD
def _write_json(path, obj):
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)        # replaces a symlinked meta.json by a file (never writes through the link)


# new: MKPROD
def _copy_ws(src, dst):
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import direct_gate
    return direct_gate.copy_ws(src, dst)


# new: MKPROD
def run_leg(ws, meta_run, prod, leg_env, run_env, work, gpu_ids, *, timeout=None):
    """Time native + candidate of ``ws`` under the production regime. Returns a partial record (status, fields)."""
    t0 = time.monotonic()
    pdir = os.path.join(os.path.abspath(work), "prod_timing")
    shutil.rmtree(pdir, ignore_errors=True)
    os.makedirs(pdir)
    leg_to = int((meta_run or {}).get("leg_timeout_s") or LEG_TIMEOUT_DEFAULT)
    timeout = timeout or (2 * leg_to + 600)       # ONE deadline for prepare + every leg attempt (bounded GPU hold)
    deadline = t0 + timeout
    cache = os.path.join(pdir, "cache")
    os.makedirs(cache)
    prod_ws = _copy_ws(ws, os.path.join(pdir, "ws"))
    _write_json(os.path.join(prod_ws, "meta.json"), leg_meta(_json(os.path.join(ws, "meta.json"), {}) or {},
                                                             prod, leg_env))
    rec = {"leg_dir": pdir, "timeout_s": timeout}
    tmp = tempfile.mkdtemp(prefix="flydsl_prod_", dir=pdir)
    base = dict(os.environ)
    for k in DROP_ENV:
        base.pop(k, None)
    if gpu_ids:
        base["HIP_VISIBLE_DEVICES"] = str(gpu_ids).replace("+", ",")
    # 1) the run-regime reference under the production copy's cache key (built once under the run regime if absent)
    build_ws = os.path.join(pdir, "run_ws")
    rc, out, to = _RUN([sys.executable, "-B", THIS, "prepare", "--run-ws", os.path.abspath(ws), "--prod-ws", prod_ws,
                        "--cache", cache, "--build-ws", build_ws],
                       dict(base, PYTHONDONTWRITEBYTECODE="1"), pdir, min(leg_to + 600, timeout))
    prep = None
    for ln in (out or "").splitlines():
        if ln.startswith(PREP_LINE):
            try:
                prep = json.loads(ln[len(PREP_LINE):])
            except ValueError:
                prep = None
    shutil.rmtree(build_ws, ignore_errors=True)
    rec["reference"] = prep
    if to or rc != 0 or not isinstance(prep, dict) or not prep.get("ok"):
        why = "timeout" if to else ((prep or {}).get("error") or _tail(out))
        rec.update(status="error", why=f"prepare (run-regime reference for the production copy): {why}",
                   gpu_seconds=round(time.monotonic() - t0, 1))
        return rec
    # 2) the timing-only leg (no correctness leg ever runs in the production regime)
    env = leg_process_env(base, run_env, leg_env, cache, gpu_ids, tmp, launch=_launch_env())
    cmd = [sys.executable, os.path.join(prod_ws, "unittest.py"), "--benchmark"]
    attempts, rc, out, to = 0, None, "", False
    for attempts in range(1, 5):          # the env-fault rerun of direct_gate._run (LOCK_TRIES), within the deadline
        left = deadline - time.monotonic()
        if left < 60:
            to = True
            break
        rc, out, to = _RUN(cmd, env, prod_ws, left)
        if to or not _env_fault(rc, out):
            break
    with open(os.path.join(pdir, "benchmark.log"), "w") as fh:
        fh.write(out or "")
    shutil.rmtree(tmp, ignore_errors=True)
    rec.update(gpu_seconds=round(time.monotonic() - t0, 1), attempts=attempts, exit=rc,
               log=os.path.join(pdir, "benchmark.log"))
    if to:
        rec.update(status="error", why=f"timeout after {timeout} s")
        return rec
    pb = parse_benchmark(out)
    if rc != 0 or not pb["cases"] or pb["geomean"] is None:
        rec.update(status="error", why=f"exit {rc}: {_tail(out)}")
        return rec
    # a bucket is contended when most of its pairs show the interference signature (rank_exec.pair_contended; the
    # candidate timing mode itself never says "contended"); the per-bucket pair lists stay in ``buckets``
    cont = sorted(s for s, c in pb["cases"].items()
                  if c["timing"] == "contended" or 2 * len(c["contended_pairs"]) > max(1, c["reps"]))
    rec.update(status="contended" if cont else "ok",
               why=(f"most pairs contended in buckets {cont}: the number is recorded but not trustworthy" if cont
                    else ""),
               contended_buckets=cont, cases=pb["cases"], geomean=pb["geomean"], weighted=pb["weighted"],
               weighted_note=pb["weighted_note"])
    return rec


# new: MKPROD
def prepare(run_ws, prod_ws, cache, build_ws):
    """(subprocess of run_leg) link the run-regime UT-lite reference under the production copy's cache key."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("_mkprod_synth_ref", os.path.join(run_ws, "mk_ut", "synth_ref.py"))
    sr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sr)
    os.environ.pop(sr.CACHE_DIR_ENV, None)
    tp = int((_json(os.path.join(run_ws, "meta.json"), {}) or {}).get("tp") or 1)
    run_key, _ = sr.cache_key(run_ws)
    names = [os.path.basename(sr.cache_path(run_ws, r, run_key)) for r in range(tp)]
    src = os.path.join(os.path.abspath(run_ws), sr.CACHE_DIR)
    how = "run_regime_cache"
    if not all(os.path.isfile(os.path.join(src, n)) for n in names):
        _copy_ws(run_ws, build_ws)
        res = sr.build(build_ws, widen=False, cache_to=cache)
        if not res.get("ok"):
            return {"ok": False, "error": f"run-regime reference build failed: {res.get('error') or res}"[:TAIL]}
        bkey, _ = sr.cache_key(build_ws)
        if bkey != run_key:
            return {"ok": False, "error": f"run-regime reference key {bkey[:12]} != the workspace's {run_key[:12]}"}
        src, how = cache, "built_run_regime"
    prod_key, _ = sr.cache_key(prod_ws)
    for r, n in enumerate(names):
        dst = os.path.join(cache, os.path.basename(sr.cache_path(prod_ws, r, prod_key)))
        for a, b in ((n, dst), (n[:-3] + ".json", dst[:-3] + ".json")):
            s = os.path.join(src, a)
            if os.path.isfile(s) and not os.path.lexists(b):
                os.symlink(os.path.realpath(s), b)
    return {"ok": True, "how": how, "run_key": run_key[:20], "prod_key": prod_key[:20], "ranks": tp}


# --------------------------------------------------------------------------------------------------------------
# the record of one verdict
# --------------------------------------------------------------------------------------------------------------

# new: MKPROD
def _verdict_numbers(stage, body, jwork):
    """``(ws, speedup, weighted, l1_log, why_not)`` of the judged deliverable of a direct / optimize body."""
    if stage == "direct":
        if body.get("problems") or body.get("blocked") or body.get("no_verdict") or body.get("judge_error"):
            return None, None, None, None, "the direct verdict does not pass: no comparable speed number"
        l1 = (body.get("checks") or {}).get("l1") or {}
        log = l1.get("log") if isinstance(l1, dict) else None
        return None, body.get("speedup"), body.get("weighted_speedup"), log or os.path.join(jwork, "l1.log"), None
    win = body.get("winner") if isinstance(body.get("winner"), dict) else None
    if body.get("status") != "accepted" or not win or body.get("problems"):
        return None, None, None, None, (f"optimize status {body.get('status')}: no new deliverable (the direct seed "
                                        "stays; its record is in verdict/direct.json prod_timing)")
    ws = win.get("workspace")
    log = os.path.join(os.path.dirname(ws), "gate", "l1.log") if ws else None
    return ws, win.get("speedup"), None, log, None


# new: MKPROD
def stage_record(stage, *, task, ws, body, jwork, gpu_ids, enabled=True):
    """The ``prod_timing`` record of a direct / optimize body. Never raises (an exception is ``status: error``)."""
    try:
        return _stage_record(stage, task=task, ws=ws, body=body, jwork=jwork, gpu_ids=gpu_ids, enabled=enabled)
    except Exception as exc:  # noqa: BLE001 -- report-only: a broken record never touches the verdict
        return _base("error", f"prod_timing: {type(exc).__name__}: {exc}"[:TAIL])


# new: MKPROD
def _stage_record(stage, *, task, ws, body, jwork, gpu_ids, enabled):
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    try:
        run, prod, src, same, leg_env = regimes(task, meta)
    except ValueError as exc:
        return _base("error", str(exc)[:TAIL])
    if prod is None:
        return _base("no_regime", f"no production regime recorded ({src}): the run-regime speedup is the only one",
                     prod_regime=None)
    view = regime_view(run, prod, src, leg_env)
    wws, sp, wsp, l1_log, why_not = _verdict_numbers(stage, body, jwork)
    run_cases = parse_cases(_read(l1_log)) if l1_log else {}
    common = {"prod_regime": view, "speedup_vs_native_run": sp, "weighted_speedup_vs_native_run": wsp,
              "native_run_s": _secs(run_cases, "native_ms"), "candidate_run_s": _secs(run_cases, "candidate_ms")}
    if why_not:
        return _base("not_run", why_not, **common)
    if same:
        return _base("same_as_run_regime", "the production regime equals the run regime (deploy_regime_check "
                     "same_regime): no extra leg; the values are the verdict's own", **common,
                     native_prod_s=common["native_run_s"], candidate_prod_s=common["candidate_run_s"],
                     speedup_vs_native_prod=sp, weighted_speedup_vs_native_prod=wsp,
                     measured={"native": "run regime (= production)", "candidate": "run regime (= production)"})
    if view["flags_differ"] and not view["env_set"] and not view["env_dropped"]:
        return _base("not_run", "the production regime differs in serve flags only: the harness builds the engine / "
                     "graph mode from the frozen meta.regime fields, not from serve_flags, so no leg here can apply "
                     "them (the serving A/B measures it)", **common)
    if not enabled:
        return _base("skipped", f"dry run: the production leg is off (cold_verify dry --prod-timing or {DRY_ENV}=1 "
                     "times it; every verdict times it)", **common)
    leg_ws = wws or ws
    if not leg_ws or not os.path.isdir(leg_ws):
        return _base("error", f"no judged workspace to time ({leg_ws})", **common)
    try:
        r = run_leg(leg_ws, meta, prod, leg_env, run.get("env") or {}, jwork, gpu_ids)
    except Exception as exc:  # noqa: BLE001 -- report-only: the run-regime numbers stay in the record
        r = {"status": "error", "why": f"production leg: {type(exc).__name__}: {exc}"[:TAIL]}
    if view["flags_differ"] and r.get("status") in ("ok", "contended"):
        r["why"] = "; ".join(x for x in (r.get("why"), "production serve flags not applied (env only)") if x)
    out = _base(r.get("status", "error"), r.get("why", ""), **common, gpu_seconds=r.get("gpu_seconds"),
                reference=r.get("reference"), attempts=r.get("attempts"),
                measured={"native": "production regime", "candidate": "production regime",
                          "applied": "production env" + ("; serve flags NOT applied (run regime's engine / graph "
                                                         "mode: the harness never reads serve_flags)"
                                                         if view["flags_differ"] else " (serve flags equal)"),
                          "how": "one unittest.py --benchmark leg: native and candidate interleaved in pairs under "
                                 "the production meta.regime (rank_exec), same cases / buckets / pairs as L1"})
    if r.get("status") in ("ok", "contended"):
        cases = r["cases"]
        out.update(native_prod_s=_secs(cases, "native_ms"), candidate_prod_s=_secs(cases, "candidate_ms"),
                   speedup_vs_native_prod=r["geomean"], weighted_speedup_vs_native_prod=r["weighted"],
                   weighted_note=r.get("weighted_note"), contended_buckets=r.get("contended_buckets"),
                   buckets={s: {k: c[k] for k in ("speedup", "reps", "clean", "contended_pairs")}
                            for s, c in cases.items()},
                   prod_vs_run_native={s: (round(cases[s]["native_ms"] / run_cases[s]["native_ms"], 4)
                                           if run_cases.get(s, {}).get("native_ms") and cases[s].get("native_ms")
                                           else None) for s in cases})
    return out


# new: MKPROD
def carried(acc_stage, acc_path, acc_sha, acc):
    """Final: the accepting verdict's record (no leg), named by that verdict's path / sha."""
    try:
        rec = (acc or {}).get("prod_timing")
        if not isinstance(rec, dict):
            return _base("not_run", f"verdict/{acc_stage}.json has no prod_timing record (judged before MKPROD)",
                         carried_from=acc_path, carried_verdict_sha=acc_sha)
        return dict(rec, carried_from=acc_path, carried_verdict_sha=acc_sha, gpu_seconds=0.0)
    except Exception as exc:  # noqa: BLE001
        return _base("error", f"prod_timing: {type(exc).__name__}: {exc}"[:TAIL])


# new: MKPROD
def summary(rec):
    """One line for reports: ``vs native (production regime) X [status]``."""
    if not isinstance(rec, dict):
        return "vs native (production regime): no record"
    sp, st = rec.get("speedup_vs_native_prod"), rec.get("status")
    w = rec.get("weighted_speedup_vs_native_prod")
    val = (f"{sp:.4g}x" if isinstance(sp, (int, float)) else "n/a") + (
        f" (weighted {w:.4g}x)" if isinstance(w, (int, float)) else "")
    return f"vs native (production regime): {val} [{st}{': ' + rec['why'] if rec.get('why') else ''}]"


# new: MKPROD
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="prod_timing internals (the prepare step of the production leg)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    for k in ("--run-ws", "--prod-ws", "--cache", "--build-ws"):
        p.add_argument(k, required=True)
    a = ap.parse_args(argv)
    try:
        r = prepare(a.run_ws, a.prod_ws, a.cache, a.build_ws)
    except Exception as exc:  # noqa: BLE001
        r = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:TAIL]}
    print(PREP_LINE + json.dumps(r), flush=True)
    return 0 if r.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
