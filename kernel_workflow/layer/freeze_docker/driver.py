"""The attempt loop: run the freeze phases, classify a failure, repair, resume; write the report.

One attempt = the phases ``[plan] -> spec (init | from-kf) -> run (freeze_layer run [--from STEP]) -> verify``
(``plan`` once, on the direct-arguments path; a retry may run fewer). Each phase runs detached in its own process
group (``executor``); the driver polls it (and ``freeze_status.json`` for progress) under the overall deadline.
"""

from __future__ import annotations

import glob
import json
import os
import re
import signal
import time

from . import DEFAULT_IMAGE, SCHEMA_REPORT
from .config import STEPS, HarnessCaps, Unsupported
from .executor import Phase, wait
from .overlay import AGENT_PROMPT, Overlay, PatchLibrary, PatchRecorder, run_agent
from .repair import Planner, Repair
from .signatures import baseline_noise, tail_lines
from .util import now_iso, read_json, read_tail, write_json


class Interrupted(Exception):
    pass


class Driver:
    def __init__(self, cfg, *, run_dir, source_repo, table, executor_factory, mode="in-place", image=DEFAULT_IMAGE,
                 patch_lib="", agent_cmd="", agent_timeout_s=3600, overlay_mode="copy", max_attempts=12,
                 max_code_repairs=2, code_repair=True, poll_s=30.0, timeout_s=12 * 3600, phase_timeout_s=None,
                 prune_cache="", lock_dir="", pass_env=(), from_step=None, resume=False, fault_inject=None,
                 log=print):
        cfg.pin_deploy_regime()      # init: the starting regime is the deployment one; repairs change the freeze one
        self.cfg = cfg
        self.run_dir = os.path.abspath(run_dir)
        self.source_repo = os.path.abspath(source_repo)
        self.table = table
        self.executor_factory = executor_factory
        self.mode = mode
        self.image = image
        self.patch_lib = PatchLibrary(patch_lib)
        self.agent_cmd = agent_cmd or ""
        self.agent_timeout_s = agent_timeout_s
        self.overlay = Overlay(self.run_dir, self.source_repo, overlay_mode)
        self.recorder = PatchRecorder(self.run_dir)
        self.max_attempts = max_attempts
        self.code_repair_on = bool(code_repair and (self.patch_lib.entries() or self.agent_cmd))
        self.planner = Planner(table, max_code_repairs=max_code_repairs, code_repair_available=self.code_repair_on)
        self.poll_s = poll_s
        self.timeout_s = timeout_s
        self.phase_timeout_s = phase_timeout_s
        self.prune_cache = prune_cache
        self.lock_dir = lock_dir
        self.pass_env = list(pass_env)
        self.from_step = from_step
        self.resume = resume
        self.fault_inject = fault_inject
        self.log = log
        self.plan_done = False
        self.applied_lib = set()
        self.deadline = None
        self._live = None
        self.report_path = os.path.join(self.run_dir, "freeze_docker_report.json")
        self.report = {"schema": SCHEMA_REPORT, "created": now_iso(), "run_dir": self.run_dir, "mode": mode,
                       "image": image if mode == "docker" else None, "source_repo": self.source_repo,
                       "task": os.path.abspath(cfg.task), "inputs": cfg.to_dict(), "fault_inject": fault_inject,
                       "limits": {"max_attempts": max_attempts, "max_code_repairs": max_code_repairs,
                                  "timeout_s": timeout_s, "per_signature": {s.id: s.max_attempts
                                                                            for s in table.signatures}},
                       "code_repair": {"on": self.code_repair_on, "patch_lib": self.patch_lib.path,
                                       "agent_cmd": bool(self.agent_cmd), "overlay_mode": overlay_mode},
                       "attempts": [], "patches": [], "final": None}

    # -- paths --------------------------------------------------------------------------------------

    @property
    def geak_root(self):
        return self.overlay.path if self.overlay.exists() else self.source_repo

    @property
    def layer_dir(self):
        return os.path.join(self.geak_root, "kernel_workflow", "layer")

    @property
    def scripts(self):
        return os.path.join(self.layer_dir, "scripts")

    @property
    def gpu_lock(self):
        return os.path.join(self.geak_root, "kernel_workflow", "scripts", "gpu_lock.sh")

    @property
    def task(self):
        return os.path.abspath(self.cfg.task)

    def caps(self):
        return HarnessCaps(self.scripts)

    def phase_env(self, cfg):
        env = {"MK_TP_GROUPS": cfg.gpus, "GPU_POOL": cfg.leader, "GPU_LOCK": self.gpu_lock,
               "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1")}
        if self.lock_dir:
            env["KERNEL_EXTRACT_LOCK_DIR"] = self.lock_dir
        if self.prune_cache:
            env["MK_PRUNE_CACHE"] = self.prune_cache
        if cfg.synth_ref_timeout:
            env["MK_SYNTH_REF_TIMEOUT"] = str(int(cfg.synth_ref_timeout))
        for name in self.pass_env:
            if name in os.environ and name not in env:
                env[name] = os.environ[name]
        return env

    # -- phases -------------------------------------------------------------------------------------

    def phase_names(self, cfg, wanted=None):
        return list(wanted or ((["plan"] if cfg.source == "init" and cfg.plan and not self.plan_done else [])
                               + ["spec", "run", "verify"]))

    def build_phase(self, cfg, adir, name, from_step=None):
        """One phase of the attempt; raises Unsupported when the harness cannot express ``cfg``."""
        env = self.phase_env(cfg)
        if name == "plan":
            return Phase("plan", cfg.plan_argv(self.scripts, self.gpu_lock), cfg.eval_dir, env, adir)
        if name == "spec":
            return Phase("spec", cfg.spec_argv(self.scripts, self.gpu_lock, self.caps()), cfg.eval_dir, env, adir)
        if name == "run":
            return Phase("run", cfg.run_argv(self.scripts, from_step), self.task, env, adir)
        if name == "verify":
            return Phase("verify", cfg.verify_argv(self.scripts, self.gpu_lock), self.task, env, adir)
        raise ValueError(name)

    def plan_commands(self):
        """Dry run: the first attempt's phases and how each would be launched (nothing is started)."""
        ex = self.executor_factory(self.geak_root)
        adir = os.path.join(self.run_dir, "attempts", "0001")
        cfg = self.cfg
        out = {"mode": self.mode, "run_dir": self.run_dir, "geak_root": self.geak_root, "caps": self.caps().as_dict(),
               "config": cfg.snapshot(), "phases": []}
        names = self.phase_names(cfg)
        if "plan" in names and not cfg.target:
            cfg = cfg.copy()
            cfg.target = "<plan_draft.json layer_class>"
        for name in names:
            try:
                ph = self.build_phase(cfg, adir, name, self.initial_from())
            except Unsupported as exc:
                out["error"] = f"FREEZE_DOCKER_UNSUPPORTED: {exc}"
                return out
            out["phases"].append({"name": ph.name, "cwd": ph.cwd, "argv": ph.argv, "env": ph.env,
                                  "launch": ex.launch_argv(ph, self.tag(1, ph.name)), "script": ph.script_text()})
            if ph.name == "plan":
                out["phases"][-1]["note"] = ("the spec phase then gets --framework-info / --gfx (and --target when "
                                             "not given) from <eval_dir>/plan_draft.json")
        return out

    def tag(self, n, phase):
        """The phase's unique tag (docker: the container name suffix): run dir name, pid, attempt, phase."""
        base = re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.basename(self.run_dir))[:60]
        return f"{base}_{os.getpid()}_a{n:04d}_{phase}"

    def initial_from(self):
        if self.from_step:
            return self.from_step
        if self.resume:
            return None
        st = read_json(os.path.join(self.task, "freeze_status.json"), None)
        return "scaffold" if st else None

    def run_phase(self, ex, ph, tag, att):
        rec = {"name": ph.name, "argv": ph.argv, "cwd": ph.cwd, "log": ph.log, "started": now_iso()}
        att["phases"].append(rec)
        os.makedirs(ph.cwd, exist_ok=True)
        t0 = time.monotonic()
        proc, info = ex.start(ph, tag)
        rec.update(pid=info["pid"], pgid=info["pgid"], container=info["container"], launch=info["argv"])
        self._note_process(att["n"], ph.name, info)
        self._live = (ex, proc, info)
        self.log(f"[freeze_docker] attempt {att['n']}: {ph.name} started (pgid {info['pgid']}"
                 + (f", container {info['container']}" if info["container"] else "") + f") log {ph.log}")
        deadline = self.deadline
        if self.phase_timeout_s:
            deadline = min(deadline, time.monotonic() + self.phase_timeout_s) if deadline else \
                time.monotonic() + self.phase_timeout_s
        seen = {}

        def tick():
            if ph.name != "run":
                return
            st = read_json(os.path.join(self.task, "freeze_status.json"), {}) or {}
            for step in STEPS:
                v = st.get(step)
                if v and seen.get(step) != (v.get("ok"), v.get("at")):
                    seen[step] = (v.get("ok"), v.get("at"))
                    self.log(f"[freeze_docker] attempt {att['n']}: step {step} {'ok' if v.get('ok') else 'FAIL'} "
                             f"({v.get('seconds')} s)")

        done = wait(proc, deadline, self.poll_s, tick)
        tick()
        if not done:
            ex.kill(proc, info)
            rec.update(rc=None, timed_out=True)
        else:
            rec.update(rc=proc.returncode, timed_out=False)
        self._live = None
        rec["seconds"] = round(time.monotonic() - t0, 1)
        rec["ended"] = now_iso()
        self._note_process(att["n"], ph.name, dict(info, rc=rec["rc"], ended=rec["ended"]))
        rec["ok"] = (not rec["timed_out"]) and self.phase_ok(ph, rec["rc"])
        return rec

    def phase_ok(self, ph, rc):
        text = read_tail(ph.log, 64 << 10)
        if ph.name == "plan":
            return rc == 0 and os.path.exists(os.path.join(self.cfg.eval_dir, "plan_draft.json"))
        if ph.name == "spec":
            return rc == 0 and os.path.exists(os.path.join(self.task, "freeze_spec.json"))
        if ph.name == "run":
            return rc == 0 and "FREEZE_LAYER: DONE" in text
        if ph.name == "verify":
            return "FREEZE_VERIFY: PASS" in text
        return rc == 0

    def _note_process(self, n, phase, info):
        path = os.path.join(self.run_dir, "processes.json")
        data = read_json(path, []) or []
        key = (n, phase, info.get("pgid"))
        data = [d for d in data if (d.get("attempt"), d.get("phase"), d.get("pgid")) != key]
        data.append({"attempt": n, "phase": phase, "pid": info.get("pid"), "pgid": info.get("pgid"),
                     "container": info.get("container"), "rc": info.get("rc"), "ended": info.get("ended")})
        write_json(path, data)

    def after_plan(self, cfg):
        """Fill the init arguments freeze_plan found (framework identity, gfx, the layer class)."""
        draft = read_json(os.path.join(cfg.eval_dir, "plan_draft.json"), {}) or {}
        if draft.get("framework") and not cfg.framework_info:
            cfg.framework_info = json.dumps(draft["framework"], sort_keys=True)
        if (draft.get("device") or {}).get("gfx") and not cfg.gfx:
            cfg.gfx = draft["device"]["gfx"]
        if not cfg.target and draft.get("layer_class"):
            cfg.target = draft["layer_class"]
        self.plan_done = True
        return draft

    # -- one attempt --------------------------------------------------------------------------------

    def run_attempt(self, n, cfg, wanted, from_step):
        adir = os.path.join(self.run_dir, "attempts", f"{n:04d}")
        os.makedirs(adir, exist_ok=True)
        att = {"n": n, "started": now_iso(), "t0": time.time(), "mode": self.mode, "geak_root": self.geak_root,
               "from_step": from_step, "phases": [], "config": None, "ok": False}
        self.report["attempts"].append(att)
        att["_mtimes"] = self._mtimes(cfg)
        ex = self.executor_factory(self.geak_root)
        for name in self.phase_names(cfg, wanted):
            try:
                ph = self.build_phase(cfg, adir, name, from_step)
            except Unsupported as exc:
                att.update(failed_phase=name, unsupported=f"FREEZE_DOCKER_UNSUPPORTED: {exc}")
                break
            rec = self.run_phase(ex, ph, self.tag(n, ph.name), att)
            if ph.name == "plan" and rec["ok"]:
                self.after_plan(cfg)     # the spec phase needs plan's answers
            if not rec["ok"]:
                att["failed_phase"] = ph.name
                att["timed_out"] = rec["timed_out"]
                break
        else:
            att["ok"] = True
        self.collect(att, cfg)
        return att

    def collect(self, att, cfg):
        spec = read_json(os.path.join(self.task, "freeze_spec.json"), None)
        att["config"] = cfg.snapshot(spec)
        st = read_json(os.path.join(self.task, "freeze_status.json"), {}) or {}
        att["freeze_status"] = {k: bool((st.get(k) or {}).get("ok")) for k in STEPS if k in st}
        failed = next((k for k in STEPS if k in st and not st[k].get("ok")), None)
        if att.get("failed_phase") == "run":
            att["failed_step"] = failed
        ret = read_json(os.path.join(self.task, "run", "RETURN.json"), {}) or {}
        att["frozen"] = ret.get("status") == "frozen"
        vlog = next((p["log"] for p in att["phases"] if p["name"] == "verify"), None)
        vline = None
        if vlog:
            for line in read_tail(vlog, 64 << 10).splitlines():
                if line.startswith("FREEZE_VERIFY:"):
                    vline = line
        att["freeze_verify"] = ("PASS" if vline and vline.startswith("FREEZE_VERIFY: PASS") else
                                "FAIL" if vline else None)
        att["verify_line"] = vline
        att["baseline_noise"] = self.noise(att, cfg, spec)

    def _step_out_files(self, cfg):
        spec = read_json(os.path.join(self.task, "freeze_spec.json"), {}) or {}
        kind = spec.get("kind") or cfg.kind
        return sorted(glob.glob(os.path.join(cfg.eval_dir, f"*_{kind}.out"))) if kind else []

    def _mtimes(self, cfg):
        out = {}
        for p in self._step_out_files(cfg):
            try:
                out[p] = os.path.getmtime(p)
            except OSError:
                pass
        return out

    def step_outputs(self, att, cfg, step=None):
        """``[(path, text)]`` of the freeze step outputs ``<eval_dir>/<step>_<kind>.out`` (re)written in this
        attempt (mtime changed since its start); only ``step``'s when given and present."""
        before = att.get("_mtimes") or {}
        changed = [p for p, m in self._mtimes(cfg).items() if before.get(p) != m]
        if step:
            own = [p for p in changed if os.path.basename(p).startswith(f"{step}_")]
            changed = own or changed
        return [(p, read_tail(p, 128 << 10)) for p in changed]

    def noise(self, att, cfg, spec):
        texts = [t for _, t in self.step_outputs(att, cfg)] + [read_tail(p["log"], 128 << 10) for p in att["phases"]]
        val = None
        for t in texts:
            v = baseline_noise(t)
            if v is not None:
                val = v
        if val is None and (att.get("freeze_status") or {}).get("smoke"):
            meta = read_json(os.path.join(self.task, "meta.json"), {}) or {}
            v = ((meta.get("numerics") or {}).get("baseline_noise") or {}).get("max_rel_err")
            val = float(v) if isinstance(v, (int, float)) else None
        return val

    def evidence(self, att, cfg):
        """The text a failure is classified on."""
        if att.get("unsupported"):
            return att["unsupported"]
        parts = []
        failed = att.get("failed_phase")
        for p in att["phases"]:
            if p["name"] == failed:
                parts.append(f"=== phase {p['name']} log {p['log']} ===\n" + read_tail(p["log"], 200 << 10))
        if failed == "run":
            st = read_json(os.path.join(self.task, "freeze_status.json"), {}) or {}
            for k in STEPS:
                if k in st and not st[k].get("ok"):
                    parts.append(f"=== freeze_status {k} ===\n{st[k].get('detail')}")
            for path, text in self.step_outputs(att, cfg, att.get("failed_step")):
                parts.append(f"=== {path} ===\n{text}")
        if att.get("timed_out"):
            parts.append("=== freeze_docker ===\nFREEZE_DOCKER_TIMEOUT: the overall / phase deadline passed")
        return "\n".join(parts)

    # -- code-level repair --------------------------------------------------------------------------

    def code_repair(self, sig, excerpt_text, text, att):
        cands = [c for c in self.patch_lib.candidates(sig.id, text) if c["file"] not in self.applied_lib]
        if not cands and not self.agent_cmd:
            return None
        info = self.overlay.create()
        self.report["overlay"] = info
        for cand in cands:
            ok, msg = self.overlay.apply(cand["file"])
            self.applied_lib.add(cand["file"])
            if not ok:
                att.setdefault("code_repair_notes", []).append(f"{cand['file']}: does not apply: {msg}")
                continue
            entry = self._record_patch(sig, excerpt_text, f"patch_lib:{os.path.basename(cand['file'])}", att, info)
            if entry:
                return entry
        if self.agent_cmd:
            adir = os.path.join(self.run_dir, "agent")
            os.makedirs(adir, exist_ok=True)
            prompt = AGENT_PROMPT.format(
                sig=sig.id, owner=sig.owner, description=sig.description, phase=att.get("failed_phase"),
                step=att.get("failed_step"), overlay=self.overlay.path, task=self.task,
                logs=", ".join(p["log"] for p in att["phases"]), attempt=att["n"],
                history=json.dumps([{"n": a["n"], "signature": a.get("signature"),
                                     "repair": (a.get("repair") or {}).get("detail")}
                                    for a in self.report["attempts"][:-1]]),
                evidence=excerpt_text)
            res = run_agent(self.agent_cmd, prompt, self.overlay.path,
                            os.path.join(adir, f"{att['n']:04d}-{sig.id}.log"), self.agent_timeout_s,
                            {"FREEZE_DOCKER_SIGNATURE": sig.id, "FREEZE_DOCKER_TASK": self.task})
            att["agent"] = res
            entry = self._record_patch(sig, excerpt_text, "agent", att, info)
            if entry:
                return entry
            self.overlay.discard()
        return None

    def _record_patch(self, sig, excerpt_text, source, att, info):
        diff, files = self.overlay.staged_diff()
        if not diff.strip():
            return None
        entry = self.recorder.record(sig.id, excerpt_text, diff, files, source, att["n"], info)
        self.overlay.commit(f"freeze_docker {entry['file']} ({source})")
        self.report["patches"] = self.recorder.load()["patches"]
        self.log(f"[freeze_docker] code repair: {entry['file']} ({source}) changed {files}")
        return entry

    def verify_patches(self, att, sig_id=None, final_ok=False):
        """Settle the pending patches with this attempt's outcome."""
        for e in self.recorder.pending():
            if e["attempt"] >= att["n"]:
                continue
            if final_ok:
                self.recorder.verify(e["id"], "passed", f"attempt {att['n']}: frozen, FREEZE_VERIFY PASS", att["n"])
            elif sig_id == e["signature"]:
                self.recorder.verify(e["id"], "failed", f"attempt {att['n']} failed with the same signature "
                                     f"{sig_id} ({att.get('failed_phase')}/{att.get('failed_step')})", att["n"])
            else:
                self.recorder.verify(e["id"], "passed", f"attempt {att['n']}: {e['signature']} gone (now "
                                     f"{sig_id} at {att.get('failed_phase')}/{att.get('failed_step')})", att["n"])
        self.report["patches"] = self.recorder.load()["patches"]

    # -- loop ---------------------------------------------------------------------------------------

    def write_report(self):
        rep = dict(self.report)
        rep["attempts"] = [{k: v for k, v in a.items() if k not in ("t0", "_mtimes")} for a in self.report["attempts"]]
        rep["updated"] = now_iso()
        write_json(self.report_path, rep)

    def finish(self, status, reason, att=None):
        last = self.report["attempts"][-1] if self.report["attempts"] else {}
        self.report["final"] = {"status": status, "reason": reason, "frozen": bool(last.get("frozen")),
                                "freeze_verify": last.get("freeze_verify"), "verify_line": last.get("verify_line"),
                                "attempts": len(self.report["attempts"]),
                                "baseline_noise": [a.get("baseline_noise") for a in self.report["attempts"]],
                                "patches": [e["file"] for e in self.report["patches"]],
                                "harness_patches": self.recorder.dir if self.report["patches"] else None,
                                "ended": now_iso()}
        self.write_report()
        self.log(f"FREEZE_DOCKER: {status.upper()} {reason} report={self.report_path}")
        return 0 if status == "frozen_verified" else 1

    def run(self):
        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(self.task, exist_ok=True)
        t0 = time.monotonic()
        self.deadline = t0 + self.timeout_s if self.timeout_s else None
        old = signal.getsignal(signal.SIGTERM)

        def on_term(signum, frame):
            raise Interrupted(f"signal {signum}")

        signal.signal(signal.SIGTERM, on_term)
        try:
            return self._loop()
        except (Interrupted, KeyboardInterrupt) as exc:
            if self._live:
                ex, proc, info = self._live
                ex.kill(proc, info)
            return self.finish("interrupted", str(exc) or "interrupted")
        finally:
            signal.signal(signal.SIGTERM, old)

    def _loop(self):
        cfg = self.cfg
        wanted, from_step = None, self.initial_from()
        for n in range(1, self.max_attempts + 1):
            if self.deadline and time.monotonic() >= self.deadline:
                return self.finish("timeout", f"overall timeout {self.timeout_s}s before attempt {n}")
            att = self.run_attempt(n, cfg, wanted, from_step)
            self.cfg = cfg
            if att["ok"] and att.get("frozen") and att.get("freeze_verify") == "PASS":
                att["outcome"] = "frozen_verified"
                self.verify_patches(att, final_ok=True)
                return self.finish("frozen_verified", f"attempt {n}: frozen, FREEZE_VERIFY PASS")
            text = self.evidence(att, cfg)
            sig, excerpt_text = self.table.primary(text)
            att["signatures"] = [s.id for s, _ in self.table.classify(text)] or [sig.id]
            att["signature"] = sig.id
            att["owner"] = sig.owner
            att["evidence"] = excerpt_text
            att["outcome"] = "timeout" if att.get("timed_out") else "failed"
            self.verify_patches(att, sig.id)
            self.log(f"[freeze_docker] attempt {n}: {att.get('failed_phase')}/{att.get('failed_step')} failed: "
                     f"{sig.id} ({sig.owner}); BASELINE_NOISE {att.get('baseline_noise')}")
            if att.get("timed_out") and self.deadline and time.monotonic() >= self.deadline:
                att["repair"] = {"level": "none", "action": "give_up", "reason": "overall timeout"}
                return self.finish("timeout", f"overall timeout {self.timeout_s}s in attempt {n} "
                                              f"({att.get('failed_phase')})")
            ctx = {"failed_phase": att.get("failed_phase"), "failed_step": att.get("failed_step"),
                   "spec": read_json(os.path.join(self.task, "freeze_spec.json"), None),
                   "noise": att.get("baseline_noise"), "is_moe": cfg.is_moe(), "caps": self.caps(),
                   "tol": (read_json(os.path.join(self.task, "freeze_spec.json"), {}) or {}).get("tol") or cfg.tol}
            repair = self.planner.decide(sig, text, cfg, ctx)
            if repair.level == "prefix":
                repair = self.infer_prefix(att, cfg, sig, ctx)
            if repair.level == "code":
                entry = self.code_repair(sig, excerpt_text, text, att)
                if entry is None:
                    repair = Repair("none", "give_up", sig.id, repair.detail,
                                    reason="code repair produced no patch (no applicable library patch"
                                           + (", the agent changed nothing" if self.agent_cmd else ", no --agent-cmd")
                                           + ")", escalated=repair.escalated)
                else:
                    repair.detail = f"{repair.detail}; patch {entry['file']} ({entry['source']})"
                    repair.config = cfg.copy()
            att["repair"] = repair.as_dict()
            self.planner.note(repair)
            self.write_report()
            if repair.level == "none":
                return self.finish("failed", f"attempt {n}: {sig.id}: {repair.reason or repair.detail}")
            self.log(f"[freeze_docker] repair ({repair.level}): {repair.detail}")
            if repair.backoff_s:
                time.sleep(min(repair.backoff_s, max(0, self.deadline - time.monotonic()) if self.deadline
                               else repair.backoff_s))
            cfg = repair.config or cfg
            wanted = repair.phases
            from_step = repair.from_step
        return self.finish("failed", f"attempt cap {self.max_attempts} reached")

    def infer_prefix(self, att, cfg, sig, ctx):
        adir = os.path.join(self.run_dir, "attempts", f"{att['n']:04d}")
        out_json = os.path.join(adir, "prefix.json")
        try:
            argv = cfg.infer_prefix_argv(self.layer_dir, out_json, cfg.layer_index(ctx.get("spec")))
        except Unsupported as exc:
            inferred = {"prefix": None, "error": str(exc)}
            att["prefix_inference"] = dict(inferred, rc=None)
            return self.planner.prefix_result(sig, cfg, inferred, ctx.get("spec"))
        ph = Phase("infer_prefix", argv, self.layer_dir, self.phase_env(cfg), adir)
        ex = self.executor_factory(self.geak_root)
        rec = self.run_phase(ex, ph, self.tag(att["n"], "prefix"), att)
        inferred = read_json(out_json, None) or {"prefix": None,
                                                 "error": "no result: " + tail_lines(read_tail(ph.log), 10)}
        att["prefix_inference"] = dict(inferred, rc=rec.get("rc"))
        return self.planner.prefix_result(sig, cfg, inferred, ctx.get("spec"))
