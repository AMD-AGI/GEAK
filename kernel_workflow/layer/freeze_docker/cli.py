"""freeze_docker CLI.

    python3 -m freeze_docker run (--docker | --in-place) --model M --gpus 0+1+2+3 --task T [--run R]
        (--kind K --target mod:Class --index N --layer-indices 4,5,6 --contexts 1024,20480 [--widths 1] ... -- <serve flags>
         | --kf-pack P [--variant V] [--kind K] [--index N] [--drop-flag F] [--serve-flag F[=V]] ...)
        [--env K=V ...] [--prefix P] [--synth-ref-timeout S] [--deterministic] [--patch-lib D] [--agent-cmd CMD]
        [--fault-inject [--fault-timeout S] [--fault-prefix empty|default]] [--dry-run]
    python3 -m freeze_docker classify LOG [LOG ...]          the signatures of a log (JSON)
    python3 -m freeze_docker infer-prefix --model M --index N [--scripts S] [--out J]
    python3 -m freeze_docker report RUN_DIR                  a summary of <run>/freeze_docker_report.json

Run from ``kernel_workflow/layer`` (or use ``scripts/freeze_docker.py``). Docs: ``docs/freeze_docker.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import DEFAULT_IMAGE
from . import fault as FAULT
from . import flags as F
from .config import STEPS, FreezeConfig
from .executor import Docker, InPlace
from .signatures import DEFAULT_TABLE, Table, baseline_noise
from .util import read_json, read_tail, write_json

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE_REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DEFAULT_PASS_ENV = ("MK_POOL_PARALLEL", "HF_HOME", "GEAK_GPU_POOL_WAIT", "MK_KEEP_RANK_LOGS")


DEFAULT_LOCK_DIR = "/tmp/team_gpu_locks"
# mounts that belong to the container itself (never the host's directory under the same name)
PRIVATE_FSTYPES = ("overlay", "aufs", "proc", "sysfs", "devpts", "mqueue", "cgroup", "cgroup2")


def in_container():
    return os.path.exists("/.dockerenv")


def _mountinfo():
    try:
        with open("/proc/self/mountinfo") as fh:
            return fh.read()
    except OSError:
        return ""


def mount_of(path, mountinfo):
    """``(mount point, root, fstype)`` of the mount holding ``path`` (longest mount-point prefix), or None."""
    path = os.path.abspath(path)
    best = None
    for line in (mountinfo or "").splitlines():
        parts = line.split()
        if " - " not in line or len(parts) < 7:
            continue
        root, mnt = parts[3], parts[4]
        fstype = line.split(" - ", 1)[1].split()[0]
        if path == mnt or path.startswith(mnt.rstrip("/") + "/"):
            if best is None or len(mnt) >= len(best[0]):
                best = (mnt, root, fstype)
    return best


def lock_dir_problem(path, explicit, container, mountinfo):
    """Why ``path`` cannot serialize the sibling containers with the jobs of the container the driver runs in, or
    None. Outside a container the host's dir is the containers' (same-name mount). Inside one the default
    ``/tmp/team_gpu_locks`` is this container's private /tmp while the siblings get the host's: the lock dir must be
    given explicitly and live on a mount from the host (not the container's root fs / its own tmpfs)."""
    if not container:
        return None
    if not explicit:
        return (f"the driver runs in a container and no --lock-dir / KERNEL_EXTRACT_LOCK_DIR is given: the default "
                f"{DEFAULT_LOCK_DIR} is this container's private /tmp, the sibling containers would lock the host's "
                "and the two never serialize")
    m = mount_of(path, mountinfo)
    if m is None:
        return None     # no mount table to judge by
    mnt, root, fstype = m
    if mnt == "/" or fstype in PRIVATE_FSTYPES or (fstype == "tmpfs" and root == "/"):
        return (f"--lock-dir {path} is on this container's own {fstype} mount {mnt} (not a directory mounted from "
                "the host under the same name), so the sibling containers lock another directory")
    return None


def _env_pairs(items):
    out = {}
    for it in items:
        if "=" not in it:
            raise SystemExit(f"--env {it!r}: want K=V")
        k, v = it.split("=", 1)
        out[k.strip()] = v
    return out


def run_parser():
    ap = argparse.ArgumentParser(prog="freeze_docker run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    m = ap.add_mutually_exclusive_group(required=True)
    m.add_argument("--docker", action="store_true", help="run every phase in a sibling container of --image")
    m.add_argument("--in-place", action="store_true", help="already in the image: run the phases directly")
    ap.add_argument("--image", default=DEFAULT_IMAGE)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpus", required=True, help="the TP group, e.g. 0+1+2+3 (physical ids)")
    ap.add_argument("--tp", type=int, default=None, help="default: the group size")
    ap.add_argument("--task", required=True, help="<eval_dir>/layers/<task>")
    ap.add_argument("--run", default="", help="driver run dir (default <eval_dir>/freeze_docker/<task name>)")
    g = ap.add_argument_group("direct arguments (freeze_plan + freeze_layer init)")
    g.add_argument("--kind", default="")
    g.add_argument("--target", default="", help="<module>:<LayerClass> (default: freeze_plan's layer_class)")
    g.add_argument("--index", type=int, default=None)
    g.add_argument("--layer-indices", default="")
    g.add_argument("--contexts", default="")
    g.add_argument("--widths", default="")
    g.add_argument("--framework", default="")
    g.add_argument("--tol", type=float, default=None)
    g.add_argument("--steps", type=int, default=None)
    g.add_argument("--init-arg", action="append", default=[], help="extra init argument (repeat; verbatim)")
    g.add_argument("--no-plan", action="store_true", help="skip freeze_plan (init then lacks --framework-info)")
    g.add_argument("--expected-gfx", default="")
    g.add_argument("--image-digest", default="")
    g.add_argument("--framework-src", default="")
    k = ap.add_argument_group("KF pack (freeze_plan from-kf)")
    k.add_argument("--kf-pack", default="")
    k.add_argument("--variant", default="")
    k.add_argument("--kf-arg", action="append", default=[], help="extra from-kf argument (repeat; verbatim)")
    c = ap.add_argument_group("regime (both paths)")
    c.add_argument("--env", action="append", default=[], help="K=V (init: the env; from-kf: an override)")
    c.add_argument("--drop-flag", action="append", default=[], help="remove a serve flag (and its value)")
    c.add_argument("--serve-flag", action="append", default=[], help="'--flag' or '--flag=value': add / replace")
    c.add_argument("--prefix", default="")
    c.add_argument("--synth-ref-timeout", type=int, default=None)
    c.add_argument("--deterministic", action="store_true", help="the harness's known deterministic freeze regime")
    r = ap.add_argument_group("repair")
    r.add_argument("--signatures", default=DEFAULT_TABLE)
    r.add_argument("--max-attempts", type=int, default=12)
    r.add_argument("--max-code-repairs", type=int, default=2, help="per signature")
    r.add_argument("--patch-lib", default=os.environ.get("FREEZE_DOCKER_PATCH_LIB", os.path.join(HERE, "patch_lib")))
    r.add_argument("--agent-cmd", default=os.environ.get("FREEZE_DOCKER_AGENT_CMD", ""),
                   help="code-repair agent hook, prompt on stdin, cwd = overlay (e.g. 'claude -p'); default off")
    r.add_argument("--agent-timeout", type=float, default=3600)
    r.add_argument("--no-code-repair", action="store_true")
    r.add_argument("--overlay-mode", choices=("copy", "worktree"), default="copy")
    r.add_argument("--source-repo", default=SOURCE_REPO, help="the GEAK checkout (never modified)")
    r.add_argument("--fault-inject", action="store_true", help="start from the GUIDE B5 faults (see fault.py)")
    r.add_argument("--fault-timeout", type=int, default=30)
    r.add_argument("--fault-prefix", choices=FAULT.PREFIX_MODES, default="empty",
                   help="the prefix fault: empty (default, GUIDE B5: no --prefix) or default (model.layers.<index> "
                        "explicitly, for a harness whose A2 inference would fix an empty one by itself)")
    e = ap.add_argument_group("execution")
    e.add_argument("--prune-cache", default=os.environ.get("MK_PRUNE_CACHE", ""))
    e.add_argument("--lock-dir", default="",
                   help=f"GPU lock dir (default $KERNEL_EXTRACT_LOCK_DIR or {DEFAULT_LOCK_DIR}); --docker from inside a "
                        "container needs one the host sees under the same path")
    e.add_argument("--mount", action="append", default=[], help="extra path to mount (docker; repeat)")
    e.add_argument("--pass-env", action="append", default=list(DEFAULT_PASS_ENV),
                   help="forward this variable when set (repeat)")
    e.add_argument("--docker-bin", default="docker")
    e.add_argument("--docker-arg", action="append", default=[], help="extra docker run argument (repeat)")
    e.add_argument("--poll", type=float, default=30.0)
    e.add_argument("--timeout-hours", type=float, default=12.0)
    e.add_argument("--phase-timeout-hours", type=float, default=None)
    e.add_argument("--from", dest="from_step", choices=STEPS, default=None, help="first attempt: run --from STEP")
    e.add_argument("--resume", action="store_true", help="first attempt: keep the steps already ok")
    e.add_argument("--force", action="store_true",
                   help="run on a task that is installed (GUIDE rule 6) or already frozen without --resume / --from")
    e.add_argument("--dry-run", action="store_true", help="print the planned commands, start nothing")
    return ap


def build_config(a, flags):
    src = "kf" if a.kf_pack else "init"
    if src == "init" and a.kf_arg:
        raise SystemExit("--kf-arg needs --kf-pack")
    if src == "kf" and (flags or a.init_arg or a.layer_indices or a.target):
        raise SystemExit("--kf-pack takes the regime from the pack: no serve flags after --, --init-arg, "
                         "--layer-indices or --target (use --drop-flag / --serve-flag / --env)")
    cfg = FreezeConfig(source=src, model=os.path.abspath(a.model), gpus=a.gpus, tp=a.tp, task=os.path.abspath(a.task),
                       kind=a.kind, target=a.target, index=a.index, layer_indices=a.layer_indices,
                       contexts=a.contexts, widths=a.widths, framework=a.framework, tol=a.tol, steps=a.steps,
                       init_args=list(a.init_arg), kf_pack=os.path.abspath(a.kf_pack) if a.kf_pack else "",
                       variant=a.variant, kf_args=list(a.kf_arg), serve_flags=list(flags), env=_env_pairs(a.env),
                       prefix=a.prefix, synth_ref_timeout=a.synth_ref_timeout, deterministic=a.deterministic,
                       plan=not a.no_plan, expected_gfx=a.expected_gfx, image_digest=a.image_digest,
                       framework_src=a.framework_src)
    if len(cfg.group) < 1:
        raise SystemExit(f"--gpus {a.gpus!r}: want e.g. 0+1+2+3")
    if cfg.tp and cfg.tp != len(cfg.group):
        raise SystemExit(f"--tp {cfg.tp} but --gpus {a.gpus} has {len(cfg.group)} GPUs (one TP group)")
    for d in a.drop_flag:
        cfg.drop_serve_flag(d)
    for s in a.serve_flag:
        cfg.set_serve_flag(*F.parse_flag_spec(s))
    return cfg


def executor_factory(a, cfg, run_dir):
    def make(geak_root):
        if a.in_place:
            return InPlace(dry_run=a.dry_run)
        mounts = [geak_root, cfg.model, cfg.eval_dir, cfg.task, run_dir, a.lock_dir] + list(a.mount)
        if a.prune_cache:
            mounts.append(a.prune_cache)
        if cfg.kf_pack:
            mounts.append(cfg.kf_pack)
        if a.framework_src:
            mounts.append(a.framework_src)
        return Docker(a.image, mounts, ro=[cfg.model], docker_bin=a.docker_bin, extra_args=a.docker_arg,
                      dry_run=a.dry_run)
    return make


def cmd_run(argv):
    flags = []
    if "--" in argv:
        i = argv.index("--")
        argv, flags = argv[:i], argv[i + 1:]
    a = run_parser().parse_args(argv)
    from .driver import Driver
    explicit = bool(a.lock_dir or os.environ.get("KERNEL_EXTRACT_LOCK_DIR"))
    a.lock_dir = os.path.abspath(a.lock_dir or os.environ.get("KERNEL_EXTRACT_LOCK_DIR") or DEFAULT_LOCK_DIR)
    if a.docker:
        why = lock_dir_problem(a.lock_dir, explicit, in_container(), _mountinfo())
        if why:
            print(f"FREEZE_DOCKER_REFUSED: {why}. Pass --lock-dir (or export KERNEL_EXTRACT_LOCK_DIR) on a host-mounted "
                  "path, e.g. under the task root, and use the same dir for the in-place jobs of this container")
            return 2
    cfg = build_config(a, flags)
    run_dir = os.path.abspath(a.run or os.path.join(cfg.eval_dir, "freeze_docker", os.path.basename(cfg.task)))
    fault = FAULT.apply(cfg, a.fault_timeout, a.fault_prefix) if a.fault_inject else None
    table = Table(a.signatures)
    patch_lib = a.patch_lib if a.patch_lib and os.path.isdir(a.patch_lib) else ""
    drv = Driver(cfg, run_dir=run_dir, source_repo=a.source_repo, table=table,
                 executor_factory=executor_factory(a, cfg, run_dir), mode="in-place" if a.in_place else "docker",
                 image=a.image, patch_lib=patch_lib, agent_cmd=a.agent_cmd, agent_timeout_s=a.agent_timeout,
                 overlay_mode=a.overlay_mode, max_attempts=a.max_attempts, max_code_repairs=a.max_code_repairs,
                 code_repair=not a.no_code_repair, poll_s=a.poll, timeout_s=a.timeout_hours * 3600,
                 phase_timeout_s=a.phase_timeout_hours * 3600 if a.phase_timeout_hours else None,
                 prune_cache=a.prune_cache, lock_dir=a.lock_dir, pass_env=a.pass_env, from_step=a.from_step,
                 resume=a.resume, fault_inject=fault, force=a.force)
    if a.dry_run:
        plan = drv.plan_commands()
        if fault:
            plan["fault_inject"] = fault
        print(json.dumps(plan, indent=2))
        return 0 if "error" not in plan else 2
    return drv.run()


def cmd_classify(argv):
    ap = argparse.ArgumentParser(prog="freeze_docker classify")
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--signatures", default=DEFAULT_TABLE)
    a = ap.parse_args(argv)
    table = Table(a.signatures)
    text = "\n".join(read_tail(p, 1 << 20) for p in a.logs)
    sig, exc = table.primary(text)
    print(json.dumps({"primary": sig.as_dict(), "matches": [s.id for s, _ in table.classify(text)],
                      "baseline_noise": baseline_noise(text), "evidence": exc}, indent=2))
    return 0


def cmd_infer_prefix(argv):
    ap = argparse.ArgumentParser(prog="freeze_docker infer-prefix")
    ap.add_argument("--model", required=True)
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--scripts", default="", help="harness scripts dir (its inference first, when it has one)")
    ap.add_argument("--target", default="")
    ap.add_argument("--no-vllm", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    from . import prefix
    res = prefix.infer(a.model, a.index, scripts_dir=a.scripts or None, use_vllm=not a.no_vllm, target=a.target)
    if a.out:
        write_json(a.out, res)
    print("FREEZE_DOCKER_PREFIX: " + json.dumps(res))
    return 0 if res.get("prefix") else 1


def cmd_report(argv):
    ap = argparse.ArgumentParser(prog="freeze_docker report")
    ap.add_argument("run_dir")
    a = ap.parse_args(argv)
    rep = read_json(os.path.join(a.run_dir, "freeze_docker_report.json"), None)
    if not rep:
        raise SystemExit(f"no freeze_docker_report.json in {a.run_dir}")
    for att in rep.get("attempts") or []:
        r = att.get("repair") or {}
        print(f"#{att['n']}: {att.get('outcome', 'ok' if att.get('ok') else '?')} "
              f"{att.get('failed_phase') or ''}/{att.get('failed_step') or ''} sig={att.get('signature')} "
              f"noise={att.get('baseline_noise')} repair={r.get('level')}:{r.get('detail', '')}")
    print("final:", json.dumps(rep.get("final")))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmds = {"run": cmd_run, "classify": cmd_classify, "infer-prefix": cmd_infer_prefix, "report": cmd_report}
    if argv[:1] and argv[0] in cmds:
        return cmds[argv[0]](argv[1:])
    if argv[:1] in (["-h"], ["--help"]):
        print(__doc__)
        return 0
    return cmd_run(argv)


if __name__ == "__main__":
    sys.exit(main())
