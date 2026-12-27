#!/usr/bin/env bash
# Copyright (c) [2026] Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Atomically publish a deep-mode continuation checkpoint (workspace snapshot + STATE.json)
# in a single Python process that owns the OS flock from acquisition through final symlink
# swap and marker cleanup (no Bash parent or separate swap child left behind).
#
# Usage:
#   publish_state.sh --state-dir <dir> --canonical <dir> --workflow-dir <dir> \
#                    --generation <positive-int> [--expected-gen <non-neg-int>] \
#                    [--eval-dir <dir>] [--state-json-file <path>]
#   publish_state.sh --reconcile --state-dir <dir>
#   (If --state-json-file is omitted, STATE.json payload is read from stdin.)
set -euo pipefail
IFS= read -r -d '' PY_CODE <<'PY' || true
import fcntl
import json
import math
import os
import re
import subprocess
import sys
import time

USAGE = (
    "Usage:\n"
    "  publish_state.sh --state-dir <dir> --canonical <dir> --workflow-dir <dir> \\\n"
    "                   --generation <positive-int> [--expected-gen <non-neg-int>] \\\n"
    "                   [--eval-dir <dir>] [--state-json-file <path>]\n"
    "  publish_state.sh --reconcile --state-dir <dir>\n"
)


def fail(msg, code=1):
    sys.stderr.write(f"publish_state: {msg}\n")
    raise SystemExit(code)


def validate_payload_obj(data, expected_gen, ctx="STATE.json"):
    if not isinstance(data, dict):
        fail(f"{ctx} payload must be a JSON object")
    cum = data.get("cumulative")
    if isinstance(cum, bool) or not isinstance(cum, (int, float)) or not math.isfinite(cum) or cum <= 0:
        fail(f"invalid cumulative speedup in {ctx}: {cum!r}")
    sg = data.get("state_generation")
    if isinstance(sg, bool) or not isinstance(sg, int) or sg != expected_gen:
        fail(f"{ctx} state_generation {sg!r} does not match expected {expected_gen}")


def parse_args(argv):
    opts = {
        "state_dir": "",
        "canonical": "",
        "eval_dir": "",
        "workflow_dir": "",
        "gen": "",
        "expected_gen": "",
        "state_json_file": "",
        "reconcile": False,
    }
    flag_map = {
        "--state-dir": "state_dir",
        "--canonical": "canonical",
        "--eval-dir": "eval_dir",
        "--workflow-dir": "workflow_dir",
        "--generation": "gen",
        "--expected-gen": "expected_gen",
        "--state-json-file": "state_json_file",
    }
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in flag_map:
            if i + 1 >= len(argv) or argv[i + 1] == "":
                fail(f"{arg} requires a non-empty value", 2)
            opts[flag_map[arg]] = argv[i + 1]
            i += 2
        elif arg == "--reconcile":
            opts["reconcile"] = True
            i += 1
        elif arg in ("-h", "--help"):
            sys.stdout.write(USAGE)
            raise SystemExit(0)
        else:
            fail(f"unknown arg: {arg}", 2)
    return opts


def replace_symlink(state_dir, link_path, dest, tag, pid):
    tmp = os.path.join(state_dir, f".{tag}.tmp_{pid}")
    if os.path.lexists(tmp):
        os.unlink(tmp)
    os.symlink(dest, tmp)
    try:
        os.replace(tmp, link_path)
    except Exception:
        if os.path.lexists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass
        raise


def validate_shapes(state_dir):
    state_link = os.path.join(state_dir, "STATE.json")
    cur_link = os.path.join(state_dir, "current")
    best_link = os.path.join(state_dir, "best")
    lock_path = os.path.join(state_dir, ".publish.lock")
    if os.path.isdir(state_link) and not os.path.islink(state_link):
        fail(f"destination STATE.json is a directory: {state_link}")
    if os.path.lexists(cur_link) and not os.path.islink(cur_link):
        fail(f"destination current exists and is not a symlink: {cur_link}")
    if os.path.lexists(best_link) and not os.path.islink(best_link) and not os.path.isdir(best_link):
        fail(f"destination best exists and is neither a directory nor a symlink: {best_link}")
    if os.path.isdir(lock_path):
        fail(f"lock path is a directory: {lock_path}")
    return cur_link, best_link, state_link, lock_path


def cleanup_stale_staged(state_dir):
    for n in os.listdir(state_dir):
        if re.fullmatch(r"\.(?:publish_rollback\.staged|rb_cur|rb_best|rb_state)\.[0-9]+", n):
            p = os.path.join(state_dir, n)
            if os.path.islink(p) or os.path.isfile(p):
                try:
                    os.unlink(p)
                except OSError:
                    pass


def fsync_dir(path):
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    fd = os.open(path, flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def restore_rollback_link(state_dir, pub_link, expected_target, staged_name, expected_prefix, fallback_tag, pid):
    if link_points_to(pub_link, {expected_target}):
        return
    if isinstance(staged_name, str) and re.fullmatch(rf"\.{expected_prefix}\.[0-9]+", staged_name):
        staged_path = os.path.join(state_dir, staged_name)
        if (
            os.path.dirname(os.path.abspath(staged_path)) == os.path.abspath(state_dir)
            and os.path.islink(staged_path)
            and os.readlink(staged_path) == expected_target
        ):
            os.replace(staged_path, pub_link)
            return
    replace_symlink(state_dir, pub_link, expected_target, fallback_tag, pid)


def link_points_to(link_path, targets):
    return os.path.islink(link_path) and os.readlink(link_path) in targets


def validate_backup_target(state_dir, backup_marker):
    with open(backup_marker, "r", encoding="utf-8") as bf:
        prev = bf.read().strip()
    base_abs = os.path.abspath(state_dir)
    prev_abs = os.path.abspath(prev) if prev else ""
    if (
        not prev_abs
        or os.path.dirname(prev_abs) != base_abs
        or not os.path.basename(prev_abs).startswith("best.old_")
        or os.path.islink(prev_abs)
        or not os.path.isdir(prev_abs)
    ):
        fail(f"invalid legacy backup marker target: {prev!r}")
    return prev_abs


def reconcile_rollback(state_dir, cur_link, best_link, state_link, backup_marker, rollback_marker, pid):
    if os.path.islink(rollback_marker) or not os.path.isfile(rollback_marker):
        fail(f"invalid rollback intent marker: {rollback_marker}")
    try:
        with open(rollback_marker, "r", encoding="utf-8") as rf:
            rb = json.load(rf)
    except Exception as e:
        fail(f"invalid rollback intent marker: {e}")
    if not isinstance(rb, dict):
        fail("rollback intent marker must be a JSON object")
    target_rel = rb.get("target_rel")
    prev_current = rb.get("prev_current")
    prev_best = rb.get("prev_best")
    prev_state_link = rb.get("prev_state_link")
    old_best = rb.get("old_best") or ""
    if not isinstance(target_rel, str) or not re.fullmatch(r"generations/g_[1-9][0-9]*_[^/]+", target_rel):
        fail(f"invalid rollback target_rel: {target_rel!r}")
    if prev_current is not None and not isinstance(prev_current, str):
        fail(f"invalid rollback prev_current: {prev_current!r}")
    if prev_best is not None and not isinstance(prev_best, str):
        fail(f"invalid rollback prev_best: {prev_best!r}")
    if prev_state_link is not None and not isinstance(prev_state_link, str):
        fail(f"invalid rollback prev_state_link: {prev_state_link!r}")
    if not isinstance(old_best, str):
        fail(f"invalid rollback old_best: {old_best!r}")
    rb_cur = rb.get("rb_cur")
    rb_best = rb.get("rb_best")
    rb_state = rb.get("rb_state")
    for k, v, pfx in (("rb_cur", rb_cur, "rb_cur"), ("rb_best", rb_best, "rb_best"), ("rb_state", rb_state, "rb_state")):
        if v is not None and (not isinstance(v, str) or not re.fullmatch(rf"\.{pfx}\.[0-9]+", v)):
            fail(f"invalid rollback {k}: {v!r}")

    managed_best = {"current/best", f"{target_rel}/best"}
    managed_state = {"current/STATE.json", f"{target_rel}/STATE.json"}
    if prev_current is None:
        has_real_best = os.path.isdir(best_link) and not os.path.islink(best_link)
        prev_abs = ""
        if old_best and not has_real_best:
            if not os.path.isfile(backup_marker):
                fail("legacy rollback intent missing .legacy_best_backup marker")
            prev_abs = validate_backup_target(state_dir, backup_marker)
            if os.path.abspath(old_best) != prev_abs:
                fail(f"rollback old_best {old_best!r} mismatches backup marker {prev_abs!r}")
        if link_points_to(best_link, managed_best):
            os.unlink(best_link)
        if link_points_to(state_link, managed_state):
            os.unlink(state_link)
        if link_points_to(cur_link, {target_rel}):
            os.unlink(cur_link)
        if os.path.lexists(cur_link):
            fail(f"rollback could not clear current link: {cur_link}")
        if prev_abs:
            if os.path.lexists(best_link):
                fail(f"best still exists before legacy rollback restore: {best_link}")
            os.rename(prev_abs, best_link)
        if old_best:
            if os.path.islink(best_link) or not os.path.isdir(best_link):
                fail(f"restored best is not a usable directory: {best_link}")
            if os.path.lexists(backup_marker):
                os.unlink(backup_marker)
        if prev_state_link is not None and not os.path.lexists(state_link):
            restore_rollback_link(state_dir, state_link, prev_state_link, rb_state, "rb_state", "state_rb", pid)
        os.unlink(rollback_marker)
        return 0

    if not link_points_to(cur_link, {prev_current}):
        if not os.path.lexists(cur_link) or link_points_to(cur_link, {target_rel}):
            restore_rollback_link(state_dir, cur_link, prev_current, rb_cur, "rb_cur", "current_rb", pid)
        else:
            fail(f"current changed unexpectedly during rollback: {cur_link}")
    if prev_best is not None and not link_points_to(best_link, {prev_best}):
        if not os.path.lexists(best_link) or link_points_to(best_link, managed_best):
            restore_rollback_link(state_dir, best_link, prev_best, rb_best, "rb_best", "best_rb", pid)
    if prev_state_link is not None and not link_points_to(state_link, {prev_state_link}):
        if not os.path.lexists(state_link) or link_points_to(state_link, managed_state):
            restore_rollback_link(state_dir, state_link, prev_state_link, rb_state, "rb_state", "state_rb", pid)
    os.unlink(rollback_marker)
    return None


def reconcile(state_dir, backup_marker, rollback_marker, pid):
    cur_link, best_link, state_link, _ = validate_shapes(state_dir)
    if os.path.lexists(rollback_marker):
        rb_gen = reconcile_rollback(state_dir, cur_link, best_link, state_link, backup_marker, rollback_marker, pid)
        if rb_gen is not None:
            cleanup_stale_staged(state_dir)
            return rb_gen
    if os.path.islink(cur_link):
        cur_real = os.path.realpath(cur_link)
        gen_file = os.path.join(cur_real, "GENERATION")
        gen_best = os.path.join(cur_real, "best")
        gen_state = os.path.join(cur_real, "STATE.json")
        if not (os.path.isdir(cur_real) and os.path.isfile(gen_file) and os.path.isdir(gen_best) and os.path.isfile(gen_state)):
            fail(f"current generation incomplete: {cur_link}")
        with open(gen_file, "r", encoding="utf-8") as gf:
            gen_raw = gf.read().strip()
        if not re.fullmatch(r"[1-9][0-9]*", gen_raw):
            fail(f"invalid current GENERATION marker: {gen_raw!r}")
        gen_int = int(gen_raw)
        try:
            with open(gen_state, "r", encoding="utf-8") as sf:
                data = json.load(sf)
        except Exception as e:
            fail(f"invalid current STATE.json: {e}")
        validate_payload_obj(data, gen_int, "current STATE.json")
        if os.path.lexists(best_link) and not os.path.islink(best_link):
            fail(f"best is a real directory alongside current symlink: {best_link}")
        if not (os.path.islink(best_link) and os.readlink(best_link) == "current/best"):
            replace_symlink(state_dir, best_link, "current/best", "best_rec", pid)
        if not (os.path.islink(state_link) and os.readlink(state_link) == "current/STATE.json"):
            replace_symlink(state_dir, state_link, "current/STATE.json", "state_rec", pid)
        if os.path.lexists(backup_marker):
            os.unlink(backup_marker)
        cleanup_stale_staged(state_dir)
        return gen_int

    is_dangling_managed_best = (
        os.path.islink(best_link)
        and not os.path.exists(best_link)
        and (
            os.readlink(best_link) == "current/best"
            or re.fullmatch(r"generations/g_[1-9][0-9]*_[^/]+/best", os.readlink(best_link)) is not None
        )
    )
    if not os.path.lexists(best_link) or is_dangling_managed_best:
        if os.path.isfile(backup_marker):
            prev_abs = validate_backup_target(state_dir, backup_marker)
            if is_dangling_managed_best:
                os.unlink(best_link)
            os.rename(prev_abs, best_link)
            if os.path.islink(best_link) or not os.path.isdir(best_link):
                fail(f"restored best is not a usable directory: {best_link}")
            os.unlink(backup_marker)
        else:
            orphans = [
                n for n in os.listdir(state_dir)
                if n.startswith("best.old_") and os.path.isdir(os.path.join(state_dir, n))
            ]
            if orphans:
                fail(f"orphaned legacy backup without best/ or current: {sorted(orphans)[0]}")
            if is_dangling_managed_best:
                fail(f"dangling managed best symlink without current or backup: {best_link}")
    else:
        if not os.path.isdir(best_link) or (os.path.lexists(backup_marker) and os.path.islink(best_link)):
            fail(f"best exists but is not a usable directory: {best_link}")
        if os.path.lexists(backup_marker):
            os.unlink(backup_marker)
    cleanup_stale_staged(state_dir)
    return 0


def main():
    opts = parse_args(sys.argv[1:])
    state_dir = opts["state_dir"]
    if not state_dir:
        fail("--state-dir required", 2)

    if opts["reconcile"] and not os.path.isdir(state_dir):
        return 0

    gen = 0
    expected_gen = None
    raw_payload = ""
    if not opts["reconcile"]:
        if not opts["canonical"] or not os.path.isdir(opts["canonical"]):
            fail("--canonical must be an existing directory", 2)
        if not opts["workflow_dir"] or not os.path.isdir(opts["workflow_dir"]):
            fail("--workflow-dir must be an existing directory", 2)
        if not re.fullmatch(r"[1-9][0-9]*", opts["gen"]):
            fail(f"--generation must be a positive integer (got {opts['gen']!r})", 2)
        gen = int(opts["gen"])
        if opts["expected_gen"] != "":
            if not re.fullmatch(r"[0-9]+", opts["expected_gen"]):
                fail(f"--expected-gen must be a non-negative integer (got {opts['expected_gen']!r})", 2)
            expected_gen = int(opts["expected_gen"])
        if opts["state_json_file"]:
            if not os.path.isfile(opts["state_json_file"]):
                fail(f"--state-json-file missing: {opts['state_json_file']}", 2)
            with open(opts["state_json_file"], "r", encoding="utf-8") as f:
                raw_payload = f.read()
        else:
            raw_payload = sys.stdin.read()
        try:
            payload = json.loads(raw_payload)
        except Exception as e:
            fail(f"invalid STATE.json payload: {e}")
        validate_payload_obj(payload, gen, "STATE.json")
        os.makedirs(state_dir, exist_ok=True)

    cur_link, best_link, state_link, lock_path = validate_shapes(state_dir)
    backup_marker = os.path.join(state_dir, ".legacy_best_backup")
    rollback_marker = os.path.join(state_dir, ".publish_rollback")
    pid = os.getpid()

    tries_raw = os.environ.get("GEAK_PUBLISH_LOCK_TRIES", "40")
    if not re.fullmatch(r"[1-9][0-9]*", tries_raw):
        fail(f"invalid GEAK_PUBLISH_LOCK_TRIES: {tries_raw}", 2)
    tries = int(tries_raw)

    # Python 3 opens files with O_CLOEXEC by default; close_fds=True keeps lock FD out of helpers.
    lock_f = open(lock_path, "a+")
    locked = False
    try:
        for i in range(tries):
            try:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except BlockingIOError:
                if i + 1 < tries:
                    time.sleep(0.05)
        if not locked:
            fail(f"could not acquire lock {lock_path}")

        cur_gen = reconcile(state_dir, backup_marker, rollback_marker, pid)
        if opts["reconcile"]:
            return 0

        if expected_gen is not None:
            if cur_gen != expected_gen:
                fail(f"generation CAS mismatch (expected {expected_gen}, on-disk {cur_gen})")
            if gen != expected_gen + 1:
                fail(f"generation {gen} must equal expected_gen + 1 ({expected_gen + 1})")
        if gen <= cur_gen:
            fail(f"stale generation {gen} <= current {cur_gen}")

        eval_root = opts["eval_dir"] or state_dir
        gen_name = f"g_{gen}_{int(time.time())}_{pid}"
        gen_dir = os.path.join(state_dir, "generations", gen_name)
        os.makedirs(gen_dir, exist_ok=True)

        mat_script = os.path.join(opts["workflow_dir"], "scripts", "materialize_workspace.sh")
        subprocess.run(
            [
                "bash", mat_script,
                "--src", opts["canonical"],
                "--dst", os.path.join(gen_dir, "best"),
                "--shared-root", os.path.join(eval_root, "_shared"),
                "--link-aiter",
            ],
            close_fds=True,
            check=True,
        )
        with open(os.path.join(gen_dir, "STATE.json"), "w", encoding="utf-8") as sf:
            sf.write(raw_payload)
        with open(os.path.join(gen_dir, "GENERATION"), "w", encoding="utf-8") as gf:
            gf.write(f"{gen}\n")

        target_rel = f"generations/{gen_name}"
        has_legacy_best = os.path.exists(best_link) and not os.path.islink(best_link)
        old_best = os.path.join(state_dir, f"best.old_{gen_name}") if has_legacy_best else ""
        prev_current = os.readlink(cur_link) if os.path.islink(cur_link) else None
        prev_best = os.readlink(best_link) if os.path.islink(best_link) else None
        prev_state_link = os.readlink(state_link) if os.path.islink(state_link) else None

        rb_staged = os.path.join(state_dir, f".publish_rollback.staged.{pid}")
        rb_cur_name = f".rb_cur.{pid}" if prev_current is not None else None
        rb_best_name = f".rb_best.{pid}" if prev_best is not None else None
        rb_state_name = f".rb_state.{pid}" if prev_state_link is not None else None
        rb_cur_tmp = os.path.join(state_dir, rb_cur_name) if rb_cur_name else ""
        rb_best_tmp = os.path.join(state_dir, rb_best_name) if rb_best_name else ""
        rb_state_tmp = os.path.join(state_dir, rb_state_name) if rb_state_name else ""
        staged_paths = [p for p in (rb_staged, rb_cur_tmp, rb_best_tmp, rb_state_tmp) if p]

        def cleanup_staged():
            for p in staged_paths:
                if os.path.lexists(p):
                    try:
                        os.unlink(p)
                    except OSError:
                        pass

        # Pre-stage rollback record and symlinks before any public mutation so persistent ENOSPC cannot block rollback.
        try:
            with open(rb_staged, "w", encoding="utf-8") as mf:
                json.dump({
                    "target_rel": target_rel,
                    "prev_current": prev_current,
                    "prev_best": prev_best,
                    "prev_state_link": prev_state_link,
                    "old_best": old_best,
                    "rb_cur": rb_cur_name,
                    "rb_best": rb_best_name,
                    "rb_state": rb_state_name,
                }, mf)
                mf.flush()
                os.fsync(mf.fileno())
            for tmp_p, dest in ((rb_cur_tmp, prev_current), (rb_best_tmp, prev_best), (rb_state_tmp, prev_state_link)):
                if tmp_p:
                    if os.path.lexists(tmp_p):
                        os.unlink(tmp_p)
                    os.symlink(dest, tmp_p)
        except Exception:
            cleanup_staged()
            raise

        if has_legacy_best:
            tmp_marker = f"{backup_marker}.tmp_{pid}"
            try:
                with open(tmp_marker, "w", encoding="utf-8") as mf:
                    mf.write(f"{old_best}\n")
                    mf.flush()
                    os.fsync(mf.fileno())
                os.replace(tmp_marker, backup_marker)
            except Exception:
                if os.path.lexists(tmp_marker):
                    try:
                        os.unlink(tmp_marker)
                    except OSError:
                        pass
                cleanup_staged()
                raise
            try:
                fsync_dir(state_dir)
                os.rename(best_link, old_best)
            except Exception:
                if os.path.lexists(backup_marker):
                    try:
                        os.unlink(backup_marker)
                    except OSError:
                        pass
                cleanup_staged()
                raise
        else:
            try:
                fsync_dir(state_dir)
            except Exception:
                cleanup_staged()
                raise

        cur_swapped = False
        best_swapped = False
        try:
            if os.path.isdir(state_link) and not os.path.islink(state_link):
                raise RuntimeError(f"STATE.json is a directory: {state_link}")
            replace_symlink(state_dir, cur_link, target_rel, "current", pid)
            cur_swapped = True
            if not (os.path.islink(best_link) and os.readlink(best_link) == "current/best"):
                replace_symlink(state_dir, best_link, "current/best", "best", pid)
                best_swapped = True
            if not (os.path.islink(state_link) and os.readlink(state_link) == "current/STATE.json"):
                replace_symlink(state_dir, state_link, "current/STATE.json", "state", pid)
        except Exception:
            marker_active = False
            try:
                os.replace(rb_staged, rollback_marker)
                marker_active = True
            except Exception:
                pass
            if marker_active and prev_current is None and best_swapped and prev_best is None:
                try:
                    os.unlink(best_link)
                    best_swapped = False
                except Exception:
                    pass
            cur_restored = not cur_swapped
            if cur_swapped:
                try:
                    if prev_current is not None:
                        if os.path.lexists(rb_cur_tmp):
                            os.replace(rb_cur_tmp, cur_link)
                        else:
                            replace_symlink(state_dir, cur_link, prev_current, "current_rb", pid)
                    else:
                        os.unlink(cur_link)
                    cur_restored = True
                except Exception:
                    cur_restored = False
            rb_done = False
            if cur_restored:
                if prev_best is not None and (best_swapped or not (os.path.islink(best_link) and os.readlink(best_link) == prev_best)):
                    try:
                        if os.path.lexists(rb_best_tmp):
                            os.replace(rb_best_tmp, best_link)
                        else:
                            replace_symlink(state_dir, best_link, prev_best, "best_rb", pid)
                        best_swapped = False
                    except Exception:
                        pass
                elif best_swapped:
                    try:
                        os.unlink(best_link)
                        best_swapped = False
                    except Exception:
                        pass
                if prev_state_link is not None and not (os.path.islink(state_link) and os.readlink(state_link) == prev_state_link):
                    try:
                        if os.path.lexists(rb_state_tmp):
                            os.replace(rb_state_tmp, state_link)
                        else:
                            replace_symlink(state_dir, state_link, prev_state_link, "state_rb", pid)
                    except Exception:
                        pass
                if prev_current is None:
                    if old_best and os.path.exists(old_best) and not os.path.lexists(best_link) and not os.path.lexists(cur_link):
                        try:
                            os.rename(old_best, best_link)
                            if os.path.isdir(best_link) and not os.path.islink(best_link) and os.path.lexists(backup_marker):
                                os.unlink(backup_marker)
                        except Exception:
                            pass
                    rb_done = (
                        not os.path.lexists(cur_link)
                        and (not old_best or (os.path.isdir(best_link) and not os.path.islink(best_link)))
                        and not os.path.lexists(backup_marker)
                        and (prev_state_link is None or (os.path.islink(state_link) and os.readlink(state_link) == prev_state_link))
                    )
                else:
                    rb_done = (
                        os.path.islink(cur_link) and os.readlink(cur_link) == prev_current
                        and (prev_best is None or (os.path.islink(best_link) and os.readlink(best_link) == prev_best))
                        and (prev_state_link is None or (os.path.islink(state_link) and os.readlink(state_link) == prev_state_link))
                    )
            if rb_done and os.path.lexists(rollback_marker):
                try:
                    os.unlink(rollback_marker)
                except OSError:
                    pass
            cleanup_staged()
            raise

        cleanup_staged()
        if os.path.lexists(backup_marker):
            os.unlink(backup_marker)
    finally:
        lock_f.close()

    reclaim = os.path.join(opts["workflow_dir"], "scripts", "reclaim_eval_artifacts.sh")
    if os.path.isfile(reclaim):
        try:
            subprocess.run(
                ["bash", reclaim, "--eval-dir", opts["eval_dir"] or state_dir, "--keep-round", "0"],
                close_fds=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except Exception:
            pass
    return 0


raise SystemExit(main())
PY
exec python3 -c "$PY_CODE" "$@"
