#!/usr/bin/env python3
"""Deterministic exec for layer_author.js (MKRUN-1, UNPINNED tool; runs on the host, never inside the container).

Every shell command the driver routes on (selfcheck, check-only, supersede, lock / verify, prepare_direct, keep,
accept, pack, final_report, ...) runs through this wrapper. It runs the command, captures its exit code, output tail
and (optionally) a JSON file, and prints ONE line ``MK_EXEC_RECEIPT <json>`` whose ``digest`` binds
(session, id, sha256(command), exit, sha256(canonical json), sha256(tail)). layer_author.js recomputes the digest, so
an LLM runner can no longer report an exit code / JSON its command did not produce (MKE2E T07: "supersede exit 5").

Exactly once per (session, id): a second or overlapping invocation of the same id waits on the id's flock and then
replays the first run's receipt instead of running the command again (MKE2E T11: a re-issued non-idempotent
prepare_direct raised FileExistsError although the first run had succeeded).

  mk_exec.py session --root DIR [--prefix P]     -> MK_EXEC_SESSION {"session": <new dir>, "digest": ...}
  mk_exec.py run --session S --id ID [--json PATH] [--timeout SEC] [--tail N] --cmd 'CMD'
                                                 -> runs bash -c CMD once; exit = CMD's exit; last line = receipt
  mk_exec.py show --session S --id ID            -> the receipt line (exit 3 + MK_EXEC_PENDING when none yet)
"""
import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from decimal import Decimal

SCHEMA = "mk.exec_receipt/1"
SESSION_SCHEMA = "mk.exec_session/1"
MARKER = ".mk_exec_session"
ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,160}$")
TAIL_CHARS = 6000
EXIT_TIMEOUT, EXIT_ID_REUSED, EXIT_NO_SESSION, EXIT_PENDING = 124, 97, 96, 3


def sha(s):
    return hashlib.sha256(s.encode("utf-8", "surrogatepass")).hexdigest()


# ---- canonical JSON = JS `canon()` in layer_author.js (sorted keys, ECMAScript number / string formatting) ----------
def _js_num(x):
    if isinstance(x, int) and abs(x) <= 2 ** 53:
        return str(x)
    x = float(x)
    if x != x or x in (float("inf"), float("-inf")):
        return "null"
    if x == 0:
        return "0"
    sign = "-" if x < 0 else ""
    t = Decimal(repr(abs(x))).normalize().as_tuple()     # shortest round-trip digits (same as ECMAScript)
    s = "".join(map(str, t.digits)).rstrip("0") or "0"
    k = len(s)
    n = t.exponent + len(t.digits)                       # value = 0.s * 10^n
    if k <= n <= 21:
        out = s + "0" * (n - k)
    elif 0 < n <= 21:
        out = s[:n] + "." + s[n:]
    elif -6 < n <= 0:
        out = "0." + "0" * (-n) + s
    else:
        e = n - 1
        out = (s if k == 1 else s[0] + "." + s[1:]) + "e" + ("+" if e >= 0 else "-") + str(abs(e))
    return sign + out


_ESC = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\f": "\\f", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


def _js_str(s):
    out = ['"']
    for ch in s:
        o = ord(ch)
        if ch in _ESC:
            out.append(_ESC[ch])
        elif o < 0x20 or 0xD800 <= o <= 0xDFFF:
            out.append("\\u%04x" % o)
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def canon(v):
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, (int, float)):
        return _js_num(v)
    if isinstance(v, str):
        return _js_str(v)
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(canon(x) for x in v) + "]"
    if isinstance(v, dict):
        keys = sorted((str(k) for k in v), key=lambda k: k.encode("utf-16-be", "surrogatepass"))
        return "{" + ",".join(_js_str(k) + ":" + canon(v[k]) for k in keys) + "}"
    raise TypeError(f"not JSON: {type(v).__name__}")


def receipt_digest(session, rid, cmd, exit_code, js, tail_sha):
    body = "\n".join([SCHEMA, session, rid, sha(cmd), str(int(exit_code)),
                      "null" if js is None else sha(canon(js)), tail_sha]) + "\n"
    return sha(body)


def session_digest(session):
    return sha(SESSION_SCHEMA + "\n" + session + "\n")


# ---- helpers ----------------------------------------------------------------------------------------------------
def _no_const(c):
    raise ValueError(f"non-JSON constant {c}")


def read_json(path):
    """The JSON object at PATH, or None (missing / not an object / NaN / Infinity)."""
    try:
        with open(path, encoding="utf-8") as fh:
            v = json.load(fh, parse_constant=_no_const)
    except (OSError, ValueError):
        return None
    return v if isinstance(v, dict) else None


def tail_of(path, n):
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - 256 * 1024))
            data = fh.read()
    except OSError:
        return ""
    lines = data.decode("utf-8", "replace").splitlines()[-n:]
    return "\n".join(lines)[-TAIL_CHARS:]


def _write_atomic(path, obj):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp_")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)


def emit(rec):
    print("MK_EXEC_RECEIPT " + json.dumps(rec, ensure_ascii=False, sort_keys=True), flush=True)


def _paths(session, rid):
    base = os.path.join(session, rid)
    return base + ".receipt.json", base + ".lock", base + ".log"


def _check(session, rid):
    if not ID_RE.match(rid or ""):
        return f"bad id {rid!r}"
    if not os.path.isfile(os.path.join(session, MARKER)):
        return f"{session}: not an mk_exec session (no {MARKER}; create it with `mk_exec.py session`)"
    return None


# ---- commands ---------------------------------------------------------------------------------------------------
def cmd_session(root, prefix):
    root = os.path.abspath(root)
    os.makedirs(root, exist_ok=True)
    pre = re.sub(r"[^A-Za-z0-9_.-]", "_", prefix or "la")[:60]
    d = tempfile.mkdtemp(prefix=pre + "_", dir=root)    # fresh, unpredictable: a stale session cannot be named
    with open(os.path.join(d, MARKER), "w") as fh:
        json.dump({"schema": SESSION_SCHEMA, "created": time.time(), "pid": os.getpid()}, fh)
    print("MK_EXEC_SESSION " + json.dumps({"session": d, "digest": session_digest(d)}), flush=True)
    return 0


def cmd_run(session, rid, command, json_path=None, timeout=None, ntail=40):
    session = os.path.abspath(session)
    bad = _check(session, rid)
    if bad:
        print(f"MK_EXEC_ERROR {bad}", flush=True)
        return EXIT_NO_SESSION
    rpath, lpath, logpath = _paths(session, rid)
    with open(lpath, "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)                   # an overlapping invocation of this id waits here
        try:
            if os.path.isfile(rpath):
                with open(rpath, encoding="utf-8") as fh:
                    rec = json.load(fh)
                if rec.get("cmd_sha") != sha(command):
                    print(f"MK_EXEC_ERROR id {rid} already ran another command in {session}", flush=True)
                    return EXIT_ID_REUSED
                emit(rec)                                 # replay: the command is never run twice
                return int(rec["exit"])
            t0 = time.time()
            with open(logpath, "ab") as log:
                p = subprocess.Popen(["bash", "-c", command], stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    rc = p.wait(timeout=timeout if timeout and timeout > 0 else None)
                except subprocess.TimeoutExpired:
                    for sig, grace in ((signal.SIGTERM, 30), (signal.SIGKILL, 30)):
                        try:
                            os.killpg(p.pid, sig)        # the group of the child this wrapper started (its pid)
                        except ProcessLookupError:
                            break
                        try:
                            p.wait(timeout=grace)
                            break
                        except subprocess.TimeoutExpired:
                            continue
                    log.write(f"\nMK_EXEC: timeout after {timeout} s: process group {p.pid} stopped\n".encode())
                    rc = EXIT_TIMEOUT
            if rc < 0:
                rc = 128 - rc                            # killed by signal N -> 128 + N (bash convention)
            js = read_json(json_path) if json_path else None
            tail = tail_of(logpath, ntail)
            tsha = sha(tail)
            rec = {"schema": SCHEMA, "session": session, "id": rid, "cmd": command, "cmd_sha": sha(command),
                   "exit": rc, "json": js, "json_path": json_path, "tail": tail, "tail_sha": tsha,
                   "log": logpath, "seconds": round(time.time() - t0, 3),
                   "digest": receipt_digest(session, rid, command, rc, js, tsha)}
            _write_atomic(rpath, rec)
            emit(rec)
            return rc
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def cmd_show(session, rid):
    session = os.path.abspath(session)
    bad = _check(session, rid)
    if bad:
        print(f"MK_EXEC_ERROR {bad}", flush=True)
        return EXIT_NO_SESSION
    rpath = _paths(session, rid)[0]
    if not os.path.isfile(rpath):
        print(f"MK_EXEC_PENDING {rid}", flush=True)
        return EXIT_PENDING
    with open(rpath, encoding="utf-8") as fh:
        rec = json.load(fh)
    emit(rec)
    return int(rec["exit"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="op", required=True)
    s = sub.add_parser("session")
    s.add_argument("--root", required=True)
    s.add_argument("--prefix", default="la")
    r = sub.add_parser("run")
    r.add_argument("--session", required=True)
    r.add_argument("--id", required=True)
    r.add_argument("--cmd", required=True)
    r.add_argument("--json", default=None)
    r.add_argument("--timeout", type=float, default=None)
    r.add_argument("--tail", type=int, default=40)
    w = sub.add_parser("show")
    w.add_argument("--session", required=True)
    w.add_argument("--id", required=True)
    a = ap.parse_args(argv)
    if a.op == "session":
        return cmd_session(a.root, a.prefix)
    if a.op == "run":
        return cmd_run(a.session, a.id, a.cmd, a.json, a.timeout, a.tail)
    return cmd_show(a.session, a.id)


if __name__ == "__main__":
    sys.exit(main())
