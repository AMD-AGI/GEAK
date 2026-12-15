#!/usr/bin/env python3
"""Pack a campaign's best result and publish it to the GEAK KB store under a fixed key.

    kb_upload.py key    --bundle DIR             # print the key only
    kb_upload.py upload --bundle DIR [--apply]   # dry run unless --apply
    kb_upload.py fetch  --key KEY --out DIR      # download and unpack the champion bundle

Stdlib only. GEAK_KB_STORE_URL / GEAK_KB_STORE_TOKEN (or KB_STORE_URL / KB_STORE_TOKEN)
come from the environment and are never printed. See SKILL.md for the bundle layout.
"""

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request

BUNDLE_NAME = "bundle.tar.gz"
REQUIRED = ("kb.json", "REPRODUCE.md")
CONFIG_ORDER = ("tp", "ep", "dp", "conc")


def _seg(value):
    # '_' separates key fields, so any other character outside [a-z0-9.-] becomes '-'.
    return re.sub(r"[^a-z0-9.-]+", "-", str(value).lower()).strip("-")


def make_key(meta):
    cfg = meta["config"]
    missing = [k for k in CONFIG_ORDER if k not in cfg]
    if missing:
        raise SystemExit("kb.json config is missing " + ", ".join(missing))
    order = list(CONFIG_ORDER) + sorted(k for k in cfg if k not in CONFIG_ORDER)
    config = "-".join(_seg(k) + _seg(cfg[k]) for k in order)
    fields = [meta["workload"], meta["docker_image"], meta["framework"], meta["harness"]]
    return "geak_v5_" + "_".join(_seg(f) for f in fields) + "_" + config


def canonical_id(key):
    # The store requires a known scheme prefix; the key itself is the rest of the id.
    return "geak:" + key


def pack(bundle):
    """Deterministic tar.gz of the bundle: same bytes in, same sha256 out."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for root, dirs, files in os.walk(bundle):
            dirs.sort()
            for name in sorted(files):
                full = os.path.join(root, name)
                if os.path.islink(full):
                    raise SystemExit("symlink in bundle (copy the real file): " + full)
                info = tar.gettarinfo(full, os.path.relpath(full, bundle))
                info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
                with open(full, "rb") as f:
                    tar.addfile(info, f)
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="wb", mtime=0) as gz:
        gz.write(raw.getvalue())
    return out.getvalue()


class Store:
    def __init__(self):
        self.base = (os.environ.get("GEAK_KB_STORE_URL") or os.environ.get("KB_STORE_URL") or "").rstrip("/")
        self.token = os.environ.get("GEAK_KB_STORE_TOKEN") or os.environ.get("KB_STORE_TOKEN") or ""
        if not self.base or not self.token:
            raise SystemExit("set GEAK_KB_STORE_URL and GEAK_KB_STORE_TOKEN")

    def call(self, method, path, payload=None, missing_ok=False):
        req = urllib.request.Request(
            self.base + urllib.parse.quote(path, safe="/:"), method=method,
            data=None if payload is None else json.dumps(payload).encode(),
            headers={"Authorization": "Bearer " + self.token, "Accept": "application/json",
                     "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                body = r.read().decode()
        except urllib.error.HTTPError as e:
            if missing_ok and e.code == 404:
                return None
            raise SystemExit("%s %s -> HTTP %s: %s" % (method, path, e.code, e.read()[:500].decode(errors="replace")))
        return json.loads(body) if body.strip() else None


def cmd_upload(a):
    meta = json.load(open(os.path.join(a.bundle, "kb.json")))
    for name in REQUIRED:
        if not os.path.isfile(os.path.join(a.bundle, name)):
            raise SystemExit("bundle is missing " + name)
    for k in ("baseline_tok_s", "best_tok_s"):
        if not isinstance(meta.get(k), (int, float)):
            raise SystemExit("kb.json needs numeric " + k)
    key = make_key(meta)
    cid = canonical_id(key)
    blob = pack(a.bundle)
    sha = hashlib.sha256(blob).hexdigest()
    sid = "s-" + sha[:16]
    knowledge = dict(meta, key=key, bundle=BUNDLE_NAME, bundle_sha256=sha, bundle_bytes=len(blob),
                     speedup=round(meta["best_tok_s"] / meta["baseline_tok_s"], 4))
    print(json.dumps({"canonical_id": cid, "session_id": sid, "bytes": len(blob),
                      "speedup": knowledge["speedup"], "applied": a.apply}))
    if not a.apply:
        return
    s = Store()
    base = "/v1/kb/%s/sessions/%s" % (cid, sid)
    entry = {"path": BUNDLE_NAME, "sha256": sha, "size": len(blob), "kind": "bundle", "meta": {}}
    grant = s.call("POST", base + "/files:grant", {"files": [entry]})
    for u in grant.get("uploads") or []:
        if u.get("upload_url") and not u.get("skip"):
            put = urllib.request.Request(u["upload_url"], data=blob, method="PUT", headers={
                "Content-Type": "application/octet-stream", "x-amz-meta-sha256": sha})
            urllib.request.urlopen(put, timeout=600).close()
    s.call("POST", base + "/files:commit", {"files": [entry], "verify": True})
    s.call("POST", "/v1/kb/" + cid, {"knowledge": knowledge, "mode": "replace", "session_id": sid})
    # Champion = highest absolute throughput under this key; same key means same stock config.
    champ = ((s.call("GET", "/v1/kb/%s/sessions" % cid, missing_ok=True) or {}).get("champion") or {})
    if champ.get("session_id") != sid and float(champ.get("value") or 0) < meta["best_tok_s"]:
        s.call("POST", "/v1/kb/%s/champion" % cid,
               {"session_id": sid, "metric": "throughput", "value": meta["best_tok_s"]})
        champ = {"session_id": sid}
    print(json.dumps({"uploaded": cid, "session_id": sid, "champion": champ.get("session_id") == sid}))


def cmd_fetch(a):
    s = Store()
    cid = a.key if a.key.startswith("geak:") else canonical_id(a.key)
    sid = a.session or ((s.call("GET", "/v1/kb/%s/sessions" % cid) or {}).get("champion") or {}).get("session_id")
    if not sid:
        raise SystemExit("no champion under " + cid)
    listing = s.call("GET", "/v1/kb/%s/sessions/%s/files" % (cid, sid))
    entry = next(f for f in listing.get("files") or [] if f.get("path") == BUNDLE_NAME)
    with urllib.request.urlopen(entry["download_url"], timeout=600) as r:
        blob = r.read()
    if hashlib.sha256(blob).hexdigest() != entry["sha256"]:
        raise SystemExit("sha256 mismatch on download")
    os.makedirs(a.out, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        tar.extractall(a.out, filter="data")
    print(json.dumps({"canonical_id": cid, "session_id": sid, "out": a.out}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("key")
    k.add_argument("--bundle", required=True)
    u = sub.add_parser("upload")
    u.add_argument("--bundle", required=True)
    u.add_argument("--apply", action="store_true")
    f = sub.add_parser("fetch")
    f.add_argument("--key", required=True)
    f.add_argument("--session", default="")
    f.add_argument("--out", required=True)
    a = p.parse_args()
    if a.cmd == "key":
        print(make_key(json.load(open(os.path.join(a.bundle, "kb.json")))))
    elif a.cmd == "upload":
        cmd_upload(a)
    else:
        cmd_fetch(a)


if __name__ == "__main__":
    sys.exit(main())
