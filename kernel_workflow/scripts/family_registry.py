# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Persistent operator strategies and independent workload snapshots for config-aware runs."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path

from family_package import PACKAGE, unpack
from geak_dispatch import Dispatcher, ManifestError


def default_registry_dir():
    override = os.environ.get("GEAK_STRATEGY_REGISTRY_DIR")
    if override:
        return override
    base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return (base / "geak" / "strategy_registry").as_posix()


def digest(value):
    data = json.dumps([1, value], sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def write_bytes_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            tmp = Path(output.name)
            output.write(data)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def store_package(source, destination, expected):
    data = Path(source).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("source digest changed after replay")
    if not destination.is_file() or hashlib.sha256(destination.read_bytes()).hexdigest() != expected:
        write_bytes_atomic(destination, data)


def validate_snapshot(path, expected):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if digest(manifest) != expected:
        raise ValueError("snapshot digest mismatch")
    resolver = Dispatcher(path)
    for key, entry in resolver.index.items():
        artifact = resolver.artifacts[entry["artifact_id"]]
        source = resolver.artifact_file(artifact)
        if (not source.resolve().is_relative_to(path.parent.resolve())
                or hashlib.sha256(source.read_bytes()).hexdigest() != artifact["source_digest"]
                or any(entry["evidence"].get(field) != artifact["source_digest"] for field in
                       ("executed_source_sha256", "correctness_source_sha256", "timing_source_sha256"))
                or resolver.lookup(entry["family_id"], entry["target"], entry["contract"], entry["signature"]) != entry):
            raise ValueError(f"invalid published artifact for {key}")
        if artifact.get("adapter") == PACKAGE:
            unpack(source.read_bytes(), artifact["entrypoint"], artifact["source_path"])
    for check in manifest.get("fallback_checks", []):
        try:
            fn = resolver.resolve(check["family_id"], check["target"], check["contract"], check["signature"])
            if not fn:
                raise ValueError("fallback did not resolve")
            if check.get("source_digest"):
                source = inspect.getsourcefile(fn)
                if (not source or fn.__name__ != check["entrypoint"]
                        or hashlib.sha256(Path(source).read_bytes()).hexdigest() != check["source_digest"]):
                    raise ValueError("fallback does not match the retained incumbent")
        except (ImportError, AttributeError, TypeError, ManifestError) as exc:
            raise ValueError(f"cannot verify fallback for {check['config_id']}: {exc}") from exc


def snapshot_identity(manifest):
    # Evaluation and registry copies have different absolute paths to identical files.
    artifacts = [{k: v for k, v in a.items() if k != "abs_path"} for a in manifest["artifacts"]]
    return digest({**manifest, "artifacts": artifacts})


class StrategyRegistry:
    """Pin each run's input view. Serialize only short writes, never GPU work."""

    def __init__(self, root, workload_id, family_id):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.scope = digest([workload_id, family_id])
        with self.transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS observations (
                seq INTEGER PRIMARY KEY, compatibility TEXT, strategy TEXT, target TEXT,
                signature TEXT, artifact TEXT, evidence_id TEXT, evidence TEXT,
                UNIQUE(compatibility, strategy, target, signature, evidence_id))""")
            db.execute("""CREATE INDEX IF NOT EXISTS by_operator ON observations
                          (compatibility, target, signature)""")
            db.execute("""CREATE TABLE IF NOT EXISTS provenance (
                observation INTEGER, origin TEXT, PRIMARY KEY(observation, origin))""")
            db.execute("CREATE TABLE IF NOT EXISTS revoked (source_digest TEXT PRIMARY KEY, reason TEXT)")
            db.execute("""CREATE TABLE IF NOT EXISTS snapshots (
                scope TEXT, revision INTEGER, checksum TEXT, PRIMARY KEY(scope, revision))""")
            db.execute("""CREATE TABLE IF NOT EXISTS heads (
                scope TEXT PRIMARY KEY, epoch INTEGER, revision INTEGER)""")
            db.execute("""CREATE TABLE IF NOT EXISTS runs (
                run TEXT PRIMARY KEY, scope TEXT, watermark INTEGER, epoch INTEGER,
                parent INTEGER, revision INTEGER, published TEXT)""")

    @contextmanager
    def transaction(self, *, write=True):
        with closing(sqlite3.connect(self.root / "registry.sqlite3", timeout=30)) as db:
            db.row_factory = sqlite3.Row
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db

    def _head(self, db):
        row = db.execute("SELECT epoch, revision FROM heads WHERE scope=?", (self.scope,)).fetchone()
        return tuple(row) if row else (0, 0)

    def _snapshot(self, revision):
        return self.root / "snapshots" / self.scope / str(revision) / "dispatch_manifest.json"

    def revoke(self, source_digest, reason):
        """Disallow further use of these package bytes across all workloads in this registry."""
        if (len(source_digest) != 64 or any(ch not in "0123456789abcdef" for ch in source_digest)
                or not reason.strip()):
            raise ValueError("revocation requires a SHA256 digest and a reason")
        with self.transaction() as db:
            db.execute("INSERT OR IGNORE INTO revoked VALUES (?,?)", (source_digest, reason))

    @staticmethod
    def check_revocations(db, manifest):
        for item in manifest["artifacts"] + manifest.get("fallback_checks", []):
            reason = db.execute("SELECT reason FROM revoked WHERE source_digest=?", (item.get("source_digest"),)).fetchone()
            if reason:
                raise ValueError(f"revoked artifact {item['source_digest']}: {reason[0]}")

    def _read(self, db, revision):
        row = db.execute("SELECT checksum FROM snapshots WHERE scope=? AND revision=?",
                         (self.scope, revision)).fetchone()
        if not row:
            raise ValueError(f"unknown workload revision {revision}")
        path = self._snapshot(revision)
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if digest(manifest) != row["checksum"]:
            raise ValueError("workload manifest digest mismatch")
        return manifest

    def active(self, rollback=None):
        with self.transaction(write=rollback is not None) as db:
            epoch, current = self._head(db)
            revision = current if rollback is None else rollback
            manifest = self._read(db, revision)
            self.check_revocations(db, manifest)
            path = self._snapshot(revision)
            validate_snapshot(path, digest(manifest))
            if rollback is not None:
                db.execute("UPDATE heads SET epoch=?,revision=? WHERE scope=?", (epoch + 1, revision, self.scope))
            return path

    def pin(self, out, prior):
        # Each fresh evaluation directory denotes a run. The step CLI reopens it every round.
        self.run = digest([self.scope, str(Path(out).resolve())])
        with self.transaction() as db:
            self.revoked = {row[0] for row in db.execute("SELECT source_digest FROM revoked")}
            row = db.execute("SELECT * FROM runs WHERE run=?", (self.run,)).fetchone()
            if not row:
                epoch, parent = self._head(db)
                watermark = db.execute("SELECT coalesce(max(seq),0) FROM observations").fetchone()[0]
                latest = db.execute("SELECT coalesce(max(revision),0) FROM snapshots WHERE scope=?",
                                    (self.scope,)).fetchone()[0]
                revision = max(latest, prior["revision"] if prior else 0) + 1
                db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,NULL)",
                           (self.run, self.scope, watermark, epoch, parent, revision))
                row = db.execute("SELECT * FROM runs WHERE run=?", (self.run,)).fetchone()
            self.watermark, self.epoch, self.revision = row["watermark"], row["epoch"], row["revision"]
            if not row["parent"]:
                return prior
            previous = self._read(db, row["parent"])
            if prior and snapshot_identity(prior) != snapshot_identity(previous):
                raise ValueError("prior_manifest differs from the active workload revision")
            return previous

    def _package_path(self, artifact):
        name = "kernel.zip" if artifact["adapter"] == PACKAGE else "kernel.py"
        return self.root / "packages" / artifact["source_digest"] / name

    def candidates(self, compatibility, target):
        with self.transaction(write=False) as db:
            rows = db.execute("""SELECT o.*, (SELECT origin FROM provenance WHERE observation=o.seq
                ORDER BY rowid LIMIT 1) AS origin FROM observations o
                WHERE compatibility=? AND seq<=? AND (?='' OR target=?) ORDER BY seq DESC""",
                              (digest(compatibility), self.watermark, target, target))
            for row in rows:
                try:
                    artifact = json.loads(row["artifact"])
                    evidence = json.loads(row["evidence"])
                    signature = json.loads(row["signature"])
                    origin = json.loads(row["origin"])
                except (TypeError, ValueError):
                    continue
                if (digest(artifact) != row["strategy"] or digest(evidence) != row["evidence_id"]
                        or artifact["source_digest"] in self.revoked):
                    continue
                artifact["abs_path"] = str(self._package_path(artifact))
                yield row["strategy"], artifact, row["target"], signature, evidence, origin

    def merge(self, observations):
        # Content is immutable. A failed transaction can leave only unreferenced bytes.
        with self.transaction() as db:
            for compatibility, target, signature, artifact, evidence, origin in observations:
                if artifact["source_digest"] in self.revoked:
                    continue
                package = self._package_path(artifact)
                store_package(artifact["file"], package, artifact["source_digest"])
                metadata = {k: v for k, v in artifact.items() if k != "file"}
                key = (digest(compatibility), digest(metadata), target, json.dumps(signature), digest(evidence))
                db.execute("""INSERT OR IGNORE INTO observations
                    (compatibility,strategy,target,signature,evidence_id,artifact,evidence) VALUES (?,?,?,?,?,?,?)""",
                           (*key, json.dumps(metadata), json.dumps(evidence)))
                seq = db.execute("""SELECT seq FROM observations WHERE compatibility=? AND strategy=?
                    AND target=? AND signature=? AND evidence_id=?""", key).fetchone()[0]
                db.execute("INSERT OR IGNORE INTO provenance VALUES (?,?)", (seq, json.dumps(origin, sort_keys=True)))

    def publish(self, manifest):
        path = self._snapshot(self.revision)
        with self.transaction() as db:
            self.check_revocations(db, manifest)
            previous = db.execute("SELECT published FROM runs WHERE run=?", (self.run,)).fetchone()[0]
            if previous:
                if previous != digest(manifest):
                    raise ValueError("evaluation directory already published a different snapshot")
                validate_snapshot(path, digest(self._read(db, self.revision)))
                return path
            epoch, _ = self._head(db)
            if epoch != self.epoch:
                raise ValueError("workload revision changed during search; reassess the new incumbent in a fresh run")
            snapshot = {**manifest, "artifacts": []}
            for artifact in manifest["artifacts"]:
                local = path.parent / artifact["path"]
                store_package(artifact["abs_path"], local, artifact["source_digest"])
                snapshot["artifacts"].append({**artifact, "abs_path": local.as_posix()})
            checksum = digest(snapshot)
            write_bytes_atomic(path, (json.dumps(snapshot, indent=2) + "\n").encode())
            validate_snapshot(path, checksum)
            db.execute("INSERT INTO snapshots VALUES (?,?,?)", (self.scope, self.revision, checksum))
            db.execute("INSERT OR REPLACE INTO heads VALUES (?,?,?)", (self.scope, epoch + 1, self.revision))
            db.execute("UPDATE runs SET published=? WHERE run=?", (digest(manifest), self.run))
            return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Resolve or roll back a workload's active strategy snapshot")
    parser.add_argument("registry", type=Path)
    parser.add_argument("--workload-id", required=True)
    parser.add_argument("--family-id", required=True)
    parser.add_argument("--rollback", type=int, metavar="REVISION")
    args = parser.parse_args()
    print(StrategyRegistry(args.registry, args.workload_id, args.family_id).active(args.rollback))
