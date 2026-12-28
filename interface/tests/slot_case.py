"""What the interface's tests share: a slot of small repositories with an Arbor task file, and the import paths."""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for place in ("interface", "interface/integrations/arbor"):
    sys.path.insert(0, str(ROOT / place))


def git(repo, *args):
    done = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-C", str(repo), *args],
                          capture_output=True, text=True, check=True)
    return done.stdout.strip()


def make_repo(path, files):
    path.mkdir(parents=True)
    git(path, "init", "-q")
    for name, text in files.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text)
    git(path, "add", "-A")
    git(path, "commit", "-qm", "base")
    return git(path, "rev-parse", "HEAD")


def commit(repo, name, text):
    (repo / name).parent.mkdir(parents=True, exist_ok=True)
    (repo / name).write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", f"edit {name}")
    return git(repo, "rev-parse", "HEAD")


class Slot:
    """A workspace with two packages, and an Arbor task file for them."""

    def __init__(self, tmp):
        self.tmp, self.ws, self.run = tmp, tmp / "ws", tmp / "run"
        self.table = tmp / "image.csv"
        self.table.write_text("a,1\n")
        launch = {"server_flags": "--x 1", "server_env": {"AITER_CONFIG_GEMM": str(self.table)}}
        self.root = make_repo(self.ws, {"a.py": "a = 1\n", "arbor/config.json": json.dumps(launch)})
        self.pkgs = {}
        for name in ("aiter", "other"):
            base = make_repo(tmp / name, {"k.py": f"{name} = 1\n"})
            self.pkgs[name] = {"name": name, "path": str(tmp / name), "base": base,
                               "base_tree": git(tmp / name, "rev-parse", "HEAD^{tree}")}
        (self.run / "ruler").mkdir(parents=True)
        for name in ("serve", "bench", "quality"):
            (self.run / "ruler" / f"{name}.sh").write_text("#!/bin/bash\n")
        self.evidence = tmp / "REPORT.md"
        self.evidence.write_text("admitted\n")

    def launch(self, **env):
        path = self.ws / "arbor/config.json"
        doc = json.loads(path.read_text())
        doc["server_env"].update(env)
        path.write_text(json.dumps(doc))
        git(self.ws, "commit", "-qam", "launch")

    def task(self, **over):
        doc = {
            "schema": "arbor.engine_task/1",
            "order": {"id": "w1", "master": "m1"},
            "objective": {"metric": "total_throughput", "goal": "max", "baseline": 5624.27, "best": 5624.27},
            "resources": {"tp": 8, "gpu_ids": "0,1,2,3,4,5,6,7", "port": 30000},
            "deadline": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 3600)),
            "workspace": {"path": str(self.ws), "base": self.root},
            "packages": list(self.pkgs.values()),
            "ruler": {k: f"ruler/{k}.sh" for k in ("serve", "bench", "quality")},
            "snapshot": {"outbox": "keeps", "extensions": ["packages/1"]},
        }
        doc.update(over)
        return {k: v for k, v in doc.items() if v is not None}

    def write(self, **over):
        path = self.run / "task.json"
        path.write_text(json.dumps(self.task(**over)))
        return path


DIRECTIONS = [{"id": f"m-{i}", "title": f"Direction {i}", "rank": i, "lane": "increment", "ops": [f"op{i}"]}
              for i in range(1, 11)]
