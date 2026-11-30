# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise shared Wiki reads and writes against a private Git remote, without network or GPUs."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

STAGES = Path(__file__).resolve().parents[1] / "stages"
LOOKUP = STAGES / "research/kernelwiki-lookup/lookup.sh"
PUBLISH = STAGES / "learn/kernelwiki-update/publish.sh"
BRANCH = "agent/kernel-level-lean"


class WikiTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.remote = self.root / "wiki.git"
        self.env = dict(os.environ, KERNELWIKI_REPO=str(self.remote), KERNELWIKI_BRANCH=BRANCH,
                        GIT_AUTHOR_NAME="Wiki Fixture", GIT_AUTHOR_EMAIL="wiki@example.invalid",
                        GIT_COMMITTER_NAME="Wiki Fixture", GIT_COMMITTER_EMAIL="wiki@example.invalid")
        self.env.pop("KERNELWIKI_REVISION", None)
        self.cmd("git", "init", "--bare", "-q", self.remote)
        seed = self.root / "seed"
        self.cmd("git", "init", "-q", "-b", BRANCH, seed)
        (seed / "AGENTS.md").write_text("# Operator router\n")
        (seed / "knowledge/general").mkdir(parents=True)
        (seed / "knowledge/general/timing.md").write_text("# Timing\n")
        tools = seed / "tools/agent"
        tools.mkdir(parents=True)
        (tools / "build_cards.py").touch()
        (tools / "lint.py").write_text(
            'from pathlib import Path\n'
            'assert "INVALID" not in Path("knowledge/general/timing.md").read_text()\n')
        self.cmd("git", "add", ".", cwd=seed)
        self.cmd("git", "commit", "-qm", "Seed Wiki fixture", cwd=seed)
        self.cmd("git", "push", "-q", self.remote, "HEAD:refs/heads/" + BRANCH, cwd=seed)
        self.base = self.tip()

    def cmd(self, *args, cwd=None, env=None, check=True):
        return subprocess.run(args, cwd=cwd, env=self.env if env is None else env,
                              text=True, capture_output=True, check=check)

    def tip(self):
        return self.cmd("git", "--git-dir", self.remote, "rev-parse", BRANCH).stdout.strip()

    def commit_note(self, repo, note):
        (repo / "knowledge/general/timing.md").write_text("# Timing\n" + note + "\n")
        self.cmd("git", "commit", "-qam", "Update timing evidence", cwd=repo)
        return self.cmd("git", "rev-parse", "HEAD", cwd=repo).stdout.strip()

    def test_other_agent_can_read_publication_and_fixed_read_is_unchanged(self):
        author = self.root / "first agent"
        self.cmd("bash", LOOKUP, author)
        revision = self.commit_note(author, "Check the slowest producer")
        self.assertIn(revision, self.cmd("bash", PUBLISH, author).stdout)
        self.assertIn("already present", self.cmd("bash", PUBLISH, author).stdout)
        reader = self.cmd("bash", LOOKUP, self.root / "second agent", "slowest producer")
        self.assertIn("knowledge/general/timing.md", reader.stdout)
        self.assertIn(revision, reader.stdout)
        pinned = self.root / "control"
        lookup = self.cmd("bash", LOOKUP, pinned, "slowest producer",
                          env=dict(self.env, KERNELWIKI_REVISION=self.base))
        self.assertIn(self.base, lookup.stdout)
        self.assertNotIn("timing.md", lookup.stdout)
        self.assertNotEqual(self.cmd("bash", PUBLISH, pinned, check=False).returncode, 0)
        self.assertEqual(self.tip(), revision)

    def test_invalid_or_conflicting_update_preserves_remote_and_local_work(self):
        first, second = self.root / "first", self.root / "second"
        for repo in (first, second):
            self.cmd("bash", LOOKUP, repo)
        self.commit_note(first, "INVALID")
        self.assertNotEqual(self.cmd("bash", PUBLISH, first, check=False).returncode, 0)
        self.assertEqual(self.tip(), self.base)
        winner = self.commit_note(second, "Independent measurement")
        self.cmd("bash", PUBLISH, second)
        pending = self.commit_note(first, "Different measurement")
        conflict = self.cmd("bash", PUBLISH, first, check=False)
        self.assertNotEqual(conflict.returncode, 0)
        self.assertIn("Concurrent Wiki update", conflict.stderr)
        self.assertEqual(self.tip(), winner)
        self.assertEqual(self.cmd("git", "rev-parse", "HEAD", cwd=first).stdout.strip(), pending)


if __name__ == "__main__":
    unittest.main()
