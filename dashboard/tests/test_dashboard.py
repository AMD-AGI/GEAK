import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build
from extract import extract


PR = "https://github.com/ROCm/aiter/pull/42"
COMMENT = PR + "#issuecomment-1"


class EvidenceTests(unittest.TestCase):
    def test_scope_provenance_and_placeholders(self):
        body = """## Summary
Qwen3 uses the paged attention kernel during decode.
<!-- Kernel perf: 300x faster -->
The optimized kernel is 1.4x faster (end-to-end throughput improved by 9%).
Projected kernel speedup is 2.5x.
"""
        data = extract("Attention optimization", [(PR, body), (COMMENT, "Model perf: 110 tok/s at TP8\nStage: N/A")])
        self.assertEqual([v["text"] for v in data["kernels"]], ["paged attention"])
        self.assertEqual(data["model_kernel"][0]["url"], PR)
        self.assertEqual([v["text"] for v in data["kernel_perf"]], ["The optimized kernel is 1.4x faster"])
        self.assertEqual(data["model_perf"][-1], {"text": "110 tok/s at TP8", "url": COMMENT})
        self.assertEqual([v["text"] for v in data["stages"]], ["decode"])
        self.assertEqual(data["summary"], "Qwen3 uses the paged attention kernel during decode.")

    def test_scoped_html_log_and_markdown_table(self):
        body = """<h2>Verification</h2><h3>Kernels</h3><p>bench: speedup best 1.32x</p>
<h2>End to end</h2><p>Not measured.</p>"""
        comment = """## End to end
### TP8 / concurrency 16
| model | baseline tok/s | optimized tok/s |
|---|---|---|
| Qwen3 | 100 | 115 |
"""
        data = extract("Add _gqa_sparse_fwd_kernel", [(PR, body), (COMMENT, comment)])
        self.assertIn("_gqa_sparse_fwd_kernel", [v["text"] for v in data["kernels"]])
        self.assertIn("1.32x", data["kernel_perf"][0]["text"])
        self.assertEqual(len(data["model_perf"]), 1)
        self.assertIn("TP8 / concurrency 16", data["model_perf"][0]["text"])
        self.assertEqual(data["model_perf"][0]["url"], COMMENT)

    def test_unscoped_measurements_and_unrelated_model_kernel(self):
        data = extract("Benchmark", [(PR, "Model: Qwen3\nKernel: op_v2\nFaster by 20%.\n")])
        for key in ("kernel_perf", "model_perf", "model_kernel"):
            self.assertEqual(data[key], [])


class BuildTests(unittest.TestCase):
    def test_registration_editor_matches_build_branch(self):
        with patch.dict(build.os.environ, {"DASHBOARD_ROSTER_REPO": "AMD-AGI/GEAK", "DASHBOARD_ROSTER_BRANCH": "main"}):
            self.assertEqual(build.registration_url(), "https://github.com/AMD-AGI/GEAK/edit/main/dashboard/members.json")
        with patch.dict(build.os.environ, {"DASHBOARD_ROSTER_REPO": "contributor/GEAK", "DASHBOARD_ROSTER_BRANCH": "feat/new-page"}):
            self.assertEqual(build.registration_url(), "https://github.com/contributor/GEAK/edit/feat/new-page/dashboard/members.json")
        with patch.dict(build.os.environ, clear=True), patch.object(
            build.subprocess, "check_output", side_effect=["origin/dashboard/upstream-pr-tracker\n", "https://github.com/AMD-AGI/GEAK.git\n"]
        ):
            self.assertEqual(build.registration_url(), "https://github.com/AMD-AGI/GEAK/edit/dashboard/upstream-pr-tracker/dashboard/members.json")

    def test_issue_pages_follow_next_link(self):
        with patch.object(build, "page", side_effect=[([1, 2], "next"), ([3], None)]) as get:
            self.assertEqual(list(build.items("/repos/example/repo/issues", creator="alice")), [1, 2, 3])
            self.assertIn("creator=alice", get.call_args_list[0].args[0])
            self.assertEqual(get.call_args_list[1].args, ("next",))

    def test_states_author_and_cache(self):
        base = {"user": {"login": "Alice"}, "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-02-01T00:00:00Z", "title": "Optimize attention",
                "body": "Kernel: paged_attention", "comments": 1, "closed_at": None}
        issues = [
            {**base, "number": n, "html_url": PR + str(n), "state": state,
             "pull_request": {"merged_at": merged}} for n, state, merged in
            [(1, "closed", "2026-02-01T00:00:00Z"), (2, "open", None), (3, "closed", None)]]
        issues += [base, {**issues[0], "user": {"login": "outsider"}}]

        def api(path, **options):
            if path.endswith("/comments"):
                return [{"user": {"login": login}, "html_url": COMMENT, "body": "Model perf: " + text}
                        for login, text in [("Alice", "105 tok/s"), ("someone-else", "999 tok/s")]]
            return issues

        def metadata(url):
            return ({"login": "Alice"} if "/users/" in url else {"visibility": "public"}), None

        with patch.object(build, "REPOS", ["ROCm/aiter"]), patch.object(build, "page", side_effect=metadata), \
                patch.object(build, "items", side_effect=api) as calls:
            first = build.collect(["alice"], {})
            self.assertEqual({p["state"] for p in first}, {"open", "merged", "closed"})
            self.assertEqual(len(first), 3)
            self.assertEqual(first[0]["details"]["model_perf"], [{"text": "105 tok/s", "url": COMMENT}])
            calls.reset_mock()
            cache = {p["url"]: p for p in first}
            self.assertEqual(build.collect(["alice"], cache), first)
            self.assertEqual(calls.call_count, 1)
            issues[2]["state"] = "open"  # Closed PR reopened upstream.
            self.assertTrue(all(p["state"] != "closed" for p in build.collect(["alice"], cache)))
            self.assertEqual(build.collect([], cache), [])

    def test_member_validation_and_literal_json(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            roster = root / "members.json"
            for contents in ('["user", "User"]', '["bad/login"]', '{"users": []}'):
                roster.write_text(contents)
                with self.assertRaises(ValueError):
                    build.read_members(roster)
            snapshot = {"prs": ["</script><i>literal</i>"]}
            build.write_site(snapshot, root)
            html = (root / "index.html").read_text()
            self.assertNotIn("</script><i>literal", html)
            self.assertEqual(json.loads((root / "data/prs.json").read_text()), snapshot)


if __name__ == "__main__":
    unittest.main()
