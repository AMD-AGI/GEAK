import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build
import attribution
from extract import extract


PR = "https://github.com/ROCm/aiter/pull/42"
COMMENT = PR + "#issuecomment-1"


class EvidenceTests(unittest.TestCase):
    def test_gain_scope_metric_and_cases(self):
        body = """## Target kernel latency
| rows | this PR vs main |
|---|---|
| 8 | 1.44× |
| 16 | 1.28× |
## End to end
| | c6 CI | c6 this PR | c10 CI | c10 this PR |
|---|---|---|---|---|
| P90 interactivity (tok/s/user) | 500 | 620 (+24%) | 400 | 508 (+27%) |
| output throughput per GPU | 100 | 108 (+8%) | 100 | 104 (+4%) |
"""
        d = extract("Muse Spark speed tests", [(PR, body), (COMMENT, "Model name: muse_spark")])
        self.assertEqual([e["text"] for e in d["models"]], ["Muse Spark"])
        self.assertEqual([e["text"] for e in d["kernel_gain"]], ["1.28× to 1.44×"])
        self.assertEqual([e["text"] for e in d["model_gain"]], ["+24% to +27%", "+4% to +8%"])
        gain = d["model_gain"][0]
        self.assertIn("P90 interactivity", gain["context"])
        self.assertIn("c10 this PR: +27%", gain["evidence"])
        self.assertEqual(gain["url"], PR)

    def test_models_come_from_the_lead_and_collapse_spellings(self):
        body = """Speeds up MegaMoE for DeepSeek-V4 on MI355X; served as DeepSeek-V4-Pro, image `rocm:deepseek-v4`.
## Other networks
GLM-5.2 1.07-1.21x, Qwen3.8 bit-exact.
"""
        d = extract("[ROCm] MegaMoE stage 1", [(PR, body), (COMMENT, "Also checked on Kimi-K3.1")])
        self.assertEqual(d["models"], [{"text": "DeepSeek-V4-Pro", "url": PR}])
        d = extract("[ROCm][Kimi-K3] AttnRes", [(PR, "## Setup\nKimi-K3.1-Pro FP4, image `kimi-k31`.")])
        self.assertEqual([e["text"] for e in d["models"]], ["Kimi-K3.1-Pro"])
        d = extract("[DSv4.1] Mono", [(PR, "Tuned decode.\n```\nvllm serve deepseek-ai/DeepSeek-V4.1-Flash --parser deepseek_v41\n```")])
        self.assertEqual([e["text"] for e in d["models"]], ["DeepSeek-V4.1-Flash"])
        d = extract("GLM-5.2 decode", [(PR, "Model: GLM-5.2, Kimi-K3.1")])
        self.assertEqual([e["text"] for e in d["models"]], ["GLM-5.2", "Kimi-K3.1"])

    def test_calculated_gains_keep_unit_and_direction(self):
        body = """## End to end
| Case | base output tok/s | opt output tok/s | base TTFT ms | opt TTFT ms |
|---|---|---|---|---|
| C1 | 100 | 115 | 20 | 25 |
"""
        d = extract("Benchmarks", [(PR, body)])
        self.assertEqual([e["text"] for e in d["model_gain"]], ["1.15×", "0.8×"])
        self.assertTrue(all("calculated" in e["context"] for e in d["model_gain"]))
        self.assertEqual(d["kernel_gain"], [])

    def test_gain_requires_relative_benchmark_and_honors_explicit_fields(self):
        d = extract("Run", [(PR, "Kernel perf: 23 µs\nModel perf: 110 tok/s\n## Accuracy\n| run | this PR |\n|---|---|\n| model | 97.2% |")])
        self.assertEqual((d["kernel_gain"], d["model_gain"]), ([], []))
        d = extract("Run", [(PR, "Kernel perf: 1.1×"), (COMMENT, "Kernel gain: 1.25× at 16 rows\nModel gain: not measured")])
        self.assertEqual(d["kernel_gain"], [{"text": "1.25× at 16 rows", "url": COMMENT}])
        self.assertEqual(d["model_gain"], [])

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
    def test_discovery_searches_only_pr_descriptions_in_tracked_repositories(self):
        repo = "vllm-project/vllm"

        def search(page, query):
            self.assertIn("is:pr in:body", query)
            self.assertIn("repo:" + repo, query)
            return [{"repository_url": build.API + "/repos/" + repo, "number": 46546, "pull_request": {"url": PR}},
                    {"repository_url": build.API + "/repos/" + repo, "number": 205},
                    {"repository_url": build.API + "/repos/other/repo", "number": 42, "pull_request": {"url": PR}}]

        with patch.object(attribution, "search_rows", side_effect=search):
            found = attribution.discover([repo], [{"login": "alice"}], None)
        self.assertEqual(found, {(repo, 46546)})

    def test_primary_and_coauthors_in_rendered_description(self):
        profiles = [{"id": i, "login": login} for i, login in enumerate(("menghongtao", "yueliu14", "chao-xu-spec"))]
        pr = {"html_url": PR, "user": {"login": "yueliu14"}}
        blocks = build.description_blocks(
            "<blockquote>Primary author: @chao-xu-spec</blockquote>"
            "<pre>Co-author @chao-xu-spec</pre><!-- Co-author @chao-xu-spec -->"
            "<p>Original implementation. Primary author: <a>@MengHongTao</a><br>"
            "<strong>Co-authored-by:</strong> <code>@yueliu14</code></p><p>Reviewed by @chao-xu-spec</p>"
        )
        self.assertEqual(attribution.description_authors(pr, blocks, profiles),
                         ("menghongtao", [{"login": "yueliu14", "url": PR}]))

    def test_registration_button_opens_shared_upstream_issue(self):
        self.assertEqual(build.registration_url(), "https://github.com/AMD-AGI/GEAK/issues/689")

    def test_submitted_prs_accept_only_tracked_github_links_and_deduplicate(self):
        pr = "https://github.com/sgl-project/sglang/pull/55372"
        comments = [{"body": s} for s in (pr, "  " + pr + "/files?diff=split#diff-abc\n",
                    pr.replace("/sglang/", "/SGLANG/"), "@yueliu14", None,
                    pr.replace("github.com", "github.com.example.org"),
                    pr.replace("/pull/", "/issues/"), pr.replace("sgl-project/sglang", "other/repo"),
                    pr.replace("55372", "1" * 5000), "see " + pr)]
        self.assertEqual(build.submitted_prs(comments), {("sgl-project/sglang", 55372)})

    def test_prefilled_submission_issues_are_durable_and_deduplicated(self):
        url = "https://github.com/sgl-project/sglang/pull/55372"
        title = "[Dashboard PR] sgl-project/sglang#55372"
        valid = {"title": title, "body": url, "state": "closed"}
        issues = [valid, dict(valid, state="open", title=title.lower()),
                  dict(valid, title="Regular issue", body=PR),
                  dict(valid, pull_request={"url": PR}, body=PR),
                  dict(valid, body="https://github.com/other/repo/pull/42")]
        self.assertEqual(build.submission_issues(issues) | build.submitted_prs([{"body": url}]),
                         {("sgl-project/sglang", 55372)})

    def test_missing_candidate_is_optional_but_api_failures_propagate(self):
        url = build.API + "/repos/ROCm/aiter/pulls/42"
        for status in (404, 410, 403):
            with self.subTest(status=status), patch.object(build, "urlopen", side_effect=HTTPError(url, status, "", {}, None)):
                if status in (404, 410):
                    self.assertEqual(build.page(url, allow_missing=True), (None, None))
                with self.assertRaises(RuntimeError):
                    build.page(url, allow_missing=(status == 403))

    def test_thread_members_need_a_self_comment_and_checked_confirmation(self):
        def comment(login, body, kind="User"):
            return {"body": body, "user": {"login": login, "type": kind}}

        path = "/repos/AMD-AGI/GEAK/issues/689"
        thread = {"body": "## Instructions\n- [x] @Before\n## Confirmed members\r\n- [x] @ALICE\r\n- [X] @Bob\r\n"
                          "- [ ] @Pending\n- [x] @Mentioned\n- [x] @Bot\n- [x] @NoComment\n## Archive\n- [x] @After"}
        comments = [comment("Alice", " @alice\r\n"), comment("Bob", "boB"),
                    comment("Pending", "@Pending"), comment("Stranger", "- [x] @Pending"),
                    comment("Stranger", "@Mentioned"), comment("Mentioned", "please add @Mentioned"),
                    comment("Mentioned", "@@Mentioned"), comment("Bot", "@Bot", "Bot"),
                    comment("Before", "@Before"), comment("After", "After"), {"body": "@Deleted", "user": None}]
        with patch.object(build, "page", return_value=(thread, None)) as get, \
                patch.object(build, "items", return_value=comments) as listed:
            self.assertEqual(list(build.thread_members()), ["Alice", "Bob"])
            get.assert_called_once_with(build.API + path)
            listed.assert_called_once_with(path + "/comments")
            thread["body"] = thread["body"].replace("[x] @ALICE", "[ ] @ALICE")
            comments[1]["body"] = "edited"
            self.assertEqual(list(build.thread_members()), [])
            del comments[0]
            thread["body"] = thread["body"].replace("[ ] @ALICE", "[x] @ALICE")
            self.assertEqual(list(build.thread_members()), [])

    def test_approved_issue_authors_enroll_once_and_can_be_removed(self):
        def issue(login, label="dashboard-member", **fields):
            return {"number": 690, "user": {"login": login, "type": "User"}, "labels": [{"name": label}], **fields}

        requests = [issue("Alice", state="closed", body="also add @Other"), issue("alice"),
                    issue("Bob"), issue("Pending", label="question"),
                    issue("PullAuthor", pull_request={}), issue("bot", user={"type": "Bot"}),
                    issue("deleted", user=None), issue("ThreadOwner", number=689)]
        with patch.object(build, "read_members", return_value=["Bob", "Ethan"]), \
                patch.object(build, "thread_members", return_value=["Dave", "dave", "ethan"]), \
                patch.object(build, "items", return_value=requests) as listed:
            self.assertEqual(build.registered_members(), ["Alice", "Bob", "Dave", "Ethan"])
            listed.assert_called_once_with("/repos/AMD-AGI/GEAK/issues", labels="dashboard-member", state="all")
            requests[0]["labels"] = requests[1]["labels"] = []
            self.assertEqual(build.registered_members(), ["Bob", "Dave", "Ethan"])

    def test_issue_pages_follow_next_link(self):
        with patch.object(build, "page", side_effect=[([1, 2], "next"), ([3], None)]) as get:
            self.assertEqual(list(build.items("/repos/example/repo/issues", creator="alice")), [1, 2, 3])
            self.assertIn("creator=alice", get.call_args_list[0].args[0])
            self.assertEqual(get.call_args_list[1].args, ("next",))

    def test_member_pr_index_is_paginated_and_scoped_to_tracked_repo_ids(self):
        def gql(query, variables):
            self.assertEqual(variables["login"], "Alice")
            more = variables["cursor"] is None
            nodes = [{"number": 27, "repository": {"id": "elsewhere"}}] if more else []
            nodes.append({"number": 10 if more else 11, "repository": {"id": "public-id"}})
            return {"user": {"pullRequests": {"nodes": nodes, "pageInfo": {"hasNextPage": more, "endCursor": "next"}}}}
        self.assertEqual(list(attribution.authored_prs(["Alice"], {"public-id": "ROCm/aiter"}, gql)),
                         [("ROCm/aiter", 10), ("ROCm/aiter", 11)])

    def test_states_team_credits_reviews_and_cache(self):
        repo = "ROCm/aiter"
        common = {"created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-02-01T00:00:00Z",
                  "title": "Optimize attention", "body": "Kernel: paged_attention", "comments": 1}
        pulls = {n: {**common, "number": n, "html_url": PR + str(n), "user": {"login": opener},
                     "draft": draft, "state": state, "merged_at": merged}
                 for n, opener, draft, state, merged in [
                     (1, "Outside", False, "closed", "2026-02-01T00:00:00Z"), (2, "Alice", True, "open", None),
                     (3, "Alice", False, "closed", None), (4, "Outside", False, "open", None)]}
        pulls[1]["body"] += "\nCo-author: @Alice"
        pulls[1]["base"] = {"ref": "release/next"}

        def get(url, *, allow_missing=False):
            if "/users/" in url:
                return {"login": "Alice", "id": 42}, None
            if "/pulls/" in url:
                self.assertTrue(allow_missing)
                return pulls.get(int(url.rsplit("/", 1)[-1])), None
            return {"visibility": "public", "node_id": "repo-id"}, None
        def api(path, **params):
            if path.endswith("/issues"):
                return [{"user": {"login": "Alice"}, "number": n, "pull_request": {}} for n in (2, 3)]
            if path.endswith("/reviews"):
                return [{"user": {"login": "Reviewer"}, "state": "APPROVED", "body": "",
                         "submitted_at": "2026-02-01T01:00:00Z", "html_url": PR + "#pullrequestreview-1"}]
            if "/issues/" in path:
                return [{"user": {"login": login}, "html_url": COMMENT, "created_at": "2026-02-01T00:00:00Z",
                         "body": "Model perf: " + text} for login, text in [("Alice", "105 tok/s"), ("Reviewer", "999 tok/s")]]
            return []
        with patch.object(build, "REPOS", [repo]), patch.object(build, "page", side_effect=get), \
                patch.object(build, "items", side_effect=api), \
                patch.object(build, "authored_prs", return_value=[]), \
                patch.object(build, "discover", return_value={(repo, 2), (repo, 4)}):
            stale = {PR + "4": {"repo": repo, "number": 4, "author": "Outside",
                                "co_authors": [{"login": "Alice", "url": PR + "/commits/old"}]}}
            submitted = build.submitted_prs([{"body": "https://github.com/ROCm/aiter/pull/1"},
                                             {"body": "https://github.com/ROCm/aiter/pull/999"}])
            rows = build.collect(["alice"], stale, submitted)
            self.assertEqual({r["number"]: r["state"] for r in rows}, {1: "merged", 2: "draft"})
            merged = next(r for r in rows if r["number"] == 1)
            self.assertEqual(merged["author"], "Outside")
            self.assertEqual(merged["base_branch"], "release/next")
            self.assertEqual([c["login"] for c in merged["co_authors"]], ["Alice"])
            self.assertEqual(merged["details"]["model_perf"], [{"text": "105 tok/s", "url": COMMENT}])
            self.assertEqual([e["kind"] for e in merged["reviews"]], ["commented", "approved"])
            cache = {r["url"]: r for r in rows}
            with patch.object(build, "extract", side_effect=AssertionError("unexpected re-extraction")):
                self.assertEqual(build.collect(["alice"], cache), rows)
            pulls[2]["draft"], pulls[3]["state"] = False, "open"
            current = build.collect(["alice"], cache)
            self.assertEqual({r["number"]: r["state"] for r in current},
                             {1: "merged", 2: "submitted", 3: "submitted"})
            self.assertEqual(build.collect([], cache), [])

    def test_author_identity_and_false_positive_mentions(self):
        profile = {"id": 7, "login": "Alice", "name": "Alice Smith", "email": "a@example.com"}
        examples = [
            ("Co-authored-by: Alice Smith <a@example.com>", True),
            ("@Alice reviewed this.\n> Co-authored-by: @Alice\n```\nCo-authored-by: @Alice\n```", False),
            ("Co-authored-by: Alice Smith <other@example.com>", False),
            ("CO-AUTHORED-BY: @aLiCe <unknown@example.com>", True),
            ("Co-authored-by: Person <7+alice@users.noreply.github.com>", True),
            ("We measured decode. co-author @Alice", True),
            ("Includes work by Alice (credited with Co-authored-by) on the target layer.", True),
            ("The PR description lists Alice as a co-author.", True),
            ("Co-authors: @Outside and @Alice", True),
            ("<!-- Co-author @Alice -->\n    Co-author @Alice", False),
        ]
        for body, expected in examples:
            with self.subTest(body=body):
                opener, credits = attribution.description_authors(
                    {"user": {"login": "Bob"}, "html_url": PR, "body": body}, [], [profile])
                self.assertEqual(opener, "Bob")
                self.assertEqual(credits, [{"login": "Alice", "url": PR}] if expected else [])

    def test_metric_rows_include_token_throughput_latency_and_ttft(self):
        body = """## Benchmark (concurrency 64)
| Metric | Base | Opt | Delta |
|---|---|---|---|
| Output throughput | 100 | 110 tok/s | +10% |
| E2E latency | 50 | 45 ms | -10% |
| Median TTFT | 40 | 32 ms | -20% |
"""
        d = extract("Benchmarks", [(PR, body)])
        self.assertEqual([(x["context"], x["text"]) for x in d["model_gain"]],
                         [("Output throughput", "+10%"), ("E2E latency", "-10%"), ("Median TTFT", "-20%")])
        self.assertEqual(d["kernel_gain"], [])
        self.assertIn("110 tok/s", d["model_gain"][0]["evidence"])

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
