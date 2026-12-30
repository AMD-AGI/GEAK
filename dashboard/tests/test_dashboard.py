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
import llm


PR = "https://github.com/ROCm/aiter/pull/42"
COMMENT = PR + "#issuecomment-1"


def llm_reply(**fields):
    return {"content": [{"type": "tool_use", "name": "record_pr", "input": {
        "summary": "s", "models": [], "kernels": [], "stages": [], "kernel_gains": [], "model_gains": [], **fields}}]}


def gain(**fields):
    return {"metric": "P90 interactivity", "reported": "+13.5%", "form": "change", "lower_is_better": False, "low": 13.5, "high": 13.5, "versus": "", "workload": "c1024",
            "quote": "+13.5% P90 interactivity at c1024", "source": 0, "family": "Interactivity", **fields}


class LlmTests(unittest.TestCase):
    def test_keeps_every_grounded_result(self):
        body = "Ours vs stock: c1024 +13.5% P90 interactivity at c1024, TPOT p90 31.75 → 27.98 ms."
        reply = llm_reply(models=["DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash"], model_gains=[
            gain(),
            gain(metric="TPOT p90 (calculated)", reported="−11.9%", values="31.75 → 27.98 ms", lower_is_better=True, low=-11.9, high=-11.9,
                 quote="TPOT p90 31.75 → 27.98 ms", family="TPOT"),
            gain(reported="+40%", low=40, high=40, quote="+40% interactivity"),  # not in the source
            gain(quote="+13.5% P90 interactivity", source=3)])  # no such source
        sent = []
        d = llm.extract("MegaMoE", [(PR, body)], request=lambda payload: sent.append(payload) or reply)
        self.assertIn("untrusted", sent[0]["system"])
        self.assertEqual(sent[0]["tool_choice"]["name"], "record_pr")
        self.assertEqual([m["text"] for m in d["models"]], ["DeepSeek-V4.1-Flash"])
        self.assertEqual([(g["family"], g["text"]) for g in d["model_gain"]], [("Interactivity", "13.5%"), ("TPOT", "13.5%")])
        self.assertEqual(d["model_gain"][1]["values"], "31.75 → 27.98 ms")
        self.assertEqual(d["model_gain"][0]["benchmark"], "c1024")
        self.assertEqual(llm.metric_uplifts(d["model_gain"]), {"p90_uplift": 13.5, "throughput_uplift": None})

    def test_p90_and_throughput_have_independent_geomeans(self):
        p90 = {"family": "Interactivity", "context": "p90 interactivity", "uplift": -10.0}
        throughput = {"family": "Token throughput", "uplift": 44.0}
        others = [{"family": "TTFT", "context": "TTFT p90", "uplift": 102.0},
                  {"family": "Interactivity", "context": "P50 interactivity", "uplift": 31.0},
                  {"family": "Request throughput", "uplift": 5.0}]
        self.assertEqual(llm.metric_uplifts(others), {"p90_uplift": None, "throughput_uplift": None})
        self.assertEqual(llm.metric_uplifts(others + [p90, throughput, {**throughput, "uplift": 0}]),
                         {"p90_uplift": -10.0, "throughput_uplift": 20.0})
        self.assertEqual(llm.metric_uplifts([{**p90, "scope": "check"}, {**throughput, "scope": "target"}]),
                         {"p90_uplift": None, "throughput_uplift": 44.0})

    def test_one_favourable_case_does_not_stand_for_the_pr(self):
        # sgl-amd-mono#341: a subset of requests at C1 read +69.9% while the other P90 cases sit far lower.
        p90 = [{"family": "Interactivity", "context": "P90 tok/s/user", "uplift": u} for u in (43.7, 32.6, 5.2, -1.0, 57.5)]
        alone = {"family": "Interactivity", "context": "P90 tok/s/user of requests that run alone", "text": "66.6–69.9%",
                 "uplift": 69.9}  # read before uplift_low existed
        tput = [{"family": "Token throughput", "context": "tok/s/GPU", "uplift": u} for u in (35.9, 18.1, 28.5, 29.7, 39.9)]
        self.assertEqual(llm.uplift_bounds(alone), (66.6, 69.9))
        self.assertEqual(llm.metric_uplifts(p90 + [alone] + tput), {"p90_uplift": 31.9, "throughput_uplift": 30.2})
        # A range counts at its geometric middle; the low end of a kernel range comes back as a percent.
        self.assertEqual(llm.metric_uplifts([{"family": "Token throughput", "text": "14.1–46.0%", "uplift": 46.0}]),
                         {"p90_uplift": None, "throughput_uplift": 29.1})
        self.assertEqual(llm.uplift_bounds({"text": "1.28–1.44×", "uplift": 44.0}), (28.0, 44.0))
        self.assertEqual(llm.uplift_bounds({"text": "−3.0–6.5%", "uplift": 6.5}), (-3.0, 6.5))
        self.assertEqual(llm.uplift_bounds({"text": "−3.0%", "uplift": -3.0}), (-3.0, -3.0))

    def test_only_target_workloads_stand_for_the_pr(self):
        # sglang#58234: the tuned rows alone and the EP check are listed but do not count.
        body = ("tp8_c16 rows only p90 +3.0%. tp8_c16 PR p90 +7.4%, tp8_c32 PR p90 +9.2%, tp8_c48 PR p90 +10.3%. "
                "dep8_c128 (EP) check p90 +4.5%.")
        cases = [("+3.0%", 3.0, "ablation"), ("+7.4%", 7.4, "target"), ("+9.2%", 9.2, "target"), ("+10.3%", 10.3, "target"),
                 ("+4.5%", 4.5, "check")]
        reply = llm_reply(model_gains=[gain(reported=r, low=u, high=u, quote=f"p90 {r}", scope=scope) for r, u, scope in cases])
        d = llm.extract("t", [(PR, body)], request=lambda _: reply)
        self.assertEqual([g["scope"] for g in d["model_gain"]], ["ablation", "target", "target", "target", "check"])
        self.assertEqual(llm.metric_uplifts(d["model_gain"])["p90_uplift"], 9.0)  # (1.074 × 1.092 × 1.103)^(1/3) − 1
        # Without a target result (or a scope at all), every result counts.
        self.assertEqual(llm.metric_uplifts([{**g, "scope": "check"} for g in d["model_gain"]]),
                         llm.metric_uplifts([{k: v for k, v in g.items() if k != "scope"} for g in d["model_gain"]]))
        self.assertIn("scope", llm.SCHEMA["properties"]["model_gains"]["items"]["required"])

    def test_quotes_must_come_from_the_cited_comment(self):
        reply = llm_reply(kernel_gains=[gain(metric="kernel", reported="1.3×", form="speedup", low=1.3, high=1.3, quote="1.3x faster", source=1)])
        d = llm.extract("t", [(PR, "body"), (COMMENT, "The kernel is **1.3x faster** on MI355X.")], request=lambda _: reply)
        self.assertEqual(d["kernel_gain"][0]["url"], COMMENT)
        d = llm.extract("t", [(PR, "body"), (COMMENT, "The kernel is faster.")], request=lambda _: reply)
        self.assertEqual(d["kernel_gain"], [])

    def test_gains_read_as_kernel_speedup_or_e2e_percent(self):
        self.assertEqual(llm.shown(1.28, 1.444, True), "1.28–1.44×")
        self.assertEqual(llm.shown(1.117, 1.117, False), "11.7%")
        self.assertEqual(llm.shown(0.97, 1.065, False), "−3.0–6.5%")
        reply = llm_reply(kernel_gains=[gain(metric="latency", form="speedup", low=1.44, high=1.28, quote="1.28x to 1.44x")])
        d = llm.extract("t", [(PR, "1.28x to 1.44x")], request=lambda _: reply)
        self.assertEqual([d["kernel_gain"][0][k] for k in ("text", "uplift_low", "uplift")], ["1.28–1.44×", 28.0, 44.0])

    def test_author_wording_sets_the_direction(self):
        # "63-64% ITL improvement" is already larger-is-better; "TTFT −50%" on a time metric is 2× faster.
        self.assertAlmostEqual(llm.speedup("improvement", 63, True), 1.63)
        self.assertAlmostEqual(llm.speedup("change", -50, True), 2.0)
        self.assertAlmostEqual(llm.speedup("change", 13.5, False), 1.135)
        self.assertAlmostEqual(llm.speedup("change", 10, True), 1 / 1.1)
        self.assertAlmostEqual(llm.speedup("speedup", 0.75, True), 0.75)
        reply = llm_reply(model_gains=[gain(metric="ITL", form="improvement", lower_is_better=True, low=63, high=64,
                                            family="Inter-token latency", quote="63-64% ITL improvement")])
        d = llm.extract("t", [(PR, "we see 63-64% ITL improvement")], request=lambda _: reply)
        self.assertEqual(d["model_gain"][0]["text"], "63.0–64.0%")

    def test_one_chip_per_model_and_baseline_kept(self):
        reply = llm_reply(models=["DeepSeek-V4", "DeepSeek-V4-Pro", "GLM-5.2-MXFP4", "GLM-5.2", "Qwen3.5-397B-A17B-FP8"],
                          model_gains=[gain(versus="spec decoding off")])
        d = llm.extract("t", [(PR, "+13.5% P90 interactivity at c1024")], request=lambda _: reply)
        self.assertEqual([m["text"] for m in d["models"]], ["DeepSeek-V4-Pro", "GLM-5.2", "Qwen3.5-397B-A17B"])
        self.assertEqual(d["model_gain"][0]["versus"], "spec decoding off")

    def test_missing_or_truncated_tool_call_fails_the_scan(self):
        with self.assertRaises(llm.ExtractionError):
            llm.extract("t", [(PR, "")], request=lambda _: {"content": [{"type": "text", "text": "{}"}]})
        with self.assertRaises(llm.ExtractionError):
            llm.extract("t", [(PR, "")], request=lambda _: {**llm_reply(), "stop_reason": "max_tokens"})


class BuildTests(unittest.TestCase):
    def test_ranked_orders_by_p90_then_update_time_with_missing_last(self):
        rows = [{"repo": "r", "number": i, "updated_at": day, "p90_uplift": p90, "throughput_uplift": throughput}
                for i, (day, p90, throughput) in enumerate([
                    ("2026-12-29", None, 100), ("2026-12-27", -3, None), ("2026-12-28", 0, None),
                    ("2026-12-27", 20, 0), ("2026-12-28", 20, -5), ("2026-12-26", None, None)])]
        self.assertEqual([row["number"] for row in build.ranked(rows)], [4, 3, 2, 1, 0, 5])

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

    def test_mention_required_members_are_checked_in_their_own_section_of_the_thread(self):
        body = ("## Confirmed members\n- [x] @Alice\n- [x] @Bob\n## GEAK mention required\n- [x] @Bob\n"
                "- [ ] @Carol\n- [X] @Dave\n## Archive\n- [x] @Erin")
        issues = [{"number": 7, "body": "## GEAK mention required\n- [x] @Frank"},
                  {"number": build.REGISTRATION_ISSUE, "body": body}]
        self.assertEqual(build.mention_required_members(issues), {"bob", "dave"})
        self.assertEqual(build.confirmed_members(body), {"alice", "bob"})
        self.assertEqual(build.mention_required_members(issues[:1]), set())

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
        def read(title, sources):
            perf = [{"text": "+5%", "url": url, "uplift": 5.0, "family": "Token throughput"} for url, text in sources
                    if "105" in text and sources[0][0] == PR + "1"]
            return {"summary": title, "models": [], "kernel_gain": [], "model_gain": perf, "sources": sources,
                    "extractor": build.extractor()}
        with patch.object(build, "REPOS", [repo]), patch.object(build, "page", side_effect=get), \
                patch.object(build, "items", side_effect=api), patch.object(build, "extract", side_effect=read), \
                patch.object(build, "authored_prs", return_value=[]), \
                patch.object(build, "discover", return_value={(repo, 2), (repo, 4)}):
            stale = {PR + "4": {"repo": repo, "number": 4, "author": "Outside",
                                "co_authors": [{"login": "Alice", "url": PR + "/commits/old"}]}}
            submitted = build.submitted_prs([{"body": "https://github.com/ROCm/aiter/pull/1"},
                                             {"body": "https://github.com/ROCm/aiter/pull/999"}])
            rows = build.collect(["alice"], stale, submitted)
            # PR 2 is a draft, so it is not counted yet.
            self.assertEqual({r["number"]: r["state"] for r in rows}, {1: "merged"})
            merged = next(r for r in rows if r["number"] == 1)
            self.assertEqual(merged["author"], "Outside")
            self.assertEqual(merged["base_branch"], "release/next")
            self.assertEqual([c["login"] for c in merged["co_authors"]], ["Alice"])
            # The LLM reads the description and the authors' comments, never a reviewer's.
            self.assertEqual([url for url, _ in merged["details"]["sources"]], [PR + "1", COMMENT])
            self.assertEqual([r["number"] for r in rows], [1])
            self.assertEqual(merged["throughput_uplift"], 5.0)
            self.assertEqual([e["kind"] for e in merged["reviews"]], ["commented", "approved"])
            cache = {r["url"]: r for r in rows}
            with patch.object(build, "extract", side_effect=AssertionError("unexpected re-extraction")):
                self.assertEqual(build.collect(["alice"], cache), rows)
            # A new review or a state change refreshes the row without reading the PR again.
            pulls[1]["updated_at"] = "2026-03-01T00:00:00Z"
            with patch.object(build, "extract", side_effect=AssertionError("unexpected re-extraction")):
                self.assertEqual(build.collect(["alice"], cache)[0]["updated_at"], "2026-03-01T00:00:00Z")
            # An edited description is read again.
            pulls[1]["body"] += "\nModel gain: +5% output tok/s"
            with patch.object(build, "extract", side_effect=read) as reread:
                build.collect(["alice"], cache)
            self.assertEqual([c.args[1][0][0] for c in reread.call_args_list], [PR + "1"])
            pulls[1]["body"] = pulls[1]["body"].rsplit("\n", 1)[0]
            pulls[2]["draft"], pulls[3]["state"] = False, "open"
            current = build.collect(["alice"], cache)
            self.assertEqual({r["number"]: r["state"] for r in current},
                             {1: "merged", 2: "submitted", 3: "submitted"})
            self.assertEqual(build.collect([], cache), [])
            with patch.object(build, "extractor", return_value="another-model v2"):
                self.assertEqual(len(build.collect(["alice"], cache, read=False)), 3)
            with patch.object(build, "extractor", return_value="another-model v2"), \
                    patch.object(build, "extract", side_effect=llm.ExtractionError("down")):
                # A failed reading keeps the PR's previous one, and fails the scan only for a PR never read.
                with self.assertRaises(llm.ExtractionError):
                    build.collect(["alice"], cache)
                pulls[3]["state"] = "closed"
                # PR 2 was first read once it left draft, in `current`.
                read_before = {r["url"]: r for r in current}
                self.assertEqual({r["number"]: r["throughput_uplift"] for r in build.collect(["alice"], read_before)},
                                 {1: 5.0, 2: None})

    def test_new_prs_and_mention_required_members_count_only_prs_that_name_geak(self):
        repo = "ROCm/aiter"
        common = {"created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-02-01T00:00:00Z", "title": "Fuse MoE",
                  "draft": False, "state": "open", "merged_at": None, "comments": 0, "user": {"login": "Alice"}}
        pulls = {1: {"body": "Faster MoE"}, 2: {"body": "Kernels generated by GEAK."},
                 3: {"body": "Faster MoE", "comments": 2}, 4: {"body": "Faster MoE\nCo-author: @Bob"},
                 5: {"body": "Faster MoE", "user": {"login": "Bob"}}, 6: {"body": "Tuned with geak-x"},
                 7: {"body": "Uses geakish names", "comments": 1},
                 # From the cutoff on, every PR needs a mention, whoever is credited.
                 8: {"body": "Faster MoE", "user": {"login": "Bob"}, "created_at": "2026-12-16T00:00:00Z"},
                 9: {"body": "By GEAK", "user": {"login": "Bob"}, "created_at": "2026-12-16T00:00:00Z"},
                 10: {"body": "Faster MoE", "user": {"login": "Bob"}, "created_at": "2026-12-15T23:59:59Z"},
                 # The title alone can name GEAK, as a word.
                 11: {"body": "Faster MoE", "title": "[GEAK] Fuse MoE"}, 12: {"body": "Faster MoE", "title": "Fuse geakish MoE"}}
        pulls = {n: {**common, **pr, "number": n, "html_url": PR + str(n)} for n, pr in pulls.items()}

        def get(url, *, allow_missing=False):
            if "/users/" in url:
                login = url.rsplit("/", 1)[-1]
                return {"login": login, "id": len(login)}, None
            if "/pulls/" in url:
                return pulls.get(int(url.rsplit("/", 1)[-1])), None
            return {"visibility": "public", "node_id": "repo-id"}, None
        def api(path, **params):
            if path.endswith("/issues/3/comments"):
                return [{"user": {"login": login}, "html_url": COMMENT, "created_at": "2026-02-01T00:00:00Z",
                         "body": text} for login, text in [("Reviewer", "Was this GEAK?"), ("Alice", "Yes, GEAK output.")]]
            if path.endswith("/issues/7/comments"):
                return [{"user": {"login": "Reviewer"}, "html_url": COMMENT, "created_at": "2026-02-01T00:00:00Z",
                         "body": "Is this GEAK?"}]
            return []
        with patch.object(build, "REPOS", [repo]), patch.object(build, "page", side_effect=get), \
                patch.object(build, "items", side_effect=api), patch.object(build, "authored_prs", return_value=[]), \
                patch.object(build, "discover", return_value={(repo, n) for n in pulls}):
            rows = build.collect(["Alice", "Bob"], {}, read=False, mention_required={"alice"})
            # Bob is not mention-required, so his credit counts PRs 4 and 5. A reviewer's mention does not count.
            self.assertEqual(sorted(r["number"] for r in rows), [2, 3, 4, 5, 6, 9, 10, 11])
            self.assertEqual(sorted(r["number"] for r in build.collect(["Alice", "Bob"], {}, read=False)),
                             [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12])

        record = {"url": "https://github.com/Inferact/moo/pull/73", "repo": "Inferact/vllm", "number": 73,
                  "title": "Fuse MoE", "author": "alice", "co_authors": [], "state": "submitted",
                  "created_at": "2026-12-01T08:00:00Z", "merged_at": None, "updated_at": "2026-12-01T08:00:00Z",
                  "base_branch": None, "description": "Faster MoE", "models": None}
        entries = [record, {**record, "url": record["url"] + "4", "description": "Generated by GEAK"},
                   {**record, "url": record["url"] + "5", "title": "[GEAK] Fuse MoE"}]
        rows = build.collect_private(entries, ["alice"], {}, read=False, mention_required={"alice"})
        self.assertEqual(sorted(r["url"] for r in rows), [record["url"] + "4", record["url"] + "5"])
        late = {**record, "created_at": "2026-12-16T08:00:00Z"}
        self.assertEqual(build.collect_private([late], ["alice"], {}, read=False), [])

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

    def test_member_pr_index_skips_entries_behind_saml(self):
        blocked = {"data": {"user": {"pullRequests": {"nodes": [None, {"number": 5, "repository": {"id": "repo-id"}}],
                                                      "pageInfo": {"hasNextPage": False}}}},
                   "errors": [{"type": "FORBIDDEN", "message": "Resource protected by organization SAML enforcement."}]}
        with patch.object(build, "page", return_value=(blocked, None)):
            self.assertEqual(list(attribution.authored_prs(["alice"], {"repo-id": "ROCm/aiter"}, build.graphql)),
                             [("ROCm/aiter", 5)])
        with patch.object(build, "page", return_value=({"data": None, "errors": [{"message": "Bad query"}]}, None)):
            with self.assertRaises(RuntimeError):
                build.graphql("q", {})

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


    def test_private_prs_are_validated_credited_and_read_from_their_description(self):
        record = {"url": "https://github.com/Inferact/moo/pull/73/files", "title": "Fuse MoE", "author": "Alice",
                  "co_authors": ["bob", "carol"], "state": "merged", "created_at": "2026-12-01T08:00:00Z",
                  "merged_at": "2026-12-05T08:00:00Z", "description": "TPUT +10% on DeepSeek-V4"}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "private-prs.json"
            for bad in ({"url": "https://github.com/ROCm/aiter/pull/1"}, {"state": "open"}, {"author": "@alice"},
                        {"created_at": "2026-12-01"}, {"state": "submitted"}, {"title": " "},
                        {"state": "draft", "merged_at": None}, {"models": "MiniMax-M4"}, {"models": [""]}):
                path.write_text(json.dumps([{**record, **bad}]))
                with self.assertRaises(ValueError):
                    build.read_private_prs(path)
            path.write_text(json.dumps([record, {**record, "url": "https://github.com/Inferact/moo/pull/74",
                                                 "author": "mallory", "co_authors": [], "state": "submitted",
                                                 "merged_at": None}]))
            entries = build.read_private_prs(path)
            path.write_text(json.dumps([{**record, "state": "open", "merged_at": None}]))
            self.assertEqual(build.read_private_prs(path)[0]["state"], "submitted")
        self.assertEqual(entries[0]["url"], "https://github.com/Inferact/moo/pull/73")
        self.assertEqual(entries[0]["repo"], "Inferact/vllm")  # the display name; the link keeps moo
        self.assertEqual(entries[0]["updated_at"], "2026-12-05T08:00:00Z")
        details = {"summary": "s", "models": [], "kernels": [], "stages": [], "kernel_gain": [],
                   "model_gain": [{"uplift": 10.0, "family": "Token throughput"}], "extractor": llm.extractor()}
        with patch.object(build, "extract", return_value=details) as extract:
            rows = build.collect_private(entries, ["alice", "Bob"], {})
            extract.assert_called_once_with("Fuse MoE", [(entries[0]["url"], "TPUT +10% on DeepSeek-V4")])
            # A cached reading of unchanged text is reused without another LLM call.
            build.collect_private(entries, ["alice", "Bob"], {rows[0]["url"]: rows[0]})
            self.assertEqual(extract.call_count, 1)
        self.assertEqual(len(rows), 1)  # mallory is not registered
        row = rows[0]
        self.assertEqual((row["author"], row["co_authors"]), ("alice", [{"login": "Bob", "url": row["url"]}]))
        self.assertEqual((row["state"], row["private"], row["throughput_uplift"]), ("merged", True, 10.0))
        # Model names given in the record replace the LLM's reading.
        with patch.object(build, "extract", return_value={**details, "models": [{"text": "Other", "url": "u"}]}):
            named = build.collect_private([{**entries[0], "models": ["MiniMax-M4", "MiniMax-M4"]}], ["alice"], {})[0]
        self.assertEqual(named["details"]["models"], [{"text": "MiniMax-M4", "url": entries[0]["url"]}])
        self.assertNotIn("models", named)
        self.assertEqual(rows[0]["details"]["models"], [])  # no names given: the LLM's reading stays

    def test_private_records_submitted_as_issues_need_a_credited_registered_submitter(self):
        record = {"url": "https://github.com/Inferact/moo/pull/73", "title": "Fuse MoE", "author": "alice",
                  "co_authors": ["bob"], "state": "submitted", "created_at": "2026-12-01T08:00:00Z"}

        def issue(number, login, body, updated, title="[Dashboard PR] Inferact/moo#73"):
            return {"number": number, "title": title, "user": {"login": login}, "body": body, "updated_at": updated}
        issues = [
            issue(1, "Bob", "```json\n" + json.dumps(record) + "\n```", "2026-12-02T00:00:00Z"),
            # Later edits win; a registered member who is not credited and an unregistered author cannot submit.
            issue(2, "alice", json.dumps({**record, "title": "Fuse MoE v2"}), "2026-12-03T00:00:00Z"),
            issue(3, "carol", json.dumps({**record, "title": "Not credited"}), "2026-12-04T00:00:00Z"),
            issue(4, "mallory", json.dumps({**record, "author": "mallory", "title": "Unregistered"}), "2026-12-05T00:00:00Z"),
            issue(5, "alice", "{not json", "2026-12-06T00:00:00Z"),
            issue(6, "alice", json.dumps({**record, "url": "https://github.com/ROCm/aiter/pull/1"}), "2026-12-07T00:00:00Z"),
            issue(7, "alice", json.dumps({**record, "title": "No prefix"}), "2026-12-08T00:00:00Z", title="Other"),
            issue(8, "alice", "https://github.com/ROCm/aiter/pull/2", "2026-12-09T00:00:00Z"),
        ]
        records = build.private_submissions(issues, ["alice", "bob", "carol"])
        self.assertEqual([r["title"] for r in records], ["Fuse MoE v2"])
        # One issue can carry many records; each is checked on its own.
        many = [{**record, "url": f"https://github.com/Inferact/moo/pull/{n}", "title": f"PR {n}"} for n in (80, 81)]
        many.append({**record, "url": "https://github.com/Inferact/moo/pull/82", "author": "mallory", "co_authors": []})
        many.append({**record, "url": "https://github.com/Inferact/moo/pull/83", "state": "closed"})
        issues.append(issue(9, "alice", json.dumps(many), "2026-12-10T00:00:00Z", title="[Dashboard PR] 4 private PRs"))
        records = build.private_submissions(issues, ["alice", "bob", "carol"])
        self.assertEqual([r["title"] for r in records], ["Fuse MoE v2", "PR 80", "PR 81"])
        # A maintainer can submit for a registered author, never for an unregistered one.
        issues.append({**issue(10, "maintainer", json.dumps([
            {**record, "url": "https://github.com/Inferact/moo/pull/90", "title": "On behalf"},
            {**record, "url": "https://github.com/Inferact/moo/pull/92", "title": "Unregistered", "author": "mallory",
             "co_authors": []}]), "2026-12-11T00:00:00Z"), "author_association": "MEMBER"})
        issues.append({**issue(11, "drive-by", json.dumps([{**record, "url": "https://github.com/Inferact/moo/pull/91",
                                                           "title": "Not a maintainer"}]), "2026-12-12T00:00:00Z"),
                       "author_association": "NONE"})
        records = build.private_submissions(issues, ["alice", "bob", "carol"])
        self.assertEqual([r["title"] for r in records][-2:], ["On behalf", "Unregistered"])
        rows = build.collect_private(records, ["alice", "bob", "carol"], {}, read=False)
        self.assertIn("On behalf", [r["title"] for r in rows])
        self.assertNotIn("Unregistered", [r["title"] for r in rows])  # mallory is not registered
        self.assertEqual(build.submission_issues(issues), {("ROCm/aiter", 2)})

if __name__ == "__main__":
    unittest.main()
