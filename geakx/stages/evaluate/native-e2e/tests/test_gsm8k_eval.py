#!/usr/bin/env python3
"""Unit tests for gsm8k_eval.py's scoring logic (stdlib only; no pytest needed).

Run:  python3 -m unittest discover -s geakx/stages/evaluate/native-e2e/tests -v
  or: python3 geakx/stages/evaluate/native-e2e/tests/test_gsm8k_eval.py

Covers the pure answer-extraction/normalisation path that decides whether a generation counts as
correct. These functions carry the accuracy number that gates a GEAK win on the quality side, so a
silent regression here would move exact_match without any kernel changing.

`requests` / `datasets` are stubbed at import time so this job stays dependency-free instead of
pulling in ~100MB of wheels. ask() and main() are driven against those stubs rather than a live
server: what is asserted there is the REQUEST SHAPE (greedy decoding must stay greedy) and the
SUBSET SELECTION (a fixed seed must pick the identical problems for baseline and candidate) -- if
either drifts, the two sides of an A/B are no longer comparable and every accuracy delta GEAK
reports becomes noise.
"""
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest

SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _stub(name, **attrs):
    """Install a placeholder module so a module-level import of it succeeds."""
    if name in sys.modules:
        return
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod


def _load(mod_name, filename):
    path = os.path.join(SCRIPTS_DIR, filename)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_stub("requests", post=lambda *a, **k: None)
_stub("datasets", load_dataset=lambda *a, **k: None)
g = _load("gsm8k_eval", "gsm8k_eval.py")


# --------------------------------------------------------------------------- #
# gold_answer / strict_pred / flexible_pred / is_correct -- lm-eval gsm8k.yaml scoring
# --------------------------------------------------------------------------- #
class TestGoldAnswer(unittest.TestCase):
    def test_keeps_only_the_marked_answer(self):
        self.assertEqual(g.gold_answer("Janet sells them.\n#### 18"), "18")

    def test_drops_thousands_separators(self):
        self.assertEqual(g.gold_answer("#### 1,000"), "1000")

    def test_negative_gold(self):
        self.assertEqual(g.gold_answer("#### -7"), "-7")

    def test_only_the_last_marker_survives(self):
        self.assertEqual(g.gold_answer("#### 1\nmore\n#### 2"), "2")


class TestStrictPred(unittest.TestCase):
    def test_takes_the_marker(self):
        self.assertEqual(g.strict_pred("...so the total is\n#### 18"), "18")

    def test_takes_the_last_marker(self):
        self.assertEqual(g.strict_pred("#### 1\nwait, recompute\n#### 2"), "2")

    def test_ignores_a_later_bare_number(self):
        self.assertEqual(g.strict_pred("#### 7\nconfidence 99"), "7")

    def test_requires_the_marker(self):
        # strict-match has no fallback: an unmarked answer is invalid, as in lm-eval.
        self.assertEqual(g.strict_pred("The answer is 42."), g.INVALID)

    def test_requires_a_space_after_the_marker(self):
        self.assertEqual(g.strict_pred("####42"), g.INVALID)


class TestFlexiblePred(unittest.TestCase):
    def test_takes_the_last_number(self):
        self.assertEqual(g.flexible_pred("I think 3 then 42"), "42")

    def test_keeps_currency_and_separators_for_cleaning(self):
        self.assertEqual(g.flexible_pred("she earns $3,000 a month"), "$3,000")

    def test_no_number_is_invalid(self):
        self.assertEqual(g.flexible_pred("no numbers here"), g.INVALID)


class TestIsCorrect(unittest.TestCase):
    def test_cleaning_matches_lm_eval(self):
        gold = g.gold_answer("#### 3000")
        self.assertTrue(g.is_correct("$3,000", gold))
        self.assertTrue(g.is_correct("3000.", gold))

    def test_invalid_is_wrong(self):
        self.assertFalse(g.is_correct(g.INVALID, g.gold_answer("#### 1")))

    def test_wrong_number(self):
        self.assertFalse(g.is_correct("4", g.gold_answer("#### 5")))


# --------------------------------------------------------------------------- #
# admission -- InferenceX Check 2(b) materially-weaker rule plus the score floor
# --------------------------------------------------------------------------- #
def _run(p, n=1319):
    return {"em_strict": p, "se_strict": g.binomial_se(p, n)}


class TestAdmission(unittest.TestCase):
    def test_equal_scores_pass(self):
        self.assertTrue(g.admission(_run(0.95), _run(0.95), 0.90)["pass"])

    def test_small_drop_within_two_se_passes(self):
        # 2*sqrt(2)*SE at p~0.95, n=1319 is ~0.017.
        verdict = g.admission(_run(0.94), _run(0.95), 0.90)
        self.assertFalse(verdict["materially_weaker"])
        self.assertTrue(verdict["pass"])

    def test_drop_beyond_two_se_fails(self):
        verdict = g.admission(_run(0.92), _run(0.95), 0.90)
        self.assertTrue(verdict["materially_weaker"])
        self.assertFalse(verdict["pass"])

    def test_below_floor_fails_even_when_reference_is_low(self):
        self.assertFalse(g.admission(_run(0.85), _run(0.85), 0.90)["pass"])

    def test_flexible_below_floor_fails(self):
        cand = dict(_run(0.95), em_flexible=0.88)
        verdict = g.admission(cand, _run(0.95), 0.90)
        self.assertFalse(verdict["above_floor"])
        self.assertFalse(verdict["pass"])

    def test_better_candidate_is_never_weaker(self):
        self.assertFalse(g.admission(_run(0.97), _run(0.92), 0.90)["materially_weaker"])


# --------------------------------------------------------------------------- #
# build_fewshot
# --------------------------------------------------------------------------- #
TRAIN = [
    {"question": "  Q1?  ", "answer": "  reasoning one #### 1  "},
    {"question": "Q2?", "answer": "reasoning two #### 2"},
    {"question": "Q3?", "answer": "reasoning three #### 3"},
]


class TestBuildFewshot(unittest.TestCase):
    def test_uses_exactly_k_shots(self):
        self.assertEqual(g.build_fewshot(TRAIN, 2).count("Question: "), 2)

    def test_shots_are_blank_line_separated(self):
        self.assertEqual(len(g.build_fewshot(TRAIN, 3).split("\n\n")), 3)

    def test_question_and_answer_are_stripped(self):
        shot = g.build_fewshot(TRAIN, 1)
        self.assertIn("Question: Q1?", shot)
        self.assertIn("Answer: reasoning one #### 1", shot)

    def test_each_shot_carries_the_format_instruction(self):
        # The instruction is what makes the strict "#### N" extraction work at eval time.
        self.assertEqual(g.build_fewshot(TRAIN, 2).count("formatted as: #### [number]"), 2)

    def test_zero_shots_is_empty(self):
        self.assertEqual(g.build_fewshot(TRAIN, 0), "")


# --------------------------------------------------------------------------- #
# ask -- request shape + reasoning/content merge
# --------------------------------------------------------------------------- #
class _FakeResponse:
    def __init__(self, message, raise_exc=None):
        self._message = message
        self._raise = raise_exc

    def raise_for_status(self):
        if self._raise is not None:
            raise self._raise

    def json(self):
        return {"choices": [{"message": self._message}]}


class _RecordingPost:
    """Stands in for requests.post, capturing the call and returning a canned message."""

    def __init__(self, message, raise_exc=None):
        self.message = message
        self.raise_exc = raise_exc
        self.url = None
        self.payload = None
        self.timeout = None

    def __call__(self, url, json=None, timeout=None):
        self.url = url
        self.payload = json
        self.timeout = timeout
        return _FakeResponse(self.message, self.raise_exc)


class TestAsk(unittest.TestCase):
    def setUp(self):
        self._orig_post = g.requests.post

    def tearDown(self):
        g.requests.post = self._orig_post

    def _call(self, message, **kw):
        post = _RecordingPost(message)
        g.requests.post = post
        text = g.ask("http://host:30000/v1", "my-model", "the prompt", 128, **kw)
        return text, post

    def test_posts_to_chat_completions_without_double_slash(self):
        _, post = self._call({"content": "#### 4"})
        self.assertEqual(post.url, "http://host:30000/v1/chat/completions")

    def test_trailing_slash_on_base_url_is_stripped(self):
        post = _RecordingPost({"content": "x"})
        g.requests.post = post
        g.ask("http://host:30000/v1/", "m", "p", 8)
        self.assertEqual(post.url, "http://host:30000/v1/chat/completions")

    def test_decoding_is_greedy_and_seeded(self):
        # The whole eval is only apples-to-apples if both servers decode greedily from
        # the same seed; a non-zero temperature here would silently make it a lottery.
        _, post = self._call({"content": "#### 4"})
        self.assertEqual(post.payload["temperature"], 0.0)
        self.assertEqual(post.payload["top_p"], 1.0)
        self.assertEqual(post.payload["seed"], 0)

    def test_model_and_prompt_are_forwarded(self):
        _, post = self._call({"content": "#### 4"})
        self.assertEqual(post.payload["model"], "my-model")
        self.assertEqual(post.payload["messages"], [{"role": "user", "content": "the prompt"}])
        self.assertEqual(post.payload["max_tokens"], 128)

    def test_default_timeout_is_forwarded(self):
        _, post = self._call({"content": "x"})
        self.assertEqual(post.timeout, 1800)

    def test_explicit_timeout_overrides_the_default(self):
        _, post = self._call({"content": "x"}, timeout=5)
        self.assertEqual(post.timeout, 5)

    def test_reasoning_precedes_content(self):
        # extract_pred's flexible fallback takes the LAST number, so the final answer
        # must land at the end -- reasoning first, content last.
        text, _ = self._call({"reasoning_content": "thinking 11", "content": "#### 4"})
        self.assertEqual(text, "thinking 11\n#### 4")

    def test_null_content_does_not_crash(self):
        # A reasoning model truncated mid-CoT returns content=None; this used to TypeError.
        text, _ = self._call({"reasoning_content": "partial 7", "content": None})
        self.assertEqual(text, "partial 7")

    def test_null_reasoning_does_not_crash(self):
        text, _ = self._call({"reasoning_content": None, "content": "#### 9"})
        self.assertEqual(text, "#### 9")

    def test_both_null_yields_empty_string(self):
        text, _ = self._call({"reasoning_content": None, "content": None})
        self.assertEqual(text, "")

    def test_http_error_propagates(self):
        g.requests.post = _RecordingPost({"content": "x"}, raise_exc=RuntimeError("503"))
        with self.assertRaises(RuntimeError):
            g.ask("http://h/v1", "m", "p", 8)


# --------------------------------------------------------------------------- #
# main -- subset selection, scoring, summary/artifact shape
# --------------------------------------------------------------------------- #
def _dataset(n_test):
    """A gsm8k-shaped dataset whose i-th gold answer is i, so scoring is checkable by hand."""
    return {
        "train": [
            {"question": f"train q{i}", "answer": f"reasoning #### {i}"} for i in range(8)
        ],
        "test": [
            {"question": f"test q{i}", "answer": f"reasoning #### {i}"} for i in range(n_test)
        ],
    }


class _MainHarness(unittest.TestCase):
    """Runs main() against stubbed dataset/ask and captures what it printed and wrote."""

    def setUp(self):
        self._orig_argv = sys.argv
        self._orig_load = g.load_dataset
        self._orig_ask = g.ask
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def tearDown(self):
        sys.argv = self._orig_argv
        g.load_dataset = self._orig_load
        g.ask = self._orig_ask

    def run_main(self, n_test=6, answer=lambda i: None, out=None, **flags):
        """answer(i) -> generated text for test item i; returning None means 'correct'."""
        data = _dataset(n_test)
        g.load_dataset = lambda *a, **k: data
        seen = []

        def fake_ask(base_url, model, prompt, max_tokens, timeout=1800):
            # Recover which item this is from the question echoed in the prompt.
            i = int(prompt.rsplit("Question: test q", 1)[1].split("\n", 1)[0])
            seen.append(i)
            text = answer(i)
            if isinstance(text, Exception):
                raise text
            return f"#### {i}" if text is None else text

        g.ask = fake_ask
        argv = ["gsm8k_eval.py", "--base-url", "http://h/v1", "--model", "m"]
        for k, v in flags.items():
            argv += [f"--{k.replace('_', '-')}", str(v)]
        if out is not None:
            argv += ["--out", out]
        sys.argv = argv
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            g.main()
        lines = buf.getvalue().strip().splitlines()
        return json.loads(lines[0]), lines[-1], seen


class TestMainScoring(_MainHarness):
    def test_all_correct_is_one(self):
        summary, last, _ = self.run_main(n_test=6, limit=6)
        self.assertEqual(summary["exact_match"], 1.0)
        self.assertEqual(summary["correct"], 6)
        self.assertEqual(last, "GSM8K_EXACT_MATCH=1.0000")

    def test_all_wrong_is_zero(self):
        summary, last, _ = self.run_main(n_test=6, limit=6, answer=lambda i: "#### 999")
        self.assertEqual(summary["exact_match"], 0.0)
        self.assertEqual(last, "GSM8K_EXACT_MATCH=0.0000")

    def test_partial_score(self):
        summary, _, _ = self.run_main(
            n_test=4, limit=4, answer=lambda i: "#### 999" if i % 2 else None
        )
        self.assertEqual(summary["correct"], 2)
        self.assertEqual(summary["exact_match"], 0.5)

    def test_strict_and_flexible_are_scored_separately(self):
        summary, _, _ = self.run_main(n_test=4, limit=4, answer=lambda i: f"The answer is {i}")
        self.assertEqual(summary["em_strict"], 0.0)
        self.assertEqual(summary["em_flexible"], 1.0)
        self.assertEqual(summary["exact_match"], summary["em_strict"])

    def test_default_grades_the_full_test_set(self):
        summary, _, seen = self.run_main(n_test=12)
        self.assertEqual(summary["n_eff"], 12)
        self.assertEqual(sorted(seen), list(range(12)))

    def test_reference_adds_the_admission_verdict(self):
        ref = os.path.join(self._tmp.name, "ref.json")
        self.run_main(n_test=10, out=ref)
        summary, _, _ = self.run_main(n_test=10, answer=lambda i: "#### 999", reference=ref, floor=0.5)
        self.assertTrue(summary["admission"]["materially_weaker"])
        self.assertFalse(summary["admission"]["pass"])

    def test_unparseable_generation_scores_wrong_not_crash(self):
        summary, _, _ = self.run_main(n_test=3, limit=3, answer=lambda i: "no digits at all")
        self.assertEqual(summary["correct"], 0)

    def test_request_failure_is_counted_wrong_and_does_not_abort(self):
        # One dead request must not take the whole eval down with it.
        summary, _, _ = self.run_main(
            n_test=4, limit=4, answer=lambda i: ConnectionError("boom") if i == 1 else None
        )
        self.assertEqual(summary["correct"], 3)
        self.assertEqual(summary["n"], 4)

    def test_empty_subset_scores_zero_rather_than_dividing_by_zero(self):
        summary, _, _ = self.run_main(n_test=5, limit=0)
        self.assertEqual(summary["exact_match"], 0.0)
        self.assertEqual(summary["n"], 0)

    def test_progress_is_reported_every_25(self):
        err = io.StringIO()
        data = _dataset(30)
        g.load_dataset = lambda *a, **k: data
        g.ask = lambda *a, **k: "#### 0"
        sys.argv = ["gsm8k_eval.py", "--base-url", "http://h/v1", "--model", "m", "--limit", "25"]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            g.main()
        self.assertIn("[gsm8k] 25/25", err.getvalue())


class TestMainSubsetSelection(_MainHarness):
    def test_same_seed_picks_the_same_problems(self):
        # This is the property that makes baseline vs candidate comparable at all.
        _, _, first = self.run_main(n_test=40, limit=8, seed=7)
        _, _, second = self.run_main(n_test=40, limit=8, seed=7)
        self.assertEqual(sorted(first), sorted(second))

    def test_different_seed_picks_a_different_subset(self):
        _, _, a = self.run_main(n_test=40, limit=8, seed=1)
        _, _, b = self.run_main(n_test=40, limit=8, seed=2)
        self.assertNotEqual(sorted(a), sorted(b))

    def test_limit_caps_the_subset(self):
        summary, _, seen = self.run_main(n_test=40, limit=5)
        self.assertEqual(summary["n"], 5)
        self.assertEqual(len(seen), 5)

    def test_limit_above_dataset_size_uses_everything(self):
        summary, _, _ = self.run_main(n_test=6, limit=999)
        self.assertEqual(summary["n"], 6)


class TestMainSummary(_MainHarness):
    def test_summary_records_the_run_parameters(self):
        summary, _, _ = self.run_main(n_test=10, limit=4, fewshot=3, seed=11)
        self.assertEqual(summary["task"], "gsm8k")
        self.assertEqual(summary["fewshot"], 3)
        self.assertEqual(summary["seed"], 11)
        self.assertEqual(summary["limit"], 4)
        self.assertTrue(summary["greedy"])
        self.assertEqual(summary["base_url"], "http://h/v1")
        self.assertIsInstance(summary["elapsed_s"], float)

    def test_out_file_holds_summary_and_per_item_results(self):
        out = os.path.join(self._tmp.name, "nested", "gsm8k.json")
        summary, _, _ = self.run_main(n_test=6, limit=3, out=out)
        with open(out) as fh:
            blob = json.load(fh)
        self.assertEqual(blob["summary"], summary)
        self.assertEqual(len(blob["results"]), 3)
        self.assertEqual(set(blob["results"][0]), {"idx", "gold", "pred", "ok", "pred_flexible", "ok_flexible"})

    def test_out_directory_is_created(self):
        out = os.path.join(self._tmp.name, "a", "b", "c.json")
        self.run_main(n_test=4, limit=2, out=out)
        self.assertTrue(os.path.exists(out))

    def test_no_out_flag_writes_nothing(self):
        before = os.listdir(self._tmp.name)
        self.run_main(n_test=4, limit=2)
        self.assertEqual(os.listdir(self._tmp.name), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
