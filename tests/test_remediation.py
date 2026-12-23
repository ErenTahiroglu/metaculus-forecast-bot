"""Offline tests: synthetic fixtures and a fake Metaculus client only. No network, no live questions.

Run: uv run python -m unittest discover -s tests -v
"""
import asyncio
import json
import math
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ.setdefault("METACULUS_TOKEN", "test-not-a-token")

import backoff  # noqa: E402
import source_reader  # noqa: E402
from forecasting_tools import BinaryQuestion, DateQuestion, MultipleChoiceQuestion, NumericQuestion  # noqa: E402
from probability import clip_binary, floor_and_normalize  # noqa: E402

NOW = datetime.now(timezone.utc)
FUT = NOW + timedelta(days=2)
R = "Evidence paragraph. " * 20


def make_questions(spot=None, slugs=("33121",)):
    api = {"question": {"spot_scoring_time": spot}} if spot else {}
    common = dict(close_time=FUT, page_url="u", tournament_slugs=list(slugs), api_json=api)
    return {
        1: BinaryQuestion(question_text="B?", id_of_post=11, id_of_question=1, **common),
        2: MultipleChoiceQuestion(question_text="M?", id_of_post=12, id_of_question=2, options=["A", "B", "C"], **common),
        3: NumericQuestion(question_text="N?", id_of_post=13, id_of_question=3, upper_bound=100, lower_bound=0,
                           open_upper_bound=True, open_lower_bound=False, zero_point=None, **common),
    }


class FakeClient:
    CURRENT_AI_COMPETITION_ID = 33121
    CURRENT_MINIBENCH_ID = "minibench"

    def __init__(self, qs, fail_comment=False, fail_predict=False):
        self.qs, self.fail_comment, self.fail_predict, self.calls = qs, fail_comment, fail_predict, []

    def get_question_by_post_id(self, pid, group_question_mode=None):
        return [q for q in self.qs.values() if q.id_of_post == pid]

    def _predict(self, kind, qid, v):
        if self.fail_predict:
            raise TimeoutError("network")
        self.calls.append((kind, qid))

    def post_binary_question_prediction(self, qid, p):
        self._predict("bin", qid, p)

    def post_multiple_choice_question_prediction(self, qid, d):
        self._predict("mc", qid, d)

    def post_numeric_question_prediction(self, qid, cdf):
        self._predict("num", qid, cdf)

    def post_question_comment(self, pid, text):
        if self.fail_comment:
            raise ConnectionError("comment failed")
        self.calls.append(("comment", pid))


def write(d, name, obj):
    (d / "inbox").mkdir(parents=True, exist_ok=True)
    (d / "inbox" / name).write_text(json.dumps(obj) if not isinstance(obj, str) else obj)


def binary(qid=1, pid=11, p=0.4):
    return dict(schema_version=1, question_id=qid, post_id=pid, type="binary", probability=p, rationale=R, model="m")


class Probability(unittest.TestCase):
    def test_floor_guarantee_holds(self):
        for probs in ([0.9, 0.1, 0.0], [1, 0, 0, 0, 0], [0.5, 0.5], [0, 0, 0]):
            out = floor_and_normalize(probs, 0.01)
            self.assertAlmostEqual(sum(out), 1.0, places=12)
            self.assertTrue(all(x >= 0.01 - 1e-12 for x in out), out)

    def test_old_method_violated_floor(self):
        probs = [max(x, 0.01) for x in [0.9, 0.1, 0.0]]
        self.assertLess(min(p / sum(probs) for p in probs), 0.01)

    def test_rejects_non_finite_and_bad(self):
        for bad in ([math.nan, 0.5], [math.inf, 0.1], [-0.1, 1.1], [True, 0.5], [None, 1]):
            with self.assertRaises(ValueError):
                floor_and_normalize(bad, 0.01)
        for bad in (math.nan, math.inf, -0.01, 1.01, True, None, "0.5"):
            with self.assertRaises(ValueError):
                clip_binary(bad)
        self.assertEqual(clip_binary(0.999), 0.97)


class Backoff(unittest.TestCase):
    def test_cooldown_and_last_chance(self):
        st = {}
        for _ in range(3):
            backoff.record(st, 7, False, NOW)
        self.assertTrue(backoff.should_skip(st, 7, NOW + timedelta(hours=5), NOW + timedelta(minutes=10)))
        self.assertTrue(backoff.should_skip(st, 7, NOW + timedelta(minutes=30), NOW + timedelta(minutes=10)))  # spacing
        self.assertFalse(backoff.should_skip(st, 7, NOW + timedelta(minutes=40), NOW + timedelta(minutes=20)))
        self.assertFalse(backoff.should_skip(st, 7, NOW + timedelta(hours=5), NOW + timedelta(minutes=70)))
        backoff.record(st, 7, True, NOW)
        self.assertNotIn("7", st)


class SourceReader(unittest.TestCase):
    def test_url_guards(self):
        for u in ["http://127.0.0.1/", "http://169.254.169.254/latest/meta-data", "http://localhost:80",
                  "file:///etc/passwd", "https://u:p@example.com/", "http://10.1.2.3/", "http://[::1]/",
                  "https://polymarket.com/x"]:
            self.assertFalse(source_reader.is_public_http_url(u), u)

    def test_extract_urls(self):
        t = r"See https://en.wikipedia.org/wiki/A_\(b\) and https://kalshi.com/x then https://x.org/p."
        self.assertEqual(source_reader.extract_urls(t, limit=5), ["https://en.wikipedia.org/wiki/A_(b)", "https://x.org/p"])


class RateLimit(unittest.TestCase):
    def test_retries_go_through_budget(self):
        import rate_limit
        from forecasting_tools import GeneralLlm
        calls = {"n": 0}

        async def flaky(self, prompt, *a, **k):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            return "ok"

        GeneralLlm.invoke = flaky
        rate_limit._installed = False
        rate_limit.install(10**9)
        orig_sleep = asyncio.sleep

        async def fast_sleep(s):
            await orig_sleep(0)

        rate_limit.asyncio.sleep = fast_sleep
        try:
            out = asyncio.run(GeneralLlm(model="gemini/x").invoke("hi"))
        finally:
            rate_limit.asyncio.sleep = orig_sleep
        self.assertEqual((out, calls["n"]), ("ok", 2))


if __name__ == "__main__":
    unittest.main()
