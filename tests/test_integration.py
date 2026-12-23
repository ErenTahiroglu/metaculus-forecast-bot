"""End-to-end without network: SDK report -> candidate -> gateway, through FallTemplateBot2026.forecast_questions."""
import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("METACULUS_TOKEN", "test-not-a-token")

from forecasting_tools import BinaryReport, MultipleChoiceReport, NumericDistribution, NumericReport  # noqa: E402
from forecasting_tools import PredictedOption, PredictedOptionList  # noqa: E402
from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion, NumericQuestion  # noqa: E402

import main  # noqa: E402
from candidates import report_to_candidate  # noqa: E402
from coordination import LocalCoordinator  # noqa: E402
from gateway import Gateway, Journal  # noqa: E402
from test_rev04 import RATIONALE, FakeMetaculus, make_post  # noqa: E402

EXPL = "# Summary\n" + RATIONALE


def question(post):
    cls = {"binary": BinaryQuestion, "multiple_choice": MultipleChoiceQuestion,
           "numeric": NumericQuestion}[post["question"]["type"]]
    return cls.from_metaculus_api_json(post)


class Integration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        os.environ.update(SUBMISSIONS_ENABLED="true", STOP_FILE=str(Path(self.tmp) / "STOP"),
                          QUESTION_BACKOFF_FILE=str(Path(self.tmp) / "b.json"))

    def gw(self, api):
        return Gateway(Journal(str(Path(self.tmp) / "j.sqlite")), api, LocalCoordinator(), {"fall-futureeval-2026"})

    def test_candidates_from_real_report_types(self):
        b = BinaryReport(question=question(make_post()), prediction=0.31, explanation=EXPL)
        c = report_to_candidate(b)
        self.assertEqual((c.question_id, c.post_id, c.question_type, c.prediction), (1, 101, "binary", 0.31))
        mcq = question(make_post(qtype="multiple_choice"))
        mc = MultipleChoiceReport(question=mcq, explanation=EXPL, prediction=PredictedOptionList(predicted_options=[
            PredictedOption(option_name=n, probability=p) for n, p in (("A", .5), ("B", .3), ("C", .2))]))
        self.assertEqual(report_to_candidate(mc).prediction, {"A": .5, "B": .3, "C": .2})
        nq = question(make_post(qtype="numeric"))
        from forecasting_tools.data_models.numeric_report import Percentile
        dist = NumericDistribution.from_question([Percentile(value=v, percentile=p) for v, p in
                                                  ((10, .1), (30, .3), (50, .5), (70, .7), (90, .9))], nq)
        nc = report_to_candidate(NumericReport(question=nq, prediction=dist, explanation=EXPL))
        api = FakeMetaculus(make_post(qtype="numeric"))
        self.assertEqual(self.gw(api).submit(nc), "submitted")  # SDK CDF passes strict validation

    def test_forecast_questions_routes_through_gateway_only(self):
        post = make_post()
        api = FakeMetaculus(post)
        bot = main.FallTemplateBot2026.__new__(main.FallTemplateBot2026)
        bot.skip_previously_forecasted_questions = True
        bot.gateway = self.gw(api)
        q = question(post)
        report = BinaryReport(question=q, prediction=0.27, explanation=EXPL)

        async def fake_super(self_, qs, return_exceptions=False):
            return [report]
        with mock.patch.object(main.ForecastBot, "forecast_questions", fake_super), \
                mock.patch.object(BinaryReport, "publish_report_to_metaculus", side_effect=AssertionError("SDK publish")):
            asyncio.run(bot.forecast_questions([q], True))
            asyncio.run(bot.forecast_questions([q], True))  # second pass: journal says done, no LLM call
        self.assertEqual((api.sent, len(api.comments)), (1, 1))
        self.assertIn("27.0% Yes", api.comments[0][1])


if __name__ == "__main__":
    unittest.main()
