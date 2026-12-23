"""Turn a forecasting engine's report into a gateway Candidate (no submission here)."""
from __future__ import annotations

from forecasting_tools import BinaryReport, MultipleChoiceReport, NumericDistribution, NumericReport

from gateway import Candidate
from metaculus_adapter import question_revision


class Unsupported(Exception):
    pass


def report_to_candidate(report, source: str = "gemma") -> Candidate:
    q = report.question
    api_q = (q.api_json or {}).get("question") or {}
    if q.id_of_question is None or q.id_of_post is None or not api_q:
        raise Unsupported("question identity or API data missing")
    if isinstance(report, BinaryReport):
        prediction = float(report.prediction)
    elif isinstance(report, MultipleChoiceReport):
        prediction = {o.option_name: float(o.probability) for o in report.prediction.predicted_options}
    elif isinstance(report, NumericReport):  # numeric, date and discrete
        dist = report.prediction
        if dist.cdf_size is None:
            dist = NumericDistribution.from_question(dist.declared_percentiles, q)
        prediction = [float(p.percentile) for p in dist.get_cdf()]
    else:
        raise Unsupported(f"report type {type(report).__name__} is not routed through the gateway")
    return Candidate(question_id=q.id_of_question, post_id=q.id_of_post, question_type=api_q.get("type"),
                     question_revision=question_revision(api_q), prediction=prediction,
                     rationale=report.explanation or "", source=source)
