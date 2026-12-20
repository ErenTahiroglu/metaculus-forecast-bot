"""Bridge between this bot and an external forecaster that has no Metaculus access.

The external forecaster (a scheduled AI assistant run by the bot maker) never
sees the Metaculus token and never calls Metaculus. It reads a queue of open
questions that this script publishes on the `external` branch, writes one JSON
forecast per question into `inbox/` on the same branch, and this script (run by
GitHub Actions with the bot's token) validates each file and posts the forecast
and its rationale through the Metaculus API.

    python external_bridge.py export <dir>   # write <dir>/queue/open_questions.json
    python external_bridge.py post <dir>     # post new <dir>/inbox/*.json, record <dir>/state/posted.json

<dir> is a checkout of the `external` branch. Both commands only touch their own
files; committing and pushing is done by the workflow.
"""

from __future__ import annotations

import json
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

from forecasting_tools import (
    BinaryQuestion,
    MetaculusClient,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
)

logger = logging.getLogger("external_bridge")

SCHEMA_VERSION = 1
PERCENTILES = [10, 20, 40, 60, 80, 90]
MIN_RATIONALE_CHARS = 200
MAX_RATIONALE_CHARS = 20_000
BINARY_CLIP = (0.03, 0.97)
MC_FLOOR = 0.01


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _find_key(obj, key: str):
    """First value for `key` anywhere in a nested API json (spot scoring time sits under question)."""
    if isinstance(obj, dict):
        if key in obj and obj[key] is not None:
            return obj[key]
        for v in obj.values():
            found = _find_key(v, key)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = _find_key(v, key)
            if found is not None:
                return found
    return None


def question_record(q, tournament: str) -> dict:
    qtype = q.get_api_type_name() if hasattr(q, "get_api_type_name") else getattr(q, "question_type", "unknown")
    rec = {
        "question_id": q.id_of_question,
        "post_id": q.id_of_post,
        "url": q.page_url,
        "tournament": tournament,
        "type": qtype,
        "title": q.question_text,
        "resolution_criteria": q.resolution_criteria,
        "fine_print": q.fine_print,
        "background_info": q.background_info,
        "unit": q.unit_of_measure,
        "open_time": iso(q.open_time),
        "close_time": iso(q.close_time),
        "cp_reveal_time": iso(q.cp_reveal_time),
        "spot_scoring_time": _find_key(q.api_json or {}, "spot_scoring_time"),
        "scheduled_resolution_time": iso(q.scheduled_resolution_time),
        "already_forecasted_by_bot": bool(q.already_forecasted),
    }
    if isinstance(q, MultipleChoiceQuestion):
        rec["options"] = list(q.options)
    if isinstance(q, NumericQuestion) or qtype == "date":
        def bound(v):
            return iso(v) if isinstance(v, datetime) else v
        rec.update(
            lower_bound=bound(q.lower_bound),
            upper_bound=bound(q.upper_bound),
            open_lower_bound=q.open_lower_bound,
            open_upper_bound=q.open_upper_bound,
        )
    return rec


def export(dir_: Path) -> None:
    client = MetaculusClient()
    records = []
    for tid, name in [
        (client.CURRENT_AI_COMPETITION_ID, "seasonal"),
        (client.CURRENT_MINIBENCH_ID, "minibench"),
    ]:
        try:
            qs = client.get_all_open_questions_from_tournament(tid)
        except Exception as e:
            logger.warning(f"Could not list tournament {tid}: {e}")
            continue
        for q in qs:
            if getattr(q, "conditional_type", None):
                continue  # conditional pairs are left to the main bot
            try:
                records.append(question_record(q, name))
            except Exception as e:
                logger.warning(f"Skipping question {getattr(q, 'id_of_question', '?')}: {e}")
    records.sort(key=lambda r: (r["spot_scoring_time"] or r["close_time"] or "9999"))
    out = dir_ / "queue" / "open_questions.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(out.read_text()) if out.exists() else {}
    payload = {"schema_version": SCHEMA_VERSION, "questions": records}
    if old.get("questions") == records:
        logger.info(f"Queue unchanged ({len(records)} open questions)")
        return
    payload["generated_at"] = iso(now_utc())
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    logger.info(f"Queue updated: {len(records)} open questions")


class Invalid(ValueError):
    pass


def _find_question(client: MetaculusClient, post_id: int, question_id: int):
    found = client.get_question_by_post_id(post_id, group_question_mode="unpack_subquestions")
    items = found if isinstance(found, list) else [found]
    for q in items:
        if q.id_of_question == question_id:
            return q
    raise Invalid(f"question {question_id} not found under post {post_id}")


def _to_value(v, qtype: str) -> float:
    if qtype == "date":
        if not isinstance(v, str):
            raise Invalid("date percentiles must be ISO dates like 2027-01-15")
        dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise Invalid("numeric percentiles must be finite numbers")
    return float(v)


def build_and_post(client: MetaculusClient, data: dict) -> str:
    if data.get("schema_version") != SCHEMA_VERSION:
        raise Invalid(f"schema_version must be {SCHEMA_VERSION}")
    qid, pid = data.get("question_id"), data.get("post_id")
    if not isinstance(qid, int) or not isinstance(pid, int):
        raise Invalid("question_id and post_id must be integers")
    rationale = (data.get("rationale") or "").strip()
    if not (MIN_RATIONALE_CHARS <= len(rationale) <= MAX_RATIONALE_CHARS):
        raise Invalid(f"rationale must be {MIN_RATIONALE_CHARS}-{MAX_RATIONALE_CHARS} characters")
    model = str(data.get("model") or "unknown model")[:80]

    q = _find_question(client, pid, qid)
    if q.close_time and q.close_time.replace(tzinfo=q.close_time.tzinfo or timezone.utc) <= now_utc():
        raise Invalid("question already closed")
    qtype = q.get_api_type_name()
    if data.get("type") != qtype:
        raise Invalid(f"type mismatch: file says {data.get('type')}, question is {qtype}")

    if isinstance(q, BinaryQuestion):
        p = data.get("probability")
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p <= 1:
            raise Invalid("probability must be a number from 0 to 1")
        p = min(max(float(p), BINARY_CLIP[0]), BINARY_CLIP[1])
        summary = f"Probability: {p:.1%}"
        client.post_binary_question_prediction(qid, p)
    elif isinstance(q, MultipleChoiceQuestion):
        probs = data.get("probabilities")
        if not isinstance(probs, dict) or set(probs) != set(q.options):
            raise Invalid(f"probabilities must have exactly these keys: {q.options}")
        vals = {}
        for k, v in probs.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
                raise Invalid("probabilities must be non-negative numbers")
            vals[k] = max(float(v), MC_FLOOR)
        total = sum(vals.values())
        vals = {k: v / total for k, v in vals.items()}
        summary = "; ".join(f"{k}: {v:.1%}" for k, v in vals.items())
        client.post_multiple_choice_question_prediction(qid, vals)
    elif isinstance(q, NumericQuestion) or qtype == "date":
        pct = data.get("percentiles")
        if not isinstance(pct, dict) or sorted(int(k) for k in pct) != PERCENTILES:
            raise Invalid(f"percentiles must have exactly the keys {PERCENTILES}")
        values = [_to_value(pct[str(k)] if str(k) in pct else pct[k], qtype) for k in PERCENTILES]
        if any(b <= a for a, b in zip(values, values[1:])):
            raise Invalid("percentile values must strictly increase")
        plist = [Percentile(percentile=k / 100, value=v) for k, v in zip(PERCENTILES, values)]
        dist = NumericDistribution.from_question(plist, q)
        cdf = [p.percentile for p in dist.get_cdf()]
        summary = "; ".join(f"P{k}: {pct[str(k)] if str(k) in pct else pct[k]}" for k in PERCENTILES)
        client.post_numeric_question_prediction(qid, cdf)
    else:
        raise Invalid(f"question type {qtype} is not supported by the bridge")

    comment = (
        f"Forecast by the bot's external forecaster ({model}), posted automatically through the API.\n"
        f"{summary}\n\n{rationale}"
    )
    client.post_question_comment(pid, comment)
    return summary


def post(dir_: Path) -> int:
    inbox = dir_ / "inbox"
    state_file = dir_ / "state" / "posted.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    files = sorted(inbox.glob("*.json")) if inbox.exists() else []
    client = None
    posted = failed = 0
    for f in files:
        key = f.name
        if key in state:
            continue
        try:
            data = json.loads(f.read_text())
        except Exception as e:
            state[key] = {"status": "invalid", "error": f"not valid JSON: {e}", "at": iso(now_utc())}
            failed += 1
            continue
        client = client or MetaculusClient()
        try:
            summary = build_and_post(client, data)
            state[key] = {"status": "posted", "summary": summary, "question_id": data.get("question_id"), "at": iso(now_utc())}
            posted += 1
            logger.info(f"Posted external forecast {key}: {summary}")
        except Invalid as e:
            state[key] = {"status": "invalid", "error": str(e), "question_id": data.get("question_id"), "at": iso(now_utc())}
            failed += 1
            logger.warning(f"Rejected {key}: {e}")
        except Exception as e:  # network / API: leave unrecorded so the next pass retries
            logger.warning(f"Could not post {key} this pass ({type(e).__name__}: {e}); will retry")
    if posted or failed:
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n")
    logger.info(f"External forecasts: {posted} posted, {failed} rejected, {len(files)} files in inbox")
    return posted


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    if len(sys.argv) != 3 or sys.argv[1] not in {"export", "post"}:
        print(__doc__)
        sys.exit(2)
    target = Path(sys.argv[2])
    if sys.argv[1] == "export":
        export(target)
    else:
        post(target)
