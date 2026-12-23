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
import os
import re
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

from probability import clip_binary, floor_and_normalize  # noqa: E402

FILENAME_RE = re.compile(r"^\d{1,9}-\d{8}T\d{4}Z\.json$")
MAX_FILE_BYTES = 64_000
SPOT_MARGIN_MIN = 5


def posting_enabled() -> bool:
    """Fail closed: posting needs EXTERNAL_BRIDGE=live, set only by an owner-approved change."""
    return (os.getenv("EXTERNAL_BRIDGE") or "off").strip().lower() == "live"


def allowed_tournaments(client) -> set:
    extra = {x.strip() for x in (os.getenv("ALLOWED_TOURNAMENT_SLUGS") or "fall-futureeval-2026").split(",") if x.strip()}
    return {str(client.CURRENT_AI_COMPETITION_ID), str(client.CURRENT_MINIBENCH_ID)} | extra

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
    now = now_utc()
    if q.close_time and q.close_time.replace(tzinfo=q.close_time.tzinfo or timezone.utc) <= now:
        raise Invalid("question already closed")
    spot = _find_key(q.api_json or {}, "spot_scoring_time")
    if spot:
        spot_dt = datetime.fromisoformat(str(spot).replace("Z", "+00:00"))
        if spot_dt.tzinfo is None:
            spot_dt = spot_dt.replace(tzinfo=timezone.utc)
        if (spot_dt - now).total_seconds() < SPOT_MARGIN_MIN * 60:
            raise Invalid("past (or within 5 min of) the spot scoring time")
    slugs = {str(x) for x in (q.tournament_slugs or [])} | {str(q.default_project_id)}
    if not slugs & allowed_tournaments(client):
        raise Invalid(f"question is not in an allowed tournament ({sorted(slugs)})")
    qtype = q.get_api_type_name()
    if data.get("type") != qtype:
        raise Invalid(f"type mismatch: file says {data.get('type')}, question is {qtype}")

    if isinstance(q, BinaryQuestion):
        try:
            p = clip_binary(data.get("probability"), *BINARY_CLIP)
        except ValueError as e:
            raise Invalid(str(e))
        summary = f"Probability: {p:.1%}"
        client.post_binary_question_prediction(qid, p)
    elif isinstance(q, MultipleChoiceQuestion):
        probs = data.get("probabilities")
        if not isinstance(probs, dict) or set(probs) != set(q.options):
            raise Invalid(f"probabilities must have exactly these keys: {q.options}")
        keys = list(q.options)
        try:
            fixed = floor_and_normalize([probs[k] for k in keys], MC_FLOOR, strict_sum=0.02)
        except ValueError as e:
            raise Invalid(str(e))
        vals = dict(zip(keys, fixed))
        summary = "; ".join(f"{k}: {v:.1%}" for k, v in vals.items())
        client.post_multiple_choice_question_prediction(qid, vals)
    elif isinstance(q, NumericQuestion) or qtype == "date":
        pct = data.get("percentiles")
        if not isinstance(pct, dict) or sorted(int(k) for k in pct) != PERCENTILES:
            raise Invalid(f"percentiles must have exactly the keys {PERCENTILES}")
        values = [_to_value(pct[str(k)] if str(k) in pct else pct[k], qtype) for k in PERCENTILES]
        if any(b <= a for a, b in zip(values, values[1:])):
            raise Invalid("percentile values must strictly increase")
        lo = q.lower_bound.timestamp() if isinstance(q.lower_bound, datetime) else q.lower_bound
        hi = q.upper_bound.timestamp() if isinstance(q.upper_bound, datetime) else q.upper_bound
        if not q.open_lower_bound and lo is not None and values[0] < lo:
            raise Invalid("10th percentile is below the closed lower bound")
        if not q.open_upper_bound and hi is not None and values[-1] > hi:
            raise Invalid("90th percentile is above the closed upper bound")
        plist = [Percentile(percentile=k / 100, value=v) for k, v in zip(PERCENTILES, values)]
        dist = NumericDistribution.from_question(plist, q)
        cdf = [p.percentile for p in dist.get_cdf()]
        summary = "; ".join(f"P{k}: {pct[str(k)] if str(k) in pct else pct[k]}" for k in PERCENTILES)
        client.post_numeric_question_prediction(qid, cdf)
    else:
        raise Invalid(f"question type {qtype} is not supported by the bridge")

    return summary


def comment_text(data: dict, summary: str) -> str:
    model = str(data.get("model") or "unknown model")[:80]
    return (
        f"Forecast by the bot's external forecaster ({model}), posted automatically through the API.\n"
        f"{summary}\n\n{(data.get('rationale') or '').strip()}"
    )


def _safe_inbox_files(inbox: Path) -> list[Path]:
    out = []
    if not inbox.is_dir() or inbox.is_symlink():
        return out
    for f in sorted(inbox.iterdir()):
        if f.name == ".gitkeep":
            continue
        if not FILENAME_RE.match(f.name) or f.is_symlink() or not f.is_file():
            logger.warning(f"Ignoring unexpected inbox entry {f.name!r}")
            continue
        if f.resolve().parent != inbox.resolve():
            continue
        out.append(f)
    return out


def post(dir_: Path) -> int:
    """Post validated external forecasts. Fail closed unless EXTERNAL_BRIDGE=live.

    One final prediction per question: a question that already has a posted
    external prediction is never posted again, whatever the file name. The
    prediction and the comment are separate steps: a prediction whose comment
    failed is recorded as comment_pending and only the comment is retried. An
    API error with an unknown outcome is recorded as uncertain and not retried
    automatically, so it cannot double-post; it needs a human check.
    """
    if not posting_enabled():
        logger.info("External posting is off (EXTERNAL_BRIDGE != live); nothing posted")
        return 0
    inbox = dir_ / "inbox"
    state_file = dir_ / "state" / "posted.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    done_questions = {str(v.get("question_id")) for v in state.values()
                      if v.get("status") in {"posted", "comment_pending", "uncertain"}}
    client = None
    posted = failed = 0
    for f in _safe_inbox_files(inbox):
        key = f.name
        rec = state.get(key)
        if rec and rec.get("status") == "comment_pending":
            client = client or MetaculusClient()
            try:
                data = json.loads(f.read_text())
                client.post_question_comment(rec["post_id"], comment_text(data, rec.get("summary_ref", "")))
                rec.update(status="posted", at=iso(now_utc()))
            except Exception as e:
                logger.warning(f"Comment for {key} still pending ({type(e).__name__})")
            continue
        if rec:
            continue
        if f.stat().st_size > MAX_FILE_BYTES:
            state[key] = {"status": "invalid", "error": "file too large", "at": iso(now_utc())}
            failed += 1
            continue
        try:
            data = json.loads(f.read_text())
            if not isinstance(data, dict):
                raise ValueError("top level must be an object")
        except Exception as e:
            state[key] = {"status": "invalid", "error": f"not valid JSON: {e}", "at": iso(now_utc())}
            failed += 1
            continue
        if str(data.get("question_id")) in done_questions:
            state[key] = {"status": "invalid", "error": "question already has a posted external forecast",
                          "question_id": data.get("question_id"), "at": iso(now_utc())}
            failed += 1
            continue
        client = client or MetaculusClient()
        try:
            summary = build_and_post(client, data)
        except Invalid as e:
            state[key] = {"status": "invalid", "error": str(e), "question_id": data.get("question_id"), "at": iso(now_utc())}
            failed += 1
            logger.warning(f"Rejected {key}: {e}")
            continue
        except Exception as e:
            # The prediction may or may not have reached Metaculus.
            state[key] = {"status": "uncertain", "error": type(e).__name__, "question_id": data.get("question_id"), "at": iso(now_utc())}
            done_questions.add(str(data.get("question_id")))
            logger.warning(f"Prediction for {key} has an unknown outcome ({type(e).__name__}); not retrying")
            continue
        done_questions.add(str(data.get("question_id")))
        comment = comment_text(data, summary)
        try:
            client.post_question_comment(data["post_id"], comment)
            state[key] = {"status": "posted", "question_id": data.get("question_id"), "at": iso(now_utc())}
        except Exception as e:
            # The comment is rebuilt from the inbox file on retry, so no forecast content is kept in state.
            state[key] = {"status": "comment_pending", "question_id": data.get("question_id"),
                          "post_id": data["post_id"], "at": iso(now_utc())}
            logger.warning(f"Prediction posted for {key}, comment pending ({type(e).__name__})")
        posted += 1
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n")
    logger.info(f"External forecasts: {posted} posted, {failed} rejected")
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
