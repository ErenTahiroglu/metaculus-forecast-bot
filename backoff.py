"""Bounded, deadline-aware retry policy per question.

State lives in a JSON file (BACKOFF file). On the Windows service it sits next
to the gateway journal and survives restarts. On a GitHub-hosted runner it
lasts only for the job, which is acceptable for a fallback.

Policy for a question that keeps failing:
- after MAX_FAILURES consecutive failures: cooldown of COOLDOWN_MIN minutes;
- inside the last LAST_CHANCE_MIN minutes before the effective deadline
  (earliest of spot scoring time and close time): at most one attempt per
  LAST_CHANCE_SPACING_MIN, not unlimited;
- never more than MAX_TOTAL_ATTEMPTS attempts in total.
Keys are immutable question IDs.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

MAX_FAILURES = int(os.getenv("QUESTION_MAX_FAILURES") or "3")
COOLDOWN_MIN = int(os.getenv("QUESTION_COOLDOWN_MIN") or "60")
LAST_CHANCE_MIN = int(os.getenv("QUESTION_LAST_CHANCE_MIN") or "45")
LAST_CHANCE_SPACING_MIN = 15
MAX_TOTAL_ATTEMPTS = int(os.getenv("QUESTION_MAX_TOTAL_ATTEMPTS") or "8")


def _path() -> Path:
    return Path(os.getenv("QUESTION_BACKOFF_FILE") or ".bot_state/failures.json")


def load() -> dict:
    try:
        return json.loads(_path().read_text())
    except Exception:
        return {}


def save(state: dict) -> None:
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    os.replace(tmp, p)  # atomic on Windows and POSIX


def _utc(dt):
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def effective_deadline(close_time, spot_time) -> datetime | None:
    times = [t for t in (_utc(close_time), _utc(spot_time)) if t is not None]
    return min(times) if times else None


def should_skip(state: dict, qid: int, deadline: datetime | None, now: datetime) -> bool:
    if deadline is not None and deadline <= now:  # checked first, also for questions with no failure record
        return True
    rec = state.get(str(qid))
    if not rec:
        return False
    if rec.get("total", 0) >= MAX_TOTAL_ATTEMPTS:
        return True
    last = datetime.fromisoformat(rec["last"]) if rec.get("last") else None
    if deadline is not None and deadline - now <= timedelta(minutes=LAST_CHANCE_MIN):
        return last is not None and now - last < timedelta(minutes=LAST_CHANCE_SPACING_MIN)
    if rec.get("count", 0) < MAX_FAILURES:
        return False
    return last is not None and now - last < timedelta(minutes=COOLDOWN_MIN)


def record(state: dict, qid: int, ok: bool, now: datetime) -> None:
    if ok:
        state.pop(str(qid), None)
        return
    rec = state.setdefault(str(qid), {"count": 0, "total": 0})
    rec["count"] = rec.get("count", 0) + 1
    rec["total"] = rec.get("total", 0) + 1
    rec["last"] = now.isoformat()
