"""Stop re-running a question that keeps failing, without giving up near its deadline.

Each watcher pass is a new process, so the failure history lives in a small
JSON file in the runner's workspace (never committed). After MAX_FAILURES
consecutive failures a question is skipped for COOLDOWN_MIN minutes, unless it
closes within LAST_CHANCE_MIN minutes. One success clears its history.
Run 51209440690 retried question 47054 27 times in one job (parser errors).
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

MAX_FAILURES = int(os.getenv("QUESTION_MAX_FAILURES") or "3")
COOLDOWN_MIN = int(os.getenv("QUESTION_COOLDOWN_MIN") or "60")
LAST_CHANCE_MIN = int(os.getenv("QUESTION_LAST_CHANCE_MIN") or "45")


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
    p.write_text(json.dumps(state, indent=1))


def should_skip(state: dict, qid: int, close_time: datetime | None, now: datetime) -> bool:
    rec = state.get(str(qid))
    if not rec or rec.get("count", 0) < MAX_FAILURES:
        return False
    if close_time is not None:
        ct = close_time if close_time.tzinfo else close_time.replace(tzinfo=timezone.utc)
        if ct - now <= timedelta(minutes=LAST_CHANCE_MIN):
            return False
    last = datetime.fromisoformat(rec["last"])
    return now - last < timedelta(minutes=COOLDOWN_MIN)


def record(state: dict, qid: int, ok: bool, now: datetime) -> None:
    if ok:
        state.pop(str(qid), None)
    else:
        rec = state.setdefault(str(qid), {"count": 0})
        rec["count"] = rec.get("count", 0) + 1
        rec["last"] = now.isoformat()
