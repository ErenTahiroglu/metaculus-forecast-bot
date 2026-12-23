"""Single submission gateway: one final prediction per question, durable state, reconciliation.

Every forecast source produces a *candidate*. Only this gateway talks to the
Metaculus write API, and it submits at most one prediction per question.

Durability: a SQLite journal (WAL mode, transactions). Before any API call
the row moves to `submitting` in a committed transaction (write-ahead), so a
crash at any point leaves evidence that a submission may have happened.

Reconciliation: before submitting, and when resolving `submitting` or
`uncertain` rows, the gateway reads the question from the API. If the
account already has a forecast on it (`already_forecasted`, latest
`start_time`), it does not submit again. Metaculus offers no idempotency key,
so exactly-once delivery is NOT guaranteed. What is guaranteed:
- no second prediction is sent while any row for the question is
  `submitting`, `uncertain` or `submitted`;
- no prediction is sent when the API shows an existing forecast by the account;
- an ambiguous outcome is never retried blindly. It stays `uncertain` until
  reconciliation proves either "forecast exists" (-> submitted) or, after a
  grace period, "no forecast exists" (-> eligible again, at most
  MAX_UNCERTAIN_RETRIES times).

Concurrency: within one host the journal serialises claims with BEGIN
IMMEDIATE. Across hosts (Windows service plus hosted fallback) a lease
(`LeaseStore`) must be held: only the lease holder submits. The lease uses
compare-and-swap, e.g. the GitHub contents API `sha` precondition.

Comments: posted only after the prediction is known to be submitted. The text
is built from the exact submitted values stored in the journal (not from any
mutable file) and its hash is recorded. A failed or ambiguous comment is
retried at most MAX_COMMENT_ATTEMPTS times; duplicates are possible only if
the API accepted a comment whose response was lost.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Protocol

from submission_control import submissions_allowed

logger = logging.getLogger("gateway")

UNCERTAIN_GRACE = timedelta(minutes=10)
MAX_UNCERTAIN_RETRIES = 1
MAX_COMMENT_ATTEMPTS = 3
DEADLINE_MARGIN = timedelta(minutes=5)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def payload_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Rejected(Exception):
    """Permanent: the candidate can never be submitted as is."""


class Transient(Exception):
    """Retry later (network, API 5xx, lease not held)."""


@dataclass
class FinalForecast:
    question_id: int
    post_id: int
    question_type: str
    question_revision: str          # hash of the question text/criteria/bounds the forecast was made for
    deadline: datetime              # earliest of spot scoring time and close time
    prediction: object              # float | dict[str, float] | list[float] (CDF)
    summary: str                    # human-readable final values, e.g. "Probability: 27.0%"
    rationale: str                  # rationale for THIS aggregated prediction
    source: str                     # "gemma", "aggregate(gemma,chatgpt)", ...


class Api(Protocol):
    def current_state(self, post_id: int, question_id: int) -> dict: ...
    def submit(self, f: FinalForecast) -> None: ...
    def comment(self, post_id: int, text: str) -> None: ...


class LeaseStore(Protocol):
    def acquire(self, holder: str, ttl: timedelta) -> bool: ...


class Journal:
    def __init__(self, path: str):
        self.db = sqlite3.connect(path, timeout=30, isolation_level=None, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS submissions(
                question_id INTEGER PRIMARY KEY,
                post_id INTEGER, state TEXT, revision TEXT, payload_hash TEXT,
                summary TEXT, rationale TEXT, source TEXT,
                started_at TEXT, updated_at TEXT, uncertain_retries INTEGER DEFAULT 0,
                comment_state TEXT, comment_hash TEXT, comment_attempts INTEGER DEFAULT 0,
                last_error TEXT)"""
        )

    def get(self, qid: int) -> dict | None:
        cur = self.db.execute("SELECT * FROM submissions WHERE question_id=?", (qid,))
        row = cur.fetchone()
        return dict(zip([c[0] for c in cur.description], row)) if row else None

    def claim(self, f: FinalForecast, h: str) -> bool:
        """Atomically move the question to `submitting` (write-ahead). False if another claim holds it."""
        now = utcnow().isoformat()
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row = self.get(f.question_id)
            if row and row["state"] in {"submitting", "uncertain", "submitted"}:
                self.db.execute("ROLLBACK")
                return False
            retries = row["uncertain_retries"] if row else 0
            self.db.execute(
                """INSERT OR REPLACE INTO submissions(question_id, post_id, state, revision, payload_hash,
                   summary, rationale, source, started_at, updated_at, uncertain_retries, comment_state,
                   comment_attempts) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,0)""",
                (f.question_id, f.post_id, "submitting", f.question_revision, h, f.summary, f.rationale,
                 f.source, now, now, retries, "none"),
            )
            self.db.execute("COMMIT")
            return True
        except Exception:
            self.db.execute("ROLLBACK")
            raise

    def set(self, qid: int, **fields):
        fields["updated_at"] = utcnow().isoformat()
        cols = ", ".join(f"{k}=?" for k in fields)
        self.db.execute(f"UPDATE submissions SET {cols} WHERE question_id=?", (*fields.values(), qid))


class Gateway:
    def __init__(self, journal: Journal, api: Api, lease: LeaseStore, holder: str,
                 clock: Callable[[], datetime] = utcnow):
        self.j, self.api, self.lease, self.holder, self.clock = journal, api, lease, holder, clock

    # ---------- reconciliation ----------
    def _api_has_forecast(self, f_or_row) -> tuple[bool, datetime | None, dict]:
        state = self.api.current_state(f_or_row["post_id"], f_or_row["question_id"])
        return bool(state.get("already_forecasted")), state.get("last_forecast_time"), state

    def reconcile(self, qid: int) -> str | None:
        row = self.j.get(qid)
        if not row or row["state"] not in {"submitting", "uncertain"}:
            return row["state"] if row else None
        try:
            has, last, _ = self._api_has_forecast(row)
        except Exception as e:  # cannot reconcile now
            logger.warning(f"reconcile q{qid}: API unavailable ({type(e).__name__})")
            return row["state"]
        started = datetime.fromisoformat(row["started_at"])
        if has and (last is None or last >= started - timedelta(seconds=5)):
            self.j.set(qid, state="submitted", last_error=None)
            return "submitted"
        if has:  # a forecast exists but predates our attempt: someone else submitted earlier
            self.j.set(qid, state="submitted", last_error="pre-existing forecast")
            return "submitted"
        # no forecast visible
        if self.clock() - started < UNCERTAIN_GRACE:
            self.j.set(qid, state="uncertain")
            return "uncertain"
        if row["uncertain_retries"] < MAX_UNCERTAIN_RETRIES:
            self.j.set(qid, state="retryable", uncertain_retries=row["uncertain_retries"] + 1)
            return "retryable"
        self.j.set(qid, state="failed", last_error="unconfirmed after retries")
        return "failed"

    # ---------- submission ----------
    def submit(self, f: FinalForecast) -> str:
        if not submissions_allowed():
            raise Transient("submissions are stopped by the global control")
        now = self.clock()
        if now >= f.deadline - DEADLINE_MARGIN:
            raise Rejected("deadline passed or too close")
        if not self.lease.acquire(self.holder, ttl=timedelta(minutes=15)):
            raise Transient("lease held by another runtime")
        h = payload_hash({"p": f.prediction, "rev": f.question_revision, "r": f.rationale})
        existing = self.j.get(f.question_id)
        if existing and existing["state"] in {"submitting", "uncertain"}:
            state = self.reconcile(f.question_id)
            if state != "retryable":
                return state
        elif existing and existing["state"] in {"submitted", "failed", "rejected"}:
            return existing["state"]
        # authoritative pre-check
        try:
            has, _, current = self._api_has_forecast({"post_id": f.post_id, "question_id": f.question_id})
        except Exception as e:
            raise Transient(f"pre-check failed: {type(e).__name__}")
        if not current.get("open", True):
            raise Rejected("question is not open")
        if current.get("revision") and current["revision"] != f.question_revision:
            raise Rejected("stale question revision")
        if current.get("type") and current["type"] != f.question_type:
            raise Rejected("question type mismatch")
        if has:
            if not existing:
                self.j.claim(f, h)
            self.j.set(f.question_id, state="submitted", last_error="pre-existing forecast")
            return "already_forecasted"
        if not self.j.claim(f, h):
            return self.j.get(f.question_id)["state"]
        # re-check the global stop right before the irreversible call
        if not submissions_allowed():
            self.j.set(f.question_id, state="retryable", last_error="stopped before send")
            raise Transient("submissions stopped before send")
        try:
            self.api.submit(f)
        except Exception as e:
            # outcome unknown (timeout, lost response) unless clearly a client-side rejection
            status = getattr(e, "status_code", None)
            if status is not None and 400 <= status < 500 and status not in (408, 409, 429):
                self.j.set(f.question_id, state="rejected", last_error=f"HTTP {status}")
                raise Rejected(f"API rejected the forecast (HTTP {status})")
            self.j.set(f.question_id, state="uncertain", last_error=type(e).__name__)
            return "uncertain"
        self.j.set(f.question_id, state="submitted", last_error=None)
        self.post_comment(f.question_id)
        return "submitted"

    def post_comment(self, qid: int) -> str:
        row = self.j.get(qid)
        if not row or row["state"] != "submitted" or row["comment_state"] == "posted":
            return row["comment_state"] if row else "none"
        if row["comment_attempts"] >= MAX_COMMENT_ATTEMPTS:
            return "gave_up"
        text = (f"{row['summary']}\n\n{row['rationale']}\n\n(Final forecast from: {row['source']})")
        ch = payload_hash(text)
        self.j.set(qid, comment_state="sending", comment_hash=ch, comment_attempts=row["comment_attempts"] + 1)
        try:
            self.api.comment(row["post_id"], text)
        except Exception as e:
            self.j.set(qid, comment_state="pending", last_error=f"comment: {type(e).__name__}")
            return "pending"
        self.j.set(qid, comment_state="posted")
        return "posted"

    def resume(self) -> dict:
        """Run after a restart: reconcile in-flight rows and retry pending comments."""
        out = {}
        for (qid,) in self.j.db.execute(
                "SELECT question_id FROM submissions WHERE state IN ('submitting','uncertain') "
                "OR (state='submitted' AND comment_state IN ('sending','pending'))").fetchall():
            st = self.reconcile(qid)
            if st == "submitted":
                st = f"submitted/{self.post_comment(qid)}"
            out[qid] = st
        return out


class InMemoryLease:
    """Test double with compare-and-swap semantics, like the GitHub contents API `sha` check."""

    def __init__(self):
        self.value, self.version = None, 0

    def read(self):
        return self.value, self.version

    def cas(self, expected_version, value) -> bool:
        if self.version != expected_version:
            return False
        self.value, self.version = value, self.version + 1
        return True

    def acquire(self, holder: str, ttl: timedelta) -> bool:
        cur, ver = self.read()
        now = time.time()
        if cur and cur["holder"] != holder and cur["expires"] > now:
            return False
        return self.cas(ver, {"holder": holder, "expires": now + ttl.total_seconds()})
