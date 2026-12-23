"""The single submission path: every forecast is a candidate, and only this gateway writes to Metaculus.

Pipeline per question:
  candidate -> global stop check -> authoritative state (strict, fail closed)
  -> identity / tournament / open / type / revision / deadline / payload checks
  -> existing-forecast check -> lease (primary runtime) -> local write-ahead row
  -> per-question claim (one sender per question across runtimes)
  -> final stop + authority + deadline check -> ONE send -> comment.

Delivery semantics (no exactly-once claim):
- A request whose outcome is unknown (timeout after send, dropped connection,
  HTTP 5xx) becomes `ambiguous` and is NEVER resent automatically (RT-33).
  Later reconciliation can only confirm it (`submitted`) when the API shows the
  account's forecast with the same values; otherwise it stays a missed question.
- A request with authoritative evidence of non-delivery (connection never made,
  401/403/429) becomes `not_delivered` and may be resent, at most
  MAX_DELIVERY_ATTEMPTS times in total, by the claim owner only.
- A crash while a request is in flight leaves `submitting`, treated as ambiguous.

Comments (RT-35): only for predictions this gateway sent, or confirmed with
matching values. Text = gateway-made summary of the exact payload + the
candidate's rationale + source, stored before the prediction is sent.
`resume()` posts comments that were never attempted (crash between the
prediction and the comment). An ambiguous comment response is not retried
(`comment_ambiguous`) and is reported for a person to check.

Global stop (RT-36): `submissions_allowed()` gates predictions AND comments,
checked at entry and again right before each send. In a running process this
sees the stop file (and environment) at that moment; a GitHub repository
variable change does not reach a running job, so hosted runs are stopped by
cancelling the run.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable

from coordination import CoordinationUnavailable, new_nonce
from metaculus_adapter import (Ambiguous, ApiRejected, NotDelivered, StateUnavailable, payload_matches,
                               validate_prediction)
from submission_control import submissions_allowed

logger = logging.getLogger("gateway")

DEADLINE_MARGIN = timedelta(minutes=5)
MAX_DELIVERY_ATTEMPTS = 2
MAX_COMMENT_ATTEMPTS = 3
MIN_RATIONALE_CHARS = 40
MAX_COMMENT_CHARS = 20000
FINAL = {"shadow_ok", "submitted", "submitted_unverified", "rejected", "existing", "taken", "expired", "ambiguous_final"}


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def payload_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Rejected(Exception):
    """Permanent: this candidate can never be submitted."""


class Transient(Exception):
    """Not now (stop switch, API or coordination unavailable, not the primary runtime)."""


@dataclass
class Candidate:
    question_id: int
    post_id: int
    question_type: str
    question_revision: str
    prediction: object           # float | dict[str, float] | list[float] (CDF)
    rationale: str
    source: str                  # "gemma", later "aggregate(gemma,chatgpt)"


def summarize(payload: dict) -> str:
    if "probability_yes" in payload:
        return f"Final forecast: {payload['probability_yes'] * 100:.1f}% Yes"
    if "probability_yes_per_category" in payload:
        parts = ", ".join(f"{k}: {v * 100:.1f}%" for k, v in payload["probability_yes_per_category"].items())
        return f"Final forecast: {parts}"
    cdf = payload["continuous_cdf"]
    n = len(cdf) - 1

    def q(p):
        i = next((i for i, v in enumerate(cdf) if v >= p), n)
        return f"{i / n:.3f}"
    return f"Final forecast (CDF over the question range, 0=min, 1=max): 10%@{q(.1)}, 50%@{q(.5)}, 90%@{q(.9)}"


class Journal:
    COLS = ("question_id INTEGER PRIMARY KEY, post_id INTEGER, state TEXT, revision TEXT, payload TEXT, "
            "payload_hash TEXT, comment_text TEXT, source TEXT, nonce TEXT, started_at TEXT, updated_at TEXT, "
            "delivery_attempts INTEGER DEFAULT 0, comment_state TEXT DEFAULT 'none', "
            "comment_attempts INTEGER DEFAULT 0, last_error TEXT")

    def __init__(self, path: str):
        self.db = sqlite3.connect(path, timeout=30, isolation_level=None, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute(f"CREATE TABLE IF NOT EXISTS submissions({self.COLS})")

    def get(self, qid: int) -> dict | None:
        cur = self.db.execute("SELECT * FROM submissions WHERE question_id=?", (qid,))
        row = cur.fetchone()
        return dict(zip([c[0] for c in cur.description], row)) if row else None

    def begin(self, qid: int, **row) -> bool:
        """Write-ahead: create or reopen the row in state `claiming`. False if another local worker holds it."""
        self.db.execute("BEGIN IMMEDIATE")
        try:
            cur = self.get(qid)
            if cur and cur["state"] not in {"not_delivered", "claimed"}:
                self.db.execute("ROLLBACK")
                return False
            if cur:
                self.db.execute("UPDATE submissions SET updated_at=? WHERE question_id=?", (utcnow().isoformat(), qid))
            else:
                row.update(question_id=qid, state="claiming", started_at=utcnow().isoformat(),
                           updated_at=utcnow().isoformat())
                cols = ", ".join(row)
                self.db.execute(f"INSERT INTO submissions({cols}) VALUES({', '.join('?' * len(row))})",
                                tuple(row.values()))
            self.db.execute("COMMIT")
            return True
        except Exception:
            self.db.execute("ROLLBACK")
            raise

    def record(self, qid: int, **row):
        """Insert a terminal row for a question this runtime will not send (existing/expired)."""
        row.update(question_id=qid, updated_at=utcnow().isoformat())
        cols = ", ".join(row)
        self.db.execute(f"INSERT OR IGNORE INTO submissions({cols}) VALUES({', '.join('?' * len(row))})",
                        tuple(row.values()))

    def transition(self, qid: int, from_states: set, to_state: str, **fields) -> bool:
        """Atomic compare-and-set on the row state: only one local worker can win a transition."""
        fields.update(state=to_state, updated_at=utcnow().isoformat())
        cols = ", ".join(f"{k}=?" for k in fields)
        marks = ", ".join("?" * len(from_states))
        cur = self.db.execute(f"UPDATE submissions SET {cols} WHERE question_id=? AND state IN ({marks})",
                              (*fields.values(), qid, *from_states))
        return cur.rowcount == 1

    def set(self, qid: int, **fields):
        fields["updated_at"] = utcnow().isoformat()
        cols = ", ".join(f"{k}=?" for k in fields)
        self.db.execute(f"UPDATE submissions SET {cols} WHERE question_id=?", (*fields.values(), qid))


class Gateway:
    def __init__(self, journal: Journal, api, coordinator, allowed_tournaments: set,
                 clock: Callable[[], datetime] = utcnow, shadow: bool = False):
        if not allowed_tournaments:
            raise ValueError("an explicit tournament allow-list is required")
        self.j, self.api, self.coord = journal, api, coordinator
        self.allowed, self.clock, self.shadow = set(map(str, allowed_tournaments)), clock, shadow

    def should_forecast(self, qid: int) -> bool:
        """False once this runtime has a terminal or in-flight record for the question (saves LLM calls)."""
        row = self.j.get(qid)
        return not row or row["state"] in {"not_delivered", "claimed"}

    # ---------- validation ----------
    def _validate(self, c: Candidate):
        try:
            st = self.api.current_state(c.post_id, c.question_id)
        except StateUnavailable as e:
            raise Transient(f"state unavailable: {e}")
        if st.post_id != c.post_id or st.question_id != c.question_id:
            raise Rejected("question/post identity mismatch")
        if not st.in_any(self.allowed):
            raise Rejected("question is not in an allowed tournament")
        if not st.is_open:
            raise Rejected(f"question status is {st.status}")
        if st.type != c.question_type:
            raise Rejected("question type changed")
        if st.revision != c.question_revision:
            raise Rejected("question changed since the forecast was made")
        if self.clock() >= st.deadline - DEADLINE_MARGIN:
            raise Rejected("past or too close to the scoring deadline")
        rationale = (c.rationale or "").strip()
        if len(rationale) < MIN_RATIONALE_CHARS:
            raise Rejected("rationale missing or too short")
        try:
            payload = validate_prediction(st, c.prediction)
        except ApiRejected as e:
            raise Rejected(f"invalid prediction: {e}")
        text = f"{summarize(payload)}\n\n{rationale}\n\n(Forecast source: {c.source})"[:MAX_COMMENT_CHARS]
        return st, payload, text

    # ---------- submission ----------
    def submit(self, c: Candidate) -> str:
        if not submissions_allowed() and not self.shadow:
            raise Transient("submissions are stopped")
        row = self.j.get(c.question_id)
        if row:
            if row["state"] in FINAL:
                return row["state"]
            if row["state"] in {"ambiguous", "submitting"}:
                state = self.reconcile(c.question_id)
                if state == "submitted":
                    self.post_comment(c.question_id)
                return state
            if row["state"] == "claiming":
                owner = self._claim_owner(row)
                if owner == "taken":
                    self.j.set(c.question_id, state="taken")
                    return "taken"
                if owner != "ours":
                    return "claiming"
                self.j.set(c.question_id, state="claimed")
                row = self.j.get(c.question_id)
            if row["state"] == "not_delivered" and row["delivery_attempts"] >= MAX_DELIVERY_ATTEMPTS:
                self.j.set(c.question_id, state="ambiguous_final", last_error="delivery attempts exhausted")
                return "ambiguous_final"
        st, payload, text = self._validate(c)
        if row and row["state"] in {"claimed", "not_delivered"} and row["payload_hash"] != payload_hash(payload):
            payload, text = json.loads(row["payload"]), row["comment_text"]  # one payload per claim
        if st.already_forecasted:
            if row:
                self.j.set(c.question_id, state="existing", last_error="account already has a forecast")
            else:
                self.j.record(c.question_id, post_id=c.post_id, state="existing", source="api",
                              started_at=self.clock().isoformat(), last_error="account already has a forecast")
            return "existing"
        if self.shadow:
            self.j.record(c.question_id, post_id=c.post_id, state="shadow_ok", source=c.source,
                          payload_hash=payload_hash(payload), started_at=self.clock().isoformat())
            logger.info(f"SHADOW: would submit q{c.question_id} (values not logged)")
            return "shadow_ok"
        if not self.coord.hold_authority():
            raise Transient("not the primary runtime")
        h = payload_hash(payload)
        nonce = row["nonce"] if row else new_nonce()
        if not self.j.begin(c.question_id, post_id=c.post_id, revision=c.question_revision,
                            payload=json.dumps(payload), payload_hash=h, comment_text=text,
                            source=c.source, nonce=nonce):
            return self.j.get(c.question_id)["state"]
        row = self.j.get(c.question_id)
        if row["state"] == "claiming":
            try:
                owner = self.coord.claim_question(c.question_id, nonce, h)
            except CoordinationUnavailable as e:
                raise Transient(f"claim not established: {e}")  # row stays `claiming`; read back next time
            if owner != "ours":
                self.j.transition(c.question_id, {"claiming"}, "taken")
                return "taken"
            self.j.transition(c.question_id, {"claiming"}, "claimed")
        return self._send(c.question_id, st)

    def _claim_owner(self, row) -> str:
        try:
            return self.coord.claim_owner(row["question_id"], row["nonce"])
        except CoordinationUnavailable:
            return "unknown"

    def _send(self, qid: int, st) -> str:
        row = self.j.get(qid)
        if not submissions_allowed():
            raise Transient("submissions stopped before send")
        if not self.coord.authority_fresh():
            raise Transient("lease renewal too old to send")
        if self.clock() >= st.deadline - DEADLINE_MARGIN:
            self.j.set(qid, state="expired")
            return "expired"
        if not self.j.transition(qid, {"claimed", "not_delivered"}, "submitting",
                                 delivery_attempts=row["delivery_attempts"] + 1):
            return self.j.get(qid)["state"]  # another local worker took it
        try:
            self.api.submit(qid, json.loads(row["payload"]))
        except NotDelivered as e:
            self.j.set(qid, state="not_delivered", last_error=str(e))
            return "not_delivered"
        except ApiRejected as e:
            self.j.set(qid, state="rejected", last_error=str(e))
            raise Rejected(f"API rejected the forecast: {e}")
        except Ambiguous as e:
            self.j.set(qid, state="ambiguous", last_error=str(e))
            return "ambiguous"
        except Exception as e:  # unknown failure after the request may have left: ambiguous
            self.j.set(qid, state="ambiguous", last_error=type(e).__name__)
            return "ambiguous"
        self.j.set(qid, state="submitted", last_error=None)
        self.post_comment(qid)
        return "submitted"

    # ---------- reconciliation ----------
    def reconcile(self, qid: int) -> str:
        """Ambiguous rows can only be CONFIRMED, never resent."""
        row = self.j.get(qid)
        if not row or row["state"] not in {"ambiguous", "submitting"}:
            return row["state"] if row else "none"
        try:
            st = self.api.current_state(row["post_id"], qid)
        except StateUnavailable:
            return row["state"]
        if not st.already_forecasted:
            if row["state"] == "submitting":
                self.j.set(qid, state="ambiguous", last_error="in flight at crash")
            return "ambiguous"
        started = datetime.fromisoformat(row["started_at"])
        match = payload_matches(st, json.loads(row["payload"]))
        recent = st.last_forecast_time is None or st.last_forecast_time >= started - timedelta(seconds=5)
        if match and recent:
            self.j.set(qid, state="submitted", last_error="confirmed by reconciliation")
            return "submitted"
        self.j.set(qid, state="submitted_unverified", comment_state="blocked_unverified",
                   last_error="a forecast exists but its values or time do not match this request")
        return "submitted_unverified"

    # ---------- comments ----------
    def post_comment(self, qid: int) -> str:
        row = self.j.get(qid)
        if not row or row["state"] != "submitted":
            return row["comment_state"] if row else "none"
        if row["comment_state"] not in {"none", "pending"}:
            return row["comment_state"]
        if row["comment_attempts"] >= MAX_COMMENT_ATTEMPTS:
            self.j.set(qid, comment_state="gave_up")
            return "gave_up"
        if not submissions_allowed():
            return row["comment_state"]
        self.j.set(qid, comment_state="sending", comment_attempts=row["comment_attempts"] + 1)
        try:
            self.api.comment(row["post_id"], row["comment_text"])
        except NotDelivered as e:
            self.j.set(qid, comment_state="pending", last_error=f"comment: {e}")
            return "pending"
        except ApiRejected as e:
            self.j.set(qid, comment_state="rejected", last_error=f"comment: {e}")
            return "rejected"
        except Exception as e:
            self.j.set(qid, comment_state="comment_ambiguous", last_error=f"comment: {type(e).__name__}")
            return "comment_ambiguous"
        self.j.set(qid, comment_state="posted")
        return "posted"

    def resume(self) -> dict:
        """After a restart: resolve in-flight rows, read back claims, post never-attempted comments."""
        out = {}
        rows = self.j.db.execute(
            "SELECT question_id, state, comment_state FROM submissions WHERE state IN "
            "('submitting','ambiguous','claiming') OR (state='submitted' AND comment_state IN "
            "('none','pending','sending'))").fetchall()
        for qid, state, cstate in rows:
            if state == "claiming":
                owner = self._claim_owner(self.j.get(qid))
                if owner == "ours":
                    self.j.set(qid, state="claimed")
                elif owner == "taken":
                    self.j.set(qid, state="taken")
                out[qid] = self.j.get(qid)["state"]
                continue
            if state in {"submitting", "ambiguous"}:
                state = self.reconcile(qid)
            if state == "submitted":
                if cstate == "sending":  # crashed mid-comment: outcome unknown
                    self.j.set(qid, comment_state="comment_ambiguous")
                    out[qid] = "submitted/comment_ambiguous"
                    continue
                out[qid] = f"submitted/{self.post_comment(qid)}"
            else:
                out[qid] = state
        return out

    def report(self) -> dict:
        """Operational metadata only (no forecast values), for a person to review."""
        rows = self.j.db.execute("SELECT state, comment_state, COUNT(*) FROM submissions GROUP BY 1, 2").fetchall()
        return {f"{s}/{c}": n for s, c, n in rows}
