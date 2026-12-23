"""Strict Metaculus API adapter used only by the submission gateway.

Reads: GET /api/posts/{post_id}/ (bounded retries; reads are safe to repeat).
Writes: POST /api/questions/forecast/ and POST /api/comments/create/, each sent
exactly ONCE per call. The forecasting_tools SDK wraps its write calls in a
retry-on-timeout decorator, which would resend a request whose response was
lost; this adapter never does that.

Every field the gateway depends on is required. A missing or malformed field
raises StateUnavailable and the gateway does not submit (fail closed).

Error classes for writes:
- NotDelivered: authoritative evidence the server did not process the request
  (connection never established, HTTP 401/403/429). Safe to retry later.
- ApiRejected: the server processed and refused the request (HTTP 400/404/422 and
  other 4xx). Do not retry the same payload.
- Ambiguous: anything else (read/write timeout, dropped connection after send,
  HTTP 5xx). The server may have recorded the forecast. Never retried blindly.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

import httpx

BASE_URL = os.getenv("METACULUS_API_BASE_URL") or "https://www.metaculus.com/api"
SUPPORTED_TYPES = {"binary", "multiple_choice", "numeric", "date", "discrete"}
MIN_CDF_STEP = 5e-05          # the SDK enforces this step; Metaculus rejects flatter CDFs
OPEN_BOUND_MIN = 0.001        # open bound: at least 0.1% mass outside the range
BINARY_MIN, BINARY_MAX = 0.001, 0.999


class StateUnavailable(Exception):
    """A required field is missing or the question cannot be read: do not submit."""


class NotDelivered(Exception):
    pass


class ApiRejected(Exception):
    pass


class Ambiguous(Exception):
    pass


def _dt(v) -> datetime | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return datetime.fromtimestamp(v, tz=timezone.utc)
    d = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def question_revision(q: dict) -> str:
    """Hash of everything a forecast depends on. A change means the candidate is stale."""
    material = {k: q.get(k) for k in ("id", "type", "title", "resolution_criteria", "fine_print",
                                      "options", "scaling", "open_lower_bound", "open_upper_bound")}
    return hashlib.sha256(json.dumps(material, sort_keys=True, default=str).encode()).hexdigest()[:16]


@dataclass
class QuestionState:
    post_id: int
    question_id: int
    type: str
    status: str
    is_open: bool
    tournament_ids: set = field(default_factory=set)
    tournament_slugs: set = field(default_factory=set)
    default_project_id: int | None = None
    close_time: datetime | None = None
    spot_time: datetime | None = None
    deadline: datetime | None = None
    revision: str = ""
    already_forecasted: bool = False
    last_forecast_time: datetime | None = None
    latest_values: list | None = None
    options: list | None = None
    open_lower: bool | None = None
    open_upper: bool | None = None
    cdf_size: int | None = None

    def in_any(self, allowed: set) -> bool:
        ids = {str(i) for i in self.tournament_ids} | {str(s) for s in self.tournament_slugs}
        if self.default_project_id is not None:
            ids.add(str(self.default_project_id))
        return bool(ids & {str(a) for a in allowed})


def _require(d: dict, key: str, kind=None):
    if not isinstance(d, dict) or key not in d or d[key] is None:
        raise StateUnavailable(f"missing field: {key}")
    v = d[key]
    if kind is not None and not isinstance(v, kind):
        raise StateUnavailable(f"bad field type: {key}")
    return v


def parse_state(post: dict, question_id: int) -> QuestionState:
    post_id = _require(post, "id", int)
    q = post.get("question")
    if not (isinstance(q, dict) and q.get("id") == question_id):
        group = (post.get("group_of_questions") or {}).get("questions") or []
        q = next((g for g in group if isinstance(g, dict) and g.get("id") == question_id), None)
    if q is None:
        if post.get("conditional"):
            raise StateUnavailable("conditional questions are not supported by the gateway")
        raise StateUnavailable(f"question {question_id} not found in post {post_id}")
    qtype = _require(q, "type", str)
    if qtype not in SUPPORTED_TYPES:
        raise StateUnavailable(f"unsupported question type {qtype}")
    status = _require(q, "status", str)
    close = _dt(_require(q, "scheduled_close_time"))
    spot = _dt(q.get("spot_scoring_time"))
    mf = _require(q, "my_forecasts", dict)  # absent when the request is not authenticated
    history = mf.get("history")
    if not isinstance(history, list):
        raise StateUnavailable("my_forecasts.history missing")
    latest = mf.get("latest") if isinstance(mf.get("latest"), dict) else None
    projects = _require(post, "projects", dict)
    tours = list(projects.get("tournament") or []) + list(projects.get("question_series") or [])
    st = QuestionState(
        post_id=post_id, question_id=question_id, type=qtype, status=status, is_open=(status == "open"),
        tournament_ids={t.get("id") for t in tours if isinstance(t, dict) and t.get("id") is not None},
        tournament_slugs={t.get("slug") for t in tours if isinstance(t, dict) and t.get("slug")},
        default_project_id=(projects.get("default_project") or {}).get("id"),
        close_time=close, spot_time=spot, deadline=min(x for x in (close, spot) if x is not None),
        revision=question_revision(q), already_forecasted=len(history) > 0,
        last_forecast_time=_dt(latest.get("start_time")) if latest else None,
        latest_values=latest.get("forecast_values") if latest else None,
    )
    if qtype == "multiple_choice":
        opts = _require(q, "options", list)
        if len(opts) < 2 or not all(isinstance(o, str) for o in opts) or len(set(opts)) != len(opts):
            raise StateUnavailable("bad options")
        st.options = opts
    elif qtype in {"numeric", "date", "discrete"}:
        scaling = _require(q, "scaling", dict)
        st.open_lower = _require(q, "open_lower_bound", bool)
        st.open_upper = _require(q, "open_upper_bound", bool)
        n = scaling.get("inbound_outcome_count")
        st.cdf_size = (int(n) + 1) if n else 201
    return st


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_prediction(st: QuestionState, prediction) -> dict:
    """Return the exact API payload, or raise ApiRejected. Nothing is repaired here."""
    if st.type == "binary":
        if not _finite(prediction) or not (BINARY_MIN <= prediction <= BINARY_MAX):
            raise ApiRejected("binary probability out of [0.001, 0.999]")
        return {"probability_yes": float(prediction)}
    if st.type == "multiple_choice":
        if not isinstance(prediction, dict) or set(prediction) != set(st.options):
            raise ApiRejected("option labels do not match the question")
        vals = [prediction[o] for o in st.options]
        if not all(_finite(v) and 0 < v < 1 for v in vals) or abs(math.fsum(vals) - 1) > 1e-6:
            raise ApiRejected("multiple-choice probabilities invalid")
        return {"probability_yes_per_category": {o: float(prediction[o]) for o in st.options}}
    cdf = prediction
    if not isinstance(cdf, (list, tuple)) or len(cdf) != st.cdf_size or not all(_finite(v) for v in cdf):
        raise ApiRejected(f"CDF must have {st.cdf_size} finite values")
    if not all(0 <= v <= 1 for v in cdf):
        raise ApiRejected("CDF outside [0, 1]")
    if any(b - a < MIN_CDF_STEP - 1e-12 for a, b in zip(cdf, cdf[1:])):
        raise ApiRejected("CDF not increasing by the minimum step")
    if st.open_lower is False and abs(cdf[0]) > 1e-9:
        raise ApiRejected("closed lower bound requires cdf[0] == 0")
    if st.open_lower is True and cdf[0] < OPEN_BOUND_MIN - 1e-12:
        raise ApiRejected("open lower bound requires cdf[0] >= 0.001")
    if st.open_upper is False and abs(cdf[-1] - 1) > 1e-9:
        raise ApiRejected("closed upper bound requires cdf[-1] == 1")
    if st.open_upper is True and cdf[-1] > 1 - OPEN_BOUND_MIN + 1e-12:
        raise ApiRejected("open upper bound requires cdf[-1] <= 0.999")
    return {"continuous_cdf": [float(v) for v in cdf]}


def payload_matches(st: QuestionState, payload: dict, tol: float = 1e-4) -> bool | None:
    """Does the account's latest forecast equal `payload`? None when the API gave no values to compare."""
    vals = st.latest_values
    if not isinstance(vals, list) or not vals:
        return None
    if "probability_yes" in payload:
        exp = [1 - payload["probability_yes"], payload["probability_yes"]]
    elif "probability_yes_per_category" in payload:
        exp = list(payload["probability_yes_per_category"].values())
    else:
        exp = payload["continuous_cdf"]
    if len(vals) != len(exp) or not all(_finite(v) for v in vals):
        return False
    return all(abs(a - b) <= tol for a, b in zip(vals, exp))


def _classify_write(e: Exception) -> Exception:
    if isinstance(e, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.UnsupportedProtocol)):
        return NotDelivered(type(e).__name__)
    return Ambiguous(type(e).__name__)


def _classify_status(r: httpx.Response) -> Exception | None:
    if r.status_code < 300:
        return None
    if r.status_code in (401, 403, 429):
        return NotDelivered(f"HTTP {r.status_code}")
    if 400 <= r.status_code < 500 and r.status_code not in (408, 409):
        return ApiRejected(f"HTTP {r.status_code}")
    return Ambiguous(f"HTTP {r.status_code}")


class MetaculusAdapter:
    def __init__(self, token: str | None = None, base_url: str = BASE_URL, transport=None,
                 timeout: float = 30.0, read_retries: int = 2, sleep=time.sleep, comment_private: bool = True):
        token = token or os.getenv("METACULUS_TOKEN")
        if not token:
            raise StateUnavailable("METACULUS_TOKEN not set")
        self.base = base_url.rstrip("/")
        self.http = httpx.Client(timeout=timeout, transport=transport, follow_redirects=False,
                                 headers={"Authorization": f"Token {token}", "Accept-Language": "en"})
        self.read_retries, self.sleep, self.comment_private = read_retries, sleep, comment_private

    def current_state(self, post_id: int, question_id: int) -> QuestionState:
        last = None
        for attempt in range(self.read_retries + 1):
            try:
                r = self.http.get(f"{self.base}/posts/{post_id}/")
                if r.status_code == 200:
                    return parse_state(r.json(), question_id)
                last = f"HTTP {r.status_code}"
                if r.status_code < 500 and r.status_code != 429:
                    break
            except (httpx.HTTPError, ValueError) as e:
                last = type(e).__name__
            if attempt < self.read_retries:
                self.sleep(2 * (attempt + 1))
        raise StateUnavailable(f"cannot read post {post_id}: {last}")

    def submit(self, question_id: int, payload: dict) -> None:
        body = [{"question": question_id, "source": "api", **payload}]
        try:
            r = self.http.post(f"{self.base}/questions/forecast/", json=body)
        except httpx.HTTPError as e:
            raise _classify_write(e) from e
        err = _classify_status(r)
        if err:
            raise err

    def comment(self, post_id: int, text: str) -> None:
        body = {"on_post": post_id, "text": text, "is_private": self.comment_private, "included_forecast": True}
        try:
            r = self.http.post(f"{self.base}/comments/create/", json=body)
        except httpx.HTTPError as e:
            raise _classify_write(e) from e
        err = _classify_status(r)
        if err:
            raise err
