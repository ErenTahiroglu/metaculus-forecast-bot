"""Cross-runtime coordination for the submission gateway (RT-32).

Two mechanisms, with different jobs:

1. Per-question claim (the safety mechanism). Before any prediction is sent, the
   runtime creates `claims/<question_id>.json` in a private coordination
   repository with create-if-absent semantics (GitHub contents API PUT without a
   `sha`: the second creator gets 409/422). Exactly one runtime can ever own a
   question's claim, so two runtimes can never both send a prediction for the
   same question, whatever their clocks, sleeps, suspensions or partitions.
   The claim carries a random nonce kept in the local journal, which makes a
   lost create response decidable: read the file back and compare nonces.
   If the local journal is lost after a claim, the nonce is unknown, the
   question reads as "taken", and it is skipped (a missed question, never a
   duplicate).

2. Lease (the liveness mechanism). Decides which runtime is primary, so the
   fallback does not spend LLM calls on questions the primary is handling.
   Renewed with compare-and-swap (contents API `sha`). Takeover is allowed
   only after the lease has been expired for SKEW seconds, to absorb clock skew.
   Before each send the holder checks that its last successful renewal is
   recent on BOTH the monotonic and the wall clock (Windows may or may not
   advance the monotonic clock during sleep; checking both catches either).
   The lease alone never authorises a send: the claim does.

Residual risk, stated plainly: Metaculus has no idempotency key, so this
cannot give exactly-once delivery. It gives at most one sender per question.
"""
from __future__ import annotations

import base64
import json
import secrets
import time
from datetime import datetime, timezone
from typing import Callable

import httpx


class CoordinationUnavailable(Exception):
    """The coordination store could not be read or written: do not send."""


def new_nonce() -> str:
    return secrets.token_hex(16)


class LocalCoordinator:
    """Single-runtime mode (one submission-capable process for the whole account).

    Valid only while no other runtime can submit; the migration plan enforces that.
    """

    def __init__(self, holder: str = "local"):
        self.holder = holder

    def hold_authority(self) -> bool:
        return True

    def authority_fresh(self) -> bool:
        return True

    def claim_question(self, qid: int, nonce: str, payload_hash: str) -> str:
        return "ours"

    def claim_owner(self, qid: int, nonce: str) -> str:
        return "ours"


class GitHubCoordinator:
    def __init__(self, repo: str, token: str, holder: str, transport=None, branch: str = "main",
                 ttl: float = 900, request_budget: float = 120, skew: float = 60,
                 wall: Callable[[], float] = time.time, mono: Callable[[], float] = time.monotonic,
                 api: str = "https://api.github.com"):
        if not (repo and token and holder):
            raise CoordinationUnavailable("coordination repo, token and runtime id are required")
        self.repo, self.holder, self.branch = repo, holder, branch
        self.ttl, self.request_budget, self.skew = ttl, request_budget, skew
        self.wall, self.mono = wall, mono
        self.http = httpx.Client(base_url=api, transport=transport, timeout=20,
                                 headers={"Authorization": f"Bearer {token}",
                                          "Accept": "application/vnd.github+json",
                                          "X-GitHub-Api-Version": "2022-11-28"})
        self._renewed_wall = None
        self._renewed_mono = None

    # ---------- contents API ----------
    def _get(self, path: str):
        try:
            r = self.http.get(f"/repos/{self.repo}/contents/{path}", params={"ref": self.branch})
        except httpx.HTTPError as e:
            raise CoordinationUnavailable(type(e).__name__) from e
        if r.status_code == 404:
            return None, None
        if r.status_code != 200:
            raise CoordinationUnavailable(f"GET {path}: HTTP {r.status_code}")
        j = r.json()
        try:
            return json.loads(base64.b64decode(j["content"])), j["sha"]
        except (KeyError, ValueError) as e:
            raise CoordinationUnavailable(f"bad content at {path}") from e

    def _put(self, path: str, data: dict, sha: str | None) -> str:
        """'ok' | 'conflict'. Raises CoordinationUnavailable when the outcome is unknown."""
        body = {"message": f"coord: {path}", "branch": self.branch,
                "content": base64.b64encode(json.dumps(data, sort_keys=True).encode()).decode()}
        if sha:
            body["sha"] = sha
        try:
            r = self.http.put(f"/repos/{self.repo}/contents/{path}", json=body)
        except httpx.HTTPError as e:
            raise CoordinationUnavailable(f"PUT {path}: {type(e).__name__}") from e
        if r.status_code in (200, 201):
            return "ok"
        if r.status_code in (409, 422):
            return "conflict"
        raise CoordinationUnavailable(f"PUT {path}: HTTP {r.status_code}")

    # ---------- lease ----------
    def hold_authority(self) -> bool:
        try:
            cur, sha = self._get("lease.json")
            now = self.wall()
            if cur and cur.get("holder") != self.holder and cur.get("expires_at", 0) + self.skew > now:
                return False
            epoch = int(cur.get("epoch", 0)) if cur else 0
            if not cur or cur.get("holder") != self.holder:
                epoch += 1
            ok = self._put("lease.json", {"holder": self.holder, "epoch": epoch,
                                          "renewed_at": now, "expires_at": now + self.ttl}, sha)
        except CoordinationUnavailable:
            self._renewed_wall = self._renewed_mono = None
            return False
        if ok != "ok":
            self._renewed_wall = self._renewed_mono = None
            return False
        self._renewed_wall, self._renewed_mono = now, self.mono()
        return True

    def authority_fresh(self) -> bool:
        """True only if the last renewal is recent enough that the lease outlives one bounded request."""
        if self._renewed_wall is None or self._renewed_mono is None:
            return False
        limit = self.ttl - self.request_budget - self.skew
        return (self.wall() - self._renewed_wall) < limit and (self.mono() - self._renewed_mono) < limit

    # ---------- per-question claim ----------
    def claim_owner(self, qid: int, nonce: str) -> str:
        """'ours' | 'taken' | 'absent'."""
        cur, _ = self._get(f"claims/{qid}.json")
        if cur is None:
            return "absent"
        return "ours" if cur.get("nonce") == nonce and cur.get("holder") == self.holder else "taken"

    def claim_question(self, qid: int, nonce: str, payload_hash: str) -> str:
        """'ours' | 'taken'. Raises CoordinationUnavailable if ownership cannot be established."""
        data = {"holder": self.holder, "nonce": nonce, "payload_hash": payload_hash,
                "created_at": datetime.now(timezone.utc).isoformat()}
        try:
            res = self._put(f"claims/{qid}.json", data, sha=None)
        except CoordinationUnavailable:
            res = None  # outcome unknown: read back
        if res == "ok":
            return "ours"
        owner = self.claim_owner(qid, nonce)
        if owner == "absent":
            raise CoordinationUnavailable("claim not established")
        return owner
