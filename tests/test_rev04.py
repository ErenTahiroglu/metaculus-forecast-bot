"""Rev.04 tests: strict adapter, no blind retry, comment recovery, global stop, real coordination,
backoff ordering, source-reader TLS / DNS / compression limits. Offline; synthetic questions only.

Run: uv run python -m unittest discover -s tests -v
"""
import asyncio
import base64
import datetime as dt
import ipaddress
import json
import os
import re
import socket
import ssl
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("METACULUS_TOKEN", "test-not-a-token")

import httpx  # noqa: E402

import backoff  # noqa: E402
import source_reader  # noqa: E402
from coordination import CoordinationUnavailable, GitHubCoordinator, LocalCoordinator  # noqa: E402
from gateway import Candidate, Gateway, Journal, Rejected, Transient  # noqa: E402
from metaculus_adapter import (Ambiguous, ApiRejected, MetaculusAdapter, NotDelivered,  # noqa: E402
                               StateUnavailable, parse_state, question_revision)

UTC = dt.timezone.utc
NOW = dt.datetime.now(UTC)
REPO = Path(__file__).resolve().parents[1]
RATIONALE = "Synthetic rationale: base rates and the stated trend point to this value."


# ---------------------------------------------------------------- synthetic Metaculus
def iso(d):
    return d.isoformat().replace("+00:00", "Z")


def make_post(qid=1, pid=101, qtype="binary", status="open", slug="fall-futureeval-2026", tid=33121,
              close=None, spot=None, title="Synthetic question?", inbound=200):
    q = {"id": qid, "type": qtype, "status": status, "title": title, "resolution_criteria": "Synthetic.",
         "fine_print": "", "scheduled_close_time": iso(close or NOW + dt.timedelta(hours=5)),
         "spot_scoring_time": iso(spot) if spot else None, "my_forecasts": {"history": [], "latest": None}}
    if qtype == "multiple_choice":
        q["options"], q["group_variable"] = ["A", "B", "C"], ""
    if qtype in {"numeric", "date", "discrete"}:
        q.update(scaling={"range_min": 0, "range_max": 100, "inbound_outcome_count": inbound, "zero_point": None,
                          "nominal_min": None, "nominal_max": None}, unit="units",
                 open_lower_bound=False, open_upper_bound=True)
    return {"id": pid, "question": q, "projects": {"tournament": [{"id": tid, "slug": slug}],
                                                   "default_project": {"id": tid}}}


def values_of(payload):
    if "probability_yes" in payload:
        return [1 - payload["probability_yes"], payload["probability_yes"]]
    if "probability_yes_per_category" in payload:
        return list(payload["probability_yes_per_category"].values())
    return payload["continuous_cdf"]


class FakeMetaculus:
    """Server model. mode: ok | lost_after_store | lost_before_store | not_delivered | reject | 5xx_store."""

    def __init__(self, post=None):
        self.posts = {}
        self.forecasts, self.comments, self.sent = [], [], 0
        self.mode, self.comment_mode, self.hidden_reads = "ok", "ok", 0
        self.lock = threading.Lock()
        if post:
            self.add(post)

    def add(self, post):
        self.posts[post["id"]] = post

    def _store(self, qid, payload, hidden=0):
        self.forecasts.append({"qid": qid, "t": dt.datetime.now(UTC), "values": values_of(payload)})
        self.hidden_reads = hidden

    def current_state(self, post_id, qid):
        post = json.loads(json.dumps(self.posts[post_id]))
        qs = [post["question"]] + list((post.get("group_of_questions") or {}).get("questions") or [])
        q = next((x for x in qs if x.get("id") == qid), None)
        if q is None:
            return parse_state(post, qid)  # raises StateUnavailable
        mine = [f for f in self.forecasts if f["qid"] == qid]
        if self.hidden_reads > 0:
            self.hidden_reads -= 1
            mine = mine[:-1]
        if mine and "my_forecasts" in q:
            q["my_forecasts"] = {"history": [{}] * len(mine),
                                 "latest": {"start_time": iso(mine[-1]["t"]), "forecast_values": mine[-1]["values"]}}
        return parse_state(post, qid)

    def submit(self, qid, payload):
        with self.lock:
            self.sent += 1
            m = self.mode
            if m == "not_delivered":
                raise NotDelivered("ConnectError")
            if m == "reject":
                raise ApiRejected("HTTP 400")
            if m == "lost_before_store":
                raise Ambiguous("ReadTimeout")
            self._store(qid, payload, hidden=self.hidden_reads)
            if m in {"lost_after_store", "5xx_store"}:
                raise Ambiguous("ReadTimeout" if m == "lost_after_store" else "HTTP 502")

    def comment(self, post_id, text):
        if self.comment_mode == "not_delivered":
            raise NotDelivered("ConnectError")
        if self.comment_mode == "ambiguous":
            self.comments.append((post_id, text))
            raise Ambiguous("ReadTimeout")
        self.comments.append((post_id, text))


def cand(qid=1, pid=101, qtype="binary", p=0.3, post=None, rationale=RATIONALE):
    post = post or make_post(qid, pid, qtype)
    q = post["question"] if post["question"]["id"] == qid else next(
        g for g in post["group_of_questions"]["questions"] if g["id"] == qid)
    return Candidate(qid, pid, qtype, question_revision(q), p, rationale, "gemma")


def cdf(n=201, lo=0.0, hi=0.98):
    return [lo + (hi - lo) * i / (n - 1) for i in range(n)]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        os.environ["SUBMISSIONS_ENABLED"] = "true"
        os.environ["STOP_FILE"] = str(Path(self.tmp) / "STOP")
        os.environ.pop("BOT_PAUSED", None)
        self.db = str(Path(self.tmp) / "j.sqlite")

    def gw(self, api, coord=None, db=None, **kw):
        return Gateway(Journal(db or self.db), api, coord or LocalCoordinator(), {"fall-futureeval-2026"}, **kw)


# ---------------------------------------------------------------- RT-33 ambiguous delivery
class AmbiguousDelivery(Base):
    def test_lost_response_server_stored_is_confirmed_not_resent(self):
        api = FakeMetaculus(make_post())
        api.mode = "lost_after_store"
        g = self.gw(api)
        self.assertEqual(g.submit(cand()), "ambiguous")
        api.mode = "ok"
        self.assertEqual(g.submit(cand()), "submitted")
        self.assertEqual((api.sent, len(api.forecasts), len(api.comments)), (1, 1, 1))

    def test_lost_response_server_did_not_store_is_never_resent(self):
        api = FakeMetaculus(make_post())
        api.mode = "lost_before_store"
        later = lambda: NOW + dt.timedelta(minutes=90)  # noqa: E731
        self.assertEqual(self.gw(api).submit(cand()), "ambiguous")
        api.mode = "ok"
        self.assertEqual(self.gw(api, clock=later).submit(cand()), "ambiguous")
        self.assertEqual((api.sent, len(api.forecasts)), (1, 0))  # missed, not resent

    def test_delayed_visibility_after_worker_timeout(self):
        api = FakeMetaculus(make_post())
        api.mode, api.hidden_reads = "lost_after_store", 3  # completes, but invisible for 3 reads
        g = self.gw(api)
        self.assertEqual(g.submit(cand()), "ambiguous")
        api.mode = "ok"
        self.assertEqual(g.submit(cand()), "ambiguous")
        self.assertEqual(g.resume()[1], "ambiguous")
        self.assertEqual(g.resume()[1], "submitted/posted")
        self.assertEqual((api.sent, len(api.forecasts), len(api.comments)), (1, 1, 1))

    def test_5xx_is_ambiguous(self):
        api = FakeMetaculus(make_post())
        api.mode = "5xx_store"
        self.assertEqual(self.gw(api).submit(cand()), "ambiguous")

    def test_not_delivered_retried_by_claim_owner_and_bounded(self):
        api = FakeMetaculus(make_post())
        api.mode = "not_delivered"
        g = self.gw(api)
        self.assertEqual(g.submit(cand()), "not_delivered")
        self.assertEqual(g.submit(cand()), "not_delivered")
        self.assertEqual(g.submit(cand()), "ambiguous_final")
        self.assertEqual(api.sent, 2)
        api2 = FakeMetaculus(make_post())
        api2.mode = "not_delivered"
        g2 = self.gw(api2, db=str(Path(self.tmp) / "k.sqlite"))
        g2.submit(cand())
        api2.mode = "ok"
        self.assertEqual(g2.submit(cand(p=0.9)), "submitted")  # one payload per claim
        self.assertAlmostEqual(api2.forecasts[0]["values"][1], 0.3)

    def test_api_rejection_is_final(self):
        api = FakeMetaculus(make_post())
        api.mode = "reject"
        with self.assertRaises(Rejected):
            self.gw(api).submit(cand())
        api.mode = "ok"
        self.assertEqual(self.gw(api).submit(cand()), "rejected")
        self.assertEqual(api.forecasts, [])


class AdapterWrites(unittest.TestCase):
    def run_one(self, handler):
        calls = []

        def h(request):
            calls.append(request.url.path)
            return handler(request)

        a = MetaculusAdapter(token="t", base_url="https://example.invalid/api", transport=httpx.MockTransport(h))
        return a, calls

    def test_classification_and_exactly_one_request(self):
        def raise_(exc):
            def h(request):
                raise exc("x", request=request)
            return h
        cases = [(raise_(httpx.ConnectError), NotDelivered), (raise_(httpx.ConnectTimeout), NotDelivered),
                 (raise_(httpx.ReadTimeout), Ambiguous), (raise_(httpx.RemoteProtocolError), Ambiguous),
                 (lambda r: httpx.Response(500), Ambiguous), (lambda r: httpx.Response(502), Ambiguous),
                 (lambda r: httpx.Response(429), NotDelivered), (lambda r: httpx.Response(401), NotDelivered),
                 (lambda r: httpx.Response(400), ApiRejected), (lambda r: httpx.Response(404), ApiRejected)]
        for handler, exc in cases:
            a, calls = self.run_one(handler)
            with self.assertRaises(exc):
                a.submit(1, {"probability_yes": 0.3})
            self.assertEqual(calls, ["/api/questions/forecast/"])
        a, calls = self.run_one(lambda r: httpx.Response(201, json=[]))
        a.submit(1, {"probability_yes": 0.3})
        self.assertEqual(len(calls), 1)

    def test_request_body_and_auth(self):
        seen = {}

        def h(request):
            seen["body"] = json.loads(request.content)
            seen["auth"] = request.headers["authorization"]
            return httpx.Response(201)
        a, _ = self.run_one(h)
        a.submit(7, {"probability_yes": 0.25})
        self.assertEqual(seen["body"], [{"question": 7, "source": "api", "probability_yes": 0.25}])
        self.assertEqual(seen["auth"], "Token t")

    def test_state_read_fails_closed(self):
        a, _ = self.run_one(lambda r: httpx.Response(503))
        a.sleep = lambda s: None
        with self.assertRaises(StateUnavailable):
            a.current_state(101, 1)


# ---------------------------------------------------------------- RT-34 validation
class Validation(Base):
    def fresh_db(self):
        self.k = getattr(self, "k", 0) + 1
        return str(Path(self.tmp) / f"v{self.k}.sqlite")

    def expect_rejected(self, post, c):
        api = FakeMetaculus(post)
        with self.assertRaises(Rejected):
            self.gw(api, db=self.fresh_db()).submit(c)
        self.assertEqual(api.sent, 0)

    def expect_transient(self, post, c):
        api = FakeMetaculus(post)
        with self.assertRaises(Transient):
            self.gw(api, db=self.fresh_db()).submit(c)
        self.assertEqual(api.sent, 0)

    def test_missing_critical_fields_fail_closed(self):
        for drop in ("status", "type", "scheduled_close_time", "my_forecasts"):
            post = make_post()
            del post["question"][drop]
            self.expect_transient(post, cand())
        post = make_post()
        del post["projects"]
        self.expect_transient(post, cand())
        post = make_post()
        post["question"]["my_forecasts"] = {"latest": None}
        self.expect_transient(post, cand())

    def test_tournament_status_type_revision(self):
        self.expect_rejected(make_post(slug="other", tid=1), cand())
        self.expect_rejected(make_post(status="closed"), cand())
        self.expect_rejected(make_post(status="upcoming"), cand())
        changed = make_post(title="Edited title?")
        self.expect_rejected(changed, cand())  # candidate made for the old text
        self.expect_rejected(make_post(qtype="multiple_choice"), cand(qtype="binary"))

    def test_identity(self):
        api = FakeMetaculus(make_post())
        with self.assertRaises(Transient):  # question not in that post: fail closed
            self.gw(api, db=self.fresh_db()).submit(Candidate(2, 101, "binary", cand().question_revision,
                                                              0.3, RATIONALE, "x"))
        real = api.current_state

        def wrong(post_id, qid):
            st = real(post_id, qid)
            st.post_id = 999
            return st
        api.current_state = wrong
        with self.assertRaises(Rejected):
            self.gw(api, db=self.fresh_db()).submit(cand())
        self.assertEqual(api.sent, 0)

    def test_earliest_deadline_is_spot(self):
        post = make_post(close=NOW + dt.timedelta(days=3), spot=NOW + dt.timedelta(minutes=3))
        self.expect_rejected(post, cand(post=post))
        post = make_post(close=NOW + dt.timedelta(days=3), spot=NOW + dt.timedelta(hours=2))
        self.assertEqual(self.gw(FakeMetaculus(post), db=self.fresh_db()).submit(cand(post=post)), "submitted")

    def test_prediction_shapes(self):
        mc = make_post(qtype="multiple_choice")
        self.expect_rejected(mc, cand(qtype="multiple_choice", post=mc, p={"A": 0.5, "B": 0.5}))
        self.expect_rejected(mc, cand(qtype="multiple_choice", post=mc, p={"A": 0.5, "B": 0.3, "C": 0.3}))
        self.assertEqual(self.gw(FakeMetaculus(mc), db=self.fresh_db()).submit(
            cand(qtype="multiple_choice", post=mc, p={"A": 0.5, "B": 0.3, "C": 0.2})), "submitted")
        for qtype in ("numeric", "date"):
            pst = make_post(qtype=qtype)
            self.expect_rejected(pst, cand(qtype=qtype, post=pst, p=cdf(200)))          # length
            self.expect_rejected(pst, cand(qtype=qtype, post=pst, p=cdf(lo=0.01)))      # closed lower
            self.expect_rejected(pst, cand(qtype=qtype, post=pst, p=cdf(hi=1.0)))       # open upper
            self.expect_rejected(pst, cand(qtype=qtype, post=pst, p=[0.0] * 5 + cdf()[5:]))  # flat
            self.assertEqual(self.gw(FakeMetaculus(pst), db=self.fresh_db()).submit(
                cand(qtype=qtype, post=pst, p=cdf())), "submitted")
        disc = make_post(qtype="discrete", inbound=10)
        self.expect_rejected(disc, cand(qtype="discrete", post=disc, p=cdf()))
        self.assertEqual(self.gw(FakeMetaculus(disc), db=self.fresh_db()).submit(
            cand(qtype="discrete", post=disc, p=cdf(11))), "submitted")
        b = make_post()
        for bad in (0.0, 1.0, float("nan"), True, "0.3"):
            self.expect_rejected(b, cand(p=bad))

    def test_group_subquestion(self):
        post = make_post()
        sub = dict(post["question"], id=5)
        post["question"] = {"id": 4}
        post["group_of_questions"] = {"questions": [dict(sub, id=4, title="other"), sub]}
        api = FakeMetaculus(post)
        self.assertEqual(self.gw(api, db=self.fresh_db()).submit(cand(qid=5, post=post)), "submitted")
        self.assertEqual(api.forecasts[0]["qid"], 5)

    def test_existing_forecast_and_rationale(self):
        api = FakeMetaculus(make_post())
        api._store(1, {"probability_yes": 0.6})
        self.assertEqual(self.gw(api).submit(cand()), "existing")
        self.assertEqual((api.sent, api.comments), (0, []))
        self.expect_rejected(make_post(), cand(rationale="too short"))


# ---------------------------------------------------------------- RT-35 comments
class CommentRecovery(Base):
    def test_crash_after_accept_before_journal_update(self):
        api = FakeMetaculus(make_post())
        g = self.gw(api)
        real = g.j.set

        def crash(qid, **f):
            if f.get("state") == "submitted":
                raise SystemExit("crash")
            real(qid, **f)
        with mock.patch.object(g.j, "set", side_effect=crash), self.assertRaises(SystemExit):
            g.submit(cand(p=0.42))
        out = self.gw(api).resume()
        self.assertEqual(out[1], "submitted/posted")
        self.assertEqual((api.sent, len(api.comments)), (1, 1))
        self.assertIn("42.0% Yes", api.comments[0][1])
        self.assertIn(RATIONALE, api.comments[0][1])

    def test_crash_between_prediction_and_comment(self):
        api = FakeMetaculus(make_post())
        g = self.gw(api)
        with mock.patch.object(g, "post_comment", side_effect=SystemExit("crash")), self.assertRaises(SystemExit):
            g.submit(cand())
        self.assertEqual(self.gw(api).j.get(1)["comment_state"], "none")
        self.assertEqual(self.gw(api).resume()[1], "submitted/posted")
        self.assertEqual(len(api.comments), 1)

    def test_ambiguous_comment_not_retried_and_crash_mid_comment(self):
        api = FakeMetaculus(make_post())
        api.comment_mode = "ambiguous"
        g = self.gw(api)
        g.submit(cand())
        api.comment_mode = "ok"
        g.resume()
        self.assertEqual((len(api.comments), g.j.get(1)["comment_state"]), (1, "comment_ambiguous"))
        g.j.set(1, comment_state="sending")
        self.assertEqual(g.resume()[1], "submitted/comment_ambiguous")
        self.assertEqual(len(api.comments), 1)

    def test_not_delivered_comment_bounded(self):
        api = FakeMetaculus(make_post())
        api.comment_mode = "not_delivered"
        g = self.gw(api)
        g.submit(cand())
        for _ in range(5):
            g.resume()
        self.assertEqual(g.j.get(1)["comment_state"], "gave_up")

    def test_no_rationale_on_unverified_forecast(self):
        api = FakeMetaculus(make_post())
        api.mode = "lost_before_store"
        g = self.gw(api)
        g.submit(cand(p=0.3))
        api._store(1, {"probability_yes": 0.8})  # someone else's forecast appears
        self.assertEqual(g.resume()[1], "submitted_unverified")
        self.assertEqual(api.comments, [])


# ---------------------------------------------------------------- RT-36 global stop and bypasses
class GlobalStop(Base):
    def test_stop_blocks_comments_too(self):
        api = FakeMetaculus(make_post())
        g = self.gw(api)
        with mock.patch.object(g, "post_comment", return_value="none"):
            g.submit(cand())
        Path(os.environ["STOP_FILE"]).write_text("stop")
        g.resume()
        self.assertEqual(api.comments, [])
        os.remove(os.environ["STOP_FILE"])
        g.resume()
        self.assertEqual(len(api.comments), 1)

    def test_stop_seen_by_running_worker_between_claim_and_send(self):
        api = FakeMetaculus(make_post())
        g = self.gw(api)
        calls = {"n": 0}

        def allowed():
            calls["n"] += 1
            return calls["n"] == 1
        with mock.patch("gateway.submissions_allowed", side_effect=allowed), self.assertRaises(Transient):
            g.submit(cand())
        self.assertEqual((api.sent, g.j.get(1)["state"]), (0, "claimed"))
        self.assertEqual(g.submit(cand()), "submitted")

    def test_no_submission_bypass_in_source(self):
        writers = []
        for p in REPO.glob("*.py"):
            text = p.read_text()
            if re.search(r"questions/forecast/|comments/create/|post_(binary|multiple_choice|numeric)_question_"
                         r"prediction|post_question_comment|publish_report_to_metaculus", text):
                writers.append(p.name)
        self.assertEqual(writers, ["metaculus_adapter.py"])
        self.assertIn("publish_reports_to_metaculus=False", (REPO / "main.py").read_text())
        self.assertFalse((REPO / "external_bridge.py").exists())
        wf = (REPO / ".github/workflows/run_bot_on_tournament.yaml").read_text()
        self.assertNotIn("external_bridge", wf)
        self.assertIn("contents: read", wf)


# ---------------------------------------------------------------- RT-32 coordination
class FakeGitHub:
    """Contents API: create-if-absent without sha, CAS with sha. Optional lost responses."""

    def __init__(self):
        self.files, self.n = {}, 0
        self.lose_next_put = False      # apply the write, then drop the response
        self.drop_next_put = False      # drop the request before it is applied
        self.lock = threading.Lock()

    def handler(self, request):
        path = request.url.path.split("/contents/", 1)[1]
        with self.lock:
            if request.method == "GET":
                if path not in self.files:
                    return httpx.Response(404)
                content, sha = self.files[path]
                return httpx.Response(200, json={"content": base64.b64encode(content).decode(), "sha": sha})
            body = json.loads(request.content)
            if self.drop_next_put:
                self.drop_next_put = False
                raise httpx.ConnectError("dropped", request=request)
            cur = self.files.get(path)
            if cur and body.get("sha") != cur[1]:
                return httpx.Response(409 if body.get("sha") else 422)
            if not cur and body.get("sha"):
                return httpx.Response(409)
            self.n += 1
            self.files[path] = (base64.b64decode(body["content"]), f"sha{self.n}")
            if self.lose_next_put:
                self.lose_next_put = False
                raise httpx.ReadTimeout("lost", request=request)
            return httpx.Response(201 if not cur else 200, json={})

    def coord(self, holder, **kw):
        return GitHubCoordinator("o/coord", "t", holder, transport=httpx.MockTransport(self.handler), **kw)


class Coordination(Base):
    def test_lease_takeover_rules_and_epoch(self):
        gh, t = FakeGitHub(), [1000.0]
        a = gh.coord("windows", wall=lambda: t[0], ttl=900, skew=60)
        b = gh.coord("hosted", wall=lambda: t[0], ttl=900, skew=60)
        self.assertTrue(a.hold_authority())
        self.assertFalse(b.hold_authority())
        t[0] += 930  # expired, but inside the skew allowance
        self.assertFalse(b.hold_authority())
        t[0] += 60
        self.assertTrue(b.hold_authority())
        lease = json.loads(gh.files["lease.json"][0])
        self.assertEqual((lease["holder"], lease["epoch"]), ("hosted", 2))
        self.assertFalse(a.hold_authority())

    def test_stale_worker_after_sleep_or_skew_cannot_send(self):
        gh, wall, mono = FakeGitHub(), [0.0], [0.0]
        c = gh.coord("w", wall=lambda: wall[0], mono=lambda: mono[0], ttl=900, request_budget=120, skew=60)
        self.assertTrue(c.hold_authority())
        self.assertTrue(c.authority_fresh())
        wall[0] += 3600  # slept; monotonic clock did not advance
        self.assertFalse(c.authority_fresh())
        wall[0], mono[0] = 0.0, 3600  # suspended; wall clock reset or skewed backwards
        self.assertFalse(c.authority_fresh())

    def test_renewal_failure_blocks(self):
        gh = FakeGitHub()
        c = gh.coord("w")
        gh.drop_next_put = True
        self.assertFalse(c.hold_authority())
        self.assertFalse(c.authority_fresh())

    def test_concurrent_claims_one_owner(self):
        gh = FakeGitHub()
        res = []

        def run(h):
            res.append(gh.coord(h).claim_question(7, f"n-{h}", "h"))
        ts = [threading.Thread(target=run, args=(f"r{i}",)) for i in range(6)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(sorted(res).count("ours"), 1)

    def test_lost_claim_response_is_read_back(self):
        gh = FakeGitHub()
        c = gh.coord("w")
        gh.lose_next_put = True
        self.assertEqual(c.claim_question(7, "n1", "h"), "ours")
        gh2 = FakeGitHub()
        gh2.drop_next_put = True
        with self.assertRaises(CoordinationUnavailable):
            gh2.coord("w").claim_question(7, "n1", "h")

    def test_two_runtimes_one_question_one_send(self):
        gh = FakeGitHub()
        api = FakeMetaculus(make_post())
        a = self.gw(api, coord=gh.coord("windows"), db=str(Path(self.tmp) / "a.sqlite"))
        b_coord = gh.coord("hosted")
        b_coord.hold_authority = lambda: True   # forged authority: lease bypassed on purpose
        b_coord.authority_fresh = lambda: True
        b = self.gw(api, coord=b_coord, db=str(Path(self.tmp) / "b.sqlite"))
        api.mode = "lost_before_store"          # A sends, nothing visible to B's pre-check
        self.assertEqual(a.submit(cand()), "ambiguous")
        api.mode = "ok"
        self.assertEqual(b.submit(cand()), "taken")
        self.assertEqual(api.sent, 1)

    def test_journal_lost_after_claim_question_is_skipped(self):
        gh = FakeGitHub()
        api = FakeMetaculus(make_post())
        api.mode = "lost_before_store"
        self.gw(api, coord=gh.coord("windows"), db=str(Path(self.tmp) / "a.sqlite")).submit(cand())
        fresh = self.gw(api, coord=gh.coord("windows"), db=str(Path(self.tmp) / "new.sqlite"))
        api.mode = "ok"
        self.assertEqual(fresh.submit(cand()), "taken")
        self.assertEqual(api.sent, 1)

    def test_claim_created_late_is_picked_up(self):
        gh = FakeGitHub()
        api = FakeMetaculus(make_post())
        g = self.gw(api, coord=gh.coord("windows"))
        gh.drop_next_put = True
        with mock.patch.object(GitHubCoordinator, "hold_authority", return_value=True):
            orig = gh.handler

            def first_put_dropped(request):
                return orig(request)
            with self.assertRaises(Transient):
                g.submit(cand())
        self.assertEqual(g.j.get(1)["state"], "claiming")
        nonce = g.j.get(1)["nonce"]
        gh.files["claims/1.json"] = (json.dumps({"holder": "windows", "nonce": nonce}).encode(), "late")
        g.coord.hold_authority()
        self.assertEqual(g.submit(cand()), "submitted")
        self.assertEqual(api.sent, 1)

    def test_local_concurrent_workers(self):
        api = FakeMetaculus(make_post())
        out = []

        def run():
            try:
                out.append(self.gw(api).submit(cand()))
            except Transient as e:
                out.append(str(e))
        ts = [threading.Thread(target=run) for _ in range(5)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(len(api.forecasts), 1, out)


# ---------------------------------------------------------------- RT-37 backoff
class BackoffOrder(unittest.TestCase):
    def test_expired_question_without_record_is_skipped(self):
        self.assertTrue(backoff.should_skip({}, 5, NOW - dt.timedelta(minutes=1), NOW))
        self.assertFalse(backoff.should_skip({}, 5, NOW + dt.timedelta(hours=1), NOW))


# ---------------------------------------------------------------- RT-38 source reader
def _certs(tmp, name):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    def key():
        return ec.generate_private_key(ec.SECP256R1())
    now = dt.datetime.now(UTC)
    ca_key = key()
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test CA")])
    ca = (x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name).public_key(ca_key.public_key())
          .serial_number(1).not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=2))
          .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
          .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=True,
                                       content_commitment=False, key_encipherment=False, data_encipherment=False,
                                       key_agreement=False, encipher_only=False, decipher_only=False), critical=True)
          .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
          .sign(ca_key, hashes.SHA256()))
    k = key()
    leaf = (x509.CertificateBuilder().subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)]))
            .issuer_name(ca_name).public_key(k.public_key()).serial_number(2)
            .not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=2))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName(name)]), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
            .add_extension(x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .sign(ca_key, hashes.SHA256()))
    pem = lambda c: c.public_bytes(serialization.Encoding.PEM)  # noqa: E731
    kp = k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                         serialization.NoEncryption())
    for fn, data in (("ca.pem", pem(ca)), ("leaf.pem", pem(leaf)), ("leaf.key", kp)):
        Path(tmp, fn).write_bytes(data)
    return Path(tmp, "ca.pem"), Path(tmp, "leaf.pem"), Path(tmp, "leaf.key")


class TLSServer:
    def __init__(self, cert, key):
        self.sni = []
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)
        ctx.sni_callback = lambda s, name, c: self.sni.append(name)
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(5)
        self.port = self.sock.getsockname()[1]
        self.ctx = ctx
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            try:
                s = self.ctx.wrap_socket(conn, server_side=True)
                s.recv(4096)
                body = b"tls page " * 40
                s.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: %d\r\n"
                          b"Connection: close\r\n\r\n%s" % (len(body), body))
                s.close()
            except (ssl.SSLError, OSError):
                conn.close()


class SourceReaderRT38(unittest.TestCase):
    def test_real_tls_verification_and_sni_on_pinned_ip(self):
        tmp = tempfile.mkdtemp()
        ca, leaf, key = _certs(tmp, "example.test")
        srv = TLSServer(leaf, key)
        trust = ssl.create_default_context(cafile=str(ca))
        resolver = lambda url: ("127.0.0.1", srv.port)  # noqa: E731  (test-only: loopback server)
        url = f"https://example.test:{srv.port}/page"
        ok = asyncio.run(source_reader.fetch_page_text(url, verify=trust, resolver=resolver))
        self.assertTrue(ok and "tls page" in ok)
        self.assertIn("example.test", srv.sni)
        # untrusted CA: refused
        self.assertIsNone(asyncio.run(source_reader.fetch_page_text(url, resolver=resolver)))
        # trusted CA but certificate for another name: refused
        url2 = f"https://other.test:{srv.port}/page"
        self.assertIsNone(asyncio.run(source_reader.fetch_page_text(url2, verify=trust, resolver=resolver)))

    def test_dns_is_bounded(self):
        import time as _t
        with mock.patch.object(source_reader, "DNS_TIMEOUT", 0.2):
            t0 = _t.monotonic()
            out = asyncio.run(source_reader.fetch_page_text(
                "https://example.com/", resolver=lambda u: (_t.sleep(2), ("93.184.216.34", 443))[1]))
            self.assertIsNone(out)
            self.assertLess(_t.monotonic() - t0, 1.5)

    def test_compressed_bodies_refused_and_identity_requested(self):
        seen = {}

        def h(request):
            seen["ae"] = request.headers.get("accept-encoding")
            return httpx.Response(200, headers={"content-type": "text/plain", "content-encoding": "gzip"},
                                  content=b"\x1f\x8b" + b"0" * 300)
        out = asyncio.run(source_reader.fetch_page_text("https://example.com/", transport=httpx.MockTransport(h),
                                                        resolver=lambda u: ("93.184.216.34", 443)))
        self.assertIsNone(out)
        self.assertEqual(seen["ae"], "identity")

    def test_fresh_client_per_hop(self):
        made = []
        real = httpx.AsyncClient

        class Spy(real):
            def __init__(self, *a, **k):
                made.append(1)
                super().__init__(*a, **k)

        def h(request):
            if request.headers["host"] == "a.example":
                return httpx.Response(302, headers={"location": "https://b.example/x"})
            return httpx.Response(200, headers={"content-type": "text/plain"}, text="b" * 300)
        with mock.patch.object(source_reader.httpx, "AsyncClient", Spy):
            out = asyncio.run(source_reader.fetch_page_text("https://a.example/", transport=httpx.MockTransport(h),
                                                            resolver=lambda u: ("93.184.216.34", 443)))
        self.assertTrue(out)
        self.assertEqual(len(made), 2)

    def test_ipv6_local_ranges_refused(self):
        for ip in ("::1", "fe80::1", "fc00::1", "::ffff:192.168.1.1", "100.64.0.1", "169.254.169.254"):
            fam = socket.AF_INET6 if ":" in ip else socket.AF_INET
            with mock.patch("socket.getaddrinfo", return_value=[(fam, socket.SOCK_STREAM, 6, "", (ip, 443))]):
                self.assertIsNone(source_reader.resolve_public("https://example.com/"), ip)
        self.assertFalse(ipaddress.ip_address("fc00::1").is_global)

    def test_off_by_default_on_personal_hosts(self):
        with mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "", "SOURCE_READER": ""}):
            self.assertFalse(source_reader.source_reader_enabled())
        with mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "true", "SOURCE_READER": ""}):
            self.assertTrue(source_reader.source_reader_enabled())
        with mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "true", "SOURCE_READER": "off"}):
            self.assertFalse(source_reader.source_reader_enabled())


if __name__ == "__main__":
    unittest.main()
