"""Rev.03 failure-injection and security tests. Offline: fakes only, no network, no live questions.

Run: uv run python -m unittest discover -s tests -v
"""
import asyncio
import os
import socket
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

os.environ.setdefault("METACULUS_TOKEN", "test-not-a-token")

import httpx  # noqa: E402

import backoff  # noqa: E402
import source_reader  # noqa: E402
import submission_control  # noqa: E402
from gateway import FinalForecast, Gateway, InMemoryLease, Journal, Rejected, Transient  # noqa: E402
from probability import clip_binary, floor_and_normalize  # noqa: E402

NOW = datetime.now(timezone.utc)


class FakeApi:
    """Simulates Metaculus. `accept_then_fail` = server stores the forecast but the response is lost."""

    def __init__(self, already=False, accept_then_fail=False, reject_status=None, comment_fail=0):
        self.forecasts, self.comments = [], []
        self.already, self.accept_then_fail, self.reject_status = already, accept_then_fail, reject_status
        self.comment_fail = comment_fail
        self.lock = threading.Lock()

    def current_state(self, post_id, question_id):
        with self.lock:
            has = self.already or any(f[0] == question_id for f in self.forecasts)
            last = max((f[1] for f in self.forecasts if f[0] == question_id), default=None)
        return {"already_forecasted": has, "last_forecast_time": last, "open": True, "revision": "rev1", "type": "binary"}

    def submit(self, f):
        if self.reject_status:
            e = RuntimeError("bad request")
            e.status_code = self.reject_status
            raise e
        with self.lock:
            self.forecasts.append((f.question_id, datetime.now(timezone.utc)))
        if self.accept_then_fail:
            raise TimeoutError("response lost")

    def comment(self, post_id, text):
        if self.comment_fail > 0:
            self.comment_fail -= 1
            raise ConnectionError("comment failed")
        self.comments.append((post_id, text))


def ff(qid=1, p=0.3, rev="rev1", deadline=None, rationale="Because of X and Y."):
    return FinalForecast(question_id=qid, post_id=100 + qid, question_type="binary", question_revision=rev,
                         deadline=deadline or NOW + timedelta(hours=5), prediction=p,
                         summary=f"Probability: {p:.1%}", rationale=rationale, source="gemma")


class GatewayBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.db = str(Path(self.tmp) / "journal.sqlite")
        os.environ["SUBMISSIONS_ENABLED"] = "true"
        os.environ["STOP_FILE"] = str(Path(self.tmp) / "STOP")
        os.environ.pop("BOT_PAUSED", None)

    def gw(self, api, lease=None, holder="win", clock=None):
        return Gateway(Journal(self.db), api, lease or InMemoryLease(), holder, **({"clock": clock} if clock else {}))


class GatewayFailures(GatewayBase):
    def test_happy_path_one_prediction_one_comment(self):
        api = FakeApi()
        self.assertEqual(self.gw(api).submit(ff()), "submitted")
        self.assertEqual(len(api.forecasts), 1)
        self.assertEqual(len(api.comments), 1)
        self.assertIn("Probability: 30.0%", api.comments[0][1])

    def test_second_candidate_same_question_never_sent(self):
        api = FakeApi()
        g = self.gw(api)
        g.submit(ff(p=0.3))
        self.assertEqual(g.submit(ff(p=0.7)), "submitted")
        self.assertEqual(len(api.forecasts), 1)

    def test_existing_gemma_forecast_blocks_submission(self):
        api = FakeApi(already=True)
        self.assertEqual(self.gw(api).submit(ff()), "already_forecasted")
        self.assertEqual(api.forecasts, [])

    def test_response_lost_then_restart_reconciles_without_resend(self):
        api = FakeApi(accept_then_fail=True)
        self.assertEqual(self.gw(api).submit(ff()), "uncertain")
        api.accept_then_fail = False
        g2 = self.gw(api)  # new process, same durable journal
        self.assertEqual(g2.resume()[1].split("/")[0], "submitted")
        self.assertEqual(g2.submit(ff()), "submitted")
        self.assertEqual(len(api.forecasts), 1)

    def test_crash_after_accept_before_state_update(self):
        api = FakeApi()
        g = self.gw(api)
        with mock.patch.object(Journal, "set", side_effect=SystemExit("crash right after the API accepted")):
            with self.assertRaises(SystemExit):
                g.submit(ff())
        # journal still says 'submitting'; restart must reconcile, not resend
        g2 = self.gw(api)
        self.assertEqual(g2.j.get(1)["state"], "submitting")
        g2.resume()
        self.assertEqual(g2.j.get(1)["state"], "submitted")
        g2.submit(ff())
        self.assertEqual(len(api.forecasts), 1)

    def test_crash_before_send_leaves_retryable_after_grace(self):
        api = FakeApi()
        g = self.gw(api)
        with mock.patch.object(api, "submit", side_effect=SystemExit("crash before send")):
            with self.assertRaises(SystemExit):
                g.submit(ff())
        later = lambda: datetime.now(timezone.utc) + timedelta(minutes=11)  # noqa: E731
        g2 = self.gw(api, clock=later)
        self.assertEqual(g2.resume()[1], "retryable")
        self.assertEqual(g2.submit(ff(deadline=NOW + timedelta(hours=5))), "submitted")
        self.assertEqual(len(api.forecasts), 1)

    def test_lost_response_within_grace_is_not_resent(self):
        api = FakeApi()
        g = self.gw(api)
        with mock.patch.object(api, "submit", side_effect=TimeoutError("lost, and server did NOT store it")):
            self.assertEqual(g.submit(ff()), "uncertain")
        self.assertEqual(g.submit(ff()), "uncertain")  # still inside grace: no blind resend
        self.assertEqual(api.forecasts, [])

    def test_client_rejection_is_permanent(self):
        api = FakeApi(reject_status=400)
        with self.assertRaises(Rejected):
            self.gw(api).submit(ff())
        api.reject_status = None
        self.assertEqual(self.gw(api).submit(ff()), "rejected")
        self.assertEqual(api.forecasts, [])

    def test_two_concurrent_workers_same_host(self):
        api = FakeApi()
        lease = InMemoryLease()
        results = []

        def run(h):
            results.append(Gateway(Journal(self.db), api, lease, "same-host").submit(ff()))

        ts = [threading.Thread(target=run, args=(i,)) for i in range(4)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(len(api.forecasts), 1, results)

    def test_two_runtimes_split_brain_prevented_by_lease(self):
        api = FakeApi()
        lease = InMemoryLease()
        a = Gateway(Journal(str(Path(self.tmp) / "a.sqlite")), api, lease, "windows")
        b = Gateway(Journal(str(Path(self.tmp) / "b.sqlite")), api, lease, "github-fallback")
        self.assertEqual(a.submit(ff()), "submitted")
        with self.assertRaises(Transient):
            b.submit(ff())
        self.assertEqual(len(api.forecasts), 1)

    def test_other_runtime_journal_lost_but_api_reconciles(self):
        api = FakeApi()
        lease = InMemoryLease()
        a = Gateway(Journal(str(Path(self.tmp) / "a.sqlite")), api, lease, "x")
        a.submit(ff())
        b = Gateway(Journal(str(Path(self.tmp) / "fresh.sqlite")), api, lease, "x")  # journal lost
        self.assertEqual(b.submit(ff()), "already_forecasted")
        self.assertEqual(len(api.forecasts), 1)

    def test_stale_revision_and_deadline(self):
        api = FakeApi()
        with self.assertRaises(Rejected):
            self.gw(api).submit(ff(rev="old"))
        with self.assertRaises(Rejected):
            self.gw(api).submit(ff(qid=2, deadline=NOW + timedelta(minutes=3)))
        self.assertEqual(api.forecasts, [])

    def test_comment_retry_uses_submitted_values_and_is_bounded(self):
        api = FakeApi(comment_fail=10)
        g = self.gw(api)
        self.assertEqual(g.submit(ff(p=0.42, rationale="Exact rationale.")), "submitted")
        self.assertEqual(g.j.get(1)["comment_state"], "pending")
        for _ in range(5):
            g.resume()
        self.assertEqual(g.j.get(1)["comment_attempts"], 3)  # bounded
        api.comment_fail = 0
        g.j.set(1, comment_attempts=0)
        g.resume()
        self.assertEqual(len(api.comments), 1)
        self.assertIn("Probability: 42.0%", api.comments[0][1])
        self.assertIn("Exact rationale.", api.comments[0][1])

    def test_global_stop_blocks_every_path(self):
        api = FakeApi()
        Path(os.environ["STOP_FILE"]).write_text("stop")
        with self.assertRaises(Transient):
            self.gw(api).submit(ff())
        os.remove(os.environ["STOP_FILE"])
        os.environ["SUBMISSIONS_ENABLED"] = "false"
        with self.assertRaises(Transient):
            self.gw(api).submit(ff())
        os.environ["SUBMISSIONS_ENABLED"] = "true"
        os.environ["BOT_PAUSED"] = "true"
        self.assertFalse(submission_control.submissions_allowed())
        os.environ.pop("BOT_PAUSED")
        self.assertEqual(api.forecasts, [])

    def test_stop_between_claim_and_send(self):
        api = FakeApi()
        g = self.gw(api)
        real = submission_control.submissions_allowed
        calls = {"n": 0}

        def flip():
            calls["n"] += 1
            return calls["n"] == 1  # allowed at entry, stopped right before send

        with mock.patch("gateway.submissions_allowed", side_effect=flip):
            with self.assertRaises(Transient):
                g.submit(ff())
        self.assertEqual(api.forecasts, [])
        self.assertEqual(g.j.get(1)["state"], "retryable")
        self.assertTrue(callable(real))


class SourceSecurity(unittest.TestCase):
    def _addr(self, ip):
        fam = socket.AF_INET6 if ":" in ip else socket.AF_INET
        return [(fam, socket.SOCK_STREAM, 6, "", (ip, 443))]

    def test_ports_creds_schemes(self):
        for u in ["https://example.com:8443/x", "ftp://example.com/", "https://a:b@example.com/", "gopher://x"]:
            self.assertIsNone(source_reader.resolve_public(u), u)

    def test_mixed_public_private_resolution_refused(self):
        with mock.patch("socket.getaddrinfo", return_value=self._addr("93.184.216.34") + self._addr("10.0.0.5")):
            self.assertIsNone(source_reader.resolve_public("https://example.com/"))

    def test_connects_to_validated_ip_not_a_second_lookup(self):
        seen = []

        def handler(request):
            seen.append((request.url.host, request.headers["host"], request.extensions.get("sni_hostname")))
            return httpx.Response(200, headers={"content-type": "text/plain"}, text="x" * 500)

        lookups = iter([self._addr("93.184.216.34"), self._addr("127.0.0.1")])  # rebinding attempt
        with mock.patch("socket.getaddrinfo", side_effect=lambda *a, **k: next(lookups)):
            out = asyncio.run(source_reader.fetch_page_text("https://example.com/data", transport=httpx.MockTransport(handler)))
        self.assertTrue(out)
        self.assertEqual(seen, [("93.184.216.34", "example.com", "example.com")])

    def test_redirect_to_private_refused(self):
        def handler(request):
            return httpx.Response(302, headers={"location": "http://169.254.169.254/latest/meta-data"})

        def fake(host, *a, **k):
            return self._addr("169.254.169.254") if host == "169.254.169.254" else self._addr("93.184.216.34")

        with mock.patch("socket.getaddrinfo", side_effect=fake):
            out = asyncio.run(source_reader.fetch_page_text("https://example.com/", transport=httpx.MockTransport(handler)))
        self.assertIsNone(out)

    def test_response_size_is_bounded(self):
        sent = {"n": 0}

        def handler(request):
            async def gen():
                for _ in range(1000):
                    sent["n"] += 1
                    yield b"a" * 65536
            return httpx.Response(200, headers={"content-type": "text/plain"}, content=gen())

        with mock.patch("socket.getaddrinfo", return_value=self._addr("93.184.216.34")):
            out = asyncio.run(source_reader.fetch_page_text("https://example.com/", transport=httpx.MockTransport(handler)))
        self.assertLessEqual(len(out), source_reader.HEAD_CHARS + source_reader.TAIL_CHARS + 100)
        self.assertLess(sent["n"], 1000)  # stopped reading early

    def test_single_request_per_hop(self):
        calls = []

        def handler(request):
            calls.append(request.method)
            return httpx.Response(200, headers={"content-type": "text/plain"}, text="y" * 300)

        with mock.patch("socket.getaddrinfo", return_value=self._addr("93.184.216.34")):
            asyncio.run(source_reader.fetch_page_text("https://example.com/", transport=httpx.MockTransport(handler)))
        self.assertEqual(calls, ["GET"])


class BackoffPolicy(unittest.TestCase):
    def test_effective_deadline_uses_spot(self):
        d = backoff.effective_deadline(NOW + timedelta(days=3), NOW + timedelta(hours=2))
        self.assertEqual(d, NOW + timedelta(hours=2))

    def test_bounded_total_and_last_chance_spacing(self):
        st = {}
        for i in range(backoff.MAX_TOTAL_ATTEMPTS):
            backoff.record(st, 9, False, NOW)
        self.assertTrue(backoff.should_skip(st, 9, NOW + timedelta(minutes=10), NOW + timedelta(minutes=100)))
        st = {}
        backoff.record(st, 9, False, NOW)
        dl = NOW + timedelta(minutes=30)
        self.assertTrue(backoff.should_skip(st, 9, dl, NOW + timedelta(minutes=5)))
        self.assertFalse(backoff.should_skip(st, 9, dl, NOW + timedelta(minutes=16)))
        self.assertTrue(backoff.should_skip(st, 9, NOW - timedelta(minutes=1), NOW))  # deadline passed

    def test_atomic_save(self):
        p = Path(tempfile.mkdtemp()) / "f.json"
        os.environ["QUESTION_BACKOFF_FILE"] = str(p)
        backoff.save({"1": {"count": 1}})
        self.assertEqual(backoff.load(), {"1": {"count": 1}})
        os.environ.pop("QUESTION_BACKOFF_FILE")


class ProbabilityValidation(unittest.TestCase):
    def test_strict_rejects_instead_of_repairing(self):
        for bad in ([0.5, 0.2], [0.0, 0.0, 0.0], [1.5, -0.5], [0.7, 0.7]):
            with self.assertRaises(ValueError):
                floor_and_normalize(bad, 0.01, strict_sum=0.02)
        self.assertEqual(len(floor_and_normalize([0.5, 0.5], 0.01, strict_sum=0.02)), 2)

    def test_extremes_overflow_counts(self):
        with self.assertRaises(ValueError):
            floor_and_normalize([1e308, 1e308], 0.01)  # sum overflows
        out = floor_and_normalize([1e-300, 1.0], 0.01)
        self.assertAlmostEqual(sum(out), 1)
        with self.assertRaises(ValueError):
            floor_and_normalize([1.0], 0.01)
        with self.assertRaises(ValueError):
            floor_and_normalize([0.01] * 101, 0.001)
        with self.assertRaises(ValueError):
            floor_and_normalize([0.2] * 5, 0.25)  # floor too large
        with self.assertRaises(ValueError):
            clip_binary(1.0000001)


if __name__ == "__main__":
    unittest.main()
