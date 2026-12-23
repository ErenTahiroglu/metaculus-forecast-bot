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
from probability import clip_binary, floor_and_normalize  # noqa: E402

NOW = datetime.now(timezone.utc)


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
