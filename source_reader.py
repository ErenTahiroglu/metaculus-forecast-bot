"""Read the pages a question names as its resolution source.

Bot makers reported large gains from reading the official source that decides
a question instead of relying on news summaries. This module pulls the http(s)
links out of a question's resolution criteria, fine print and background,
downloads up to a few of them with a strict size and time budget, and turns
HTML into plain text. Prediction markets and Metaculus itself are skipped so
crowd numbers never reach the prompt. Every failure is swallowed: a page that
cannot be read just means no extra context.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import re
import socket
import threading
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

import httpx

logger = logging.getLogger(__name__)

URL_RE = re.compile(r"https?://(?:[^\s<>\"'\(\)\[\]\{\}]|\([^\s<>\"'\(\)]*\))+")
SKIP_HOSTS = (
    "metaculus.com",
    "polymarket.com",
    "kalshi.com",
    "manifold.markets",
    "predictit.org",
    "gjopen.com",
    "goodjudgment.com",
    "insightprediction.com",
    "futuur.com",
)
MAX_BYTES = 3_000_000
HEAD_CHARS = 3_000
TAIL_CHARS = 7_000  # free Gemma allows 16k input tokens/min
USER_AGENT = (
    "Mozilla/5.0 (compatible; forecasting-bot/1.0; "
    "+https://github.com/ErenTahiroglu/metaculus-forecast-bot)"
)


def extract_urls(*texts: str | None, limit: int = 2) -> list[str]:
    """Distinct http(s) links in order of appearance, skipping markets and Metaculus."""
    seen: list[str] = []
    for text in texts:
        for raw in URL_RE.findall((text or "").replace("\\(", "(").replace("\\)", ")").replace("\\_", "_")):
            url = raw.rstrip(".,;:!?*")
            host = (urlparse(url).hostname or "").lower()
            if not host or any(host == h or host.endswith("." + h) for h in SKIP_HOSTS):
                continue
            if url not in seen:
                seen.append(url)
            if len(seen) >= limit:
                return seen
    return seen


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "svg", "head", "template"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in {"br", "p", "div", "tr", "li", "h1", "h2", "h3", "h4", "table", "section"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag in {"td", "th"}:
            self.parts.append(" | ")

    def handle_data(self, data):
        if not self._skip_depth:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    try:
        parser.feed(html)
    except Exception:  # malformed markup: keep what was parsed
        pass
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def clip_middle(text: str, head: int = HEAD_CHARS, tail: int = TAIL_CHARS) -> str:
    """Keep the start (titles, definitions) and the end (latest rows of a table or series)."""
    if len(text) <= head + tail:
        return text
    return text[:head] + "\n[... middle of page omitted ...]\n" + text[-tail:]


MAX_REDIRECTS = 5
ALLOWED_PORTS = {80, 443}
TOTAL_TIMEOUT = 30.0
DNS_TIMEOUT = 5.0


def source_reader_enabled() -> bool:
    """Off on personal hosts unless explicitly enabled (RT-38). On by default only on GitHub-hosted runners."""
    v = (os.getenv("SOURCE_READER") or "").strip().lower()
    if v in {"on", "true", "1"}:
        return True
    if v in {"off", "false", "0"}:
        return False
    return os.getenv("GITHUB_ACTIONS") == "true"


def _host_allowed(host: str) -> bool:
    return not any(host == h or host.endswith("." + h) for h in SKIP_HOSTS)


def resolve_public(url: str) -> tuple[str, int] | None:
    """Return (ip, port) if the URL is http(s) on port 80/443 and EVERY resolved address is public."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        return None
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        return None
    if port not in ALLOWED_PORTS or not _host_allowed(parsed.hostname.lower()):
        return None
    try:
        infos = socket.getaddrinfo(parsed.hostname, port, type=socket.SOCK_STREAM)
    except OSError:
        return None
    ips = []
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global or ip.is_multicast:
            return None
        ips.append(str(ip))
    return (ips[0], port) if ips else None


def is_public_http_url(url: str) -> bool:
    return resolve_public(url) is not None


def _pinned(url: str, ip: str, port: int) -> tuple[str, dict, dict]:
    """URL that connects to the already-validated IP, with Host header and TLS SNI/verification for the name."""
    parsed = urlparse(url)
    host = parsed.hostname
    ip_part = f"[{ip}]" if ":" in ip else ip
    pinned = parsed._replace(netloc=f"{ip_part}:{port}").geturl()
    default = 443 if parsed.scheme == "https" else 80
    headers = {"Host": host if port == default else f"{host}:{port}"}
    ext = {"sni_hostname": host} if parsed.scheme == "https" else {}
    return pinned, headers, ext


async def _resolve_bounded(url: str, resolver=None):
    """Bounded DNS: getaddrinfo runs in a worker thread and is abandoned after DNS_TIMEOUT."""
    fn = resolver or resolve_public
    loop = asyncio.get_running_loop()
    fut = loop.create_future()

    def work():  # a daemon thread, so an abandoned lookup never delays shutdown
        try:
            res = fn(url)
            loop.call_soon_threadsafe(lambda: fut.done() or fut.set_result(res))
        except Exception:
            loop.call_soon_threadsafe(lambda: fut.done() or fut.set_result(None))

    threading.Thread(target=work, daemon=True).start()
    try:
        return await asyncio.wait_for(fut, DNS_TIMEOUT)
    except asyncio.TimeoutError:
        logger.info(f"Resolution source {url}: DNS timed out")
        return None


async def _fetch(url: str, timeout: float, transport=None, verify=True, resolver=None) -> tuple[str, str] | None:
    for _ in range(MAX_REDIRECTS + 1):
        target = await _resolve_bounded(url, resolver)
        if target is None:
            logger.info(f"Resolution source {url} refused (not a public http(s) address on 80/443)")
            return None
        pinned, headers, ext = _pinned(url, *target)
        headers["Accept-Encoding"] = "identity"  # no compression: the byte cap then bounds memory
        # A fresh client (and connection pool) per hop: a TLS connection made for one
        # hostname is never reused for another hostname that resolves to the same IP.
        async with httpx.AsyncClient(
            follow_redirects=False, timeout=timeout, trust_env=False, transport=transport, verify=verify,
            headers={"User-Agent": USER_AGENT, "Accept": "text/html,text/plain,text/csv,application/json;q=0.9,*/*;q=0.5"},
        ) as client, client.stream("GET", pinned, headers=headers, extensions=ext) as resp:
            if resp.is_redirect:
                loc = resp.headers.get("location")
                if not loc:
                    return None
                url = urljoin(url, loc)
                continue
            if resp.status_code >= 400:
                logger.info(f"Resolution source {url} returned HTTP {resp.status_code}")
                return None
            enc = resp.headers.get("content-encoding", "").strip().lower()
            if enc not in {"", "identity"}:
                logger.info(f"Resolution source {url} refused (compressed body: {enc})")
                return None
            ctype = resp.headers.get("content-type", "").lower()
            if any(t in ctype for t in ("pdf", "image/", "video/", "audio/", "zip", "octet-stream")):
                logger.info(f"Resolution source {url} skipped (content-type {ctype})")
                return None
            body = bytearray()
            async for chunk in resp.aiter_bytes():  # identity encoding only, so these are the raw bytes
                body.extend(chunk)
                if len(body) >= MAX_BYTES:
                    del body[MAX_BYTES:]
                    break
            return body.decode(resp.encoding or "utf-8", errors="replace"), ctype
    return None


async def fetch_page_text(url: str, timeout: float = 20.0, transport=None, verify=True, resolver=None) -> str | None:
    """One bounded streaming GET per hop, connected to the validated IP (no DNS rebinding window)."""
    try:
        raw = await asyncio.wait_for(_fetch(url, timeout, transport, verify, resolver), TOTAL_TIMEOUT)
        if raw is None:
            return None
        text, ctype = raw
        if "html" in ctype or text.lstrip()[:200].lower().startswith(("<!doctype", "<html")):
            text = html_to_text(text)
        text = text.strip()
        return clip_middle(text) if len(text) >= 200 else None
    except Exception as e:  # network, TLS, decoding: never block a forecast
        logger.info(f"Resolution source {url} could not be read: {type(e).__name__}: {e}")
        return None
