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

import ipaddress
import logging
import re
import socket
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


def is_public_http_url(url: str) -> bool:
    """Only http(s) to hosts whose every resolved address is public (no SSRF to private networks)."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        return False
    host = parsed.hostname.lower()
    if any(host == h or host.endswith("." + h) for h in SKIP_HOSTS):
        return False
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except OSError:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global or ip.is_multicast:
            return False
    return True


async def fetch_page_text(url: str, timeout: float = 20.0) -> str | None:
    try:
        async with httpx.AsyncClient(
            follow_redirects=False,
            timeout=timeout,
            headers={"User-Agent": USER_AGENT, "Accept": "text/html,text/plain,text/csv,application/json;q=0.9,*/*;q=0.5"},
        ) as client:
            for _ in range(MAX_REDIRECTS + 1):
                if not is_public_http_url(url):
                    logger.info(f"Resolution source {url} refused (not a public http(s) address)")
                    return None
                head = await client.request("GET", url, headers={"Range": "bytes=0-0"})
                if head.is_redirect and head.headers.get("location"):
                    url = urljoin(url, head.headers["location"])
                    continue
                break
            else:
                return None
            async with client.stream("GET", url) as resp:
                if resp.status_code >= 400:
                    logger.info(f"Resolution source {url} returned HTTP {resp.status_code}")
                    return None
                ctype = resp.headers.get("content-type", "").lower()
                if any(t in ctype for t in ("pdf", "image/", "video/", "audio/", "zip", "octet-stream")):
                    logger.info(f"Resolution source {url} skipped (content-type {ctype})")
                    return None
                body = bytearray()
                async for chunk in resp.aiter_bytes():
                    body.extend(chunk)
                    if len(body) > MAX_BYTES:
                        break
                text = body.decode(resp.encoding or "utf-8", errors="replace")
        if "html" in ctype or text.lstrip()[:200].lower().startswith(("<!doctype", "<html")):
            text = html_to_text(text)
        text = text.strip()
        return clip_middle(text) if len(text) >= 200 else None
    except Exception as e:  # network, TLS, decoding: never block a forecast
        logger.info(f"Resolution source {url} could not be read: {type(e).__name__}: {e}")
        return None
