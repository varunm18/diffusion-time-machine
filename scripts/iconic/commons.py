"""A small, polite client for the Wikimedia Commons API (category trees, file metadata, thumbnails).

Politeness rules (https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits and API:Etiquette): one generic
User-Agent for every request, ``maxlag=5`` on every API call, titles batched 50 per query, and back-off on ``maxlag``
errors, HTTP 429 and server errors (``Retry-After`` honored, else at least a minute). A generic User-Agent without
contact details falls in Wikimedia's "unidentified" tier (10 requests per minute), so all API calls of the process
share one :class:`RateLimiter` (one call every ``API_INTERVAL`` seconds); media downloads (upload.wikimedia.org,
fetched with curl, see :meth:`Commons.download`) share another. Thumbnails use a standard width (960 px): non-standard widths are rendered on demand and rate-limited
separately (``renderfile-nonstandard``).

The ``imageinfo`` pages it returns have the same shape as MegaScenes' ``raw_metadata.json`` pages (``pageid``,
``title``, ``imageinfo: [{extmetadata, commonmetadata, url, ...}]``), so ``timemachine.megascenes.metadata.parse_page``
parses them unchanged; the file's categories are in ``extmetadata.Categories``.
"""
from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

import requests

API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "research-data-client/0.1"
BATCH = 50                       # titles per query (the API's limit for normal clients)
IIPROP = "extmetadata|commonmetadata|url|size|mime|timestamp"
THUMB_WIDTH = 960                # a standard thumbnail width (pre-rendered and cached by Wikimedia)
API_INTERVAL = 6.5               # seconds between API calls: < 10 per minute
MEDIA_INTERVAL = 6.0             # seconds between media downloads (serial)
RATE_LIMITED_WAIT = 60.0         # wait after a 429 without Retry-After
MIN_MEDIA_BACKOFF = 120.0        # upload.wikimedia.org escalates to 600 s penalties when retried too soon


class CommonsError(RuntimeError):
    """The API answered with an error that retrying will not fix."""


class RateLimiter:
    """At most one request every ``interval`` seconds across all threads; :meth:`pause` holds everyone back."""

    def __init__(self, interval: float):
        self.interval = interval
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next)
            self._next = slot + self.interval
        time.sleep(max(0.0, slot - now))

    def pause(self, seconds: float) -> None:
        with self._lock:
            self._next = max(self._next, time.monotonic() + seconds)


class Commons:
    """Commons API client with a shared rate limit, retries and back-off (thread-safe: one session per thread)."""

    def __init__(self, api_interval: float = API_INTERVAL, media_interval: float = MEDIA_INTERVAL,
                 retries: int = 8, timeout: float = 120.0):
        self.api_limit = RateLimiter(api_interval)
        self.media_limit = RateLimiter(media_interval)
        self.retries = retries
        self.timeout = timeout
        self._local = threading.local()
        self.requests = 0

    # -- HTTP plumbing ---------------------------------------------------------------------------------------------
    @property
    def _session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            session.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
            self._local.session = session
        return session

    def _get(self, url: str, limiter: RateLimiter, params: dict | None = None) -> requests.Response:
        """GET under ``limiter``, with back-off on 429/5xx and network errors."""
        for attempt in range(self.retries):
            limiter.wait()
            self.requests += 1
            try:
                response = self._session.get(url, params=params, timeout=self.timeout)
            except requests.RequestException:
                limiter.pause(min(300, 10 * 2 ** attempt))
                continue
            if response.status_code == 429 or response.status_code >= 500:
                retry_after = response.headers.get("Retry-After", "")
                wait = float(retry_after) if retry_after.isdigit() else RATE_LIMITED_WAIT * 2 ** min(attempt, 3)
                print(f"    HTTP {response.status_code}, waiting {wait:.0f} s", flush=True)
                limiter.pause(wait)
                continue
            return response
        raise CommonsError(f"gave up after {self.retries} attempts: {url} {params}")

    def call(self, **params) -> dict:
        """One API call (``action=query`` by default); retries ``maxlag`` and ``ratelimited`` errors."""
        params = {"action": "query", "format": "json", "formatversion": "2", "maxlag": "5", **params}
        for attempt in range(self.retries):
            response = self._get(API_URL, self.api_limit, params)
            response.raise_for_status()
            data = response.json()
            code = data.get("error", {}).get("code")
            if code in ("maxlag", "ratelimited"):
                retry_after = response.headers.get("Retry-After", "")
                self.api_limit.pause(float(retry_after) if retry_after.isdigit() else 10 * 2 ** min(attempt, 4))
                continue
            if code:
                raise CommonsError(f"{code}: {data['error'].get('info')}")
            return data
        raise CommonsError(f"API still lagged after {self.retries} attempts: {params}")

    def query_all(self, **params) -> Iterator[dict]:
        """Every page of a ``continue``-paginated query (yields each response's ``query`` block)."""
        cont: dict = {}
        while True:
            data = self.call(**params, **cont)
            if "query" in data:
                yield data["query"]
            if "continue" not in data:
                return
            cont = data["continue"]

    # -- Category tree ---------------------------------------------------------------------------------------------
    def subcats_and_files(self, category: str) -> tuple[list[str], list[str]]:
        """Direct subcategories (bare names) and files (``File:`` titles) of a category, in one listing."""
        subcats, files = [], []
        for q in self.query_all(list="categorymembers", cmtitle=_cat(category), cmtype="subcat|file",
                                cmlimit="500", cmprop="title|type"):
            for m in q.get("categorymembers", []):
                (subcats if m.get("type") == "subcat" else files).append(m["title"])
        return [_bare(s) for s in subcats], files

    def parents(self, category: str) -> list[str]:
        """Visible (non-hidden) parent categories of a category, as bare names."""
        out = []
        for q in self.query_all(prop="categories", titles=_cat(category), cllimit="500", clshow="!hidden"):
            for page in q.get("pages", []):
                out += [_bare(c["title"]) for c in page.get("categories", [])]
        return out

    def category_sizes(self, categories: Iterable[str]) -> dict[str, dict]:
        """``{name: {"files": n, "subcats": n, "exists": bool}}`` for categories (batched)."""
        names = list(dict.fromkeys(categories))
        out = {}
        for i in range(0, len(names), BATCH):
            chunk = names[i:i + BATCH]
            for q in self.query_all(prop="categoryinfo", titles="|".join(_cat(c) for c in chunk)):
                for page in q.get("pages", []):
                    info = page.get("categoryinfo", {})
                    out[_bare(page["title"])] = {"files": info.get("files", 0), "subcats": info.get("subcats", 0),
                                                 "exists": not page.get("missing", False)}
        return out

    def search_files(self, query: str, limit: int = 500) -> list[str]:
        """``File:`` titles matching a full-text search (CirrusSearch syntax), at most ``limit``."""
        titles: list[str] = []
        cont: dict = {}
        while len(titles) < limit:
            data = self.call(list="search", srsearch=query, srnamespace="6", srlimit="500", srinfo="",
                             srprop="", **cont)
            titles += [r["title"] for r in data.get("query", {}).get("search", [])]
            if "continue" not in data:
                break
            cont = data["continue"]
        return titles[:limit]

    # -- File metadata ---------------------------------------------------------------------------------------------
    def imageinfo(self, titles: Iterable[str], thumb_width: int = THUMB_WIDTH) -> list[dict]:
        """Metadata pages for ``File:`` titles, in MegaScenes ``raw_metadata.json`` page format.

        One query per 50 titles: ``prop=imageinfo`` with ``iiprop`` = extmetadata, commonmetadata, url, size, mime,
        timestamp and a ``thumb_width`` thumbnail URL. Missing files are dropped.
        """
        titles = list(dict.fromkeys(titles))
        pages: list[dict] = []
        for i in range(0, len(titles), BATCH):
            data = self.call(prop="imageinfo", titles="|".join(titles[i:i + BATCH]), iiprop=IIPROP,
                             iiurlwidth=str(thumb_width), formatversion="1")
            for key, page in data.get("query", {}).get("pages", {}).items():
                if int(key) > 0 and page.get("imageinfo"):
                    pages.append(page)
        return pages

    # -- Downloads -------------------------------------------------------------------------------------------------
    def download(self, url: str, dest: Path) -> bool:
        """Fetch a media file (e.g. a thumbnail) to ``dest`` atomically; False if it cannot be fetched.

        Uses the ``curl`` command line tool (HTTP/2): upload.wikimedia.org answers 429 to python-requests clients
        even at one request per 15 s, while curl with the same User-Agent at the same pace gets the files. Calls
        stay serial, under ``media_limit``, and honor 429/``Retry-After``.
        """
        if dest.exists():
            return True
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp, headers = dest.with_name(dest.name + ".part"), dest.with_name(dest.name + ".headers")
        try:
            for attempt in range(self.retries):
                self.media_limit.wait()
                self.requests += 1
                status = _curl(url, tmp, headers, self.timeout)
                if status == 200 and tmp.exists() and tmp.stat().st_size:
                    tmp.replace(dest)
                    return True
                if status in (429, 0) or status >= 500:
                    retry_after = _header(headers, "retry-after")
                    wait = float(retry_after) if retry_after.isdigit() else RATE_LIMITED_WAIT * 2 ** min(attempt, 3)
                    wait = max(wait, MIN_MEDIA_BACKOFF)
                    print(f"    HTTP {status} (media), waiting {wait:.0f} s", flush=True)
                    self.media_limit.pause(wait)
                    continue
                return False  # 404 etc.: retrying will not help
            return False
        finally:
            tmp.unlink(missing_ok=True)
            headers.unlink(missing_ok=True)


def _curl(url: str, out: Path, headers: Path, timeout: float) -> int:
    """GET ``url`` with curl into ``out`` (response headers into ``headers``); the HTTP status, 0 on failure."""
    cmd = ["curl", "-s", "--http2", "-A", USER_AGENT, "--max-time", str(int(timeout)),
           "-o", str(out), "-D", str(headers), "-w", "%{http_code}", url]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 30, check=False)
        return int(result.stdout.strip() or 0)
    except (subprocess.TimeoutExpired, ValueError):
        return 0


def _header(path: Path, name: str) -> str:
    """A response header's value from a curl ``-D`` dump ('' if absent)."""
    if not path.exists():
        return ""
    for line in path.read_text(errors="replace").splitlines():
        key, _, value = line.partition(":")
        if key.strip().lower() == name:
            return value.strip()
    return ""


def _cat(name: str) -> str:
    """``Category:`` title for a bare or prefixed category name."""
    return name if name.startswith("Category:") else f"Category:{name}"


def _bare(title: str) -> str:
    """Category or file name without its namespace prefix."""
    return title.split(":", 1)[1] if title.startswith(("Category:", "File:")) else title
