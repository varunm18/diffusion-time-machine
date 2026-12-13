"""Unit tests for ``scripts/iconic/commons.py``, the polite Wikimedia Commons API client.

Covered: the shared :class:`RateLimiter` (slots one ``interval`` apart, :meth:`pause` pushes the next slot back
and never pulls it forward), the per-thread session and its generic User-Agent, ``_get``'s back-off on network
errors, HTTP 429 and 5xx (``Retry-After`` honored), ``call``'s default parameters and its retries on ``maxlag``
errors, ``query_all``'s ``continue`` pagination, the category-tree, search and ``imageinfo`` helpers (batching by
50, de-duplication, dropped missing pages), the curl-based ``download`` (atomic rename, back-off floor, give-up
cases, temporary files always removed) and the small helpers ``_curl``, ``_header``, ``_cat`` and ``_bare``.

No network: the HTTP session, the clock, ``subprocess.run`` and ``_curl`` are replaced by fakes. Runs in the
project's environment (``.venv``).
"""
from __future__ import annotations

import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

from tests.helpers import load_script

commons = load_script("iconic/commons")


# ----------------------------------------------------------------------------------------------------------------
# Fakes
# ----------------------------------------------------------------------------------------------------------------
class FakeClock:
    """Stands in for the ``time`` module: ``sleep`` advances ``monotonic`` and is recorded."""

    def __init__(self, now: float = 100.0):
        self.now = now
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class RecordingLimiter:
    """A limiter that never sleeps and records every wait and pause."""

    def __init__(self):
        self.waits = 0
        self.pauses: list[float] = []

    def wait(self) -> None:
        self.waits += 1

    def pause(self, seconds: float) -> None:
        self.pauses.append(seconds)


class FakeResponse:
    def __init__(self, status: int = 200, payload: dict | None = None, headers: dict | None = None):
        self.status_code = status
        self._payload = payload or {}
        self.headers = headers or {}

    def json(self) -> dict:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class FakeSession:
    """Answers GETs from a script of responses (or exceptions), recording the parameters of each call."""

    def __init__(self, script: list):
        self.script = list(script)
        self.calls: list[dict] = []

    def get(self, url, params=None, timeout=None):
        self.calls.append({"url": url, "params": params, "timeout": timeout})
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def client(script: list, retries: int = 4) -> tuple:
    """A Commons client whose session answers from ``script`` and whose limiters never sleep."""
    api = commons.Commons(retries=retries)
    session = FakeSession(script)
    api._local.session = session
    api.api_limit, api.media_limit = RecordingLimiter(), RecordingLimiter()
    return api, session


class FakeCaller:
    """Replaces ``Commons.call``: answers from a list of responses and records the parameters."""

    def __init__(self, responses: list[dict]):
        self.responses = list(responses)
        self.params: list[dict] = []

    def __call__(self, **params) -> dict:
        self.params.append(params)
        return self.responses.pop(0)


def api_with_calls(monkeypatch, responses: list[dict]) -> tuple:
    api = commons.Commons()
    caller = FakeCaller(responses)
    monkeypatch.setattr(api, "call", caller)
    return api, caller


# ----------------------------------------------------------------------------------------------------------------
# RateLimiter
# ----------------------------------------------------------------------------------------------------------------
def test_rate_limiter_lets_the_first_request_through_without_sleeping(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(commons, "time", clock)
    commons.RateLimiter(5.0).wait()
    assert clock.sleeps == [0.0]


def test_rate_limiter_spaces_back_to_back_requests_one_interval_apart(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(commons, "time", clock)
    limiter = commons.RateLimiter(5.0)
    limiter.wait()
    limiter.wait()
    limiter.wait()
    assert clock.sleeps == [0.0, 5.0, 5.0]


def test_rate_limiter_does_not_sleep_when_the_interval_has_already_passed(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(commons, "time", clock)
    limiter = commons.RateLimiter(5.0)
    limiter.wait()
    clock.now += 60
    limiter.wait()
    assert clock.sleeps == [0.0, 0.0]


def test_rate_limiter_pause_holds_the_next_request_back(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(commons, "time", clock)
    limiter = commons.RateLimiter(5.0)
    limiter.pause(30.0)
    limiter.wait()
    assert clock.sleeps == [30.0]


def test_rate_limiter_pause_never_brings_a_later_slot_forward(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(commons, "time", clock)
    limiter = commons.RateLimiter(5.0)
    limiter.pause(30.0)
    limiter.pause(1.0)
    assert limiter._next == pytest.approx(clock.now + 30.0)


# ----------------------------------------------------------------------------------------------------------------
# Session and _get
# ----------------------------------------------------------------------------------------------------------------
def test_session_sends_the_generic_user_agent_and_is_reused_within_a_thread():
    api = commons.Commons()
    session = api._session
    assert session.headers["User-Agent"] == commons.USER_AGENT
    assert session.headers["Accept-Encoding"] == "gzip"
    assert api._session is session


def test_each_thread_gets_its_own_session():
    api = commons.Commons()
    mine = api._session
    other = []
    thread = threading.Thread(target=lambda: other.append(api._session))
    thread.start()
    thread.join()
    assert other[0] is not mine


def test_get_returns_a_successful_response_and_counts_the_request():
    ok = FakeResponse(200)
    api, session = client([ok])
    assert api._get("http://x", api.api_limit, {"a": 1}) is ok
    assert api.requests == 1
    assert api.api_limit.waits == 1
    assert session.calls[0]["params"] == {"a": 1} and session.calls[0]["timeout"] == api.timeout


def test_get_honors_retry_after_on_http_429():
    api, _ = client([FakeResponse(429, headers={"Retry-After": "17"}), FakeResponse(200)])
    response = api._get("http://x", api.api_limit)
    assert response.status_code == 200
    assert api.api_limit.pauses == [17.0]
    assert api.requests == 2


def test_get_backs_off_exponentially_on_server_errors_without_retry_after():
    api, _ = client([FakeResponse(503)] * 5 + [FakeResponse(200)], retries=6)
    api._get("http://x", api.api_limit)
    wait = commons.RATE_LIMITED_WAIT
    assert api.api_limit.pauses == [wait, 2 * wait, 4 * wait, 8 * wait, 8 * wait]   # capped at 2 ** 3


def test_get_ignores_a_retry_after_that_is_not_a_number_of_seconds():
    api, _ = client([FakeResponse(429, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}),
                     FakeResponse(200)])
    api._get("http://x", api.api_limit)
    assert api.api_limit.pauses == [commons.RATE_LIMITED_WAIT]


def test_get_pauses_and_retries_after_a_network_error():
    api, _ = client([requests.ConnectionError("down"), requests.Timeout("slow"), FakeResponse(200)])
    assert api._get("http://x", api.api_limit).status_code == 200
    assert api.api_limit.pauses == [10, 20]


def test_get_caps_the_network_error_back_off_at_five_minutes():
    api, _ = client([requests.ConnectionError("down")] * 7 + [FakeResponse(200)], retries=8)
    api._get("http://x", api.api_limit)
    assert api.api_limit.pauses[-1] == 300
    assert max(api.api_limit.pauses) == 300


def test_get_returns_client_errors_other_than_429_without_retrying():
    api, session = client([FakeResponse(404)])
    assert api._get("http://x", api.api_limit).status_code == 404
    assert len(session.calls) == 1


def test_get_gives_up_after_the_configured_number_of_attempts():
    api, session = client([FakeResponse(500)] * 3, retries=3)
    with pytest.raises(commons.CommonsError, match="gave up after 3 attempts"):
        api._get("http://x", api.api_limit)
    assert len(session.calls) == 3


# ----------------------------------------------------------------------------------------------------------------
# call and query_all
# ----------------------------------------------------------------------------------------------------------------
def test_call_adds_the_default_query_parameters():
    api, session = client([FakeResponse(200, {"query": {}})])
    api.call(list="search", srsearch="x")
    params = session.calls[0]["params"]
    assert session.calls[0]["url"] == commons.API_URL
    assert params == {"action": "query", "format": "json", "formatversion": "2", "maxlag": "5",
                      "list": "search", "srsearch": "x"}


def test_call_lets_the_caller_override_a_default_parameter():
    api, session = client([FakeResponse(200, {})])
    api.call(formatversion="1")
    assert session.calls[0]["params"]["formatversion"] == "1"


def test_call_retries_a_maxlag_error_after_the_servers_retry_after():
    lagged = FakeResponse(200, {"error": {"code": "maxlag", "info": "lagged"}}, {"Retry-After": "5"})
    api, _ = client([lagged, FakeResponse(200, {"query": {"ok": 1}})])
    assert api.call() == {"query": {"ok": 1}}
    assert api.api_limit.pauses == [5.0]


def test_call_backs_off_exponentially_on_ratelimited_errors_without_retry_after():
    limited = FakeResponse(200, {"error": {"code": "ratelimited"}})
    api, _ = client([limited] * 6 + [FakeResponse(200, {})], retries=7)
    api.call()
    assert api.api_limit.pauses == [10, 20, 40, 80, 160, 160]   # capped at 2 ** 4


def test_call_raises_commons_error_on_other_api_errors():
    api, _ = client([FakeResponse(200, {"error": {"code": "badtitle", "info": "Bad title"}})])
    with pytest.raises(commons.CommonsError, match="badtitle: Bad title"):
        api.call(titles="<>")


def test_call_gives_up_when_the_api_stays_lagged():
    lagged = FakeResponse(200, {"error": {"code": "maxlag"}})
    api, _ = client([lagged] * 2, retries=2)
    with pytest.raises(commons.CommonsError, match="still lagged after 2 attempts"):
        api.call()


def test_call_raises_http_errors_that_get_returned_unretried():
    api, _ = client([FakeResponse(403)])
    with pytest.raises(requests.HTTPError):
        api.call()


def test_query_all_follows_continue_tokens_until_the_last_page(monkeypatch):
    api, caller = api_with_calls(monkeypatch, [
        {"query": {"page": 1}, "continue": {"cmcontinue": "b", "continue": "-||"}},
        {"query": {"page": 2}, "continue": {"cmcontinue": "c", "continue": "-||"}},
        {"query": {"page": 3}},
    ])
    assert list(api.query_all(list="categorymembers")) == [{"page": 1}, {"page": 2}, {"page": 3}]
    assert caller.params[0] == {"list": "categorymembers"}
    assert caller.params[1] == {"list": "categorymembers", "cmcontinue": "b", "continue": "-||"}
    assert caller.params[2]["cmcontinue"] == "c"


def test_query_all_skips_responses_without_a_query_block(monkeypatch):
    api, _ = api_with_calls(monkeypatch, [{"continue": {"x": "1"}}, {"query": {"page": 2}}])
    assert list(api.query_all()) == [{"page": 2}]


# ----------------------------------------------------------------------------------------------------------------
# Category tree and search
# ----------------------------------------------------------------------------------------------------------------
def test_subcats_and_files_splits_members_by_type_across_pages(monkeypatch):
    api, caller = api_with_calls(monkeypatch, [
        {"query": {"categorymembers": [{"title": "Category:Old views", "type": "subcat"},
                                       {"title": "File:A.jpg", "type": "file"}]}, "continue": {"c": "1"}},
        {"query": {"categorymembers": [{"title": "File:B.jpg", "type": "file"},
                                       {"title": "Category:History", "type": "subcat"}]}},
    ])
    subcats, files = api.subcats_and_files("Stari Most")
    assert subcats == ["Old views", "History"]
    assert files == ["File:A.jpg", "File:B.jpg"]
    assert caller.params[0]["cmtitle"] == "Category:Stari Most"
    assert caller.params[0]["cmtype"] == "subcat|file"


def test_subcats_and_files_of_an_empty_category_is_two_empty_lists(monkeypatch):
    api, _ = api_with_calls(monkeypatch, [{"query": {}}])
    assert api.subcats_and_files("Category:Nothing") == ([], [])


def test_parents_lists_visible_parent_categories_as_bare_names(monkeypatch):
    api, caller = api_with_calls(monkeypatch, [
        {"query": {"pages": [{"title": "Category:X", "categories": [{"title": "Category:Bridges"},
                                                                     {"title": "Category:Mostar"}]}]}},
    ])
    assert api.parents("X") == ["Bridges", "Mostar"]
    assert caller.params[0]["titles"] == "Category:X"
    assert caller.params[0]["clshow"] == "!hidden"


def test_category_sizes_reports_counts_and_existence(monkeypatch):
    api, _ = api_with_calls(monkeypatch, [{"query": {"pages": [
        {"title": "Category:A", "categoryinfo": {"files": 3, "subcats": 1}},
        {"title": "Category:Gone", "missing": True},
    ]}}])
    sizes = api.category_sizes(["A", "Gone"])
    assert sizes == {"A": {"files": 3, "subcats": 1, "exists": True},
                     "Gone": {"files": 0, "subcats": 0, "exists": False}}


def test_category_sizes_batches_fifty_titles_per_query_and_drops_duplicates(monkeypatch):
    names = [f"C{i}" for i in range(120)]
    api, caller = api_with_calls(monkeypatch, [{"query": {"pages": []}}] * 3)
    api.category_sizes(names + names[:10])
    batches = [p["titles"].split("|") for p in caller.params]
    assert [len(b) for b in batches] == [50, 50, 20]
    assert batches[0][0] == "Category:C0" and batches[2][-1] == "Category:C119"


def test_category_sizes_of_no_categories_makes_no_call(monkeypatch):
    api, caller = api_with_calls(monkeypatch, [])
    assert api.category_sizes([]) == {}
    assert caller.params == []


def test_search_files_searches_the_file_namespace_and_pages_through_results(monkeypatch):
    api, caller = api_with_calls(monkeypatch, [
        {"query": {"search": [{"title": "File:A.jpg"}]}, "continue": {"sroffset": 1}},
        {"query": {"search": [{"title": "File:B.jpg"}]}},
    ])
    assert api.search_files('"Genbaku"') == ["File:A.jpg", "File:B.jpg"]
    assert caller.params[0]["srnamespace"] == "6" and caller.params[0]["srsearch"] == '"Genbaku"'
    assert caller.params[1]["sroffset"] == 1


def test_search_files_stops_once_the_limit_is_reached(monkeypatch):
    page = {"query": {"search": [{"title": f"File:{i}.jpg"} for i in range(3)]}, "continue": {"sroffset": 3}}
    api, caller = api_with_calls(monkeypatch, [page, page, page])
    assert api.search_files("q", limit=4) == ["File:0.jpg", "File:1.jpg", "File:2.jpg", "File:0.jpg"]
    assert len(caller.params) == 2


# ----------------------------------------------------------------------------------------------------------------
# imageinfo
# ----------------------------------------------------------------------------------------------------------------
def test_imageinfo_asks_for_the_metadata_and_a_standard_thumbnail(monkeypatch):
    api, caller = api_with_calls(monkeypatch, [{"query": {"pages": {}}}])
    api.imageinfo(["File:A.jpg"])
    params = caller.params[0]
    assert params["prop"] == "imageinfo" and params["iiprop"] == commons.IIPROP
    assert params["iiurlwidth"] == str(commons.THUMB_WIDTH)
    assert params["formatversion"] == "1"


def test_imageinfo_drops_missing_files_and_pages_without_imageinfo(monkeypatch):
    api, _ = api_with_calls(monkeypatch, [{"query": {"pages": {
        "11": {"pageid": 11, "title": "File:A.jpg", "imageinfo": [{"url": "u"}]},
        "-1": {"title": "File:Gone.jpg", "missing": ""},
        "12": {"pageid": 12, "title": "File:NoInfo.jpg"},
    }}}])
    pages = api.imageinfo(["File:A.jpg", "File:Gone.jpg", "File:NoInfo.jpg"])
    assert [p["title"] for p in pages] == ["File:A.jpg"]


def test_imageinfo_batches_fifty_titles_per_query_and_drops_duplicates(monkeypatch):
    titles = [f"File:{i}.jpg" for i in range(60)]
    api, caller = api_with_calls(monkeypatch, [{"query": {"pages": {}}}] * 2)
    api.imageinfo(titles + titles[:5], thumb_width=330)
    assert [len(p["titles"].split("|")) for p in caller.params] == [50, 10]
    assert caller.params[0]["iiurlwidth"] == "330"


# ----------------------------------------------------------------------------------------------------------------
# download (curl)
# ----------------------------------------------------------------------------------------------------------------
class FakeCurl:
    """Replaces ``_curl``: each call takes the next (status, body, headers) and writes the files curl would."""

    def __init__(self, script: list[tuple[int, bytes, str]]):
        self.script = list(script)
        self.calls: list[tuple] = []

    def __call__(self, url, out: Path, headers: Path, timeout):
        self.calls.append((url, out, headers, timeout))
        status, body, head = self.script.pop(0)
        if body is not None:
            out.write_bytes(body)
        headers.write_text(head)
        return status


def downloader(monkeypatch, script, retries: int = 4):
    api = commons.Commons(retries=retries)
    api.media_limit = RecordingLimiter()
    curl = FakeCurl(script)
    monkeypatch.setattr(commons, "_curl", curl)
    return api, curl


def leftovers(dest: Path) -> list[str]:
    return sorted(p.name for p in dest.parent.iterdir() if p.name != dest.name)


def test_download_skips_a_file_that_is_already_there(monkeypatch, tmp_path):
    dest = tmp_path / "a.jpg"
    dest.write_bytes(b"old")
    api, curl = downloader(monkeypatch, [])
    assert api.download("http://u/a.jpg", dest) is True
    assert curl.calls == [] and dest.read_bytes() == b"old"


def test_download_writes_the_file_atomically_and_creates_its_folder(monkeypatch, tmp_path):
    dest = tmp_path / "sub" / "a.jpg"
    api, curl = downloader(monkeypatch, [(200, b"jpeg", "HTTP/2 200\n")])
    assert api.download("http://u/a.jpg", dest) is True
    assert dest.read_bytes() == b"jpeg"
    assert curl.calls[0][1] == dest.with_name("a.jpg.part")
    assert leftovers(dest) == []
    assert api.requests == 1 and api.media_limit.waits == 1


def test_download_backs_off_at_least_the_media_minimum_after_a_429(monkeypatch, tmp_path):
    dest = tmp_path / "a.jpg"
    api, _ = downloader(monkeypatch, [(429, None, "HTTP/2 429\nRetry-After: 5\n"), (200, b"jpeg", "")])
    assert api.download("http://u/a.jpg", dest) is True
    assert api.media_limit.pauses == [commons.MIN_MEDIA_BACKOFF]


def test_download_honors_a_retry_after_longer_than_the_media_minimum(monkeypatch, tmp_path):
    dest = tmp_path / "a.jpg"
    api, _ = downloader(monkeypatch, [(503, None, "retry-after: 600\n"), (200, b"jpeg", "")])
    api.download("http://u/a.jpg", dest)
    assert api.media_limit.pauses == [600.0]


def test_download_retries_when_curl_itself_failed(monkeypatch, tmp_path):
    dest = tmp_path / "a.jpg"
    api, curl = downloader(monkeypatch, [(0, None, ""), (200, b"jpeg", "")])
    assert api.download("http://u/a.jpg", dest) is True
    assert len(curl.calls) == 2


def test_download_gives_up_at_once_on_a_404(monkeypatch, tmp_path):
    dest = tmp_path / "a.jpg"
    api, curl = downloader(monkeypatch, [(404, b"not found", "")])
    assert api.download("http://u/a.jpg", dest) is False
    assert len(curl.calls) == 1
    assert not dest.exists() and leftovers(dest) == []


def test_download_treats_an_empty_200_body_as_a_failure(monkeypatch, tmp_path):
    dest = tmp_path / "a.jpg"
    api, _ = downloader(monkeypatch, [(200, b"", "")])
    assert api.download("http://u/a.jpg", dest) is False
    assert not dest.exists()


def test_download_gives_up_after_the_configured_number_of_attempts(monkeypatch, tmp_path):
    dest = tmp_path / "a.jpg"
    api, curl = downloader(monkeypatch, [(429, b"x", "")] * 3, retries=3)
    assert api.download("http://u/a.jpg", dest) is False
    assert len(curl.calls) == 3
    assert leftovers(dest) == []


def test_download_removes_its_temporary_files_even_when_curl_raises(monkeypatch, tmp_path):
    dest = tmp_path / "a.jpg"
    api = commons.Commons()
    api.media_limit = RecordingLimiter()

    def broken(url, out, headers, timeout):
        out.write_bytes(b"partial")
        headers.write_text("x")
        raise KeyboardInterrupt

    monkeypatch.setattr(commons, "_curl", broken)
    with pytest.raises(KeyboardInterrupt):
        api.download("http://u/a.jpg", dest)
    assert leftovers(dest) == []


# ----------------------------------------------------------------------------------------------------------------
# _curl, _header, _cat, _bare
# ----------------------------------------------------------------------------------------------------------------
def fake_subprocess(result=None, error: Exception | None = None, calls: list | None = None):
    def run(cmd, **kwargs):
        if calls is not None:
            calls.append((cmd, kwargs))
        if error is not None:
            raise error
        return result
    return SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired)


def test_curl_runs_curl_with_the_generic_user_agent_and_returns_the_status(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(commons, "subprocess", fake_subprocess(SimpleNamespace(stdout="200\n"), calls=calls))
    status = commons._curl("http://u/a.jpg", tmp_path / "o", tmp_path / "h", 30.0)
    cmd, kwargs = calls[0]
    assert status == 200
    assert cmd[0] == "curl" and "--http2" in cmd
    assert cmd[cmd.index("-A") + 1] == commons.USER_AGENT
    assert cmd[cmd.index("--max-time") + 1] == "30"
    assert cmd[cmd.index("-o") + 1] == str(tmp_path / "o") and cmd[cmd.index("-D") + 1] == str(tmp_path / "h")
    assert cmd[-1] == "http://u/a.jpg"
    assert kwargs["timeout"] == 60.0 and kwargs["check"] is False


def test_curl_returns_zero_when_curl_prints_no_status(monkeypatch, tmp_path):
    monkeypatch.setattr(commons, "subprocess", fake_subprocess(SimpleNamespace(stdout="")))
    assert commons._curl("http://u", tmp_path / "o", tmp_path / "h", 10) == 0


def test_curl_returns_zero_when_the_status_is_not_a_number(monkeypatch, tmp_path):
    monkeypatch.setattr(commons, "subprocess", fake_subprocess(SimpleNamespace(stdout="garbage")))
    assert commons._curl("http://u", tmp_path / "o", tmp_path / "h", 10) == 0


def test_curl_returns_zero_when_curl_times_out(monkeypatch, tmp_path):
    monkeypatch.setattr(commons, "subprocess",
                        fake_subprocess(error=subprocess.TimeoutExpired(cmd="curl", timeout=1)))
    assert commons._curl("http://u", tmp_path / "o", tmp_path / "h", 10) == 0


def test_header_finds_a_header_case_insensitively(tmp_path):
    dump = tmp_path / "h"
    dump.write_text("HTTP/2 429\r\nContent-Type: text/html\r\nRetry-After: 120\r\n\r\n")
    assert commons._header(dump, "retry-after") == "120"


def test_header_is_empty_when_the_header_is_absent(tmp_path):
    dump = tmp_path / "h"
    dump.write_text("HTTP/2 200\ncontent-length: 4\n")
    assert commons._header(dump, "retry-after") == ""


def test_header_is_empty_when_curl_wrote_no_header_file(tmp_path):
    assert commons._header(tmp_path / "missing", "retry-after") == ""


@pytest.mark.parametrize("name, title", [("Stari Most", "Category:Stari Most"),
                                         ("Category:Stari Most", "Category:Stari Most")])
def test_cat_prefixes_bare_names_only(name, title):
    assert commons._cat(name) == title


@pytest.mark.parametrize("title, bare", [("Category:Stari Most", "Stari Most"), ("File:A:B.jpg", "A:B.jpg"),
                                         ("Plain name", "Plain name"), ("Template:X", "Template:X")])
def test_bare_strips_only_the_category_or_file_prefix(title, bare):
    assert commons._bare(title) == bare
