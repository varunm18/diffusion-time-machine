"""Unit tests for ``timemachine.megascenes.s3``: key layout and the anonymous HTTPS reader of the MegaScenes bucket.

No network: ``requests.Session`` is replaced by a fake that answers from a handler, so every request the
bucket makes is recorded and checked. Covered:

* key builders (beyond the basic cases in ``tests/test_megascenes.py``): every space becomes an underscore,
  only ``.minibin`` files live in ``reconstruct_aux/``, large and small scene ids;
* ``MegaScenesBucket``: URL building and quoting, one retrying session per thread with the project's
  User-Agent, ``get`` (content, 403/404 as ``FileNotFoundError``, other errors raised), ``download`` (atomic
  write, cache hit, ``overwrite``, nothing left behind on failure), and ``list`` (objects and prefixes,
  pagination via continuation tokens, optional delimiter, HTTP errors).

Runs in the core environment (``.venv``: requests, urllib3).
"""
import threading

import pytest
import requests

from timemachine.config import MEGASCENES_S3_URL, USER_AGENT
from timemachine.megascenes import s3
from timemachine.megascenes.s3 import (
    ListResult, MegaScenesBucket, image_key, raw_metadata_key, reconstruction_key,
)


# ----------------------------------------------------------------------------- key builders
def test_image_key_replaces_every_space_with_an_underscore():
    assert image_key(110925, "commons/Notre Dame/0/pictures/A B  C.jpg") == \
        "images/110/925/commons/Notre_Dame/0/pictures/A_B__C.jpg"


@pytest.mark.parametrize("filename, root", [
    ("images.minibin", "reconstruct_aux"),
    ("cameras.bin", "reconstruct"),
    ("images.bin", "reconstruct"),
    ("points3D.bin", "reconstruct"),
])
def test_reconstruction_key_puts_only_minibin_files_in_reconstruct_aux(filename, root):
    assert reconstruction_key(110925, 3, filename) == f"{root}/110/925/colmap/3/{filename}"


def test_raw_metadata_key_keeps_the_subcategory_verbatim():
    assert raw_metadata_key(1234567, "Notre-Dame (1900s)") == "images/1234/567/commons/Notre-Dame (1900s)/raw_metadata.json"


def test_list_result_instances_do_not_share_their_lists():
    a, b = ListResult(), ListResult()
    a.objects.append(("k", 1))
    a.prefixes.append("p/")
    assert b.objects == [] and b.prefixes == []


# ----------------------------------------------------------------------------- fake HTTP
class FakeResponse:
    def __init__(self, status_code: int = 200, content: bytes = b""):
        self.status_code, self.content = status_code, content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")


class FakeSession:
    """Records requests; ``handler(url, params)`` returns the ``FakeResponse``."""

    handler = staticmethod(lambda url, params: FakeResponse(200, b"ok"))
    instances: list = []

    def __init__(self):
        self.headers, self.mounted, self.requests = {}, {}, []
        FakeSession.instances.append(self)

    def mount(self, prefix, adapter):
        self.mounted[prefix] = adapter

    def get(self, url, params=None, timeout=None):
        self.requests.append({"url": url, "params": dict(params) if params else None, "timeout": timeout})
        return self.handler(url, params)


@pytest.fixture
def http(monkeypatch):
    """Route the bucket's sessions to ``FakeSession``; set ``http.handler`` to answer requests."""
    FakeSession.instances = []
    monkeypatch.setattr(s3.requests, "Session", FakeSession)
    monkeypatch.setattr(FakeSession, "handler", staticmethod(lambda url, params: FakeResponse(200, b"ok")))
    return FakeSession


def answer(http, monkeypatch, handler):
    monkeypatch.setattr(http, "handler", staticmethod(handler))


# ----------------------------------------------------------------------------- URLs and sessions
def test_the_bucket_defaults_to_the_public_megascenes_url():
    assert MegaScenesBucket().base_url == MEGASCENES_S3_URL


def test_url_strips_a_trailing_slash_from_the_base_and_keeps_slashes_in_the_key():
    bucket = MegaScenesBucket("https://example.org/bucket/")
    assert bucket.url("images/000/007/a.jpg") == "https://example.org/bucket/images/000/007/a.jpg"


@pytest.mark.parametrize("key, quoted", [
    ("a b.jpg", "a%20b.jpg"),
    ("Café.jpg", "Caf%C3%A9.jpg"),
    ("x?y#z&.jpg", "x%3Fy%23z%26.jpg"),
    ("50%.jpg", "50%25.jpg"),
])
def test_url_percent_encodes_characters_that_are_not_safe_in_a_path(key, quoted):
    assert MegaScenesBucket("https://b").url(f"dir/{key}") == f"https://b/dir/{quoted}"


def test_session_identifies_the_project_and_retries_throttling_and_server_errors(http):
    bucket = MegaScenesBucket(retries=7)
    session = bucket._session
    assert session.headers["User-Agent"] == USER_AGENT
    retry = session.mounted["https://"].max_retries
    assert retry.total == 7 and {429, 500, 502, 503, 504} <= set(retry.status_forcelist)
    assert set(retry.allowed_methods) == {"GET", "HEAD"}


def test_session_is_created_once_per_thread(http):
    bucket = MegaScenesBucket()
    first = bucket._session
    assert bucket._session is first
    other = []
    thread = threading.Thread(target=lambda: other.append(bucket._session))
    thread.start()
    thread.join()
    assert other[0] is not first and len(http.instances) == 2


# ----------------------------------------------------------------------------- get
def test_get_returns_the_object_bytes_from_its_url_with_the_timeout(http, monkeypatch):
    answer(http, monkeypatch, lambda url, params: FakeResponse(200, b"payload"))
    bucket = MegaScenesBucket("https://b", timeout=12.5)
    assert bucket.get("dir/a b.jpg") == b"payload"
    (request,) = http.instances[0].requests
    assert request["url"] == "https://b/dir/a%20b.jpg" and request["timeout"] == 12.5


@pytest.mark.parametrize("status", [403, 404])
def test_get_reports_a_missing_key_as_file_not_found(http, monkeypatch, status):
    answer(http, monkeypatch, lambda url, params: FakeResponse(status))
    with pytest.raises(FileNotFoundError, match="dir/missing.json"):
        MegaScenesBucket("https://b").get("dir/missing.json")


def test_get_raises_other_http_errors(http, monkeypatch):
    answer(http, monkeypatch, lambda url, params: FakeResponse(500))
    with pytest.raises(requests.HTTPError, match="500"):
        MegaScenesBucket("https://b").get("dir/a.jpg")


# ----------------------------------------------------------------------------- download
def test_download_writes_the_object_creating_parent_directories(http, monkeypatch, tmp_path):
    answer(http, monkeypatch, lambda url, params: FakeResponse(200, b"bytes"))
    dest = tmp_path / "deep" / "dir" / "a.bin"
    assert MegaScenesBucket("https://b").download("k", dest) == dest
    assert dest.read_bytes() == b"bytes"
    assert list(dest.parent.iterdir()) == [dest]              # no leftover ".part" file


def test_download_accepts_a_string_destination(http, tmp_path):
    out = MegaScenesBucket("https://b").download("k", str(tmp_path / "a.bin"))
    assert out == tmp_path / "a.bin" and out.read_bytes() == b"ok"


def test_download_skips_a_file_that_is_already_there(http, tmp_path):
    dest = tmp_path / "a.bin"
    dest.write_bytes(b"cached")
    bucket = MegaScenesBucket("https://b")
    assert bucket.download("k", dest).read_bytes() == b"cached"
    assert http.instances == []                                 # no request at all


def test_download_with_overwrite_fetches_again(http, tmp_path):
    dest = tmp_path / "a.bin"
    dest.write_bytes(b"cached")
    assert MegaScenesBucket("https://b").download("k", dest, overwrite=True).read_bytes() == b"ok"


def test_a_failed_download_leaves_no_file_behind(http, monkeypatch, tmp_path):
    answer(http, monkeypatch, lambda url, params: FakeResponse(404))
    dest = tmp_path / "a.bin"
    with pytest.raises(FileNotFoundError):
        MegaScenesBucket("https://b").download("k", dest)
    assert list(tmp_path.iterdir()) == []


# ----------------------------------------------------------------------------- list
def listing(keys=(), prefixes=(), token=None) -> bytes:
    contents = "".join(f"<Contents><Key>{k}</Key><Size>{size}</Size></Contents>" for k, size in keys)
    common = "".join(f"<CommonPrefixes><Prefix>{p}</Prefix></CommonPrefixes>" for p in prefixes)
    next_token = f"<NextContinuationToken>{token}</NextContinuationToken>" if token else ""
    return (f'<?xml version="1.0" encoding="UTF-8"?><ListBucketResult '
            f'xmlns="http://s3.amazonaws.com/doc/2006-03-01/">{contents}{common}{next_token}</ListBucketResult>').encode()


def test_list_returns_the_objects_and_sub_prefixes_under_a_prefix(http, monkeypatch):
    answer(http, monkeypatch, lambda url, params: FakeResponse(200, listing(
        keys=[("images/000/007/a.json", 120), ("images/000/007/b.json", 0)], prefixes=["images/000/007/sub/"])))
    result = MegaScenesBucket("https://b").list("images/000/007/")
    assert result.objects == [("images/000/007/a.json", 120), ("images/000/007/b.json", 0)]
    assert result.prefixes == ["images/000/007/sub/"]
    (request,) = http.instances[0].requests
    assert request["url"] == "https://b/"
    assert request["params"] == {"list-type": "2", "prefix": "images/000/007/", "delimiter": "/"}


def test_list_follows_continuation_tokens_across_pages(http, monkeypatch):
    pages = {None: listing(keys=[("a", 1)], prefixes=["p1/"], token="t1"),
             "t1": listing(keys=[("b", 2)], token="t2"),
             "t2": listing(keys=[("c", 3)], prefixes=["p2/"])}
    answer(http, monkeypatch, lambda url, params: FakeResponse(200, pages[params.get("continuation-token")]))
    result = MegaScenesBucket("https://b").list("x/")
    assert result.objects == [("a", 1), ("b", 2), ("c", 3)] and result.prefixes == ["p1/", "p2/"]
    tokens = [r["params"].get("continuation-token") for r in http.instances[0].requests]
    assert tokens == [None, "t1", "t2"]


def test_list_without_a_delimiter_sends_no_delimiter(http, monkeypatch):
    answer(http, monkeypatch, lambda url, params: FakeResponse(200, listing()))
    result = MegaScenesBucket("https://b").list("x/", delimiter=None)
    assert result.objects == [] and result.prefixes == []
    assert "delimiter" not in http.instances[0].requests[0]["params"]


def test_list_reads_a_missing_size_as_zero(http, monkeypatch):
    body = listing().replace(b"</ListBucketResult>", b"<Contents><Key>k</Key></Contents></ListBucketResult>")
    answer(http, monkeypatch, lambda url, params: FakeResponse(200, body))
    assert MegaScenesBucket("https://b").list("").objects == [("k", 0)]


def test_list_raises_http_errors(http, monkeypatch):
    answer(http, monkeypatch, lambda url, params: FakeResponse(503))
    with pytest.raises(requests.HTTPError, match="503"):
        MegaScenesBucket("https://b").list("x/")
