"""Fixtures shared by every test.

``package_user_agent``: some scripts (``scripts/iconic/old_photos.py``, ``scripts/data/process_scenes_generic_ua.py``)
set the shared S3 client's User-Agent to a generic one when they are imported, on purpose for their own runs.
Test files import them at collection, so before each test the package default is put back; a test sees the
package as it ships unless it changes the value itself.
"""
import pytest

try:
    import timemachine.megascenes.s3 as s3
    from timemachine.config import USER_AGENT
except ImportError:                     # an environment without the package's HTTP dependencies
    s3 = None


@pytest.fixture(autouse=True)
def package_user_agent(monkeypatch):
    if s3 is not None:
        monkeypatch.setattr(s3, "USER_AGENT", USER_AGENT)
    yield
