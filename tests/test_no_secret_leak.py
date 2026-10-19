"""The database URL (it holds a password) must never appear in a response, a log line or
an exception - even when the driver's own error text contains it."""
import logging
import subprocess
import sys
import textwrap
import traceback
from pathlib import Path

import pytest

import sync_store
from fake_pg import FakeDataError, FakeOperationalError, FakeServer
from sync_store import PostgresStore, StorageRejected, StorageUnavailable

MARKER = "SECRET-MARKER-7f3a9c"
URL = f"postgresql://someone:{MARKER}@db.example.invalid:5432/dbname?sslmode=require"
NOW = __import__("datetime").datetime(2026, 1, 1, tzinfo=__import__("datetime").timezone.utc)
BATCH = [{"record_type": "diagnosis", "record_id": 1, "payload": {"k": "v"}}]


@pytest.fixture
def captured_logs(caplog):
    logger = logging.getLogger("uvicorn.error")
    logger.addHandler(caplog.handler)
    caplog.set_level(logging.DEBUG, logger="uvicorn.error")
    yield caplog
    logger.removeHandler(caplog.handler)


def everything_visible(response, caplog):
    return "\n".join([response.text, str(dict(response.headers)), caplog.text])


class LeakyServer(FakeServer):
    """Every failure carries the full URL in its message, like a careless driver."""

    def __init__(self, error_class=FakeOperationalError):
        super().__init__()
        self.connect_failures = [error_class(f"connection to {URL} failed") for _ in range(10)]


@pytest.fixture
def leaky_client(main_module, client, monkeypatch):
    server = LeakyServer()
    monkeypatch.setattr(main_module, "store", PostgresStore(URL, driver=server.driver(), sleep=lambda s: None))
    return client


def test_503_responses_and_logs_do_not_contain_the_url(leaky_client, api_headers, captured_logs):
    r1 = leaky_client.post("/sync", json=BATCH, headers=api_headers)
    r2 = leaky_client.get("/sync/status", headers=api_headers)
    assert r1.status_code == 503 and r2.status_code == 503
    for r in (r1, r2):
        assert MARKER not in everything_visible(r, captured_logs)
        assert "db.example.invalid" not in everything_visible(r, captured_logs)
    # the log line is there (so this test is not vacuous), with the class name only
    assert "FakeOperationalError" in captured_logs.text


def test_422_from_the_database_does_not_contain_the_url(main_module, client, api_headers, captured_logs, monkeypatch):
    server = FakeServer()
    server.statement_failure = lambda sql, params: FakeDataError(f"bad value near {URL}") if sql.lstrip().startswith("INSERT") else None
    monkeypatch.setattr(main_module, "store", PostgresStore(URL, driver=server.driver(), sleep=lambda s: None))
    r = client.post("/sync", json=BATCH, headers=api_headers)
    assert r.status_code == 422
    assert MARKER not in everything_visible(r, captured_logs)
    assert "FakeDataError" in captured_logs.text


def test_exceptions_raised_by_the_store_carry_no_text_and_no_cause():
    for error_class, expected in ((FakeOperationalError, StorageUnavailable), (FakeDataError, StorageRejected)):
        server = LeakyServer(error_class)
        store = PostgresStore(URL, driver=server.driver(), sleep=lambda s: None)
        with pytest.raises(expected) as info:
            store.upsert_records(BATCH, NOW)
        exc = info.value
        text = "\n".join([str(exc), repr(exc), "".join(traceback.format_exception(exc)), repr(exc.args)])
        assert MARKER not in text
        assert exc.__cause__ is None and exc.__context__ is None


def test_store_object_does_not_show_the_url():
    store = PostgresStore(URL)
    assert MARKER not in repr(store) and MARKER not in str(store)


def test_real_psycopg_errors_never_leak_the_url(main_module, client, api_headers, captured_logs, monkeypatch):
    """Uses the real driver with addresses that fail at once or time out (nothing is listening on
    port 1, and the other strings are malformed), so the driver's genuine error messages are
    exercised. The connect timeout is shortened here only to keep the test quick."""
    pytest.importorskip("psycopg")
    monkeypatch.setattr(sync_store, "CONNECT_TIMEOUT_SECONDS", 1)
    urls = [
        f"postgresql://someone:{MARKER}@127.0.0.1:1/dbname",
        f"postgresql://someone:{MARKER}@127.0.0.1:1/dbname?connect_timeout=abc",
        f"postgresql://someone:{MARKER}@[bad/dbname",
        f"host=127.0.0.1 port=1 user=someone password={MARKER} dbname=x",
        f"not a url {MARKER}",
    ]
    for url in urls:
        label = url.replace(MARKER, "<marker>")
        store = PostgresStore(url, sleep=lambda s: None)
        with pytest.raises(StorageUnavailable) as info:
            store.counts()
        assert MARKER not in "".join(traceback.format_exception(info.value)), label
    # and once through the web layer with the real driver
    monkeypatch.setattr(main_module, "store", PostgresStore(urls[0], sleep=lambda s: None))
    r = client.post("/sync", json=BATCH, headers=api_headers)
    assert r.status_code == 503
    assert MARKER not in everything_visible(r, captured_logs)
    assert "OperationalError" in captured_logs.text or "ProgrammingError" in captured_logs.text


def test_server_starts_and_serves_with_an_unreachable_database(tmp_path):
    """A fresh process with DATABASE_URL pointing nowhere must start, answer /health and /predict,
    answer /sync with a 503, and print the URL nowhere."""
    tests_dir = str(Path(__file__).resolve().parent)
    root = str(Path(__file__).resolve().parent.parent)
    script = tmp_path / "startup_probe.py"
    script.write_text(textwrap.dedent(f"""
        import io, os, sys
        sys.path.insert(0, {tests_dir!r})
        import conftest                     # registers the stand-in model runtime, sets a throw-away API key
        os.environ["DATABASE_URL"] = {("postgresql://someone:" + MARKER + "@127.0.0.1:1/dbname")!r}
        sys.path.insert(0, {root!r})
        import main
        import sync_store
        sync_store.CONNECT_TIMEOUT_SECONDS = 1   # keep the probe quick; the real value is 15
        sync_store.RETRY_PAUSE_SECONDS = 0
        from fastapi.testclient import TestClient
        from PIL import Image
        print("storage", main.store.name)
        c = TestClient(main.app)
        h = {{"x-api-key": conftest.TEST_API_KEY}}
        print("health", c.get("/health").status_code)
        buf = io.BytesIO(); Image.new("RGB", (64, 64), (90, 30, 30)).save(buf, "JPEG")
        print("predict", c.post("/predict", files={{"file": ("a.jpg", buf.getvalue(), "image/jpeg")}}, headers=h).status_code)
        print("sync", c.post("/sync", json=[{{"record_type": "visit", "record_id": 1, "payload": {{}}}}], headers=h).status_code)
        print("status", c.get("/sync/status", headers=h).status_code)
    """), encoding="utf-8")
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=180, cwd=str(tmp_path))
    out = result.stdout + result.stderr
    assert result.returncode == 0, out.replace(MARKER, "<marker>")
    assert MARKER not in out
    assert "storage postgres" in out
    assert "health 200" in out and "predict 200" in out
    assert "sync 503" in out and "status 503" in out
    assert not (tmp_path / "sync_data.db").exists()
