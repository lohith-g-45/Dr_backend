"""PostgresStore against an in-memory fake driver: the SQL it sends, transactions, retry,
error mapping and the HTTP behaviour on top of it. Nothing here talks to a real Postgres."""
import re
from datetime import datetime, timezone

import pytest

import sync_store
from fake_pg import (
    FakeDataError,
    FakeJsonb,
    FakeOperationalError,
    FakeServer,
)
from sync_store import (
    CONNECT_TIMEOUT_SECONDS,
    CREATE_TABLE_SQL,
    PostgresStore,
    RETRY_PAUSE_SECONDS,
    SqliteStore,
    StorageRejected,
    StorageUnavailable,
    UPSERT_SQL,
    create_store,
)

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
URL = "postgresql://user:not-a-real-password@db.example.invalid/dbname"


def rec(rtype="diagnosis", rid=1, **payload):
    return {"record_type": rtype, "record_id": rid, "payload": payload or {"k": "v"}}


@pytest.fixture
def server():
    return FakeServer()


@pytest.fixture
def sleeps():
    return []


@pytest.fixture
def store(server, sleeps):
    return PostgresStore(URL, driver=server.driver(), sleep=sleeps.append)


def sql_kinds(server):
    kinds = []
    for sql, _ in server.statements:
        text = " ".join(sql.split())
        kinds.append(" ".join(text.split()[:3]))
    return kinds


# ---- the SQL ----------------------------------------------------------------------------
def test_table_definition_uses_the_required_column_types():
    sql = " ".join(CREATE_TABLE_SQL.split())
    assert "CREATE TABLE IF NOT EXISTS synced_records" in sql
    assert "record_id BIGINT NOT NULL" in sql
    assert "payload JSONB NOT NULL" in sql
    assert "synced_at TIMESTAMPTZ NOT NULL" in sql
    assert "UNIQUE (record_type, record_id)" in sql


def test_upsert_is_an_on_conflict_update_with_bound_parameters():
    sql = " ".join(UPSERT_SQL.split())
    assert "ON CONFLICT (record_type, record_id) DO UPDATE SET payload = EXCLUDED.payload, synced_at = EXCLUDED.synced_at" in sql
    assert sql.count("%s") == 4  # values are always bound, never pasted into the text


def test_all_statements_use_placeholders_not_pasted_values(store, server):
    store.upsert_records([rec("diagnosis", 123456789, secret_looking="'; DROP TABLE x; --")], NOW)
    for sql, params in server.statements:
        assert "123456789" not in sql and "DROP TABLE" not in sql


# ---- one request = one connection = one transaction ---------------------------------------
def test_first_batch_statement_sequence(store, server):
    store.upsert_records([rec("diagnosis", 1), rec("patient", 2)], NOW)
    assert sql_kinds(server) == [
        "SET LOCAL statement_timeout",
        "CREATE TABLE IF",
        "SELECT 1 FROM", "INSERT INTO synced_records",
        "SELECT 1 FROM", "INSERT INTO synced_records",
    ]
    assert len(server.connects) == 1
    assert (server.commits, server.rollbacks, server.closes, server.open_connections) == (1, 0, 1, 0)


def test_table_is_created_only_by_the_first_successful_request(store, server):
    store.upsert_records([rec(rid=1)], NOW)
    store.upsert_records([rec(rid=2)], NOW)
    kinds = sql_kinds(server)
    assert kinds.count("CREATE TABLE IF") == 1
    assert len(server.connects) == 2  # a short-lived connection per request


def test_connection_arguments(store, server):
    store.upsert_records([rec()], NOW)
    call = server.connects[0]
    assert call["args"] == (URL,)
    assert call["kwargs"]["connect_timeout"] == CONNECT_TIMEOUT_SECONDS


def test_connect_timeout_is_at_least_ten_seconds_for_a_database_that_wakes_from_idle():
    assert CONNECT_TIMEOUT_SECONDS >= 10


def test_statement_timeout_is_set_inside_the_transaction_with_set_local(store, server):
    store.counts()
    first = " ".join(server.statements[0][0].split())
    assert re.fullmatch(r"SET LOCAL statement_timeout = \d+", first)


def test_values_reach_the_database_with_the_right_types(store, server):
    payload = {"a": 1, "nested": {"b": [1, 2, 3]}}
    store.upsert_records([rec("diagnosis", 4503599627370495, **payload)], NOW)
    insert = [(s, p) for s, p in server.statements if s.lstrip().startswith("INSERT")][0]
    rtype, rid, wrapped, stamp = insert[1]
    assert (rtype, rid) == ("diagnosis", 4503599627370495) and isinstance(rid, int)
    assert isinstance(wrapped, FakeJsonb) and wrapped.obj == payload
    assert stamp == NOW and stamp.tzinfo is not None
    assert server.rows[("diagnosis", 4503599627370495)] == (payload, NOW)


# ---- counting inserted / updated --------------------------------------------------------
def test_inserted_and_updated_counts(store, server):
    assert store.upsert_records([rec(rid=1), rec(rid=2)], NOW) == (2, 0)
    assert store.upsert_records([rec(rid=2, v="new"), rec(rid=3)], NOW) == (1, 1)
    assert server.rows[("diagnosis", 2)][0] == {"v": "new"}
    assert len(server.rows) == 3  # upsert, no duplicates


def test_duplicate_inside_one_batch_is_inserted_then_updated(store, server):
    assert store.upsert_records([rec(rid=9, n=1), rec(rid=9, n=2)], NOW) == (1, 1)
    assert server.rows[("diagnosis", 9)][0] == {"n": 2}


def test_same_id_with_a_different_type_is_a_different_row(store, server):
    assert store.upsert_records([rec("visit", 5), rec("image", 5)], NOW) == (2, 0)


def test_empty_batch(store, server):
    assert store.upsert_records([], NOW) == (0, 0)
    assert server.commits == 1


def test_counts_are_plain_ints_by_type(store, server):
    store.upsert_records([rec("diagnosis", 1), rec("diagnosis", 2), rec("patient", 1)], NOW)
    counts = store.counts()
    assert counts == {"diagnosis": 2, "patient": 1}
    assert all(type(v) is int for v in counts.values())


def test_counts_on_a_new_database_creates_the_table_and_returns_empty(store, server):
    assert store.counts() == {}
    assert server.table_exists


# ---- all or nothing -----------------------------------------------------------------------
def test_failure_in_the_middle_of_a_batch_rolls_everything_back(store, server, sleeps):
    def fail_on_third_record(sql, params):
        if sql.lstrip().startswith("INSERT") and params[1] == 3:
            return FakeOperationalError("connection lost")

    server.statement_failure = fail_on_third_record
    with pytest.raises(StorageUnavailable):
        store.upsert_records([rec(rid=1), rec(rid=2), rec(rid=3)], NOW)
    assert server.rows == {}  # not even the first two records
    assert server.commits == 0 and server.rollbacks == 2  # both attempts rolled back
    assert server.open_connections == 0 and server.closes == 2


def test_rejected_data_rolls_back_and_is_not_retried(store, server, sleeps):
    with pytest.raises(StorageRejected):
        store.upsert_records([rec(rid=1), rec(rid=2, bad=float("nan"))], NOW)
    assert server.rows == {}
    assert len(server.connects) == 1 and sleeps == []
    assert server.rollbacks == 1 and server.commits == 0


def test_out_of_range_id_is_rejected_by_the_database_too(store, server):
    with pytest.raises(StorageRejected):
        store.upsert_records([rec(rid=2**63)], NOW)


def test_a_failed_first_request_does_not_mark_the_table_as_ready(server, sleeps):
    server.statement_failure = lambda sql, params: FakeOperationalError("x") if sql.lstrip().startswith("INSERT") else None
    store = PostgresStore(URL, driver=server.driver(), sleep=sleeps.append)
    with pytest.raises(StorageUnavailable):
        store.upsert_records([rec()], NOW)
    assert server.table_exists is False  # the CREATE rolled back with the rest
    server.statement_failure = None
    store.upsert_records([rec()], NOW)
    assert server.table_exists and sql_kinds(server).count("CREATE TABLE IF") == 3  # 2 failed attempts + 1 success


# ---- retry once, then 503 -----------------------------------------------------------------
def test_one_retry_after_a_short_pause_then_success(store, server, sleeps):
    server.connect_failures = [FakeOperationalError("database is waking up")]
    assert store.upsert_records([rec()], NOW) == (1, 0)
    assert len(server.connects) == 2
    assert sleeps == [RETRY_PAUSE_SECONDS]
    assert server.commits == 1


def test_gives_up_after_exactly_two_attempts(store, server, sleeps):
    server.connect_failures = [FakeOperationalError("down"), FakeOperationalError("still down"), FakeOperationalError("never used")]
    with pytest.raises(StorageUnavailable):
        store.upsert_records([rec()], NOW)
    assert len(server.connects) == 2
    assert sleeps == [RETRY_PAUSE_SECONDS]
    assert len(server.connect_failures) == 1  # the third was never consumed


def test_counts_also_retry(store, server, sleeps):
    server.connect_failures = [FakeOperationalError("waking")]
    assert store.counts() == {}
    assert len(server.connects) == 2


def test_worst_case_time_fits_in_the_phone_apps_100_second_limit():
    assert 2 * CONNECT_TIMEOUT_SECONDS + RETRY_PAUSE_SECONDS + 2 * (sync_store.STATEMENT_TIMEOUT_MS / 1000) < 100


# ---- laziness and construction ----------------------------------------------------------
def test_constructing_the_store_never_connects_or_loads_the_driver():
    store = PostgresStore(URL)
    assert store._driver is None


def test_create_store_uses_postgres_only_when_a_url_is_given(tmp_path):
    assert isinstance(create_store("postgresql://x/y", tmp_path / "unused.db"), PostgresStore)
    assert not (tmp_path / "unused.db").exists()  # no SQLite file is made in that case
    for blank in (None, "", "   "):
        s = create_store(blank, tmp_path / "s.db")
        assert isinstance(s, SqliteStore) and s.name == "sqlite"
    assert (tmp_path / "s.db").exists()


def test_a_missing_driver_is_an_outage_not_a_crash(monkeypatch, sleeps):
    class Boom:
        def __init__(self):
            raise ImportError("psycopg is not installed")

    monkeypatch.setattr(sync_store, "_PsycopgDriver", Boom)
    store = PostgresStore(URL, sleep=sleeps.append)
    with pytest.raises(StorageUnavailable):
        store.counts()


def test_repr_and_str_hide_the_url(store):
    assert "postgresql" not in repr(store) and "password" not in str(store)


# ---- through the web layer ------------------------------------------------------------------
@pytest.fixture
def pg_client(main_module, client, server, sleeps, monkeypatch):
    monkeypatch.setattr(main_module, "store", PostgresStore(URL, driver=server.driver(), sleep=sleeps.append))
    return client


def test_http_round_trip_and_status(pg_client, api_headers, server):
    r = pg_client.post("/sync", json=[rec("diagnosis", 1), rec("patient", 1)], headers=api_headers)
    assert r.status_code == 200
    assert r.json() == {"inserted": 2, "updated": 0, "total_received": 2}
    r = pg_client.post("/sync", json=[rec("diagnosis", 1, v="new")], headers=api_headers)
    assert r.json() == {"inserted": 0, "updated": 1, "total_received": 1}
    assert pg_client.get("/sync/status", headers=api_headers).json() == {"storage": "postgres", "diagnosis": 1, "patient": 1}


def test_http_key_and_validation_still_come_first(pg_client, api_headers, server):
    assert pg_client.post("/sync", json=[rec()]).status_code == 401
    assert pg_client.get("/sync/status").status_code == 401
    r = pg_client.post("/sync", json=[rec(), {"record_type": "bogus", "record_id": 1, "payload": {}}], headers=api_headers)
    assert r.status_code == 422
    assert server.connects == []  # a bad batch never even reaches the database


def test_http_database_down_gives_a_plain_503(pg_client, api_headers, server):
    server.connect_failures = [FakeOperationalError("down")] * 4
    r = pg_client.post("/sync", json=[rec()], headers=api_headers)
    assert r.status_code == 503
    assert r.json() == {"detail": "Sync storage is temporarily unavailable. Please try again later."}
    assert r.headers["retry-after"] == "60"
    r = pg_client.get("/sync/status", headers=api_headers)
    assert r.status_code == 503
    assert r.json() == {"detail": "Sync storage is temporarily unavailable. Please try again later."}


def test_http_database_recovers_without_a_restart(pg_client, api_headers, server):
    server.connect_failures = [FakeOperationalError("down")] * 2
    assert pg_client.post("/sync", json=[rec()], headers=api_headers).status_code == 503
    assert pg_client.post("/sync", json=[rec()], headers=api_headers).status_code == 200


def test_http_data_the_database_cannot_store_is_a_422_with_a_fixed_message(pg_client, api_headers, server):
    r = pg_client.post("/sync", json=[rec(rid=1, text="ok")], headers=api_headers)
    assert r.status_code == 200
    server.statement_failure = lambda sql, params: FakeDataError("detail that must not be shown") if sql.lstrip().startswith("INSERT") else None
    r = pg_client.post("/sync", json=[rec(rid=2)], headers=api_headers)
    assert r.status_code == 422
    assert r.json() == {"detail": [{"field": "payload", "error": "contains data the database cannot store"}]}
    assert "must not be shown" not in r.text


def _tiny_jpeg():
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (120, 40, 40)).save(buf, "JPEG")
    return buf.getvalue()


def test_predict_and_health_work_while_the_database_is_down(pg_client, api_headers, server):
    server.connect_failures = [FakeOperationalError("down")] * 50
    assert pg_client.get("/health").json() == {"status": "ok"}
    r = pg_client.post("/predict", files={"file": ("eye.jpg", _tiny_jpeg(), "image/jpeg")}, headers=api_headers)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"predictions", "top_class", "model_version"}
    assert set(body["predictions"]) == {"No DR", "Mild", "Moderate", "Severe", "Proliferative"}
    assert server.connects == []  # /predict never touched the database
