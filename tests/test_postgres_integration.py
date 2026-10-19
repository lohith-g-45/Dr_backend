"""Runs PostgresStore against a REAL Postgres. Skipped unless TEST_DATABASE_URL is set.

    TEST_DATABASE_URL=postgresql://... python -m pytest tests/test_postgres_integration.py

SAFETY: these tests empty the synced_records table, so they refuse to run unless the database
name contains "test". Never point TEST_DATABASE_URL at the production database.
"""
import os
import threading
from datetime import datetime, timezone

import pytest

psycopg = pytest.importorskip("psycopg")

from sync_store import PostgresStore, StorageRejected  # noqa: E402

URL = os.environ.get("TEST_DATABASE_URL", "").strip()
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL is not set")

NOW = datetime(2026, 3, 4, 5, 6, 7, tzinfo=timezone.utc)


def rec(rtype="diagnosis", rid=1, **payload):
    return {"record_type": rtype, "record_id": rid, "payload": payload or {"k": "v"}}


@pytest.fixture
def store():
    dbname = psycopg.conninfo.conninfo_to_dict(URL).get("dbname", "")
    if "test" not in dbname.lower():
        pytest.skip("refusing to run: the database name must contain 'test'")
    s = PostgresStore(URL)
    s.counts()  # creates the table on first use
    with psycopg.connect(URL) as conn:
        conn.execute("DELETE FROM synced_records")
    return s


def query(sql, params=None):
    with psycopg.connect(URL) as conn:
        return conn.execute(sql, params).fetchall()


def test_columns_have_the_required_types(store):
    cols = dict(query(
        "SELECT column_name, data_type FROM information_schema.columns WHERE table_name = 'synced_records'"
    ))
    assert cols["record_id"] == "bigint"
    assert cols["payload"] == "jsonb"
    assert cols["synced_at"] == "timestamp with time zone"


def test_creating_the_table_twice_is_harmless(store):
    PostgresStore(URL).counts()
    PostgresStore(URL).counts()


def test_insert_update_and_counts(store):
    assert store.upsert_records([rec("diagnosis", 1, a=1), rec("patient", 1)], NOW) == (2, 0)
    assert store.upsert_records([rec("diagnosis", 1, a=2)], NOW) == (0, 1)
    assert store.counts() == {"diagnosis": 1, "patient": 1}
    assert query("SELECT payload FROM synced_records WHERE record_type='diagnosis'")[0][0] == {"a": 2}


def test_unique_per_type_and_id_and_duplicate_in_one_batch(store):
    assert store.upsert_records([rec("diagnosis", 9, n=1), rec("diagnosis", 9, n=2)], NOW) == (1, 1)
    assert store.upsert_records([rec("visit", 9), rec("image", 9)], NOW) == (2, 0)
    assert query("SELECT COUNT(*) FROM synced_records")[0][0] == 3


def test_big_ids_and_jsonb_round_trip(store):
    payload = {"patient_pid": "ab" * 16, "offline_result": {"label": "No DR", "confidence": 0.93}, "tags": [1, 2, "x"], "unicode": "é漢"}
    ids = [2**52 - 1, 2**63 - 1, -(2**63)]
    store.upsert_records([rec("diagnosis", i, **payload) for i in ids], NOW)
    stored = {r[0]: r[1] for r in query("SELECT record_id, payload FROM synced_records")}
    assert sorted(stored) == sorted(ids)
    assert all(v == payload for v in stored.values())


def test_timestamp_is_stored_with_its_time_zone(store):
    store.upsert_records([rec()], NOW)
    assert query("SELECT synced_at FROM synced_records")[0][0] == NOW


def test_a_bad_record_rolls_back_the_whole_batch(store):
    with pytest.raises(StorageRejected):
        store.upsert_records([rec(rid=1), rec(rid=2), rec(rid=3, bad=float("nan"))], NOW)
    assert query("SELECT COUNT(*) FROM synced_records")[0][0] == 0


def test_text_postgres_cannot_store_is_rejected_not_an_outage(store):
    with pytest.raises(StorageRejected):
        store.upsert_records([rec(rid=1, text="a\u0000b")], NOW)
    assert query("SELECT COUNT(*) FROM synced_records")[0][0] == 0


def test_id_beyond_64_bits_is_rejected_by_the_database(store):
    with pytest.raises(StorageRejected):
        store.upsert_records([rec(rid=2**63)], NOW)


def test_concurrent_upserts_of_the_same_key_leave_one_row(store):
    errors = []

    def worker(n):
        try:
            for i in range(10):
                PostgresStore(URL).upsert_records([rec("diagnosis", 77, writer=n, i=i)], NOW)
        except Exception as exc:  # noqa: BLE001
            errors.append(type(exc).__name__)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert query("SELECT COUNT(*) FROM synced_records WHERE record_id = 77")[0][0] == 1


def test_through_the_web_layer(store, main_module, client, api_headers, monkeypatch):
    monkeypatch.setattr(main_module, "store", PostgresStore(URL))
    r = client.post("/sync", json=[rec("diagnosis", 5), rec("diagnosis", 6)], headers=api_headers)
    assert r.json() == {"inserted": 2, "updated": 0, "total_received": 2}
    assert client.post("/sync", json=[rec("diagnosis", 5, v=2)], headers=api_headers).json()["updated"] == 1
    assert client.get("/sync/status", headers=api_headers).json() == {"storage": "postgres", "diagnosis": 2}
