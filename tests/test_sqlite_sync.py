"""Regression tests for the original SQLite behaviour of /sync and /sync/status.

They are written against the HTTP interface only, so the same file passes on the original
main.py (before the storage layer) and on the current one; tests that use the `new_only`
fixture cover additions and are skipped on the original.
"""
import json
import sqlite3

import pytest

ID52 = 2**52 - 1  # the phone sends random 52-bit integers


def rec(rtype="diagnosis", rid=1, **payload):
    return {"record_type": rtype, "record_id": rid, "payload": payload or {"k": "v"}}


def rows(path):
    conn = sqlite3.connect(path)
    try:
        return conn.execute(
            "SELECT record_type, record_id, payload, synced_at FROM synced_records ORDER BY id"
        ).fetchall()
    finally:
        conn.close()


@pytest.fixture
def new_only(main_module):
    if not hasattr(main_module, "store"):
        pytest.skip("covers behaviour added with the storage layer")


# ---- authentication -------------------------------------------------------------------
def test_sync_without_key_is_401(client, sqlite_db):
    r = client.post("/sync", json=[rec()])
    assert r.status_code == 401
    assert rows(sqlite_db) == []


def test_sync_with_wrong_key_is_401(client, sqlite_db):
    r = client.post("/sync", json=[rec()], headers={"x-api-key": "wrong"})
    assert r.status_code == 401
    assert r.json() == {"detail": "Invalid or missing API key"}
    assert rows(sqlite_db) == []


def test_status_without_key_is_401(client, sqlite_db):
    assert client.get("/sync/status").status_code == 401
    assert client.get("/sync/status", headers={"x-api-key": "wrong"}).status_code == 401


def test_server_without_configured_key_is_500(client, sqlite_db, main_module, monkeypatch):
    monkeypatch.setattr(main_module, "API_KEY", None)
    r = client.post("/sync", json=[rec()], headers={"x-api-key": "anything"})
    assert r.status_code == 500
    assert r.json() == {"detail": "Server has no API key configured"}


# ---- inserted / updated counts and upsert ----------------------------------------------
def test_new_records_are_inserted(client, sqlite_db, api_headers):
    batch = [rec("diagnosis", 1, a=1), rec("patient", 1, b=2)]
    r = client.post("/sync", json=batch, headers=api_headers)
    assert r.status_code == 200
    assert r.json() == {"inserted": 2, "updated": 0, "total_received": 2}
    stored = rows(sqlite_db)
    assert [(t, i) for t, i, _, _ in stored] == [("diagnosis", 1), ("patient", 1)]
    assert json.loads(stored[0][2]) == {"a": 1}


def test_same_key_is_updated_not_duplicated(client, sqlite_db, api_headers):
    client.post("/sync", json=[rec("diagnosis", 7, v="old")], headers=api_headers)
    first_stamp = rows(sqlite_db)[0][3]
    r = client.post("/sync", json=[rec("diagnosis", 7, v="new")], headers=api_headers)
    assert r.json() == {"inserted": 0, "updated": 1, "total_received": 1}
    stored = rows(sqlite_db)
    assert len(stored) == 1
    assert json.loads(stored[0][2]) == {"v": "new"}
    assert stored[0][3] >= first_stamp


def test_same_id_different_type_is_a_different_record(client, sqlite_db, api_headers):
    r = client.post("/sync", json=[rec("visit", 5), rec("image", 5)], headers=api_headers)
    assert r.json() == {"inserted": 2, "updated": 0, "total_received": 2}


def test_duplicate_inside_one_batch_inserts_then_updates(client, sqlite_db, api_headers):
    r = client.post("/sync", json=[rec("diagnosis", 9, n=1), rec("diagnosis", 9, n=2)], headers=api_headers)
    assert r.json() == {"inserted": 1, "updated": 1, "total_received": 2}
    stored = rows(sqlite_db)
    assert len(stored) == 1 and json.loads(stored[0][2]) == {"n": 2}


def test_mixed_batch_counts(client, sqlite_db, api_headers):
    client.post("/sync", json=[rec("diagnosis", 1)], headers=api_headers)
    r = client.post("/sync", json=[rec("diagnosis", 1), rec("diagnosis", 2)], headers=api_headers)
    assert r.json() == {"inserted": 1, "updated": 1, "total_received": 2}


def test_52_bit_ids_and_nested_payload_round_trip(client, sqlite_db, api_headers):
    payload = {"patient_pid": "ab" * 16, "offline_result": {"label": "No DR", "confidence": 0.93}, "tags": [1, 2, "x"]}
    r = client.post("/sync", json=[{"record_type": "diagnosis", "record_id": ID52, "payload": payload}], headers=api_headers)
    assert r.status_code == 200
    stored = rows(sqlite_db)
    assert stored[0][1] == ID52
    assert json.loads(stored[0][2]) == payload


def test_empty_batch_is_accepted(client, sqlite_db, api_headers):
    r = client.post("/sync", json=[], headers=api_headers)
    assert r.status_code == 200
    assert r.json() == {"inserted": 0, "updated": 0, "total_received": 0}


# ---- all-or-nothing validation (422) ---------------------------------------------------
def test_one_bad_record_rejects_the_whole_batch(client, sqlite_db, api_headers):
    batch = [rec("diagnosis", 1), {"record_type": "bogus", "record_id": 2, "payload": {}}, rec("patient", 3)]
    r = client.post("/sync", json=batch, headers=api_headers)
    assert r.status_code == 422
    assert r.json()["detail"] == [{
        "index": 1, "field": "record_type",
        "error": "must be one of ['patient', 'visit', 'image', 'diagnosis']", "received": "bogus",
    }]
    assert rows(sqlite_db) == []  # nothing from the good records was kept


def test_validation_messages_for_each_field(client, sqlite_db, api_headers):
    batch = [
        {"record_type": "visit", "record_id": "12", "payload": {}},
        {"record_type": "visit", "record_id": True, "payload": {}},
        {"record_type": "visit", "record_id": 1, "payload": "text"},
        {"record_type": "visit", "record_id": 1},
    ]
    r = client.post("/sync", json=batch, headers=api_headers)
    assert r.status_code == 422
    assert r.json()["detail"] == [
        {"index": 0, "field": "record_id", "error": "must be an integer"},
        {"index": 1, "field": "record_id", "error": "must be an integer"},
        {"index": 2, "field": "payload", "error": "must be a JSON object"},
        {"index": 3, "field": "payload", "error": "must be a JSON object"},
    ]
    assert rows(sqlite_db) == []


def test_list_element_that_is_not_an_object_is_422(client, sqlite_db, api_headers):
    # rejected by FastAPI's own list[dict] check, before the server's validation runs
    assert client.post("/sync", json=["not an object"], headers=api_headers).status_code == 422
    assert rows(sqlite_db) == []


def test_body_that_is_not_a_list_is_422(client, sqlite_db, api_headers):
    assert client.post("/sync", json={"record_type": "visit"}, headers=api_headers).status_code == 422


def test_validation_runs_after_the_key_check(client, sqlite_db):
    assert client.post("/sync", json=[{"record_type": "bogus"}]).status_code == 401


# ---- /sync/status ----------------------------------------------------------------------
def test_status_counts_by_type(client, sqlite_db, api_headers):
    client.post("/sync", json=[rec("diagnosis", 1), rec("diagnosis", 2), rec("patient", 1)], headers=api_headers)
    body = client.get("/sync/status", headers=api_headers).json()
    body.pop("storage", None)  # added later; checked in its own test
    assert body == {"diagnosis": 2, "patient": 1}


def test_status_on_an_empty_store(client, sqlite_db, api_headers):
    r = client.get("/sync/status", headers=api_headers)
    assert r.status_code == 200
    body = r.json()
    body.pop("storage", None)
    assert body == {}


# ---- other endpoints are untouched -----------------------------------------------------
def test_health_and_model_info(client, api_headers):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/model-info").status_code == 401
    assert client.get("/model-info", headers=api_headers).json() == {
        "model_file": "model/dr_5class_v1_qwk0.80.keras",
        "version": "v1-qwk0.80",
    }


# ---- behaviour added with the storage layer ---------------------------------------------
def test_status_names_the_storage_and_nothing_else(client, sqlite_db, api_headers, new_only):
    client.post("/sync", json=[rec("visit", 1)], headers=api_headers)
    assert client.get("/sync/status", headers=api_headers).json() == {"storage": "sqlite", "visit": 1}


@pytest.mark.parametrize("bad", [2**63, -(2**63) - 1, 10**30])
def test_id_outside_signed_64_bit_is_422(client, sqlite_db, api_headers, new_only, bad):
    r = client.post("/sync", json=[rec("visit", bad)], headers=api_headers)
    assert r.status_code == 422
    assert r.json()["detail"] == [{"index": 0, "field": "record_id", "error": "must fit in a signed 64-bit integer"}]


def test_largest_and_smallest_64_bit_ids_are_accepted(client, sqlite_db, api_headers, new_only):
    r = client.post("/sync", json=[rec("visit", 2**63 - 1), rec("visit", -(2**63))], headers=api_headers)
    assert r.json() == {"inserted": 2, "updated": 0, "total_received": 2}
