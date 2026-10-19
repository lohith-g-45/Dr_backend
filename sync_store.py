"""Storage for the /sync endpoints.

Two implementations with the same small interface:

* SqliteStore   - the original behaviour (a local sync_data.db file). The default.
* PostgresStore - used only when the DATABASE_URL environment variable is set, so the
                  records survive a restart or redeploy of a host with an ephemeral disk.

Interface (both):  name, upsert_records(records, now) -> (inserted, updated), counts() -> {type: n}
Errors the web layer understands:
    StorageUnavailable  the store cannot be reached or failed          -> HTTP 503
    StorageRejected     the database refused the data itself           -> HTTP 422

Security rule for this module: the database URL (it contains a password) and the text of
driver errors (they can echo parts of the URL) must never reach a response, a log line or
an exception message. Only the exception CLASS NAME is ever logged, and the exceptions
raised from here carry no message and no cause.
"""
import json
import logging
import sqlite3
import time
from datetime import datetime
from typing import Callable, Optional

# Same logger main.py uses, so these lines reach the host's logs.
_log = logging.getLogger("uvicorn.error")

# Neon's free tier suspends the database when idle; the first connection afterwards can
# take several seconds. Never lower this below 10.
CONNECT_TIMEOUT_SECONDS = 15
# One more try after a short pause before giving up with a 503.
RETRY_PAUSE_SECONDS = 1.0
# Applied per transaction with SET LOCAL (works behind Neon's pooled endpoint, which
# rejects connection-level options).
STATEMENT_TIMEOUT_MS = 20_000


class StorageUnavailable(Exception):
    """The store cannot be reached or failed. Deliberately carries no details."""

    def __init__(self):
        super().__init__("sync storage unavailable")


class StorageRejected(Exception):
    """The database refused the data itself (for example text it cannot store)."""

    def __init__(self):
        super().__init__("sync storage rejected the data")


# ---------------------------------------------------------------------------------------
# SQLite (unchanged behaviour)
# ---------------------------------------------------------------------------------------
class SqliteStore:
    name = "sqlite"

    def __init__(self, path):
        self._path = path

    def init(self) -> None:
        conn = sqlite3.connect(self._path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS synced_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_type TEXT NOT NULL,
                record_id INTEGER NOT NULL,
                payload TEXT NOT NULL,
                synced_at TEXT NOT NULL,
                UNIQUE(record_type, record_id)
            )
        """)
        conn.commit()
        conn.close()

    def upsert_records(self, records: list, now: datetime):
        conn = sqlite3.connect(self._path)
        try:
            inserted, updated = 0, 0
            stamp = now.isoformat()
            for rec in records:
                rtype = rec["record_type"]
                rid = rec["record_id"]
                payload = json.dumps(rec["payload"])
                existing = conn.execute(
                    "SELECT id FROM synced_records WHERE record_type=? AND record_id=?",
                    (rtype, rid),
                ).fetchone()
                if existing:
                    conn.execute(
                        "UPDATE synced_records SET payload=?, synced_at=? WHERE record_type=? AND record_id=?",
                        (payload, stamp, rtype, rid),
                    )
                    updated += 1
                else:
                    conn.execute(
                        "INSERT INTO synced_records (record_type, record_id, payload, synced_at) VALUES (?, ?, ?, ?)",
                        (rtype, rid, payload, stamp),
                    )
                    inserted += 1
            conn.commit()
            return inserted, updated
        finally:
            conn.close()

    def counts(self) -> dict:
        conn = sqlite3.connect(self._path)
        try:
            rows = conn.execute(
                "SELECT record_type, COUNT(*) FROM synced_records GROUP BY record_type"
            ).fetchall()
        finally:
            conn.close()
        return {r[0]: r[1] for r in rows}


# ---------------------------------------------------------------------------------------
# PostgreSQL
# ---------------------------------------------------------------------------------------
CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS synced_records (
    id BIGSERIAL PRIMARY KEY,
    record_type TEXT NOT NULL,
    record_id BIGINT NOT NULL,
    payload JSONB NOT NULL,
    synced_at TIMESTAMPTZ NOT NULL,
    UNIQUE (record_type, record_id)
)
"""
SET_TIMEOUT_SQL = "SET LOCAL statement_timeout = %d" % STATEMENT_TIMEOUT_MS
EXISTS_SQL = "SELECT 1 FROM synced_records WHERE record_type = %s AND record_id = %s"
UPSERT_SQL = (
    "INSERT INTO synced_records (record_type, record_id, payload, synced_at) "
    "VALUES (%s, %s, %s, %s) "
    "ON CONFLICT (record_type, record_id) "
    "DO UPDATE SET payload = EXCLUDED.payload, synced_at = EXCLUDED.synced_at"
)
COUNTS_SQL = "SELECT record_type, COUNT(*) FROM synced_records GROUP BY record_type"


class _PsycopgDriver:
    """What PostgresStore needs from psycopg 3, in one object (so tests can swap in a fake)."""

    def __init__(self):
        import psycopg
        from psycopg.types.json import Jsonb

        self.connect = psycopg.connect
        self.Jsonb = Jsonb
        self.DataError = psycopg.DataError


class PostgresStore:
    name = "postgres"

    def __init__(self, url: str, driver=None, sleep: Callable[[float], None] = time.sleep):
        self._url = url
        self._driver = driver
        self._sleep = sleep
        self._table_ready = False

    def __repr__(self) -> str:  # never show the URL
        return "PostgresStore()"

    __str__ = __repr__

    # -- public interface ---------------------------------------------------------------
    def upsert_records(self, records: list, now: datetime):
        def work(conn, driver):
            inserted, updated = 0, 0
            for rec in records:
                rtype = rec["record_type"]
                rid = rec["record_id"]
                exists = conn.execute(EXISTS_SQL, (rtype, rid)).fetchone() is not None
                conn.execute(UPSERT_SQL, (rtype, rid, driver.Jsonb(rec["payload"]), now))
                if exists:
                    updated += 1
                else:
                    inserted += 1
            return inserted, updated

        return self._run(work)

    def counts(self) -> dict:
        def work(conn, driver):
            rows = conn.execute(COUNTS_SQL).fetchall()
            return {r[0]: int(r[1]) for r in rows}

        return self._run(work)

    # -- internals ----------------------------------------------------------------------
    def _once(self, work):
        """One attempt: a short-lived connection and exactly one transaction. The
        connection context manager commits when the block ends normally, rolls back when
        it raises, and closes the connection either way."""
        if self._driver is None:
            self._driver = _PsycopgDriver()
        driver = self._driver
        with driver.connect(self._url, connect_timeout=CONNECT_TIMEOUT_SECONDS) as conn:
            conn.execute(SET_TIMEOUT_SQL)
            if not self._table_ready:
                conn.execute(CREATE_TABLE_SQL)
            result = work(conn, driver)
        self._table_ready = True  # only after the commit succeeded
        return result

    def _run(self, work):
        rejected = False
        for attempt in (1, 2):
            try:
                return self._once(work)
            except Exception as exc:  # noqa: BLE001 - classified below, details never kept
                driver = self._driver
                rejected = driver is not None and isinstance(exc, driver.DataError)
                # Class name only: driver messages can echo the connection string.
                _log.warning("sync storage error %s (attempt %d)", type(exc).__name__, attempt)
            if rejected:
                break
            if attempt == 1:
                self._sleep(RETRY_PAUSE_SECONDS)
        # Raised outside the except block on purpose: no chained exception text.
        if rejected:
            raise StorageRejected()
        raise StorageUnavailable()


def create_store(database_url: Optional[str], sqlite_path) -> "SqliteStore | PostgresStore":
    """DATABASE_URL set (and not blank) -> Postgres, which connects only when first used so
    an unreachable database can never stop the server from starting. Otherwise SQLite."""
    url = (database_url or "").strip()
    if url:
        return PostgresStore(url)
    store = SqliteStore(sqlite_path)
    store.init()
    return store
