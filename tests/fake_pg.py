"""An in-memory stand-in for the parts of psycopg 3 that PostgresStore uses.

It behaves like a small transactional database: changes made through a connection are
staged and applied on commit, discarded on rollback. It records every connection and
statement so tests can check the SQL and the transaction behaviour. It is NOT a Postgres
and proves nothing about real SQL execution (see test_postgres_integration.py for that).
"""
import json
import math


class FakeOperationalError(Exception):
    """Stands in for psycopg.OperationalError (cannot connect, connection dropped)."""


class FakeDataError(Exception):
    """Stands in for psycopg.DataError (the database refuses the value)."""


class FakeProgrammingError(Exception):
    pass


class FakeJsonb:
    def __init__(self, obj):
        self.obj = obj


def _contains_non_finite(obj):
    if isinstance(obj, float):
        return math.isnan(obj) or math.isinf(obj)
    if isinstance(obj, dict):
        return any(_contains_non_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_non_finite(v) for v in obj)
    return False


class FakeServer:
    def __init__(self):
        self.rows = {}  # (record_type, record_id) -> (payload object, synced_at)
        self.table_exists = False
        self.statements = []  # (sql, params) of every statement, across connections
        self.connects = []  # {"args": (...), "kwargs": {...}}
        self.connect_failures = []  # exceptions raised by the next connect() calls, in order
        self.statement_failure = None  # callable(sql, params) -> Exception or None
        self.commits = 0
        self.rollbacks = 0
        self.closes = 0
        self.open_connections = 0

    def driver(self):
        return FakeDriver(self)


class FakeDriver:
    DataError = FakeDataError
    Jsonb = FakeJsonb

    def __init__(self, server):
        self._server = server

    def connect(self, *args, **kwargs):
        server = self._server
        server.connects.append({"args": args, "kwargs": kwargs})
        if server.connect_failures:
            raise server.connect_failures.pop(0)
        return FakeConnection(server)


class FakeCursor:
    def __init__(self, rows):
        self._rows = list(rows)

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)


class FakeConnection:
    def __init__(self, server):
        self._server = server
        server.open_connections += 1
        self._rows = dict(server.rows)
        self._table = server.table_exists

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        server = self._server
        if exc_type is None:
            server.rows = self._rows
            server.table_exists = self._table
            server.commits += 1
        else:
            server.rollbacks += 1
        server.closes += 1
        server.open_connections -= 1
        return False  # never swallow

    def execute(self, sql, params=None):
        server = self._server
        server.statements.append((sql, params))
        if server.statement_failure is not None:
            failure = server.statement_failure(sql, params)
            if failure is not None:
                raise failure
        text = " ".join(sql.split())
        if text.startswith("SET LOCAL statement_timeout"):
            return FakeCursor([])
        if text.startswith("CREATE TABLE IF NOT EXISTS synced_records"):
            self._table = True
            return FakeCursor([])
        if not self._table:
            raise FakeProgrammingError('relation "synced_records" does not exist')
        if text.startswith("SELECT 1 FROM synced_records WHERE"):
            return FakeCursor([(1,)] if tuple(params) in self._rows else [])
        if text.startswith("INSERT INTO synced_records"):
            rtype, rid, payload, stamp = params
            if not (-(2**63) <= rid <= 2**63 - 1):
                raise FakeDataError("bigint out of range")
            obj = payload.obj
            if _contains_non_finite(obj):
                raise FakeDataError("invalid input syntax for type json")
            json.dumps(obj)  # must be serializable
            self._rows[(rtype, rid)] = (obj, stamp)
            return FakeCursor([])
        if text.startswith("SELECT record_type, COUNT(*) FROM synced_records GROUP BY record_type"):
            counts = {}
            for (rtype, _rid) in self._rows:
                counts[rtype] = counts.get(rtype, 0) + 1
            return FakeCursor(list(counts.items()))
        raise AssertionError("unexpected SQL: " + text)
