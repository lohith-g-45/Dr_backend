# Persistent storage for /sync

Until now the records received by `POST /sync` went into a SQLite file (`sync_data.db`) next to `main.py`. On Render's free tier that
disk is **ephemeral**: it is wiped on every restart, redeploy and idle shutdown, so received records disappeared. This change lets the
server keep them in a **Postgres** database instead. Nothing changes unless you set one environment variable.

| | Without `DATABASE_URL` (default) | With `DATABASE_URL` |
|---|---|---|
| Where `/sync` records go | `sync_data.db` (exactly as before) | Postgres table `synced_records` |
| Survives restart / redeploy | No (on Render free) | Yes |
| `GET /sync/status` | `{"storage": "sqlite", ...counts}` | `{"storage": "postgres", ...counts}` |

`/predict`, `/health` and `/model-info` do not use the database at all and are unaffected either way.

## 1. Create the free Neon database
1. Sign up at <https://neon.tech> (a GitHub or Google login is fine).
2. **Create project**: any name (for example `dr-sync`); pick the region **closest to your Render service**; the default Postgres version is fine.
   The default database name is fine. (If you ever run the integration tests, use a *different*, throw-away database whose name contains `test`.)
3. Open the project's **Connect** dialog and copy the **connection string**. It looks like `postgresql://<user>:<password>@<host>/<db>?sslmode=require`.
   Either the *pooled* connection (host contains `-pooler`) or the direct one works; the server opens a short connection per request and sends
   no connection-level options, which is what Neon's pooler needs.
4. Treat that string as a **password**: do not paste it into a chat, a file in this repository, a commit, an issue or a log.

## 2. Give it to Render
Render dashboard -> your web service -> **Environment** tab -> **Add Environment Variable**:
* Key: `DATABASE_URL`
* Value: the connection string from step 1
Save. Render redeploys; the new build also installs `psycopg[binary]` (it is in `requirements.txt`). The server creates the table by itself on first use
(`CREATE TABLE IF NOT EXISTS`); you do not run any SQL. To go back to SQLite, delete the variable.

## 3. Check that it works
Call `/sync/status` with the server key (take it from your password manager; do not type it into a shared place):

```
curl -s -H "x-api-key: $DR_BACKEND_API_KEY" https://<your-service>.onrender.com/sync/status
```
Expected: `{"storage":"postgres", ...}` (plus a count per record type once something has been synced). If it says `"sqlite"` the variable is not set on that
service; if it answers `503` the database cannot be reached (see section 6). The first call after a quiet period can take several seconds while Neon wakes up.
Then, in the phone app, turn on *Share de-identified results*, press **Sync now**, and watch the count rise; restart the Render service and confirm the count is unchanged.

## 4. What is stored
One table, `synced_records`:

| Column | Type | Meaning |
|---|---|---|
| `id` | `BIGSERIAL` primary key | row number |
| `record_type` | `TEXT` | `patient`, `visit`, `image` or `diagnosis` (the app sends only `diagnosis`) |
| `record_id` | `BIGINT` | the app's random 52-bit number; unique together with `record_type` |
| `payload` | `JSONB` | the record |
| `synced_at` | `TIMESTAMPTZ` | when the server last wrote it (UTC) |

The phone app sends **de-identified records only**: a random patient code (not derived from the person), an age band, sex, month of visit, which eye,
and the two screening results. **No name, phone number, photograph, notes or exact date.** Note that the *server* does not check this - it stores whatever valid
JSON it is sent for the four record types - so the guarantee is the app's (`docs/sync_notes.md` in the app repository). A repeated send of the same
`(record_type, record_id)` replaces the row (an upsert), so retries never create duplicates.

## 5. Free-tier limits, backups
Limits change; check Neon's current pricing page. As last known: about 0.5 GB of storage per project, compute that **suspends after a few idle minutes** and
restarts on the next connection (a few seconds), a monthly compute-hour allowance, and only a short built-in history for point-in-time restore. A record is a few
hundred bytes, so storage is not the practical limit. Because the free database can be paused, limited or removed by the provider, **keep your own copy**:

* From your PC with the PostgreSQL client tools installed: `pg_dump "<connection string>" --format=custom --file=drsync.dump` (put the string in an environment
  variable rather than typing it into the shell history), or in `psql`: `\copy synced_records TO 'drsync.csv' CSV HEADER`.
* Do it on a schedule that matches how much data you can afford to lose (for example weekly during a study).
* Keep the dump somewhere private: the data is de-identified but is still study data.
* Neon's own restore-to-a-point-in-time (project settings) is a second line of defence, not a backup you control.

## 6. What happens when the database is down
* The server **starts normally**: it never connects at start-up, so an unreachable database cannot stop it booting.
* `/predict`, `/health` and `/model-info` keep working.
* `POST /sync` and `GET /sync/status` try to connect with a **15-second** timeout (Neon may be waking from idle), wait one second and try **once more**.
  If that also fails they answer **503** `{"detail": "Sync storage is temporarily unavailable. Please try again later."}` with `Retry-After: 60`. The worst case is
  about 31 seconds, inside the phone app's 100-second request limit.
* Nothing from a failed request is kept (one transaction per request - all or nothing) and the phone keeps its records in its own queue and retries later with its
  back-off (30 s, doubling, up to 6 h; after 10 failed attempts a record is marked failed until the user presses **Sync now**).
* If `DATABASE_URL` is set but wrong, the server does **not** fall back to SQLite: that would quietly put records on the disk that is wiped. You get 503 until it is fixed.
* The URL, its password and the driver's own error text are never put in a response, a log line or an exception message. Logs show only the error class name,
  for example `sync storage error OperationalError (attempt 1)`, and one line at start-up: `sync_storage=postgres` (or `sqlite`).

## 7. Memory
Importing the Postgres driver adds about **5.5 MB** of resident memory (4 MB private) measured on Windows with nothing else changed; the driver is imported only when
`DATABASE_URL` is set and a request needs it. Connections are short-lived (no pool), so no idle connection memory is held. Render's free tier has 512 MB and the server
previously peaked near 300 MB, so the expected peak is about 306 MB - **not measured on Render**.

## 8. Decisions taken without asking
| Question | Choice | Why |
|---|---|---|
| Database selection | Postgres only if `DATABASE_URL` is non-blank; otherwise SQLite exactly as before | The default must not change |
| Invalid or unreachable `DATABASE_URL` | 503 on `/sync`, never a silent fall back to SQLite | A fallback would hide data loss |
| When to connect | Lazily, at the first `/sync` or `/sync/status`; the table is created then | An unreachable database must not block start-up; Neon may be asleep |
| Insert vs update counting | `SELECT` the key, then `INSERT ... ON CONFLICT DO UPDATE` | Counts stay exact (also for duplicates inside a batch); the `xmax` trick is undocumented |
| Transaction | one connection, one transaction per request; commit at the end, rollback on any error | all-or-nothing, like the SQLite path |
| Timeouts | connect 15 s (never below 10), one retry after 1 s; `SET LOCAL statement_timeout = 20 s` | Neon wake-up; `SET LOCAL` works behind Neon's pooler (startup options do not) |
| What is retried | everything except "the database refuses this data" | a dropped connection or a race on first table creation both heal on retry; the upsert is idempotent |
| Data the database refuses (e.g. NUL character, NaN, id beyond 64 bits) | 422 with a fixed message | it is the caller's data, not an outage; retrying cannot help |
| Ids beyond signed 64 bits | now a 422 validation error **for both stores** | on SQLite this used to be a 500 (integer overflow); Postgres `BIGINT` would reject it too |
| `/sync/status` shape | the counts as before, plus a `"storage"` key | existing readers of the counts keep working |
| Driver | `psycopg[binary]==3.3.6`, no pool | pinned; a pool would hold idle connections and memory |
| Existing SQLite data | not migrated | it lives on the ephemeral disk and is gone after a restart anyway |
| Test-only dependencies | `requirements-dev.txt` (`pytest`, `httpx`), not installed on the server | |

## 9. Tests
`python -m pytest` from the project folder (install `requirements-dev.txt` first).
* `tests/test_sqlite_sync.py` - the existing SQLite behaviour (401, 422, counts, upsert, status). **The same file was also run against an untouched copy of the original
  `main.py` from the `main` branch** and passes there (19 tests; 5 tests of the new behaviour are skipped there).
* `tests/test_postgres_store.py` - the Postgres SQL, one transaction per request, rollback, retry, error mapping and the HTTP behaviour, against an in-memory fake driver
  (`tests/fake_pg.py`). `/predict` and `/health` are shown to work while the database is down.
* `tests/test_no_secret_leak.py` - a marker string inside a fake `DATABASE_URL` (also echoed by fake and by real driver errors) never appears in a response, a log line,
  an exception message or its traceback, nor in the output of a fresh server process started with an unreachable database. The test was proven able to fail by
  temporarily logging the driver message.
* `tests/test_postgres_integration.py` - runs against a **real** Postgres when `TEST_DATABASE_URL` is set; it refuses to run unless the database name contains `test`,
  because it empties the table.
* The model runtime (`ai_edge_litert`) is not installable on the author's Windows machine, so the tests register a stand-in `Interpreter`; the real model is therefore not run
  by these tests.

## 10. NOT verified
**Verified**
* The existing SQLite behaviour: 19 regression tests pass on both the original `main.py` and the new code; 24 pass on the new code.
* The Postgres SQL, transaction, retry, error mapping and HTTP behaviour against a fake driver; the URL-leak tests, including real `psycopg` error messages and a fresh server
  process with an unreachable database.
* **A real PostgreSQL 16.2** (a throw-away local server from the `pgserver` pip package, on Windows, deleted afterwards): the 11 tests in `tests/test_postgres_integration.py`
  all pass - column types (`bigint`, `jsonb`, `timestamptz`), upsert and counts, ids up to the signed 64-bit limits, whole-batch rollback on NaN, rejection of NUL characters
  and ids beyond 64 bits, four concurrent writers on one key, and the HTTP layer.
* `git diff` shows `/predict`, the preprocessing, the model loading and the model file unchanged (see the final report of this work).

**NOT verified**
* **Neon itself.** Never connected to a Neon database: its pooled endpoint, TLS settings, real cold-start time and the free-tier numbers above (taken from memory - check the pricing page).
* **Render.** Not deployed. Not checked: that `psycopg[binary]` installs in Render's build, that `DATABASE_URL` set in the Environment tab is picked up, and the real memory peak
  (the +5.5 MB is a Windows measurement of the import only).
* **The retry against a really sleeping database.** The "wake-up then succeed on the second try" path is simulated; the 31-second worst case is computed from the constants, not measured.
* **The first-use table creation racing between two simultaneous first requests.** It is covered by the retry in theory; tested only for concurrent upserts after the table exists.
* **The real model and `/predict` in these tests.** `ai_edge_litert` is not installed on this machine, so a stand-in model runtime was used; `/predict` is shown unchanged by the diff, not by running the real model.
* **The phone app against this server.** Its handling of a 503 was read from the app's code, not run.
* **Python versions.** Tested on the local Python 3.11.9; Render uses the version in `.python-version`.
