"""Shared test setup.

* The server module is imported with a random, throw-away API key and with no
  DATABASE_URL, so a test can never touch a real key or a real database.
* If the TensorFlow Lite runtime (ai_edge_litert) is not installed - it is not on the
  author's Windows machine - a tiny stand-in Interpreter is registered so that main.py can
  be imported. The sync tests do not use the model; the /predict test only checks that
  /predict is independent of the sync storage.
* DR_BACKEND_UNDER_TEST can point at another copy of the project (the regression tests
  were also run against the unchanged original main.py this way).
"""
import os
import secrets
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(os.environ.get("DR_BACKEND_UNDER_TEST", Path(__file__).resolve().parent.parent)).resolve()
sys.path.insert(0, str(ROOT))

os.environ.pop("DATABASE_URL", None)
TEST_API_KEY = secrets.token_hex(12)  # random per run; not the real server key
os.environ["DR_BACKEND_API_KEY"] = TEST_API_KEY

try:
    import ai_edge_litert.interpreter  # noqa: F401
except ImportError:
    _pkg = types.ModuleType("ai_edge_litert")
    _mod = types.ModuleType("ai_edge_litert.interpreter")

    class _StandInInterpreter:
        def __init__(self, model_path=None):
            pass

        def allocate_tensors(self):
            pass

        def get_input_details(self):
            return [{"index": 0}]

        def get_output_details(self):
            return [{"index": 1}]

        def set_tensor(self, index, value):
            pass

        def invoke(self):
            pass

        def get_tensor(self, index):
            return np.array([[0.1, 0.2, 0.3, 0.25, 0.15]], dtype=np.float32)

    _mod.Interpreter = _StandInInterpreter
    _pkg.interpreter = _mod
    sys.modules["ai_edge_litert"] = _pkg
    sys.modules["ai_edge_litert.interpreter"] = _mod


@pytest.fixture(scope="session")
def main_module():
    import main

    return main


@pytest.fixture
def api_headers():
    return {"x-api-key": TEST_API_KEY}


@pytest.fixture
def sqlite_db(main_module, tmp_path, monkeypatch):
    """A fresh SQLite sync database for one test; returns its path. Works with the original
    main.py (module-level DB_PATH) and with the storage layer (main.store)."""
    path = tmp_path / "sync_test.db"
    if hasattr(main_module, "store"):
        from sync_store import SqliteStore

        store = SqliteStore(path)
        store.init()
        monkeypatch.setattr(main_module, "store", store)
    else:
        monkeypatch.setattr(main_module, "DB_PATH", path)
        main_module.init_db()
    return path


@pytest.fixture
def client(main_module):
    from fastapi.testclient import TestClient

    return TestClient(main_module.app)
