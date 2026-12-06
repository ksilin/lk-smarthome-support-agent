"""Guard: a `.env` file on disk must not enable the paid conversation evals.

The evals skip when LIVEKIT_API_KEY, LIVEKIT_API_SECRET or LIVEKIT_URL is
absent. An earlier version loaded `.env` at import time, before the gate was
evaluated, so a `.env` on disk made the evals run with no exported
credentials. `tests/conftest.py` now disables that load during tests.
"""

import importlib
import os
from pathlib import Path

import dotenv


def test_conftest_disables_dotenv_loading():
    assert os.environ.get("SMARTHOME_SKIP_DOTENV") == "1"


def test_agent_config_does_not_load_dotenv_under_pytest(monkeypatch):
    calls = []
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: calls.append(a) or True)
    import agent.config

    importlib.reload(agent.config)
    assert calls == []


def test_backend_app_does_not_load_dotenv_under_pytest():
    import backend.app

    source = Path(backend.app.__file__).read_text()
    assert 'if not os.environ.get("SMARTHOME_SKIP_DOTENV"):\n    load_dotenv()' in source
