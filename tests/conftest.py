"""Test-wide setup that must run before any project module is imported.

`agent/config.py` and `backend/app.py` call `load_dotenv()` at import time.
Without this file, a `.env` on disk fills `os.environ` with real LiveKit
credentials before the `skipif` gates in `tests/test_evals.py` and
`tests/test_adversarial_evals.py` are evaluated. The evals then run and make
paid model calls, although the shell has no credentials.

pytest imports this file before the test modules. It sets
`SMARTHOME_SKIP_DOTENV`, and both modules then skip `load_dotenv()`. The eval
gates therefore see only the variables that the shell exports.

To run the evals on purpose, export the credentials in the shell:

    set -a; . ./.env; set +a
    uv run pytest -m eval
"""

import os

os.environ["SMARTHOME_SKIP_DOTENV"] = "1"
