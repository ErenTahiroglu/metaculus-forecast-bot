"""One submission switch for every entry point (scheduled, manual dispatch, local service).

Fail closed: submissions happen only when ALL of these hold:
1. SUBMISSIONS_ENABLED is exactly "true" (repo variable / service config).
2. No stop file exists (STOP_FILE, default .bot_state/STOP). A running local
   worker sees it on its next check, with no restart.
3. BOT_PAUSED is not "true".

Checked at start-up (main.py decides publish_to_metaculus) and again
immediately before each irreversible API call in the gateway. A request
already sent when the switch flips cannot be recalled; it is recorded as
uncertain and reconciled.
"""
from __future__ import annotations

import os
from pathlib import Path


def stop_file() -> Path:
    return Path(os.getenv("STOP_FILE") or ".bot_state/STOP")


def submissions_allowed() -> bool:
    if (os.getenv("SUBMISSIONS_ENABLED") or "").strip().lower() != "true":
        return False
    if (os.getenv("BOT_PAUSED") or "").strip().lower() == "true":
        return False
    return not stop_file().exists()
