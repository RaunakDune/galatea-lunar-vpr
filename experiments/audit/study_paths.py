"""Repository inputs and optional external caches for the follow-up experiments."""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results" / "audit"
CACHE = Path(os.environ.get("GALATEA_AUDIT_CACHE", Path.home())).expanduser()
