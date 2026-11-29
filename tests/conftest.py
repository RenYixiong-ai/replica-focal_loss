"""Test configuration: make the ``src`` layout importable without installation."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Keep Matplotlib's cache inside the repository / a writable temporary path.
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
