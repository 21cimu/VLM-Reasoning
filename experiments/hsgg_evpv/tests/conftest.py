"""Ensure experiments/hsgg_evpv is importable when running bare `pytest`."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
