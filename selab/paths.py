"""Where this project keeps its fetched inputs and its outputs."""

from __future__ import annotations

from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data"  # scripts/fetch_data.sh
OUT = PROJECT / "out"
