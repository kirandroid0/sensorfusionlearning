"""Repository locations, so every script works from any working directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE07_DATA = ROOT / "data" / "generated" / "stage07"
RESULTS = ROOT / "results"
