"""Compatibility imports for scripts launched from outside the project root."""
import sys
from pathlib import Path

root = str(Path(__file__).resolve().parents[1])
if root not in sys.path:
    sys.path.insert(0, root)

from src.eval.ranking_metrics import *  # noqa: E402,F401,F403
