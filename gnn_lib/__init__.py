"""Helpers for gnn.py. The original repository's packages (atomization, generation, crawlers) live in method/."""
import sys
from pathlib import Path

_METHOD = str(Path(__file__).resolve().parent.parent / "method")
if _METHOD not in sys.path:
    sys.path.insert(0, _METHOD)
