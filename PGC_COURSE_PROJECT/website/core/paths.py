"""Repository paths and the simulator import (Q4). Never import simulator/validate_dual.py (F1)."""
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]
ROOT = WEB.parent                                   # PGC_COURSE_PROJECT/
if str(ROOT / "simulator") not in sys.path:
    sys.path.insert(0, str(ROOT / "simulator"))

from gpusim import Job, simulate  # noqa: E402

__all__ = ["WEB", "ROOT", "Job", "simulate"]
