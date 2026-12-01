"""Make the scratch modules importable from the tests."""

import sys
from pathlib import Path

SCRATCH_DIR = Path(__file__).resolve().parent.parent
REPO_SRC = SCRATCH_DIR.parent / 'src'

sys.path.insert(0, str(SCRATCH_DIR))
try:
    import simpy  # noqa: F401
except ImportError:  # fall back to this repository's SimPy source
    sys.path.insert(0, str(REPO_SRC))
