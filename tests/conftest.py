"""Shared pytest setup for the chess thesis test suite.

The project currently keeps importable modules directly inside ``src`` rather
than packaging them as an installable Python package. Adding ``src`` to
``sys.path`` here lets tests import modules in the same way the training
scripts do when launched with ``python src/train_supervised.py``.

If the repository is packaged later, this file can be simplified or removed.
"""

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

# Insert at the front so tests always exercise this checkout's source files,
# not an unrelated module with the same name installed elsewhere.
sys.path.insert(0, str(SRC_DIR))
