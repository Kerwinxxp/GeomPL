"""Puts common/ and every block folder on sys.path, so a script in one block can import from another.

Every script starts with
    sys.path.insert(0, str(HERE.parent / "common"))
    import repo_paths
Module names are unique across the block folders, so the order below does not matter.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ["common", "1_extract_cues", "2_protect", "3_mpl", "4_utility", "4_utility/downstream_tasks", "5_composition"]


def setup():
    """(Re)place the folders at the front of sys.path.  Called again after a virtual environment is mounted."""
    wanted = [str(ROOT / f) for f in FOLDERS]
    sys.path[:] = wanted + [p for p in sys.path if p not in wanted]


setup()
