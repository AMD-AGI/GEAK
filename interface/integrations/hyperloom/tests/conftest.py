"""These tests need Hyperloom importable; without it nothing here is collected."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "interface"))


def _there(name):
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


if not (_there("hyperloom.specialist") or _there("hyperloom_multibranch")):
    collect_ignore_glob = ["test_*.py"]
