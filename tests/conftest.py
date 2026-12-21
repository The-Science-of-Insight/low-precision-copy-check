"""Test helpers. The case study's simulation (investigate.py) and saved results (results.json) sit in this
folder; the tool itself is imported from the installed package, so the tests also check the packaging."""
import importlib.util
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
SLOW_FILES = {"test_served_copy_audit.py"}


def load_study():
    """Load the case study's investigate.py by file path."""
    if "study_investigate" not in sys.modules:
        spec = importlib.util.spec_from_file_location("study_investigate", HERE / "investigate.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["study_investigate"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["study_investigate"]


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: re-runs the full case study simulation (minutes)")


def pytest_collection_modifyitems(config, items):
    for item in items:
        if pathlib.Path(str(item.fspath)).name in SLOW_FILES:
            item.add_marker(pytest.mark.slow)
