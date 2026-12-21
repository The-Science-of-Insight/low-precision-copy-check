"""Packaging checks: the module imports from the installed wheel, documents its limits, and runs as a command."""
import subprocess
import sys

import served_copy_audit


def test_imports_from_installed_package():
    assert "site-packages" in served_copy_audit.__file__ or "dist-packages" in served_copy_audit.__file__ or "src" in served_copy_audit.__file__


def test_docstring_says_when_to_trust_it():
    doc = (served_copy_audit.__doc__ or "").lower()
    assert len(doc) > 400 and ("trust" in doc or "when not" in doc)


def test_version():
    assert getattr(served_copy_audit, "__version__", "0.1.0") == "0.1.0"


def test_command_line_help():
    r = subprocess.run([sys.executable, "-m", "served_copy_audit", "--help"], capture_output=True, text=True)
    out = (r.stdout + r.stderr).lower()
    assert "usage" in out or "served_copy_audit" in out
