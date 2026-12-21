"""python -m served_copy_audit and the served-copy-audit command: run the tool's own command line."""
import pathlib
import runpy
import sys


def run():
    """Run served_copy_audit's command line exactly as `python served_copy_audit.py` would."""
    try:
        runpy.run_path(str(pathlib.Path(__file__).with_name("__init__.py")), run_name="__main__")
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    return 0


if __name__ == "__main__":
    sys.exit(run())
