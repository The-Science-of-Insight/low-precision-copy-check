"""Runtime benchmark for served_copy_audit: median wall time of its main function on seeded synthetic inputs.

    python benchmarks/bench.py                 # small and large inputs, Markdown table
    python benchmarks/bench.py --json out.json

Inputs exercise the code paths; they are not realistic data. Statistical behaviour (coverage, false alarms,
power) comes from the case study simulation, which tests/ re-runs and checks against the published results.
"""
import argparse
import json
import pathlib
import platform
import statistics
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bench_case  # noqa: E402
import low_precision_copy_check  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    rows = []
    for size, n in bench_case.SIZES.items():
        call = bench_case.make(n, np.random.default_rng(0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            call()
            times = []
            for _ in range(a.repeat):
                t = time.perf_counter()
                call()
                times.append(time.perf_counter() - t)
        rows.append({"size": size, "n": n, "median_s": statistics.median(times)})
    env = {"served_copy_audit": getattr(low_precision_copy_check, "__version__", "0.1.0"), "numpy": np.__version__,
           "python": platform.python_version(), "machine": f"{platform.system()} {platform.machine()}"}
    print(f"served_copy_audit {env['served_copy_audit']}, numpy {env['numpy']}, Python {env['python']}, {env['machine']}\n")
    print("| Input | n | Median time |\n|---|---|---|")
    for r in rows:
        print(f"| {r['size']} | {r['n']} | {r['median_s'] * 1000:,.1f} ms |")
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps({"environment": env, "results": rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
