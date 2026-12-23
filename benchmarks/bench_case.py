"""Benchmark case for served_copy_audit: make(n, rng) returns a zero-argument call to time."""
import numpy as np

import low_precision_copy_check as tool

SIZES = {"small": 256, "large": 4096}


def make(n, rng):
    before = {f"w{i}": rng.normal(0, 0.02, (n, 64)).astype(np.float32) for i in range(4)}
    after = {k: v + rng.normal(0, 1e-4, v.shape).astype(np.float32) for k, v in before.items()}
    return lambda: tool.audit_tensors(before, after)
