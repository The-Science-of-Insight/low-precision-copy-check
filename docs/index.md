# low-precision-copy-check

[![CI](https://github.com/The-Science-of-Insight/low-precision-copy-check/actions/workflows/ci.yml/badge.svg)](https://github.com/The-Science-of-Insight/low-precision-copy-check/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/soi-low-precision-copy-check.svg)](https://pypi.org/project/soi-low-precision-copy-check/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/The-Science-of-Insight/low-precision-copy-check/blob/main/LICENSE)
![Status](https://img.shields.io/badge/status-prototype%2C%20simulation--tested-orange)

**In simulation, a snapshot audit flagged stalled low-precision weight copies.**

served_copy_audit is a Python prototype: from two snapshots of master weights it returns, per tensor and overall, how much of the update reaches a BF16, 8-bit or 4-bit copy under three rounding rules, with warnings, chiefly for a stalled copy. Use it as a screen, not a clearance, in low-precision RL post-training. Tested only in simulation.

In its case study, and in the docstring below, this tool is called `served_copy_audit`. Import it as `low_precision_copy_check`.

A product of [The Science of Insight](https://github.com/The-Science-of-Insight). It came out of a published
Small-model fine-tuning case study (2026-12-13): [overview](https://insight.agenticstandardmodel.ai/slm/2026-12-13/case/) · [paper](https://insight.agenticstandardmodel.ai/slm/2026-12-13/case/paper/) ·
[software](https://insight.agenticstandardmodel.ai/slm/2026-12-13/case/software/) · [knowledge graph](https://insight.agenticstandardmodel.ai/slm/2026-12-13/case/graph/).

## Install

```bash
pip install soi-low-precision-copy-check
```

numpy is the only dependency (pandas optional). Python 3.10 or newer.

## Use

```python
import low_precision_copy_check
```

```bash
low-precision-copy-check --help          # or: python -m low_precision_copy_check --help
```

| Function |
|---|
| `scales(w, fmt)` |
| `cell(w, fmt, s)` |
| `quantize(w, fmt, s, rule, u=None)` |
| `audit(theta0, theta1, fmt, rule="nearest", rng=None, s=None)` |
| `audit_tensors(before, after, fmt="bf16", rules=RULES, seed=0)` |
| `warnings(measures, ties=True, unmoved=True)` |

## Worked example

[docs/examples/walkthrough.ipynb](examples/walkthrough.ipynb) applies the tool to data outside its case study, step by step, with outputs.

## When to trust it

Every result from this tool is scoped to the case study's simulation. The docstring below, copied verbatim from the reviewed code, says when to trust it and when not to.

```text
served_copy_audit: does the low-precision copy your RL generator serves actually follow the master weights?

In RL post-training the trainer keeps full-precision master weights and, after each update, rounds them to a
coarser grid (BF16, FP8, 4-bit) for the generator that writes the rollouts. Under nearest rounding an update
smaller than half a grid cell is rounded straight back, so the served copy can stall while the master learns.
This tool takes two snapshots of the master weights (for example the checkpoints at step 0 and step 30) and
reports, per tensor and overall, what reaches the served copy under nearest rounding, stochastic rounding with
a fresh draw at every export, and stochastic rounding with one draw per weight kept for every export.

Measures (all from the master snapshots alone; no rollouts, no model code):
  delivered       <q1 - q0, t1 - t0> / |t1 - t0|^2 : share of the master's displacement that the served copy
                  made. 1 means the copy moved with the master, 0 that it did not move at all.
  changed         share of served weights that differ between the two copies.
  dead_zone       share of moved weights whose nearest copy did not change.
  ties            share of weights at load exactly halfway between two grid values (a tiny update flips them
                  by a whole cell under nearest rounding).
  predicted_once  expected share of weights that change under a kept draw, mean min(|move| / cell, 1).
  error           |dq - dt| / |dt| : how far the served displacement is from the master's, in either direction.
  beyond_max      share of weights in the second snapshot past the format's largest value (448 x scale for FP8,
                  6 x scale for 4 bits) at the first snapshot's scales; real formats saturate or rescale them, and
                  this audit does neither. Reported only: with max-abs block scales (4 bits, max-abs FP8) each
                  block's largest weight sits exactly on the maximum at load, so almost any update that grows it
                  crosses the maximum by a sliver, and nearest rounding still returns the maximum itself.
  past_top_cell   share of weights in the second snapshot more than half a top grid cell past the maximum
                  (past 7 x scale for 4 bits, 464 x scale for FP8), where nearest rounding would leave the format
                  if the grid went on; this audit then rounds to a value the format does not have, so a nonzero
                  share triggers a warning.

Stall, jump and past-the-maximum warnings are given per tensor as well as overall. The overall measures pool the
dot products over tensors, so each tensor weighs in proportion to its squared displacement |t1 - t0|^2, not its
size: a stalled tensor that moved little can be hidden in the overall figures, which is why the per-tensor
warnings matter.

When to trust it. In our simulation study (a linear softmax policy trained with a GRPO-style objective; see the
case study), the one reliable signal was a stalled copy: under nearest rounding, when masters start on the
serving grid (a BF16 checkpoint served in BF16, or a model released and served in 4 bits), an early-window
delivered fraction well below 1 went with lost learning, and the lower it was the more was lost (0.53, 0.28 and
0.14 went with shortfalls of about 1, 3 and 9 points in BF16; 0.0 went with 15 to 40 points in 4 bits). On
unrounded masters in our shallowest world (round 1, depth 1), unbiased copies (fresh or kept draws) delivered
about 1 on every grid, and the predicted changed share for a kept draw matched the measured share within 10%.
In deeper worlds, on each arm's own masters (round 4), their delivered fractions spread: 0.61 (fresh, depth 24)
to 2.98 (fresh, depth 48) on FP8 with power-of-two scales and 1.22 to 1.33 on 4 bits at depth 48, while BF16
stayed between 0.95 and 1.02; so do not read a stochastic copy's fraction as exact.

When not to trust it. (1) A delivered fraction near or above 1 is NOT evidence that learning is safe. On FP8
with power-of-two scales, where about 6% of BF16 weights sit on ties, nearest rounding delivered 1.9 to 9 times
the master's displacement, mostly through weights that started on ties and jumped a whole cell, and learning was
unharmed in some worlds and harmed in others; a kept draw lost 27 points in one deep FP8 setting with a
delivered fraction of 0.88. (2) The audit compares displacements, so it cannot see the static rounding error a
copy carries from load: a BF16 checkpoint served in FP8 already differs from its master before any update. In
our deep FP8 worlds the nearest copy agreed with the master's greedy action on only about half of held-out
contexts at step 0, and much of the lost accuracy was already there before training began. Evaluate the served
copy at load. (3) The error measure did not rank learning loss in our tests: unbiased rounding noise gave large
errors with little harm, so use it as a description, not a warning. (4) Fresh draws cost learning in our deep
FP8 worlds (30 to 31 points on average at depth 48, up to 35 points in one world) with delivered fractions from
0.61 to 2.98, so neither a fraction near 1 nor one
far from it told harm from safety there; this tool does not measure that cost. (5) Scales are fixed from the
first snapshot and values past the format's maximum are not saturated (the audit reports their share, and warns
only when a value lies more than half a top grid cell past the maximum, because with max-abs block scales the
block maxima sit exactly on it and almost every update crosses it by a sliver);
formats that recompute scales at every export, activation quantization and kernel differences between trainer
and generator are not modelled. (6) For the stochastic rules the measures are one random draw: with few weights
changing (small tensors, tiny moves) their delivered fraction is noisy. (7) Everything was tested only in
simulation. Evaluate the served copy itself on held-out tasks before trusting any threshold here.

Python:
    from served_copy_audit import audit_tensors
    rep = audit_tensors({"layer0.w": w_step0}, {"layer0.w": w_step30}, fmt="bf16")
    print(rep["overall"]["nearest"]["delivered"], rep["warnings"], rep["tensor_warnings"])

Command line, on two .npz files with the same tensor names (for example saved from a state dict):
    python served_copy_audit.py step0.npz step30.npz --format bf16 [--json]

Formats: bf16 (no scale); fp8_pow2 (E4M3, power-of-two scale per block of 32 along the flattened tensor, as in
MX formats); fp8_maxabs (E4M3, one scale per tensor, max magnitude over 448); fp4 (E2M1, scale per block of 16,
max magnitude over 6). Version 0.1.0, prototype.
```

## Tests

The tests re-run the case study's simulation and check every number matches the published results exactly
(same seed, same code hash), check the tool's functions agree with the investigation's, and check bad input is
refused. CI builds the wheel, installs it and tests the installed package on Python 3.10 to 3.13.

```bash
pip install -e ".[test]"
pytest                 # everything
pytest -m "not slow"   # skip the full simulation re-run
```

## Benchmarks

```bash
python benchmarks/bench.py
```

## Documentation

[https://the-science-of-insight.github.io/low-precision-copy-check/](https://the-science-of-insight.github.io/low-precision-copy-check/) (built from `docs/` with `mkdocs serve`).

## Releases

Tag `vX.Y.Z` matching the version in `pyproject.toml`; the release workflow tests the wheel and publishes it
to PyPI with trusted publishing.

## License

Apache 2.0. Copyright The Science of Insight.
