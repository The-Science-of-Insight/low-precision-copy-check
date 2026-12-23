"""served_copy_audit: does the low-precision copy your RL generator serves actually follow the master weights?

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
"""
import json
import sys

import numpy as np

__version__ = "0.1.0"
FMT = {"bf16": dict(m=7, emin=-126, maxv=None, block=None, scale="none"),
       "fp8_pow2": dict(m=3, emin=-6, maxv=448.0, block=32, scale="pow2"),
       "fp8_maxabs": dict(m=3, emin=-6, maxv=448.0, block=None, scale="maxabs"),
       "fp4": dict(m=1, emin=0, maxv=6.0, block=16, scale="maxabs_block")}
RULES = ("nearest", "fresh", "once")
STALL_BELOW = 0.5      # early-window delivered fraction under nearest rounding that we flag as a stalled copy
JUMP_ABOVE = 1.5       # delivered fraction above which nearest rounding moves by whole-cell jumps
TIE_SHARE = 0.01       # share of weights on ties at load above which we warn


def _check_format(fmt):
    if fmt not in FMT:
        raise ValueError(f"unknown format {fmt!r}; use one of {sorted(FMT)}")


def scales(w, fmt):
    """Per-weight scale for a grid, computed from the weights at load (the first snapshot)."""
    _check_format(fmt)
    f = FMT[fmt]
    flat = np.asarray(w, dtype=np.float64).ravel()
    if f["scale"] == "none":
        return np.ones_like(flat)
    if f["scale"] == "maxabs":
        return np.full_like(flat, np.abs(flat).max() / f["maxv"])
    b = f["block"]
    if flat.size % b:
        raise ValueError(f"{fmt} needs a tensor size divisible by its block of {b}; got {flat.size}")
    a = np.abs(flat.reshape(-1, b)).max(1)
    a = np.where(a > 0, a, 1.0)
    s = 2.0 ** np.ceil(np.log2(a / f["maxv"])) if f["scale"] == "pow2" else a / f["maxv"]
    return np.repeat(s, b)


def _half_top_cell(fmt):
    """Half the width of the grid cell just below the format's maximum, in scaled units (1 for 4 bits, 16 for
    FP8 E4M3). Past maximum + this, nearest rounding would leave the format if its grid went on."""
    f = FMT[fmt]
    return 0.5 * 2.0 ** (np.floor(np.log2(f["maxv"])) - f["m"])


def cell(w, fmt, s):
    """Lower grid neighbour and cell width (in scaled units), phase in [0, 1) and cell index."""
    f = FMT[fmt]
    y = np.asarray(w, dtype=np.float64).ravel() / s
    e = np.maximum(np.floor(np.log2(np.maximum(np.abs(y), 1e-300))), f["emin"])
    step = 2.0 ** (e - f["m"])
    k = np.floor(y / step)
    return k * step, step, y / step - k, k


def quantize(w, fmt, s, rule, u=None):
    """Round to the grid. rule 'nearest' (ties to even) or 'stochastic' (upper neighbour when u < phase)."""
    lo, step, frac, k = cell(w, fmt, s)
    if rule == "nearest":
        up = (frac > 0.5) | ((frac == 0.5) & (k % 2 == 1))
    elif rule == "stochastic":
        up = u < frac
    else:
        raise ValueError(f"unknown rounding {rule!r}")
    return ((lo + up * step) * s).reshape(np.shape(w))


def _copies(t0, t1, fmt, s, rule, rng):
    if rule == "nearest":
        return quantize(t0, fmt, s, "nearest"), quantize(t1, fmt, s, "nearest")
    if rule == "fresh":
        return (quantize(t0, fmt, s, "stochastic", rng.random(t0.size)),
                quantize(t1, fmt, s, "stochastic", rng.random(t0.size)))
    if rule == "once":
        u = rng.random(t0.size)
        return quantize(t0, fmt, s, "stochastic", u), quantize(t1, fmt, s, "stochastic", u)
    raise ValueError(f"unknown rule {rule!r}; use one of {RULES}")


def _validate(t0, t1, name="tensor"):
    t0 = np.asarray(t0, dtype=np.float64)
    t1 = np.asarray(t1, dtype=np.float64)
    if t0.shape != t1.shape:
        raise ValueError(f"{name}: snapshots have shapes {t0.shape} and {t1.shape}")
    if t0.size == 0:
        raise ValueError(f"{name}: empty tensor")
    if not (np.isfinite(t0).all() and np.isfinite(t1).all()):
        raise ValueError(f"{name}: snapshots contain NaN or infinite values")
    return t0, t1


def _parts(t0, t1, fmt, rule, rng, s):
    q0, q1 = _copies(t0, t1, fmt, s, rule, rng)
    dt, dq = (t1 - t0).ravel(), (q1 - q0).ravel()
    n0, n1 = quantize(t0, fmt, s, "nearest").ravel(), quantize(t1, fmt, s, "nearest").ravel()
    moved = dt != 0
    _, step, frac0, _ = cell(t0, fmt, s)
    maxv = FMT[fmt]["maxv"]
    y1 = np.abs(t1.ravel()) / s
    over = int(np.sum(y1 > maxv)) if maxv is not None else 0
    far = int(np.sum(y1 > maxv + _half_top_cell(fmt))) if maxv is not None else 0
    return {"dq_dt": float(dq @ dt), "dt_dt": float(dt @ dt), "res2": float((dq - dt) @ (dq - dt)),
            "changed": int(np.sum(dq != 0)), "n": int(dt.size), "moved": int(moved.sum()),
            "stuck": int(np.sum(n0[moved] == n1[moved])),
            "pred": float(np.sum(np.minimum(np.abs(dt) / (step * s), 1.0))), "ties": int(np.sum(frac0 == 0.5)),
            "over": over, "far": far}


def _summary(p):
    if p["dt_dt"] == 0:
        return {"delivered": None, "changed": p["changed"] / p["n"], "dead_zone": None,
                "predicted_once": 0.0, "ties": p["ties"] / p["n"], "error": None, "beyond_max": p["over"] / p["n"],
                "past_top_cell": p["far"] / p["n"]}
    return {"delivered": p["dq_dt"] / p["dt_dt"], "changed": p["changed"] / p["n"],
            "dead_zone": p["stuck"] / p["moved"] if p["moved"] else 1.0,
            "predicted_once": p["pred"] / p["n"], "ties": p["ties"] / p["n"],
            "error": float(np.sqrt(p["res2"] / p["dt_dt"])), "beyond_max": p["over"] / p["n"],
            "past_top_cell": p["far"] / p["n"]}


def audit(theta0, theta1, fmt, rule="nearest", rng=None, s=None):
    """Audit one tensor under one rule. Returns delivered, changed, dead_zone, predicted_once, ties, error,
    beyond_max, past_top_cell.
    rng: a numpy Generator for the stochastic rules (default seed 0); s: scales (default: from theta0)."""
    _check_format(fmt)
    t0, t1 = _validate(theta0, theta1)
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; use one of {RULES}")
    rng = np.random.default_rng(0) if rng is None else rng
    s = scales(t0, fmt) if s is None else s
    p = _parts(t0, t1, fmt, rule, rng, s)
    out = _summary(p)
    if p["dt_dt"] > 0:  # single tensor: the same arithmetic as the case study
        out["error"] = float(np.sqrt(p["res2"]) / np.sqrt(p["dt_dt"]))
    return out


def audit_tensors(before, after, fmt="bf16", rules=RULES, seed=0):
    """Audit a model: before and after map tensor names to arrays (the same names in both). Scales are
    computed per tensor from `before`. Returns {"tensors": {name: {rule: measures}}, "overall": {rule:
    measures}, "warnings": [...], "tensor_warnings": {name: [...]}}. Overall pools the dot products over
    tensors, so each tensor weighs in proportion to its squared displacement, not its size, and a stalled tensor
    that moved little can vanish from the overall figures; stall, jump and past-the-maximum warnings are therefore
    also computed per tensor, listed under tensor_warnings and repeated, prefixed with the tensor's name, in
    warnings."""
    _check_format(fmt)
    if not isinstance(before, dict) or not isinstance(after, dict):
        raise TypeError("before and after must map tensor names to arrays")
    if set(before) != set(after):
        raise ValueError(f"tensor names differ: {sorted(set(before) ^ set(after))}")
    if not before:
        raise ValueError("no tensors to audit")
    rng = np.random.default_rng(seed)
    per, tot = {}, {r: None for r in rules}
    for name in sorted(before):
        t0, t1 = _validate(before[name], after[name], name)
        s = scales(t0, fmt)
        per[name] = {}
        for r in rules:
            p = _parts(t0, t1, fmt, r, rng, s)
            per[name][r] = _summary(p)
            tot[r] = p if tot[r] is None else {k: tot[r][k] + p[k] for k in p}
    overall = {r: _summary(tot[r]) for r in rules}
    warn = warnings(overall)
    per_warn = {}
    for name in sorted(per):
        w = warnings(per[name], ties=False, unmoved=False)
        if w:
            per_warn[name] = w
            warn += [f"tensor {name!r}: {x}" for x in w]
    return {"format": fmt, "tensors": per, "overall": overall, "warnings": warn, "tensor_warnings": per_warn}


def warnings(measures, ties=True, unmoved=True):
    """Plain-language warnings from one set of measures, overall or for one tensor (thresholds from the
    simulation study only). ties: include the ties-at-load note; unmoved: report a master that did not move."""
    out = []
    nr = measures.get("nearest")
    if nr is None:
        return out
    if nr.get("past_top_cell", 0) > 0:
        out.append(f"{nr['past_top_cell']:.2%} of weights in the second snapshot lie more than half a grid cell "
                   "past the format's maximum at the first snapshot's scales (" + f"{nr['beyond_max']:.2%}"
                   " past it at all); a real format would saturate or rescale them, which this audit does not "
                   "model, so its measures are approximate there.")
    if nr["delivered"] is None:
        return out + (["the master did not move between the two snapshots; nothing to audit"] if unmoved else [])
    if nr["delivered"] < STALL_BELOW:
        out.append(f"stalled copy: under nearest rounding the served copy made only {nr['delivered']:.0%} of the "
                   "master's displacement; in our simulation this went with lost learning. Consider stochastic "
                   "rounding with one kept draw per weight, and evaluate the served copy, not the master.")
    if nr["delivered"] > JUMP_ABOVE:
        out.append(f"whole-cell jumps: under nearest rounding the copy moved {nr['delivered']:.1f} times the "
                   "master's displacement; this is not a sign that learning is safe.")
    if ties and nr["ties"] > TIE_SHARE:
        out.append(f"{nr['ties']:.1%} of weights sit exactly on rounding ties at load; tiny updates flip them by "
                   "a whole cell under nearest rounding.")
    return out


def _load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="Audit whether a low-precision served copy follows the master weights.")
    p.add_argument("before", help=".npz of master tensors at the start of the window")
    p.add_argument("after", help=".npz of the same tensors at the end of the window")
    p.add_argument("--format", default="bf16", choices=sorted(FMT))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    rep = audit_tensors(_load(a.before), _load(a.after), a.format, seed=a.seed)
    if a.json:
        print(json.dumps(rep, indent=1))
        return rep
    print(f"served_copy_audit {__version__}, format {a.format}")
    for r in RULES:
        o = rep["overall"][r]
        fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
        print(f"  {r:8s} delivered {fmt(o['delivered'])}  changed {o['changed']:.3f}  error {fmt(o['error'])}")
    nr = rep["overall"]["nearest"]
    print(f"  dead zone (nearest) {nr['dead_zone']}, ties at load {nr['ties']:.3f}, past maximum "
          f"{nr['beyond_max']:.4f} (more than half a cell past: {nr['past_top_cell']:.4f})")
    for w in rep["warnings"]:
        print("  WARNING:", w)
    print("  (the audit compares displacements; it cannot see the rounding error the copy carries from load)")
    return rep


if __name__ == "__main__":
    main(sys.argv[1:])
