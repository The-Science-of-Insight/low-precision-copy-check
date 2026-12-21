"""Active synthesis: our own investigation, bounded at four rounds.

SLM Fine-Tuning, issue 25 (2026-12-13), theme rollout-trainer-mismatch: rounding the generator's
low-precision weight copy during RL post-training. Our own simulations, not peer reviewed, not evidence
for the theme's grade.

Opening question: from snapshots of the trainer's master weights alone, can a team measure how much of the
learned update reaches its low-precision served copy under each rounding rule, and does that measure warn
of the learning that nearest rounding loses in a simulated RL task, across BF16, FP8 and 4-bit grids? We set
no expected answer. Each round's question was chosen after reading the previous round's result.

Simulated world: a linear softmax policy over K=8 actions on d=1024 dimensional contexts. Contexts carry a
low-dimensional task part (rank 2) plus noise; the rewarded action is the argmax of a teacher that equals
the starting weights plus a rank-2 correction, so RL must move every weight a little in one shared
direction. Training is a GRPO-style clipped policy gradient (8 samples per context, group-mean advantage,
clip 0.2) with Adam. The served copy is the master rounded to a grid with scales fixed at load; rollouts
come from the served copy (or the copy one export behind) and the loss is computed on the served copy
(or, in one round, on the master), with gradients passed straight through to the master.

Grids: bf16 (7 mantissa bits); fp8_pow2 (E4M3, power-of-two scale per block of 32, as in MX formats);
fp8_maxabs (E4M3, one scale per tensor, max magnitude over 448); fp4 (E2M1, scale per block of 16, max
magnitude over 6). Masters start on the BF16 grid (a released BF16 checkpoint), except in the fp4 world,
where they start on the 4-bit grid (a model released in 4 bits).

Added after independent review 1 (no change to any earlier number): each run also records its served copy's
held-out accuracy and greedy-action agreement with the master at step 0, before any update. Rounds 2 to 4
report the step-0 accuracy gap (the static rounding error at load, which the displacement audit cannot see),
the step-0 agreement and the final-step gap next to the average shortfall; round 3 reports the share of the
nearest copy's changed weights that sat on a rounding tie at load; round 1 reports how many unrounded masters
went past the format's maximum at the load-time scales by step 300 (the grids here do not saturate).

Run everything:   python investigate.py
Run one round:    python investigate.py R2
Faster, rougher:  python investigate.py --scale 0.25      (numpy only; also runs in the browser)
"""
import hashlib, json, os, sys, time
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # tiny matrices: one thread per process is faster; numbers are unchanged
import numpy as np

SEED, SCALE = 20261213, 1.0
D, K, RANK, GAMMA = 1024, 8, 2, 3.0
LR, STEPS, BATCH, GROUP, CLIP = 5e-5, 300, 32, 8, 0.2
N_EVAL, EVAL_EVERY = 2000, 10
GRIDS = ("bf16", "fp8_pow2", "fp8_maxabs", "fp4")
FMT = {"bf16": dict(m=7, emin=-126, maxv=None, block=None, scale="none"),
       "fp8_pow2": dict(m=3, emin=-6, maxv=448.0, block=32, scale="pow2"),
       "fp8_maxabs": dict(m=3, emin=-6, maxv=448.0, block=None, scale="maxabs"),
       "fp4": dict(m=1, emin=0, maxv=6.0, block=16, scale="maxabs_block")}


def reps(n):
    return max(2, int(round(n * SCALE)))


def stream(rid, *extra):
    return np.random.default_rng([SEED, int(rid[1:]), *extra])


# ---------- grids and rounding (the tool implements the same functions) ----------
def scales(w, fmt):
    """Per-weight scale for a grid, fixed from the weights at load."""
    f = FMT[fmt]
    flat = w.ravel()
    if f["scale"] == "none":
        return np.ones_like(flat)
    if f["scale"] == "maxabs":
        return np.full_like(flat, np.abs(flat).max() / f["maxv"])
    b = f["block"]
    a = np.abs(flat.reshape(-1, b)).max(1)
    a = np.where(a > 0, a, 1.0)
    s = 2.0 ** np.ceil(np.log2(a / f["maxv"])) if f["scale"] == "pow2" else a / f["maxv"]
    return np.repeat(s, b)


def cell(w, fmt, s):
    """Lower grid neighbour, cell width (both in scaled units), phase in [0, 1) and cell index."""
    f = FMT[fmt]
    y = w.ravel() / s
    e = np.maximum(np.floor(np.log2(np.maximum(np.abs(y), 1e-300))), f["emin"])
    step = 2.0 ** (e - f["m"])
    k = np.floor(y / step)
    return k * step, step, y / step - k, k


def quantize(w, fmt, s, rule, u=None):
    """rule 'nearest' (ties to even) or 'stochastic' (upper neighbour when u < phase; u fresh or kept)."""
    lo, step, frac, k = cell(w, fmt, s)
    if rule == "nearest":
        up = (frac > 0.5) | ((frac == 0.5) & (k % 2 == 1))
    else:
        up = u < frac
    return ((lo + up * step) * s).reshape(w.shape)


def audit(theta0, theta1, fmt, rule, rng, s=None, u=None):
    """Compare the served copies of two master snapshots. delivered = <q1-q0, t1-t0> / |t1-t0|^2 (1: the whole
    master displacement reached the copy, 0: none); changed = share of served weights that differ;
    dead_zone = share of moved weights whose nearest copy did not change; predicted_once = mean min(|move| /
    cell, 1), the expected changed share under a kept threshold."""
    s = scales(theta0, fmt) if s is None else s
    if rule == "once":
        u = rng.random(theta0.size) if u is None else u
        q0, q1 = quantize(theta0, fmt, s, "stochastic", u), quantize(theta1, fmt, s, "stochastic", u)
    elif rule == "fresh":
        q0 = quantize(theta0, fmt, s, "stochastic", rng.random(theta0.size))
        q1 = quantize(theta1, fmt, s, "stochastic", rng.random(theta0.size))
    else:
        q0, q1 = quantize(theta0, fmt, s, "nearest"), quantize(theta1, fmt, s, "nearest")
    dt, dq = (theta1 - theta0).ravel(), (q1 - q0).ravel()
    n0, n1 = quantize(theta0, fmt, s, "nearest").ravel(), quantize(theta1, fmt, s, "nearest").ravel()
    moved = dt != 0
    _, step, frac0, _ = cell(theta0, fmt, s)
    return {"delivered": float(dq @ dt / (dt @ dt)), "changed": float(np.mean(dq != 0)),
            "dead_zone": float(np.mean(n0[moved] == n1[moved])) if moved.any() else 1.0,
            "predicted_once": float(np.mean(np.minimum(np.abs(dt) / (step * s), 1.0))),
            "ties": float(np.mean(frac0 == 0.5))}


def served_error(theta0, theta1, fmt, rule, rng, s):
    """Two-sided fidelity of the served copy over a window: e = |dq - dt| / |dt| (0: the copy moved exactly as
    the master; about 1: it did not move; above 1: it moved by rounding noise or whole-cell jumps), with the
    delivered fraction for comparison."""
    if rule == "nearest":
        q0, q1 = quantize(theta0, fmt, s, "nearest"), quantize(theta1, fmt, s, "nearest")
    else:
        u0 = rng.random(theta0.size)
        u1 = u0 if rule == "once" else rng.random(theta0.size)
        q0, q1 = quantize(theta0, fmt, s, "stochastic", u0), quantize(theta1, fmt, s, "stochastic", u1)
    dt, dq = (theta1 - theta0).ravel(), (q1 - q0).ravel()
    return float(np.linalg.norm(dq - dt) / np.linalg.norm(dt)), float(dq @ dt / (dt @ dt))


def tie_share_of_changed(theta0, theta1, fmt, s):
    """Added after independent review 1: of the weights whose nearest copy changed between two snapshots, the
    share that sat exactly on a rounding tie in the first snapshot (None if no weight changed)."""
    n0, n1 = quantize(theta0, fmt, s, "nearest").ravel(), quantize(theta1, fmt, s, "nearest").ravel()
    ch = n0 != n1
    _, _, frac0, _ = cell(theta0, fmt, s)
    return float(np.mean(frac0[ch] == 0.5)) if ch.any() else None


def load_stats(d, prefix, ref, arm):
    """Added after independent review 1: step-0 accuracy gap (unrounded minus served copy, both before any
    update), greedy-action agreement of the served copy with the master at step 0, and the final-step gap."""
    gap0 = np.array([r["acc0"] for r in ref]) - np.array([r["acc0"] for r in arm])
    agree = np.array([r["agree0"] for r in arm])
    fin = np.array([r["final"] for r in ref]) - np.array([r["final"] for r in arm])
    d["load_gap" + prefix] = float(gap0.mean())
    d["load_gap%s_min" % prefix] = float(gap0.min())
    d["load_gap%s_max" % prefix] = float(gap0.max())
    d["agree0" + prefix] = float(agree.mean())
    d["agree0%s_min" % prefix] = float(agree.min())
    d["agree0%s_max" % prefix] = float(agree.max())
    d["final_short" + prefix] = float(fin.mean())


def spearman(a, b):
    """Spearman correlation with midranks for ties."""
    def rank(x):
        x = np.asarray(x, float)
        order = np.argsort(x, kind="mergesort")
        r = np.empty(len(x))
        r[order] = np.arange(len(x))
        for v in np.unique(x):
            m = x == v
            r[m] = r[m].mean()
        return r
    ra, rb = rank(a), rank(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float(ra @ rb / np.sqrt((ra @ ra) * (rb @ rb)))


# ---------- the simulated RL world ----------
def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def world(rng, release, mag=1):
    """mag > 1 makes the weights mag times larger outside the task directions while the contexts' noise
    shrinks by the same factor, so the policy is the same but each weight's needed move is mag times
    smaller relative to the weight (and to its grid cell)."""
    W0 = rng.normal(0, 1, (D, K)) * 3 / np.sqrt(2 * D)
    U = np.linalg.qr(rng.normal(size=(D, RANK)))[0]
    V = rng.normal(size=(K, RANK))
    if mag != 1:
        inside = U @ (U.T @ W0)
        W0 = inside + mag * (W0 - inside)
    teacher = W0 + GAMMA * np.sqrt(RANK / D) * U @ V.T
    if release != "fp32":
        W0 = quantize(W0, release, scales(W0, release), "nearest")

    def contexts(n):
        task = np.sqrt(D / RANK) * rng.normal(size=(n, RANK)) @ U.T
        return task + rng.normal(size=(n, D)) / mag
    return W0, teacher, contexts


def train(rng, grid, rule="nearest", loss_on="served", lag=0, steps=STEPS, snaps=(), mag=1):
    """One RL run. grid 'fp32' is the unrounded reference. rule: nearest, fresh or once. Returns held-out
    greedy accuracy of the served copy every EVAL_EVERY steps and at the end, the master's final accuracy,
    and master snapshots at the requested steps."""
    release = "fp4" if grid == "fp4" or grid == "fp32_fp4" else "bf16"
    g = "fp32" if grid.startswith("fp32") else grid
    W0, teacher, contexts = world(rng, release, mag)
    Xe = contexts(N_EVAL)
    ye = (Xe @ teacher).argmax(1)
    th = W0.copy()
    s = scales(W0, g) if g != "fp32" else None
    u_kept = rng.random(W0.size)

    def serve(w):
        if g == "fp32":
            return w.copy()
        if rule == "nearest":
            return quantize(w, g, s, "nearest")
        return quantize(w, g, s, "stochastic", u_kept if rule == "once" else rng.random(w.size))
    m = np.zeros_like(th)
    v = np.zeros_like(th)
    served = [serve(th)]
    acc, saved, clipped = [], {0: th.copy()} if 0 in snaps else {}, []
    # load-time (static) rounding error, added after independent review 1: greedy-action agreement of the
    # served copy with the master on the held-out contexts before any update (no random draws are used)
    agree0 = float(np.mean((Xe @ served[0]).argmax(1) == (Xe @ th).argmax(1)))
    for t in range(steps):
        q, qs = served[-1], served[max(0, len(served) - 1 - lag)]
        if t % EVAL_EVERY == 0:
            acc.append(float(np.mean((Xe @ q).argmax(1) == ye)))
        X = contexts(BATCH)
        ys = (X @ teacher).argmax(1)
        ps = softmax(X @ qs)
        a = (rng.random((BATCH, GROUP))[:, :, None] > ps.cumsum(1)[:, None, :]).sum(-1).clip(0, K - 1)
        R = (a == ys[:, None]).astype(float)
        A = R - R.mean(1, keepdims=True)
        pt = softmax(X @ (q if loss_on == "served" else th))
        ratio = np.take_along_axis(pt, a, 1) / np.take_along_axis(ps, a, 1)
        keep = ~(((A > 0) & (ratio > 1 + CLIP)) | ((A < 0) & (ratio < 1 - CLIP)))
        clipped.append(float(np.mean(~keep)))
        oh = np.zeros((BATCH, GROUP, K))
        np.put_along_axis(oh, a[:, :, None], 1, 2)
        grad = X.T @ ((A * ratio * keep)[:, :, None] * (oh - pt[:, None, :])).sum(1) / (BATCH * GROUP)
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad * grad
        th = th + LR * (m / (1 - 0.9 ** (t + 1))) / (np.sqrt(v / (1 - 0.999 ** (t + 1))) + 1e-12)
        served = (served + [serve(th)])[-(lag + 2):]
        if t + 1 in snaps:
            saved[t + 1] = th.copy()
    acc.append(float(np.mean((Xe @ served[-1]).argmax(1) == ye)))
    return {"acc": np.array(acc), "avg": float(np.mean(acc[1:])), "final": acc[-1], "acc0": acc[0], "agree0": agree0,
            "master": float(np.mean((Xe @ th).argmax(1) == ye)), "snaps": saved, "W0": W0,
            "clipped": float(np.mean(clipped))}


# ---------- running many seeded runs (in parallel where the platform allows; results do not depend on it) ----------
def _job(job):
    key, grid, kw = job
    return train(stream(*key), grid, **kw)


def run_all(jobs):
    """jobs: list of (stream key, grid, keyword arguments). Identical jobs run once. Each run draws only from
    its own seeded stream, so serial and parallel execution give the same numbers."""
    uniq = {}
    for j in jobs:
        uniq.setdefault(repr(j), j)
    keys = list(uniq)
    try:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(min(4, mp.cpu_count())) as pool:
            outs = pool.map(_job, [uniq[k] for k in keys])
    except Exception:  # no processes in the browser
        outs = [_job(uniq[k]) for k in keys]
    done = dict(zip(keys, outs))
    return [done[repr(j)] for j in jobs]


# ---------- rounds ----------
def R1():
    """Audit master snapshots of unrounded runs on four grids under three rules."""
    n = reps(8)
    # the same world for each grid, except the fp4 world's 4-bit release
    jobs = [(("R1", w), "fp32_fp4" if g == "fp4" else "fp32", {"snaps": (50, 150, 300)}) for w in range(n) for g in GRIDS]
    runs = iter(run_all(jobs))
    out = {g: {r: {} for r in ("nearest", "fresh", "once")} for g in GRIDS}
    pred_err = {g: [] for g in GRIDS}
    beyond = {g: [] for g in GRIDS}
    for w in range(n):
        for g in GRIDS:
            res = next(runs)
            th0 = res["W0"]
            for step in (50, 150, 300):
                for rule in ("nearest", "fresh", "once"):
                    a = audit(th0, res["snaps"][step], g, rule, stream("R1", w, step, len(rule), len(g)))
                    for k, v in a.items():
                        out[g][rule].setdefault(f"{k}_{step}", []).append(v)
                    if rule == "once" and step == 300:
                        pred_err[g].append(abs(a["predicted_once"] - a["changed"]) / max(a["changed"], 1e-12))
            if FMT[g]["maxv"] is not None:  # added after independent review 1: masters past the format maximum
                y = np.abs(res["snaps"][300].ravel()) / scales(th0, g)
                beyond[g].append((float(np.mean(y > FMT[g]["maxv"])), float(y.max() / FMT[g]["maxv"])))
    res = {g: {r: {k: float(np.mean(v)) for k, v in d.items()} for r, d in out[g].items()} for g in GRIDS}
    for g in GRIDS:
        res[g]["once"]["pred_rel_err_max"] = float(max(pred_err[g]))
        for rule in ("fresh", "once"):
            vals = out[g][rule]["delivered_300"]
            res[g][rule]["delivered_300_min"] = float(min(vals))
            res[g][rule]["delivered_300_max"] = float(max(vals))
    res["beyond_max"] = {g: {"share_300": float(np.mean([x[0] for x in beyond[g]])),
                             "ratio_300_max": float(max(x[1] for x in beyond[g]))} for g in GRIDS if beyond[g]}
    res["worlds"] = n
    return res


def R2():
    """Learning on each grid, two depths: shortfall of each rounding rule against the unrounded run, and the
    nearest run's own audit over early and late 30-step windows."""
    n = reps(4)
    jobs = []
    for depth, mag in (("shallow", 1), ("deep", 6)):
        for g in GRIDS:
            for w in range(n):
                jobs.append((("R2", w, mag), "fp32_fp4" if g == "fp4" else "fp32", {"mag": mag}))
                for rule in ("nearest", "fresh", "once"):
                    jobs.append((("R2", w, mag), g, {"rule": rule, "mag": mag,
                                                     "snaps": (0, 30, 270, 300) if rule == "nearest" else ()}))
    runs = iter(run_all(jobs))
    res = {}
    for depth, mag in (("shallow", 1), ("deep", 6)):
        res[depth] = {}
        for g in GRIDS:
            rows = {k: [] for k in ("ref", "nearest", "fresh", "once", "master_nearest")}
            aud = {"early": [], "late": [], "changed_early": [], "changed_late": []}
            ref_runs, near_runs = [], []
            for w in range(n):
                ref_runs.append(next(runs))
                rows["ref"].append(ref_runs[-1]["avg"])
                for rule in ("nearest", "fresh", "once"):
                    r = next(runs)
                    rows[rule].append(r["avg"])
                    if rule == "nearest":
                        near_runs.append(r)
                        rows["master_nearest"].append(r["master"])
                        for win, (a, b) in (("early", (0, 30)), ("late", (270, 300))):
                            x = audit(r["snaps"][a], r["snaps"][b], g, "nearest", None, s=scales(r["W0"], g))
                            aud[win].append(x["delivered"])
                            aud["changed_" + win].append(x["changed"])
            d = {"ref": float(np.mean(rows["ref"]))}
            for rule in ("nearest", "fresh", "once"):
                gap = np.array(rows["ref"]) - np.array(rows[rule])
                d[rule] = float(np.mean(rows[rule]))
                d["short_" + rule] = float(gap.mean())
                d["short_%s_min" % rule] = float(gap.min())
                d["short_%s_max" % rule] = float(gap.max())
            d.update({"delivered_" + k: float(np.mean(v)) for k, v in aud.items() if not k.startswith("changed")})
            d.update({k: float(np.mean(v)) for k, v in aud.items() if k.startswith("changed")})
            d["master_nearest"] = float(np.mean(rows["master_nearest"]))
            load_stats(d, "_nearest", ref_runs, near_runs)
            res[depth][g] = d
    res["worlds"] = n
    return res


def compare(rid, mags, grids, n, rules=("nearest", "fresh", "once"), extra=None):
    """Average held-out accuracy of each arm against the unrounded run in the same world (paired), per grid
    and depth, with the nearest run's early (steps 0 to 30) audit. extra: more arms as {name: train kwargs}."""
    extra = extra or {}
    arms = [(r, {"rule": r}) for r in rules] + list(extra.items())
    jobs = []
    for mag in mags:
        for g in grids:
            for w in range(n):
                jobs.append(((rid, w, mag), "fp32_fp4" if g == "fp4" else "fp32", {"mag": mag}))
                for name, kw in arms:
                    kw = dict(kw, mag=mag)
                    if name == "nearest":
                        kw["snaps"] = (0, 30)
                    jobs.append(((rid, w, mag), g, kw))
    runs = iter(run_all(jobs))
    res = {}
    for mag in mags:
        res["mag%d" % mag] = {}
        for g in grids:
            rows = {name: [] for name, _ in arms}
            ref, early, changed, clipped = [], [], [], {name: [] for name, _ in arms}
            ref_runs, arm_runs, ties = [], {name: [] for name, _ in arms}, []
            for w in range(n):
                ref_runs.append(next(runs))
                ref.append(ref_runs[-1]["avg"])
                for name, _ in arms:
                    r = next(runs)
                    arm_runs[name].append(r)
                    rows[name].append(r["avg"])
                    clipped[name].append(r["clipped"])
                    if name == "nearest":
                        x = audit(r["snaps"][0], r["snaps"][30], g, "nearest", None, s=scales(r["W0"], g))
                        early.append(x["delivered"])
                        changed.append(x["changed"])
                        ties.append((x["ties"], tie_share_of_changed(r["snaps"][0], r["snaps"][30], g,
                                                                     scales(r["W0"], g))))
            d = {"ref": float(np.mean(ref))}
            for name, _ in arms:
                gap = np.array(ref) - np.array(rows[name])
                d[name] = float(np.mean(rows[name]))
                d["short_" + name] = float(gap.mean())
                d["short_%s_min" % name] = float(gap.min())
                d["short_%s_max" % name] = float(gap.max())
                d["clipped_" + name] = float(np.mean(clipped[name]))
                load_stats(d, "_" + name, ref_runs, arm_runs[name])
            if early:
                d["delivered_early"] = float(np.mean(early))
                d["changed_early"] = float(np.mean(changed))
                d["ties_at_load"] = float(np.mean([t[0] for t in ties]))
                tc = [t[1] for t in ties if t[1] is not None]
                if tc:
                    d["ties_among_changed_early"] = float(np.mean(tc))
            res["mag%d" % mag][g] = d
    res["worlds"] = n
    return res


def R3():
    """Deeper worlds: masters on their own BF16 grid against FP8 with power-of-two scales."""
    return compare("R3", (12, 24, 48), ("bf16", "fp8_pow2"), reps(4))


def R4():
    """A two-sided audit measure on new worlds: does the served copy's displacement error rank shortfall?"""
    n, mags, grids, rules = reps(3), (1, 6, 24, 48), ("bf16", "fp8_pow2", "fp4"), ("nearest", "fresh", "once")
    jobs = []
    for mag in mags:
        for g in grids:
            for w in range(n):
                jobs.append((("R4", w, mag), "fp32_fp4" if g == "fp4" else "fp32", {"mag": mag}))
                for rule in rules:
                    jobs.append((("R4", w, mag), g, {"rule": rule, "mag": mag, "snaps": (0, 30)}))
    runs = iter(run_all(jobs))
    cells, res = [], {}
    for mag in mags:
        for g in grids:
            ref, sh, er, dl = [], {r: [] for r in rules}, {r: [] for r in rules}, {r: [] for r in rules}
            ref_runs, arm_runs = [], {r: [] for r in rules}
            for w in range(n):
                ref_runs.append(next(runs))
                ref.append(ref_runs[-1]["avg"])
                for rule in rules:
                    r = next(runs)
                    arm_runs[rule].append(r)
                    sh[rule].append(ref[-1] - r["avg"])
                    e, dv = served_error(r["snaps"][0], r["snaps"][30], g, rule, stream("R4", w, mag, len(g), len(rule)),
                                         scales(r["W0"], g))
                    er[rule].append(e)
                    dl[rule].append(dv)
            for rule in rules:
                c = {"short": float(np.mean(sh[rule])), "error": float(np.mean(er[rule])),
                     "delivered": float(np.mean(dl[rule]))}
                load_stats(c, "", ref_runs, arm_runs[rule])
                res.setdefault(g, {}).setdefault("mag%d" % mag, {})[rule] = c
                cells.append((g, c))
    allc = [c for _, c in cells]
    res["rho_error_all"] = spearman([c["error"] for c in allc], [c["short"] for c in allc])
    res["rho_delivered_all"] = spearman([abs(1 - c["delivered"]) for c in allc], [c["short"] for c in allc])
    for g in grids:
        gc = [c for gg, c in cells if gg == g]
        res[g]["rho_error"] = spearman([c["error"] for c in gc], [c["short"] for c in gc])
        res[g]["rho_delivered"] = spearman([abs(1 - c["delivered"]) for c in gc], [c["short"] for c in gc])
    low = [c for c in allc if c["error"] <= 0.5]
    harmed = [c for c in allc if c["short"] > 0.05]
    res["cells"] = len(allc)
    res["low_error_cells"] = len(low)
    res["low_error_max_short"] = float(max(c["short"] for c in low)) if low else 0.0
    res["harmed_cells"] = len(harmed)
    res["harmed_min_error"] = float(min(c["error"] for c in harmed)) if harmed else 0.0
    res["harmed_error_ge_1"] = sum(c["error"] >= 1 for c in harmed)
    res["harmed_fp8_cells"] = sum(c["short"] > 0.05 and g == "fp8_pow2" for g, c in cells)  # added after independent review 1
    mid = [c for c in allc if 0.5 < c["error"] < 1]
    res["mid_error_cells"] = len(mid)
    res["mid_error_max_short"] = float(max(c["short"] for c in mid)) if mid else 0.0
    res["worlds"] = n
    return res


ROUNDS = {"R1": R1, "R2": R2, "R3": R3, "R4": R4}


def main(argv):
    global SCALE
    args = list(argv)
    if "--scale" in args:
        i = args.index("--scale")
        SCALE = float(args[i + 1])
        del args[i:i + 2]
    which = args or list(ROUNDS)
    out = {}
    for r in which:
        t = time.time()
        out[r] = ROUNDS[r]()
        out[r]["seconds"] = round(time.time() - t, 1)
    code = open(__file__, "rb").read()
    return {"seed": SEED, "scale": SCALE, "code_sha256": hashlib.sha256(code).hexdigest(), "results": out}


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1:]), indent=1))
