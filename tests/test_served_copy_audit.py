"""Tests for served_copy_audit.py.

The reproduction tests rerun rounds 1, 3 and 4 of the case study with the tool's own grid, rounding and audit
functions swapped into investigate.py, and require the published numbers in results.json exactly. The other
tests check the grids against an independent BF16 cast, the warnings (overall and per tensor, including values
more than half a grid cell past the format's maximum, and no warning for a sliver past it) and bad input.

Run: python test_served_copy_audit.py      (about a minute; numpy only)
"""
from conftest import load_study
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
inv = load_study()  # noqa: E402
import low_precision_copy_check as tool  # noqa: E402

PUBLISHED = json.loads((HERE / "results.json").read_text())["results"]


def _swap_in_tool():
    """Replace the case study's grid, rounding and audit functions with the tool's."""
    inv.scales, inv.cell, inv.quantize = tool.scales, tool.cell, tool.quantize

    def audit(theta0, theta1, fmt, rule, rng, s=None, u=None):
        assert u is None
        r = tool.audit(theta0, theta1, fmt, rule, rng=rng, s=s)
        return {k: r[k] for k in ("delivered", "changed", "dead_zone", "predicted_once", "ties")}

    def served_error(theta0, theta1, fmt, rule, rng, s):
        r = tool.audit(theta0, theta1, fmt, rule, rng=rng, s=s)
        return r["error"], r["delivered"]
    inv.audit, inv.served_error = audit, served_error


def _same(round_id):
    got = dict(getattr(inv, round_id)())
    want = dict(PUBLISHED[round_id])
    got.pop("seconds", None)
    want.pop("seconds", None)
    assert got == want, f"{round_id} differs from results.json"


def test_bf16_matches_an_independent_cast():
    w = np.random.default_rng(1).normal(0, 0.05, 100000).astype(np.float32)
    b = w.view(np.uint32).astype(np.uint64)
    ref = (((b + 0x7FFF + ((b >> 16) & 1)) >> 16) << 16).astype(np.uint32).view(np.float32).astype(np.float64)
    q = tool.quantize(w.astype(np.float64), "bf16", tool.scales(w, "bf16"), "nearest")
    assert np.array_equal(q, ref)


def test_ties_on_power_of_two_fp8_grid():
    """About one BF16 weight in sixteen sits on an FP8 tie under power-of-two scales, none under max-abs."""
    w = np.random.default_rng(2).normal(0, 0.05, 2 ** 16)
    w = tool.quantize(w, "bf16", tool.scales(w, "bf16"), "nearest")
    pow2 = tool.audit(w, w + 1e-9, "fp8_pow2")["ties"]
    assert 0.055 < pow2 < 0.07, pow2
    assert tool.audit(w, w + 1e-9, "fp8_maxabs")["ties"] < 0.01


def test_reproduces_round_1():
    _swap_in_tool()
    _same("R1")
    assert PUBLISHED["R1"]["fp4"]["nearest"]["delivered_50"] == 0.0


def test_reproduces_round_3():
    _swap_in_tool()
    _same("R3")
    r = PUBLISHED["R3"]
    assert r["mag12"]["bf16"]["delivered_early"] > r["mag24"]["bf16"]["delivered_early"] > r["mag48"]["bf16"]["delivered_early"]


def test_reproduces_round_4():
    _swap_in_tool()
    _same("R4")


def test_stall_warning_for_a_frozen_four_bit_copy():
    rng = np.random.default_rng(3)
    w0 = rng.normal(0, 0.05, 2 ** 16)
    w0 = tool.quantize(w0, "fp4", tool.scales(w0, "fp4"), "nearest")  # released in 4 bits
    w1 = w0 + 1e-3 * rng.normal(size=w0.size)  # small updates, below half a 4-bit cell
    rep = tool.audit_tensors({"w": w0}, {"w": w1}, fmt="fp4")
    assert rep["overall"]["nearest"]["delivered"] < 0.05
    assert any(x.startswith("stalled copy") for x in rep["warnings"])
    assert 0.9 < rep["overall"]["once"]["delivered"] < 1.1


def test_no_stall_warning_when_the_copy_follows():
    rng = np.random.default_rng(4)
    w0 = rng.normal(0, 0.05, 4096)
    w1 = w0 + 0.01 * rng.normal(size=w0.size)  # moves of many BF16 cells
    rep = tool.audit_tensors({"w": w0}, {"w": w1}, fmt="bf16")
    assert rep["overall"]["nearest"]["delivered"] > 0.99
    assert not any(x.startswith("stalled copy") for x in rep["warnings"])


def test_stalled_tensor_warned_even_when_hidden_in_overall():
    """Overall pools dot products, so it weighs tensors by squared displacement: a stalled tensor that moved
    little vanishes from the overall figures, and only the per-tensor warning flags it."""
    rng = np.random.default_rng(5)
    a0, b0 = rng.normal(0, 0.05, 4096), rng.normal(0, 0.05, 64)
    a0, b0 = (tool.quantize(x, "bf16", tool.scales(x, "bf16"), "nearest") for x in (a0, b0))  # on the grid
    rep = tool.audit_tensors({"a": a0, "b": b0}, {"a": a0 + 0.01, "b": b0 + 1e-7}, fmt="bf16", rules=("nearest",))
    assert rep["tensors"]["b"]["nearest"]["delivered"] < 0.5 < rep["overall"]["nearest"]["delivered"]
    assert not any(x.startswith("stalled copy") for x in tool.warnings(rep["overall"]))
    assert any(x.startswith("stalled copy") for x in rep["tensor_warnings"]["b"])
    assert "a" not in rep["tensor_warnings"]
    assert any(x.startswith("tensor 'b': stalled copy") for x in rep["warnings"])


def test_warns_past_the_format_maximum():
    """A 4-bit block maximum sits at 6 x scale. Growing it by more than half the top cell (past 7 x scale) is
    outside the format and is flagged; a sliver past 6 x scale, which nearest rounding still maps to the
    maximum and which almost any update of a block maximum produces, is reported but not warned on."""
    rng = np.random.default_rng(8)
    w0 = rng.normal(0, 0.05, 256)
    w0 = tool.quantize(w0, "fp4", tool.scales(w0, "fp4"), "nearest")
    w1 = w0.copy()
    i = int(np.argmax(np.abs(w0[:16])))
    w1[i] *= 1.2  # the first block's largest weight grows by 20 percent
    rep = tool.audit_tensors({"w": w0}, {"w": w1}, fmt="fp4")
    assert rep["overall"]["nearest"]["beyond_max"] == 1 / 256
    assert rep["overall"]["nearest"]["past_top_cell"] == 1 / 256
    assert any("past the format's maximum" in x for x in rep["warnings"])
    assert any("past the format's maximum" in x for x in rep["tensor_warnings"]["w"])
    w2 = w0.copy()
    w2[i] *= 1.1  # 6.6 x scale: past the maximum, but within half a top cell (2 x scale wide) of it
    rep = tool.audit_tensors({"w": w0}, {"w": w2}, fmt="fp4")
    assert rep["overall"]["nearest"]["beyond_max"] == 1 / 256
    assert rep["overall"]["nearest"]["past_top_cell"] == 0
    assert not any("past the format's maximum" in x for x in rep["warnings"])
    assert "w" not in rep["tensor_warnings"] or not any("maximum" in x for x in rep["tensor_warnings"]["w"])
    rep = tool.audit_tensors({"w": w0}, {"w": w0 * 0.99}, fmt="fp4")
    assert rep["overall"]["nearest"]["beyond_max"] == 0
    assert not any("past the format's maximum" in x for x in rep["warnings"])
    assert tool.audit_tensors({"w": w0}, {"w": w1 * 1e3}, fmt="bf16")["overall"]["nearest"]["beyond_max"] == 0


def test_routine_update_is_not_flagged_past_the_maximum():
    """Small updates to a 4-bit release push about half the block maxima outward by a sliver; that is
    reported as beyond_max but gives no warning. The FP8 E4M3 threshold is 448 + 16 = 464 x scale."""
    rng = np.random.default_rng(9)
    w0 = rng.normal(0, 0.05, 2 ** 14)
    w0 = tool.quantize(w0, "fp4", tool.scales(w0, "fp4"), "nearest")
    w1 = w0 + 1e-4 * rng.normal(size=w0.size)
    rep = tool.audit_tensors({"w": w0}, {"w": w1}, fmt="fp4", rules=("nearest",))
    assert rep["overall"]["nearest"]["beyond_max"] > 0.01
    assert rep["overall"]["nearest"]["past_top_cell"] == 0
    assert not any("maximum" in x for x in rep["warnings"])
    assert tool._half_top_cell("fp4") == 1.0 and tool._half_top_cell("fp8_maxabs") == 16.0


def test_unmoved_master():
    w = np.random.default_rng(6).normal(0, 0.05, 256)
    rep = tool.audit_tensors({"w": w}, {"w": w.copy()}, fmt="bf16")
    assert rep["overall"]["nearest"]["delivered"] is None
    assert "did not move" in rep["warnings"][0]


def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__}")


def test_bad_input():
    w = np.zeros(64) + 0.1
    _raises(lambda: tool.audit(w, np.zeros(65), "bf16"))
    _raises(lambda: tool.audit(w, w * np.nan, "bf16"))
    _raises(lambda: tool.audit(w, w, "fp16"))
    _raises(lambda: tool.audit(w, w, "bf16", rule="truncate"))
    _raises(lambda: tool.audit(np.zeros(20) + 0.1, np.zeros(20) + 0.2, "fp4"))  # 20 is not a multiple of 16
    _raises(lambda: tool.audit(np.array([]), np.array([]), "bf16"))
    _raises(lambda: tool.audit_tensors({"a": w}, {"b": w}))
    _raises(lambda: tool.audit_tensors({}, {}))
    _raises(lambda: tool.audit_tensors([w], [w]), TypeError)
    _raises(lambda: tool.quantize(w, "bf16", tool.scales(w, "bf16"), "up"))


def test_command_line():
    rng = np.random.default_rng(7)
    w0 = rng.normal(0, 0.05, 1024)
    with tempfile.TemporaryDirectory() as d:
        np.savez(os.path.join(d, "a.npz"), w=w0)
        np.savez(os.path.join(d, "b.npz"), w=w0 + 0.01)
        out = subprocess.run([sys.executable, tool.__file__, os.path.join(d, "a.npz"),
                              os.path.join(d, "b.npz"), "--format", "bf16", "--json"],
                             capture_output=True, text=True, check=True).stdout
    assert json.loads(out)["overall"]["nearest"]["delivered"] > 0.99


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    passed = failed = 0
    for t in tests:
        try:
            t()
            passed += 1
            print("ok  ", t.__name__)
        except Exception as e:  # report and keep going
            failed += 1
            print("FAIL", t.__name__, repr(e))
    print(f"{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
