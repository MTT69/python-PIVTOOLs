"""Ensemble uniform-shift bias through the CLI: the ensemble side of the 0.01 px rule.

Every particle of every pair moves by the same (dx, dy), so the truth is exact everywhere
and the field mean of the final pass isolates the systematic bias of the ensemble
pipeline (warp kernel, shared predictor, ensemble peak fit).

Recipe: the ``pivtools-cli init`` ensemble default (std 128/64/32 px, 50 % overlap) on
20 pairs that differ only in their particles. Shifts are chosen so that each frame moves
by a quarter or three quarters of a pixel (d/2 mod 1 = 0.25 or 0.75), where the
symmetric-warp bias of a 2 px period peaks in the instantaneous sweep.

The Lanczos kernels meet the rule. The 4-tap cubic (Keys) kernel cannot and stays
selectable, so its bias is a characterisation pin.
"""

from __future__ import annotations

import numpy as np
import pytest
from accuracy_fields import (
    PIN_FACTOR,
    UNIFORM_BIAS_TOLERANCE_PX,
    cli_log_tail,
    figure_path,
    find_output_dir,
    interior,
    record,
    run_cli,
    seed_for,
    template_config,
    write_uniform_pairs,
)

pytestmark = [pytest.mark.accuracy, pytest.mark.slow]

IMAGE_SHAPE = (256, 384)
NUM_PAIRS = 20
SHIFTS_DX_DY = ((4.5, -1.5), (3.5, 0.5))
# Interior vectors that must be valid on a clean uniform shift.
MIN_VALID_FRACTION = 0.995

KERNELS = ("cubic", "lanczos3", "lanczos4")
# Characterisation of the cubic kernel: worst final-pass bias over both shifts and
# components [px], committed seed, measured 23 Nov 2026. Pinned at PIN_FACTOR x this.
CUBIC_BIAS_MEASURED_PX = 0.0648


def _run_shift(work, shift, kernel):
    from pivtools_cli.piv.save_results import load_ensemble_result

    write_uniform_pairs(
        work / "src", IMAGE_SHAPE, [shift] * NUM_PAIRS, seed=seed_for(11)
    )
    template_config(
        work,
        work / "src",
        NUM_PAIRS,
        {
            "ensemble_piv": {"image_warp_interpolation": kernel},
            "processing": {"instantaneous": False, "ensemble": True},
        },
    )
    run = run_cli("ensemble", work)
    assert run.returncode == 0, cli_log_tail(run)
    out = find_output_dir(work, "ensemble")
    result, _ = load_ensemble_result(out / "ensemble_result.mat")
    final = result.passes[-1]
    ux, uy = np.asarray(final.ux_mat, float), np.asarray(final.uy_mat, float)
    inner = interior(ux.shape)
    ok = inner & np.isfinite(ux) & np.isfinite(uy)
    return {
        "bias_ux": float(np.mean(ux[ok] - shift[0])),
        "bias_uy": float(np.mean(uy[ok] - shift[1])),
        "valid_fraction": float(ok.sum() / inner.sum()),
        "cli_seconds": run.seconds,
    }


def _figure(results, kernel):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4))
    labels = [f"({dx:g}, {dy:g})" for dx, dy in SHIFTS_DX_DY]
    pos = np.arange(len(labels))
    ax.bar(pos - 0.18, [r["bias_ux"] for r in results], 0.36, label="ux bias")
    ax.bar(pos + 0.18, [r["bias_uy"] for r in results], 0.36, label="uy bias")
    ax.axhspan(
        -UNIFORM_BIAS_TOLERANCE_PX,
        UNIFORM_BIAS_TOLERANCE_PX,
        color="0.88",
        zorder=0,
        label=f"rule ±{UNIFORM_BIAS_TOLERANCE_PX} px",
    )
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(pos, labels)
    ax.set_xlabel("uniform shift (dx, dy) [px, y down]")
    ax.set_ylabel("mean error over interior vectors [px]")
    ax.set_title(
        f"Ensemble uniform-shift bias, warp {kernel}, template std 128/64/32 px,\n"
        f"{NUM_PAIRS} pairs {IMAGE_SHAPE[0]}x{IMAGE_SHAPE[1]} px, final pass",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = figure_path(f"ensemble-uniform-bias-{kernel}")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  figure: {path}")


@pytest.mark.parametrize("kernel", KERNELS)
def test_ensemble_uniform_shift_bias(tmp_path, kernel, make_figures):
    results = []
    for k, shift in enumerate(SHIFTS_DX_DY):
        r = _run_shift(tmp_path / f"shift{k}", shift, kernel)
        record(f"ens_uniform_bias[{kernel},{shift}]", **r)
        results.append(r)
    if make_figures:
        _figure(results, kernel)
    for shift, r in zip(SHIFTS_DX_DY, results, strict=True):
        assert r["valid_fraction"] > MIN_VALID_FRACTION, (
            f"[{kernel}, {shift}] {r['valid_fraction']:.1%} valid"
        )
    worst = max(max(abs(r["bias_ux"]), abs(r["bias_uy"])) for r in results)
    record(f"ens_uniform_bias[{kernel}] worst", worst_abs_bias_px=worst)
    if kernel == "cubic":
        limit = PIN_FACTOR * CUBIC_BIAS_MEASURED_PX
        what = f"cubic characterisation pin {limit:.4f} px"
    else:
        limit, what = UNIFORM_BIAS_TOLERANCE_PX, f"rule {UNIFORM_BIAS_TOLERANCE_PX} px"
    assert worst <= limit, (
        f"[{kernel}] ensemble uniform-shift bias {worst:.4f} px, {what}: {results}"
    )
