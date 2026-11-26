"""Ensemble vectors at the frame edge: no-data pixels outside the frame.

The warp samples frame A at x - d/2 and frame B at x + d/2; with a mean shift of
(5.5, -2.035) px the outer 2-3 px of every edge window have no data. Those pixels are
left out of both windows and of the window means, so the edge ring keeps the interior's
accuracy. Within a pair every particle moves by the same shift; the shift varies from
pair to pair by a normal spread of PAIR_SPREAD_PX, which gives the ensemble real,
realizable stresses (a field with none fails the stress realizability check
everywhere, whatever the edge treatment). The truth is the mean shift over the pairs.

Recipe: the ``pivtools-cli init`` ensemble default (std 128/64/32 px, 50 % overlap) on
20 pairs, background methods 'correlation' (the default) with the envelope divide off
(the default) and on (edge windows divided by the envelope of their own support), both
scored; 'image' and 'window_mean' only checked for NaN reaching the saved vectors.
"""

from __future__ import annotations

import numpy as np
import pytest
from accuracy_fields import (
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
SHIFT_DX_DY = (5.5, -2.035)
# Pair-to-pair spread of the shift [px, standard deviation per component].
PAIR_SPREAD_PX = 0.3
# Run name -> ensemble_piv overrides.
RUNS = {
    "correlation": {"background_subtraction_method": "correlation"},
    "correlation_envelope": {
        "background_subtraction_method": "correlation",
        "envelope_divide": True,
    },
    "image": {"background_subtraction_method": "image"},
    "window_mean": {"background_subtraction_method": "window_mean"},
}
SCORED = ("correlation", "correlation_envelope")
# Largest edge-ring RMS |error| over the interior's (4 rings in) for the default
# 'correlation' background. A 20-pair ensemble has 0.024 px of vector scatter in the
# interior, which the edge cannot beat. Measured 25 Nov 2026: 1.02 with no-data edges;
# zero-filled edges (the earlier pipeline) 1.64.
EDGE_TO_INTERIOR_RMS_MAX = 1.25


def _run(work, overrides):
    from pivtools_cli.piv.save_results import load_ensemble_result

    rng = np.random.default_rng(seed_for(29))
    shifts = [
        (SHIFT_DX_DY[0] + dx, SHIFT_DX_DY[1] + dy)
        for dx, dy in rng.normal(0.0, PAIR_SPREAD_PX, (NUM_PAIRS, 2))
    ]
    truth = np.mean(shifts, axis=0)
    write_uniform_pairs(work / "src", IMAGE_SHAPE, shifts, seed=seed_for(23))
    template_config(
        work,
        work / "src",
        NUM_PAIRS,
        {
            "ensemble_piv": overrides,
            "processing": {"instantaneous": False, "ensemble": True},
        },
    )
    run = run_cli("ensemble", work)
    assert run.returncode == 0, cli_log_tail(run)
    out = find_output_dir(work, "ensemble")
    result, _ = load_ensemble_result(out / "ensemble_result.mat")
    final = result.passes[-1]
    ux, uy = np.asarray(final.ux_mat, float), np.asarray(final.uy_mat, float)
    reason = np.asarray(final.nan_reason)
    err = np.hypot(ux - truth[0], uy - truth[1])
    ring = ~interior(ux.shape)
    inner = interior(ux.shape, border=4)
    return {
        "ux": ux,
        "uy": uy,
        "reason": reason,
        "err": err,
        "edge_rms_px": float(np.sqrt(np.nanmean(err[ring] ** 2))),
        "edge_flagged": float(np.mean(reason[ring] != 0)),
        "interior_rms_px": float(np.sqrt(np.nanmean(err[inner] ** 2))),
        "finite": bool(np.isfinite(ux).all() and np.isfinite(uy).all()),
        "cli_seconds": run.seconds,
    }


def _figure(results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(results), figsize=(4.6 * len(results), 3.6))
    for ax, (bg, r) in zip(np.atleast_1d(axes), results.items(), strict=True):
        im = ax.imshow(r["err"], cmap="viridis", vmin=0, vmax=0.02)
        ax.set_title(
            f"{bg}: edge RMS {r['edge_rms_px']:.4f} px, "
            f"interior {r['interior_rms_px']:.4f} px",
            fontsize=9,
        )
        ax.set_xlabel("window column")
        ax.set_ylabel("window row")
        fig.colorbar(im, ax=ax, label="|error| [px]")
    fig.suptitle(
        f"Ensemble final pass, shift {SHIFT_DX_DY} px +/- {PAIR_SPREAD_PX} px per pair, "
        f"{NUM_PAIRS} pairs "
        f"{IMAGE_SHAPE[0]}x{IMAGE_SHAPE[1]} px, template std 128/64/32 px",
        fontsize=10,
    )
    fig.tight_layout()
    path = figure_path("ensemble-edge-ring")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  figure: {path}")


def test_ensemble_edge_ring_matches_the_interior(tmp_path, make_figures):
    results = {}
    for bg, overrides in RUNS.items():
        r = _run(tmp_path / bg, overrides)
        record(
            f"ens_edge_ring[{bg}]",
            **{k: v for k, v in r.items() if not isinstance(v, np.ndarray)},
        )
        results[bg] = r
    if make_figures:
        _figure(results)
    for bg, r in results.items():
        assert r["finite"], f"[{bg}] a NaN or Inf reached the saved vectors"
    for name in SCORED:
        r = results[name]
        ratio = r["edge_rms_px"] / r["interior_rms_px"]
        assert ratio <= EDGE_TO_INTERIOR_RMS_MAX, (
            f"[{name}] edge ring RMS {r['edge_rms_px']:.4f} px is {ratio:.2f} x the "
            f"interior's {r['interior_rms_px']:.4f} px (limit {EDGE_TO_INTERIOR_RMS_MAX})"
        )
