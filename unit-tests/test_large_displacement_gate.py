"""Large displacements in the instantaneous correlator: the reach and the later-pass gate.

The peak search reaches integer lags -N/4 .. +N/4 on every pass. After the first pass the
predictor has removed the bulk displacement, so a fitted residual beyond a quarter of the
window is rejected with reason ``NAN_LARGE_DISP``; the first pass has no such gate.

Seam: ``InstantaneousCorrelatorCPU.correlate_batch``, on a shear flow inside the reach of
one 32 px pass (its truth is known at every window centre) and on a residual planted
after the real C call of a chosen pass.
"""

from __future__ import annotations

import numpy as np
import pytest
import tifffile
from accuracy_fields import (
    PARTICLE_PEAK_COUNTS,
    PARTICLE_SIGMA_PX,
    PARTICLES_PER_PIXEL,
    figure_path,
    render_particles_integrated,
    seed_for,
    template_config,
)

from pivtools_cli.piv.piv_backend.cpu_instantaneous import InstantaneousCorrelatorCPU
from pivtools_cli.piv.piv_backend.nan_reason_codes import NAN_LARGE_DISP, NAN_VALID
from pivtools_core.config import Config

FRAME = (192, 384)
WINDOW_PX = 32
# The 32 px pass reaches integer lags -8 .. +8; a fitted peak at +8 can sit up to half a
# lag beyond. The inside-reach shear stays this far below the reach.
REACH_PX = WINDOW_PX // 4
SURELY_INSIDE_PX = REACH_PX - 1.0
PARTICLE_SEED = 53
SEED_MARGIN_PX = 30.0
# A vector within half a lag of the truth comes from the true correlation peak [px].
RIGHT_PEAK_TOL_PX = 0.5


def _shear_ux(x: np.ndarray, ux_left: float, ux_right: float) -> np.ndarray:
    """ux grows linearly from ux_left at x = 0 to ux_right at the right edge (y down)."""
    return ux_left + (ux_right - ux_left) * np.asarray(x, float) / FRAME[1]


def _write_shear_pair(src, ux_left: float, ux_right: float) -> None:
    """Particles at the midpoint m move by ux(m): A at m - ux/2, B at m + ux/2."""
    rng = np.random.default_rng(seed_for(PARTICLE_SEED))
    h, w = FRAME
    n = int(PARTICLES_PER_PIXEL * (h + 2 * SEED_MARGIN_PX) * (w + 2 * SEED_MARGIN_PX))
    xm = rng.uniform(-SEED_MARGIN_PX, w + SEED_MARGIN_PX, n)
    ym = rng.uniform(-SEED_MARGIN_PX, h + SEED_MARGIN_PX, n)
    amp = rng.uniform(*PARTICLE_PEAK_COUNTS, n)
    half = 0.5 * _shear_ux(xm, ux_left, ux_right)
    a = render_particles_integrated(FRAME, xm - half, ym, amp, PARTICLE_SIGMA_PX)
    b = render_particles_integrated(FRAME, xm + half, ym, amp, PARTICLE_SIGMA_PX)
    src.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(src / "B00001_A.tif", np.rint(a).astype(np.uint16))
    tifffile.imwrite(src / "B00001_B.tif", np.rint(b).astype(np.uint16))


def _run_shear(tmp_path, ux_left: float, ux_right: float):
    """Pass-1 result of one 32 px pass and the true ux at its window centres."""
    src = tmp_path / "src"
    _write_shear_pair(src, ux_left, ux_right)
    cfg = Config(
        path=str(
            template_config(
                tmp_path,
                src,
                1,
                {
                    "instantaneous_piv": {
                        "window_size": [[WINDOW_PX, WINDOW_PX]],
                        "overlap": [50],
                        "runs": [1],
                    }
                },
            )
        )
    )
    pair = np.stack([tifffile.imread(src / f"B00001_{f}.tif") for f in "AB"]).astype(
        np.float32
    )
    correlator = InstantaneousCorrelatorCPU(cfg, camera=1)
    result = correlator.correlate_batch(pair[None], config=cfg, vector_masks=None)[
        0
    ].passes[0]
    cx = np.asarray(result.win_ctrs_x, float).ravel()
    cy = np.asarray(result.win_ctrs_y, float).ravel()
    X, _ = np.meshgrid(cx, cy)
    return result, _shear_ux(X, ux_left, ux_right)


def _figure(result, true_ux, slug: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reason = np.asarray(result.nan_reason)
    ux = np.asarray(result.ux_mat, float)
    cx = np.asarray(result.win_ctrs_x, float).ravel()
    valid = reason == NAN_VALID
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    a0.plot(cx, true_ux[0], "k-", label="true ux")
    a0.plot(np.tile(cx, ux.shape[0]), ux.ravel(), "b.", ms=3, label="measured ux")
    a0.axhline(REACH_PX, color="r", ls="--", label=f"reach +{REACH_PX} px")
    a0.set_ylabel("ux [px]")
    a0.legend(loc="upper left")
    err = np.where(valid, np.abs(ux - true_ux), np.nan)
    a1.plot(np.tile(cx, err.shape[0]), err.ravel(), "g.", ms=3)
    a1.axhline(RIGHT_PEAK_TOL_PX, color="r", ls="--", label="right-peak tolerance")
    a1.set_xlabel("window centre x [px]")
    a1.set_ylabel("|ux - true ux| of valid vectors [px]")
    a1.legend(loc="upper left")
    fig.suptitle(
        f"One {WINDOW_PX} px pass, shear ux = {true_ux.min():.1f}..{true_ux.max():.1f} px "
        f"inside the +-{REACH_PX} px reach\n"
        f"{valid.mean():.1%} of vectors valid, none rejected as a large displacement"
    )
    fig.tight_layout()
    path = figure_path(f"large-disp-{slug}")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  figure: {path}")


def test_shear_inside_the_reach_is_measured_on_the_first_pass(tmp_path, make_figures):
    """No window inside the reach is rejected as a large displacement, and every vector
    that survives outlier detection comes from the true correlation peak."""
    result, true_ux = _run_shear(tmp_path, 1.0, SURELY_INSIDE_PX - 0.5)
    reason = np.asarray(result.nan_reason)
    assert not (reason == NAN_LARGE_DISP).any()
    valid = reason == NAN_VALID
    assert valid.any()
    err = np.abs(np.asarray(result.ux_mat, float) - true_ux)[valid]
    assert err.max() < RIGHT_PEAK_TOL_PX, f"largest valid error {err.max():.3f} px"
    if make_figures:
        _figure(result, true_ux, "shear-inside")


class _PlantResidual:
    """Proxy for the correlator's C library: after the real ``bulkxcorr2d`` call of pass
    ``pass_index``, window (row 2, col 3) of the pair gets the fitted residual ``value``
    in x. Everything else delegates."""

    WINDOW = (2, 3)
    # Position of fPkLocX in the bulkxcorr2d argument list.
    PK_LOC_X_ARG = 13

    def __init__(self, lib, pass_index: int, value: float):
        self._lib, self.pass_index, self.value, self.calls = lib, pass_index, value, 0

    def __getattr__(self, name):
        return getattr(self._lib, name)

    def bulkxcorr2d(self, *args):
        err = self._lib.bulkxcorr2d(*args)
        if self.calls == self.pass_index:
            r, c = self.WINDOW
            args[self.PK_LOC_X_ARG][0, 0, r, c] = self.value
        self.calls += 1
        return err


@pytest.mark.parametrize(
    ("pass_index", "excess", "rejected"),
    [(1, 0.3, True), (1, -0.3, False), (0, 0.3, False)],
    ids=["pass2_beyond_quarter", "pass2_inside_quarter", "pass1_beyond_quarter"],
)
def test_later_pass_residual_beyond_a_quarter_window_is_rejected(
    tmp_path, pass_index, excess, rejected
):
    """After the first pass the predictor has removed the bulk displacement, so a fitted
    residual beyond a quarter of the window is rejected as a large displacement. On the
    first pass a fit just beyond +N/4 is the symmetric reach at work and is kept."""
    src = tmp_path / "src"
    _write_shear_pair(src, 2.0, 2.0)
    windows = [[64, 64], [32, 32]]
    cfg = Config(
        path=str(
            template_config(
                tmp_path,
                src,
                1,
                {
                    "instantaneous_piv": {
                        "window_size": windows,
                        "overlap": [50, 50],
                        "runs": [1, 2],
                    },
                    "outlier_detection": {"enabled": False, "methods": []},
                },
            )
        )
    )
    pair = np.stack([tifffile.imread(src / f"B00001_{f}.tif") for f in "AB"]).astype(
        np.float32
    )
    corr = InstantaneousCorrelatorCPU(cfg, camera=1)
    quarter = windows[pass_index][1] / 4
    corr.lib = _PlantResidual(corr.lib, pass_index, quarter + excess)
    result = corr.correlate_batch(pair[None], config=cfg, vector_masks=None)[0]
    reason = np.asarray(result.passes[pass_index].nan_reason)[_PlantResidual.WINDOW]
    assert (reason == NAN_LARGE_DISP) == rejected, f"reason {reason}"
