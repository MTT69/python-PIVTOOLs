"""Large displacements in the instantaneous correlator: reason code, logging and warning.

A window whose correlation plane holds a taller peak beyond the quarter-window search
reach than inside it is invalid with reason ``NAN_LARGE_DISP``, and no secondary peak
rescues it. Every pass logs one summary line per batch with the flagged count among the
windows C correlated; on the first pass a pair whose flagged fraction exceeds
``LARGE_DISP_WARN_FRACTION`` gets its own warning, naming it by its run-wide pair
number. The run never stops on it.

Seams: ``_log_large_displacements`` (counting and the threshold, with hand-made flag
maps), and ``InstantaneousCorrelatorCPU.correlate_batch`` on a shear flow whose
displacement crosses the reach of the single 32 px pass, so the expected reason of each
window follows from its known displacement.
"""

from __future__ import annotations

import logging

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

from pivtools_cli.piv.piv_backend.cpu_instantaneous import (
    LARGE_DISP_NOT_CORRELATED,
    LARGE_DISP_WARN_FRACTION,
    InstantaneousCorrelatorCPU,
    _log_large_displacements,
)
from pivtools_cli.piv.piv_backend.nan_reason_codes import NAN_LARGE_DISP, NAN_VALID
from pivtools_core.config import Config

WARNING_TEXT = "large displacements"


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def _infos(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]


# ---------------------------------------------------------------------------------------
# counting and the threshold
# ---------------------------------------------------------------------------------------
GRID = (10, 10)  # 100 windows, so k flagged windows are k %


def _flags(n_flagged: int, n_uncorrelated: int = 0) -> np.ndarray:
    """One pair's C flag map: the last ``n_uncorrelated`` windows were not correlated."""
    flag = np.zeros((1, *GRID), np.uint8)
    flag.flat[:n_flagged] = 1
    if n_uncorrelated:
        flag.flat[-n_uncorrelated:] = LARGE_DISP_NOT_CORRELATED
    return flag


def _no_gate(flag: np.ndarray) -> np.ndarray:
    return np.zeros(flag.shape, bool)


def _log(flag, pass_idx=0, first_pair=None, gated=None):
    _log_large_displacements(
        flag, _no_gate(flag) if gated is None else gated, pass_idx, first_pair
    )


def test_limit_is_two_percent():
    assert LARGE_DISP_WARN_FRACTION == 0.02


@pytest.mark.parametrize("n_flagged", [0, 1, 2])
def test_no_warning_at_or_below_the_limit(caplog, n_flagged):
    with caplog.at_level(logging.INFO):
        _log(_flags(n_flagged))
    assert not _warnings(caplog)
    (summary,) = _infos(caplog)
    assert f"{n_flagged} of 100 correlated windows" in summary


@pytest.mark.parametrize("n_flagged", [3, 50, 100])
def test_warning_above_the_limit(caplog, n_flagged):
    with caplog.at_level(logging.INFO):
        _log(_flags(n_flagged))
    (msg,) = _warnings(caplog)
    assert WARNING_TEXT in msg and "4 x (largest displacement + 1 px)" in msg


def test_windows_c_did_not_correlate_are_not_counted(caplog):
    """2 flagged of 50 correlated windows is 4 %: a warning, though 2 % of the grid.
    Masked, off-frame and no-signal windows all reach Python as not correlated."""
    with caplog.at_level(logging.INFO):
        _log(_flags(2, n_uncorrelated=50))
    assert len(_warnings(caplog)) == 1
    assert "2 of 50 correlated windows" in _infos(caplog)[0]


def test_pairs_are_named_by_their_run_wide_number(caplog):
    flagged = np.concatenate([_flags(1), _flags(10), _flags(2)])
    with caplog.at_level(logging.INFO):
        _log(flagged, first_pair=41)
    (msg,) = _warnings(caplog)
    assert msg.startswith("Pass 1, pair 42:"), msg
    assert "pairs 41-43" in _infos(caplog)[0]


def test_without_a_run_wide_number_the_batch_slot_is_named(caplog):
    with caplog.at_level(logging.INFO):
        _log(np.concatenate([_flags(0), _flags(10)]))
    (msg,) = _warnings(caplog)
    assert msg.startswith("Pass 1, batch slot 1:"), msg


def test_later_passes_log_a_summary_with_the_residual_gate_and_never_warn(caplog):
    flag = _flags(30)
    gated = _no_gate(flag)
    gated.flat[50:55] = True
    with caplog.at_level(logging.INFO):
        _log(flag, pass_idx=2, first_pair=1, gated=gated)
    assert not _warnings(caplog)
    (summary,) = _infos(caplog)
    assert summary.startswith("Pass 3, pair 1: 30 of 100 correlated windows")
    assert "5 more fitted residuals beyond a quarter window" in summary


def test_a_batch_with_nothing_correlated_logs_nothing(caplog):
    with caplog.at_level(logging.INFO):
        _log(_flags(0, n_uncorrelated=100))
    assert not caplog.records


# ---------------------------------------------------------------------------------------
# end to end: a shear flow crossing the reach of one 32 px pass
# ---------------------------------------------------------------------------------------
FRAME = (192, 384)
WINDOW_PX = 32
# The 32 px pass reaches integer lags -8 .. +8; a fitted peak at +8 can sit up to half a
# lag beyond. Windows are judged against these margins around the reach.
REACH_PX = WINDOW_PX // 4
SURELY_INSIDE_PX = REACH_PX - 1.0
SURELY_BEYOND_PX = REACH_PX + 2.0
PARTICLE_SEED = 53
SEED_MARGIN_PX = 30.0
# Measured detection of the flag on displacements beyond the reach: 99-100 % of the
# wrong windows; false flags at most 1e-4 of the right ones.
MIN_DETECTION = 0.99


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


def _run_shear(
    tmp_path,
    caplog,
    ux_left: float,
    ux_right: float,
    piv: dict | None = None,
    first_pair: int | None = None,
):
    """Pass-1 result and true ux at its window centres; log records go to ``caplog``."""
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
                        **(piv or {}),
                    }
                },
            )
        )
    )
    pair = np.stack([tifffile.imread(src / f"B00001_{f}.tif") for f in "AB"]).astype(
        np.float32
    )
    correlator = InstantaneousCorrelatorCPU(cfg, camera=1)
    # Config replaces the root logger's handlers with its own, pytest's included.
    logging.getLogger().addHandler(caplog.handler)
    caplog.set_level(logging.INFO)
    result = correlator.correlate_batch(
        pair[None], config=cfg, vector_masks=None, first_pair=first_pair
    )[0].passes[0]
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
    flagged = (reason == NAN_LARGE_DISP).mean(axis=0)
    valid = (reason == NAN_VALID).mean(axis=0)
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    a0.plot(cx, true_ux[0], "k-", label="true ux")
    a0.plot(
        np.tile(cx, ux.shape[0]),
        ux.ravel(),
        "b.",
        ms=3,
        label="saved ux (flagged windows infilled)",
    )
    a0.axhline(REACH_PX, color="r", ls="--", label=f"reach +{REACH_PX} px")
    a0.set_ylabel("ux [px]")
    a0.legend(loc="upper left")
    a1.plot(cx, flagged, "r-o", ms=3, label="fraction NAN_LARGE_DISP")
    a1.plot(cx, valid, "g-s", ms=3, label="fraction valid")
    a1.set_xlabel("window centre x [px]")
    a1.set_ylabel("fraction of window column")
    a1.legend(loc="center left")
    fig.suptitle(
        f"One {WINDOW_PX} px pass, shear ux = {true_ux.min():.1f}..{true_ux.max():.1f} px\n"
        f"windows beyond the +{REACH_PX} px reach get reason NAN_LARGE_DISP"
    )
    fig.tight_layout()
    path = figure_path(f"large-disp-{slug}")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  figure: {path}")


def _assert_beyond_flagged_inside_not(result, true_ux) -> None:
    reason = np.asarray(result.nan_reason)
    beyond = true_ux > SURELY_BEYOND_PX
    inside = true_ux < SURELY_INSIDE_PX
    assert beyond.sum() > 0 and inside.sum() > 0
    detection = float((reason[beyond] == NAN_LARGE_DISP).mean())
    assert detection >= MIN_DETECTION, (
        f"flagged {detection:.3f} of windows beyond; reasons there "
        f"{np.unique(reason[beyond]).tolist()}"
    )
    assert not (reason[inside] == NAN_LARGE_DISP).any(), "a window inside was flagged"
    assert np.asarray(result.nan_mask)[reason == NAN_LARGE_DISP].all()


def test_shear_beyond_the_reach_is_flagged_and_warned(tmp_path, caplog, make_figures):
    result, true_ux = _run_shear(tmp_path, caplog, 2.0, 14.0, first_pair=7)
    _assert_beyond_flagged_inside_not(result, true_ux)
    (warning,) = [m for m in _warnings(caplog) if WARNING_TEXT in m]
    assert warning.startswith("Pass 1, pair 7:"), warning
    if make_figures:
        _figure(result, true_ux, "shear-beyond")


def test_a_secondary_peak_does_not_rescue_a_flagged_window(tmp_path, caplog):
    """With secondary peaks on, a flagged window keeps its reason: its in-reach peaks
    are all suspect, so the substitution loop must leave it alone."""
    result, true_ux = _run_shear(
        tmp_path, caplog, 2.0, 14.0, piv={"num_peaks": 3, "secondary_peak": True}
    )
    _assert_beyond_flagged_inside_not(result, true_ux)


class _PlantResidual:
    """Proxy for the correlator's C library: after the real ``bulkxcorr2d`` call of pass
    ``pass_index``, window (row 2, col 3) of the pair gets the fitted residual ``value``
    in x, with no large-displacement flag. Everything else delegates."""

    WINDOW = (2, 3)

    def __init__(self, lib, pass_index: int, value: float):
        self._lib, self.pass_index, self.value, self.calls = lib, pass_index, value, 0

    def __getattr__(self, name):
        return getattr(self._lib, name)

    def bulkxcorr2d(self, *args):
        err = self._lib.bulkxcorr2d(*args)
        if self.calls == self.pass_index:
            pk_loc_x, large_disp = args[14], args[21]
            r, c = self.WINDOW
            pk_loc_x[0, 0, r, c] = self.value
            large_disp[0, r, c] = 0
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


def test_shear_inside_the_reach_is_neither_flagged_nor_warned(tmp_path, caplog):
    result, _ = _run_shear(tmp_path, caplog, 1.0, SURELY_INSIDE_PX - 0.5)
    assert any(m.startswith("Pass 1, batch slot 0: 0 of ") for m in _infos(caplog)), (
        f"the first-pass summary was not logged: {_infos(caplog)}"
    )
    assert not (np.asarray(result.nan_reason) == NAN_LARGE_DISP).any()
    assert not [m for m in _warnings(caplog) if WARNING_TEXT in m]
