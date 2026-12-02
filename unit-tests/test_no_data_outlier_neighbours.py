"""Windows dropped for missing data never act as outlier-test neighbours.

A rectangular mask over the top 16 rows and left 16 columns leaves the first row and
column of 32 px windows (50 % overlap) with unmasked centres and half their pixels
masked, so they are dropped for missing data (reason 7). Their stored values carry no
measurement; were they seen as numbers, the corner window (1, 1), whose 3 x 3
neighbourhood holds five dropped windows against three valid ones, would be flagged an
outlier of a perfectly uniform field. (Both cases run one pass: after a warp the stencil spreads
the mask's no-data further and the band becomes a staircase with no such corner.) Both pipelines run through the CLI.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.io
from accuracy_fields import (
    cli_log_tail,
    find_output_dir,
    run_cli,
    seed_for,
    template_config,
    write_uniform_pairs,
)

from pivtools_cli.piv.piv_backend.nan_reason_codes import NAN_NO_DATA

pytestmark = pytest.mark.slow

IMAGE_SHAPE = (256, 256)
SHIFT_DX_DY = (3.0, 1.0)
MASK_MARGIN_PX = 16
# A 3 x 3 median: the smallest neighbourhood, where five dropped neighbours outvote
# three valid ones if they count.
MEDIAN_3X3 = [{"type": "median_2d", "threshold": 2, "epsilon": 0.1, "size": 3}]
MASKING = {
    "enabled": True,
    "mode": "rectangular",
    "rectangular": {
        "top": MASK_MARGIN_PX,
        "bottom": 0,
        "left": MASK_MARGIN_PX,
        "right": 0,
    },
}


def _check(reason: np.ndarray) -> None:
    """The first row and column are dropped; every valid window with at least four
    dropped neighbours in its 3 x 3 (where dropped values seen as numbers would outvote
    the valid ones) stays valid."""
    from scipy.ndimage import convolve

    dropped = reason == NAN_NO_DATA
    assert dropped[0, :].all() and dropped[:, 0].all(), reason[:3, :6]
    n_dropped = convolve(dropped.astype(int), np.ones((3, 3), int), mode="constant")
    exposed = ~dropped & (n_dropped >= 4)
    assert exposed.any(), "the case has no window beside a corner of the dropped band"
    assert np.all(reason[exposed] == 0), (
        f"windows beside the dropped band were invalidated: {reason[:4, :4]}"
    )


def test_instantaneous_dropped_windows_are_not_outlier_neighbours(tmp_path):
    write_uniform_pairs(tmp_path / "src", IMAGE_SHAPE, [SHIFT_DX_DY] * 2, seed_for(41))
    template_config(
        tmp_path,
        tmp_path / "src",
        2,
        {
            "instantaneous_piv": {
                "window_size": [[32, 32]],
                "overlap": [50],
                "runs": [1],
                "save_mode": "full",
            },
            "outlier_detection": {"enabled": True, "methods": MEDIAN_3X3},
            "masking": MASKING,
        },
    )
    run = run_cli("instantaneous", tmp_path)
    assert run.returncode == 0, cli_log_tail(run)
    out = find_output_dir(tmp_path, "instantaneous")
    mat = scipy.io.loadmat(
        str(out / "00001.mat"), struct_as_record=False, squeeze_me=True
    )
    res = np.atleast_1d(mat["piv_result"])[0]
    _check(np.asarray(res.nan_reason))


def test_ensemble_dropped_windows_are_not_outlier_neighbours(tmp_path):
    """One 32 px pass (no warp, so the band is one window deep as in instantaneous and the
    corner window has five dropped neighbours). Pair-to-pair shift spread gives
    realizable stresses (see the ensemble edge-ring test)."""
    from pivtools_cli.piv.save_results import load_ensemble_result

    rng = np.random.default_rng(seed_for(43))
    shifts = [
        (SHIFT_DX_DY[0] + dx, SHIFT_DX_DY[1] + dy)
        for dx, dy in rng.normal(0.0, 0.3, (20, 2))
    ]
    write_uniform_pairs(tmp_path / "src", IMAGE_SHAPE, shifts, seed_for(47))
    template_config(
        tmp_path,
        tmp_path / "src",
        len(shifts),
        {
            "processing": {"instantaneous": False, "ensemble": True},
            "ensemble_piv": {
                "window_size": [[32, 32]],
                "overlap": [50],
                "type": ["std"],
                "runs": [1],
            },
            "ensemble_outlier_detection": {"enabled": True, "methods": MEDIAN_3X3},
            "masking": MASKING,
        },
    )
    run = run_cli("ensemble", tmp_path)
    assert run.returncode == 0, cli_log_tail(run)
    out = find_output_dir(tmp_path, "ensemble")
    result, _ = load_ensemble_result(out / "ensemble_result.mat")
    _check(np.asarray(result.passes[-1].nan_reason))
