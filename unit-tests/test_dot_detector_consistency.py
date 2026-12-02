"""The dot detector's self-consistency check: a mark its eight nearest neighbours do not predict is dropped.

The neighbours predict a mark through a local homography. The check drops a mark only when its residual is an
outlier among the view's residuals AND exceeds what the measurement uncertainty of the mark and its neighbours
explains. The second test needs the uncertainty of the prediction, propagated from the neighbours' centre
uncertainties through the homography; `geometry.homography_prediction_jacobian` gives it to first order.
"""

from __future__ import annotations

import numpy as np
import pytest
from dot_board_render import render_board

import pivtools_gui.calibration.detection.dots.api as api
from pivtools_gui.calibration.boards import load_preset
from pivtools_gui.calibration.detection.dots import OK, detect_dots
from pivtools_gui.calibration.detection.dots.geometry import (
    apply_h,
    homography,
    homography_prediction_jacobian,
)

# A 3 x 3 patch (plate units, the centre left out) under a homography with some perspective, as a tilted board's
# local map is.
PATCH = np.array(
    [(i, j) for j in (-1.0, 0.0, 1.0) for i in (-1.0, 0.0, 1.0) if (i, j) != (0, 0)]
)
TRUE_H = np.array([[41.0, 3.0, 812.0], [-2.0, 38.0, 604.0], [0.004, -0.006, 1.0]])
PREDICTED = np.array([[0.0, 0.0]])
# Range of the neighbours' centre sigmas (px), unequal on purpose.
NEIGHBOUR_SIGMA_PX = (0.02, 0.08)
MC_TRIALS = 4000
# Sampling error of a variance from 4000 Gaussian draws is sqrt(2 / 4000) = 2.2 %; 10 % leaves room for the
# first-order (linear) propagation, which is what is under test.
MC_REL_TOL = 0.10
DISPLACED_PX = 1.0  # a gross centre error: one tenth of a typical mark radius, far above any centre sigma
FLAT_SIZE = (1600, 1200)


def test_the_propagated_prediction_covariance_matches_monte_carlo():
    """Neighbour centres perturbed with their own sigmas scatter the homography's prediction as J diag(s^2) J^T."""
    rng = np.random.default_rng(7)
    dst = apply_h(TRUE_H, PATCH)
    sig = rng.uniform(*NEIGHBOUR_SIGMA_PX, size=dst.shape)
    H = homography(PATCH, dst)
    J = homography_prediction_jacobian(H, PATCH, PREDICTED[0])
    assert J.shape == (2, 2 * len(PATCH))
    cov = J @ np.diag(sig.ravel() ** 2) @ J.T
    preds = np.empty((MC_TRIALS, 2))
    for t in range(MC_TRIALS):
        Ht = homography(PATCH, dst + rng.normal(size=dst.shape) * sig)
        preds[t] = apply_h(Ht, PREDICTED)[0]
    sample = np.cov(preds.T)
    assert np.linalg.norm(sample - cov) <= MC_REL_TOL * np.linalg.norm(cov), (
        sample,
        cov,
    )


def test_a_translation_of_every_neighbour_moves_the_prediction_by_the_same_amount():
    """The prediction is equivariant: the Jacobian's 2 x 2 blocks sum to the identity."""
    H = homography(PATCH, apply_h(TRUE_H, PATCH))
    J = homography_prediction_jacobian(H, PATCH, PREDICTED[0])
    np.testing.assert_allclose(
        J.reshape(2, len(PATCH), 2).sum(axis=1), np.eye(2), atol=1e-9
    )


@pytest.fixture(scope="module")
def flat_view():
    board = load_preset("lavision-qr7-560-21.2")
    return board, render_board(board, size=FLAT_SIZE, bright=False, seed=1).image


def test_a_grossly_displaced_mark_is_still_dropped(flat_view, monkeypatch):
    """The uncertainty floor never shelters a mark DISPLACED_PX from where its neighbours put it."""
    board, image = flat_view
    clean = detect_dots(image, board)
    assert clean.status == OK, clean.reason
    pole = api.vanishing_pole
    chosen = {}

    def displaced(params, k, centres, plate, same_plane):
        p = pole(params, k, centres, plate, same_plane)
        if p is not None and not chosen:
            chosen[k] = p + DISPLACED_PX
            return chosen[k]
        return chosen.get(k, p)

    monkeypatch.setattr(api, "vanishing_pole", displaced)
    det = detect_dots(image, board)
    assert det.status == OK, det.reason
    (moved,) = chosen.values()
    assert np.min(np.hypot(*(det.points_px - moved).T)) > DISPLACED_PX / 2
    assert det.info["dropped_by_consistency"] >= 1
