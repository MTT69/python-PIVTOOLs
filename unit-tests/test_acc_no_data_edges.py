"""Vectors at the frame edge and beside an interior mask, where windows have no-data pixels.

The production instantaneous correlator with the CLI template (128/64/32/16 px at 50 %),
on 512 x 512 px pairs of pixel-integrated particles (diameter 3 px, 0.05 particles per
pixel, peak 0.8-1.0), four seeds per case. Final pass.

* Frame edge: uniform (5.5, -2.035) px with no background and with a 3 x peak pedestal.
  Edge ring (outermost window ring): RMS |error| <= 0.01 px, flagged (any reason,
  dropped-for-missing-data included) <= 5 %.
* Interior mask: a 32 px strip across the frame and a 64 x 64 px hole, flow (0, 5.5) px
  across them. The masked raw pixels hold 3 x peak (a reflection). Windows within 16 px
  of the mask (centre distance, unmasked): RMS <= 0.01 px, flagged <= 2 % (windows
  dropped for missing data, reason 7, are by design and not counted).
"""

from __future__ import annotations

import numpy as np
import pytest
import tifffile
from accuracy_fields import (
    record,
    render_particles_integrated,
    seed_for,
    template_config,
)
from scipy.ndimage import distance_transform_cdt

from pivtools_cli.piv.piv_backend.nan_reason_codes import NAN_NO_DATA

pytestmark = [pytest.mark.accuracy, pytest.mark.slow]

FRAME = (512, 512)
DIAMETER_PX = 3.0
PPP = 0.05
SEED_MARGIN_PX = 40.0
PEAK_MEAN = 0.9  # amplitudes uniform on [0.8, 1.0]
SEEDS = (1, 2, 3, 4)
EDGE_RMS_TOL_PX = 0.01
EDGE_FLAGGED_TOL = 0.05
BESIDE_RMS_TOL_PX = 0.01
BESIDE_FLAGGED_TOL = 0.02
# Windows within this distance of a masked pixel (window centre, chessboard) [px].
BESIDE_PX = 16


def _pair(field, seed: int, background: float = 0.0, mask=None) -> np.ndarray:
    rng = np.random.default_rng(seed_for(seed))
    h, w = FRAME
    n = int(round(PPP * (h + 2 * SEED_MARGIN_PX) * (w + 2 * SEED_MARGIN_PX)))
    xm = rng.uniform(-SEED_MARGIN_PX, w + SEED_MARGIN_PX, n)
    ym = rng.uniform(-SEED_MARGIN_PX, h + SEED_MARGIN_PX, n)
    amp = rng.uniform(0.8, 1.0, n)
    u, v = field(xm, ym)
    sigma = DIAMETER_PX / 4.0
    a = render_particles_integrated(FRAME, xm - u / 2, ym - v / 2, amp, sigma)
    b = render_particles_integrated(FRAME, xm + u / 2, ym + v / 2, amp, sigma)
    pair = np.stack([a + background, b + background]).astype(np.float32)
    if mask is not None:
        pair[:, mask] = np.float32(3.0 * PEAK_MEAN)
    return pair


@pytest.fixture(scope="module")
def correlator(tmp_path_factory):
    from pivtools_cli.piv.piv_backend.cpu_instantaneous import (
        InstantaneousCorrelatorCPU,
    )
    from pivtools_core.config import Config

    work = tmp_path_factory.mktemp("no_data_edges")
    src = work / "src"
    src.mkdir()
    for f in "AB":
        tifffile.imwrite(src / f"B00001_{f}.tif", np.zeros(FRAME, np.uint16))
    cfg = Config(path=str(template_config(work, src, 1)))
    return cfg, InstantaneousCorrelatorCPU(cfg, camera=1)


def _run(correlator, pair, mask=None):
    from pivtools_cli.processing.dask_pipeline import apply_all_filters_slim
    from pivtools_core.image_handling.load_images import compute_vector_mask

    cfg, corr = correlator
    block = np.ascontiguousarray(pair[None])
    kw = {}
    if mask is not None:
        block = apply_all_filters_slim(block, filter_specs=[], pixel_mask=mask)
        kw = {
            "vector_masks": compute_vector_mask(mask, cfg, 1, ensemble=False),
            "pixel_valid": np.ascontiguousarray(~mask),
        }
    return corr.correlate_batch(block, config=cfg, **kw)[0].passes[-1]


def _errors(p, field):
    X, Y = np.meshgrid(np.asarray(p.win_ctrs_x, float), np.asarray(p.win_ctrs_y, float))
    tu, tv = field(X, Y)
    return np.asarray(p.ux_mat, float) - tu, np.asarray(p.uy_mat, float) - tv, X, Y


def _uniform(u, v):
    return lambda x, y: (np.full_like(x, u), np.full_like(y, v))


@pytest.mark.parametrize("background_x_peak", [0.0, 3.0], ids=["bg0", "bg3"])
def test_edge_ring_matches_the_interior(correlator, background_x_peak):
    field = _uniform(5.5, -2.035)
    err, flagged = [], []
    for s in SEEDS:
        p = _run(correlator, _pair(field, s, background_x_peak * PEAK_MEAN))
        ex, ey, _, _ = _errors(p, field)
        ring = np.zeros(ex.shape, bool)
        ring[[0, -1], :] = True
        ring[:, [0, -1]] = True
        ring &= ~np.asarray(p.b_mask, bool)
        err.append(np.hypot(ex, ey)[ring])
        flagged.append(np.asarray(p.nan_mask, bool)[ring])
    rms = float(np.sqrt(np.mean(np.concatenate(err) ** 2)))
    frac = float(np.mean(np.concatenate(flagged)))
    record(f"no_data_edge_ring[bg{background_x_peak:g}]", rms_px=rms, flagged=frac)
    assert rms <= EDGE_RMS_TOL_PX, f"edge ring RMS {rms:.4f} px"
    assert frac <= EDGE_FLAGGED_TOL, f"edge ring flagged {frac:.1%}"


def _strip():
    m = np.zeros(FRAME, bool)
    m[224:256, :] = True
    return m


def _hole():
    m = np.zeros(FRAME, bool)
    m[224:288, 224:288] = True
    return m


@pytest.mark.parametrize("make_mask", [_strip, _hole], ids=["strip", "hole"])
def test_vectors_beside_an_interior_mask(correlator, make_mask):
    mask = make_mask()
    field = _uniform(0.0, 5.5)
    dist = distance_transform_cdt(~mask, metric="chessboard")
    err, flagged = [], []
    for s in SEEDS:
        p = _run(correlator, _pair(field, s, mask=mask), mask=mask)
        ex, ey, X, Y = _errors(p, field)
        d_c = dist[np.rint(Y).astype(int), np.rint(X).astype(int)]
        beside = ~np.asarray(p.b_mask, bool) & (d_c <= BESIDE_PX)
        reason = np.asarray(p.nan_reason)
        err.append(np.hypot(ex, ey)[beside])
        flagged.append((np.asarray(p.nan_mask, bool) & (reason != NAN_NO_DATA))[beside])
    rms = float(np.sqrt(np.mean(np.concatenate(err) ** 2)))
    frac = float(np.mean(np.concatenate(flagged)))
    record(f"no_data_beside_mask[{make_mask.__name__}]", rms_px=rms, flagged=frac)
    assert rms <= BESIDE_RMS_TOL_PX, f"beside-mask RMS {rms:.4f} px"
    assert frac <= BESIDE_FLAGGED_TOL, f"beside-mask flagged {frac:.1%}"
