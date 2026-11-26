"""The ensemble path with no-data (NaN) pixels.

The C accumulators leave a pixel that is NaN in either frame out of every weighted
buffer and of the window means (the support common to both frames); windows with no
missing pixel are unchanged bit for bit. Python carries per-pixel counts with the warp
sums, takes the mean images over the pairs with data, and at finalize drops windows with
too little data; the others keep the full-window envelopes.
"""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from pivtools_cli.piv.piv_backend.base import CrossCorrelator
from pivtools_cli.piv.piv_backend.cpu_ensemble import _sum_with_data
from pivtools_cli.piv.piv_backend.cpu_instantaneous import bulkxcorr2d_library_path
from pivtools_cli.piv.piv_backend.no_data import mean_over_frames_with_data
from pivtools_cli.piv.piv_backend.single_pass_accumulator import (
    _common_validity,
    _window_missing_counts,
)

FRAME = (96, 96)
WINDOW = (32, 32)
CENTRES = np.array([15.5, 31.5, 47.5, 63.5, 79.5], np.float32)
N_PAIRS = 4
# Window (row, col) on the grid holed with NaN, and the NaN block within the frame.
HOLED = (0, 4)
NAN_ROWS, NAN_COLS = slice(0, 32), slice(90, 96)
# The C plane against the float64 NumPy reference, relative to its largest value.
PLANE_RTOL = 1e-4

_F32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
_I32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")


@pytest.fixture(scope="module")
def lib():
    handle = ctypes.CDLL(bulkxcorr2d_library_path())
    handle.bulkxcorr2d_accumulate_triple.restype = ctypes.c_ubyte
    handle.bulkxcorr2d_accumulate_triple.argtypes = (
        [_F32, _F32, _F32, _I32, ctypes.c_int, _F32, _F32, _I32]
        + [_F32] * 4
        + [_I32, _I32, ctypes.c_int, ctypes.c_int]
        + [_F32] * 3
    )
    handle.bulkxcorr2d_accumulate.restype = ctypes.c_ubyte
    handle.bulkxcorr2d_accumulate.argtypes = [
        _F32,
        _F32,
        _F32,
        _I32,
        ctypes.c_int,
        _F32,
        _F32,
        _I32,
        _F32,
        _F32,
        _I32,
        _I32,
        _F32,
    ]
    return handle


def _stacks(seed=5):
    rng = np.random.default_rng(seed)
    a = rng.gamma(2.0, 40.0, (N_PAIRS, *FRAME)).astype(np.float32)
    b = np.roll(a, (1, 2), axis=(1, 2)) + rng.normal(0, 3, a.shape).astype(np.float32)
    return np.ascontiguousarray(a), np.ascontiguousarray(b.astype(np.float32))


def _holed(stack):
    out = stack.copy()
    out[:, NAN_ROWS, NAN_COLS] = np.nan
    return out


def _windows_without_nan() -> np.ndarray:
    """Windows of the grid whose pixel block misses the NaN block."""
    nan = np.zeros(FRAME, bool)
    nan[NAN_ROWS, NAN_COLS] = True
    out = np.ones((len(CENTRES), len(CENTRES)), bool)
    for jj, cy in enumerate(CENTRES):
        r0 = int(np.floor(cy - (WINDOW[0] - 1) / 2 + 0.5))
        for ii, cx in enumerate(CENTRES):
            c0 = int(np.floor(cx - (WINDOW[1] - 1) / 2 + 0.5))
            out[jj, ii] = not nan[r0 : r0 + WINDOW[0], c0 : c0 + WINDOW[1]].any()
    return out


def _taper():
    return np.ascontiguousarray(
        CrossCorrelator._window_weight_fun(WINDOW, "gaussian"), np.float32
    )


def _triple(lib, a, b, mean_subtract, per_pair_norm=0):
    n = len(CENTRES)
    out = [np.zeros(n * n * WINDOW[0] * WINDOW[1], np.float32) for _ in range(3)]
    w = _taper()
    rc = lib.bulkxcorr2d_accumulate_triple(
        a,
        b,
        np.zeros(n * n, np.float32),
        np.array(FRAME, np.int32),
        N_PAIRS,
        CENTRES,
        CENTRES,
        np.array([n, n], np.int32),
        w,
        w,
        w,
        w,
        np.array(WINDOW, np.int32),
        np.array(WINDOW, np.int32),
        mean_subtract,
        per_pair_norm,
        *out,
    )
    assert rc == 0
    return [o.reshape(n, n, *WINDOW) for o in out]


def _reference_ab(a, b, jj, ii, mean_subtract):
    """Sum over pairs of the circular correlation of the common-support windows."""
    r0 = int(np.floor(CENTRES[jj] - (WINDOW[0] - 1) / 2 + 0.5))
    c0 = int(np.floor(CENTRES[ii] - (WINDOW[1] - 1) / 2 + 0.5))
    w = _taper().astype(np.float64)
    total = np.zeros(WINDOW)
    for n in range(N_PAIRS):
        wa = a[n, r0 : r0 + WINDOW[0], c0 : c0 + WINDOW[1]].astype(np.float64)
        wb = b[n, r0 : r0 + WINDOW[0], c0 : c0 + WINDOW[1]].astype(np.float64)
        v = np.isfinite(wa) & np.isfinite(wb)
        sw = w * v
        ma = (sw * np.nan_to_num(wa)).sum() / sw.sum() if mean_subtract else 0.0
        mb = (sw * np.nan_to_num(wb)).sum() / sw.sum() if mean_subtract else 0.0
        pa = np.where(v, (np.nan_to_num(wa) - ma) * w, 0.0)
        pb = np.where(v, (np.nan_to_num(wb) - mb) * w, 0.0)
        c = np.fft.ifft2(np.fft.fft2(pb) * np.conj(np.fft.fft2(pa))).real
        total += np.fft.fftshift(c)  # the ensemble planes are not divided by numel
    return total


@pytest.mark.parametrize("mean_subtract", [0, 1], ids=["raw", "window_mean"])
def test_triple_accumulator_correlates_the_common_support(lib, mean_subtract):
    """No NaN reaches the planes; windows without missing pixels are bit-identical
    to the NaN-free run; the holed window's AB plane matches the reference built
    from the pixels valid in both frames (means over that support)."""
    a, b = _stacks()
    clean = _triple(lib, a, b, mean_subtract)
    ah = _holed(a)
    holed = _triple(lib, ah, b, mean_subtract)
    keep = _windows_without_nan()
    assert (~keep).sum() == 2, "the NaN block should reach windows (0, 4) and (1, 4)"
    for c_plane, h_plane in zip(clean, holed, strict=True):
        assert np.isfinite(h_plane).all()
        np.testing.assert_array_equal(h_plane[keep], c_plane[keep])
    ref = _reference_ab(ah, b, *HOLED, mean_subtract)
    got = holed[0][HOLED].astype(np.float64)
    assert np.max(np.abs(got - ref)) <= PLANE_RTOL * np.max(np.abs(ref))


def test_a_window_with_no_valid_pixel_adds_nothing_under_per_pair_norm(lib):
    """A window missing in full has zero energy: under per-pair normalisation it is
    skipped (the guard also refuses a NaN energy), and its planes stay zero."""
    a, b = _stacks()
    a[:, 0:32, 64:96] = np.nan
    planes = _triple(lib, a, b, mean_subtract=1, per_pair_norm=1)
    for p in planes:
        assert np.isfinite(p).all()
        assert not p[HOLED].any()


def test_single_accumulator_leaves_no_data_out(lib):
    """The plain accumulator (stereo self-calibration) zeroes no-data pixels in both
    windows: finite planes, other windows bit-identical."""
    a, b = _stacks()
    n = len(CENTRES)
    w = _taper()

    def run(x, y):
        out = np.zeros(n * n * WINDOW[0] * WINDOW[1], np.float32)
        rc = lib.bulkxcorr2d_accumulate(
            x,
            y,
            np.zeros(n * n, np.float32),
            np.array(FRAME, np.int32),
            N_PAIRS,
            CENTRES,
            CENTRES,
            np.array([n, n], np.int32),
            w,
            w,
            np.array(WINDOW, np.int32),
            np.array(WINDOW, np.int32),
            out,
        )
        assert rc == 0
        return out.reshape(n, n, *WINDOW)

    clean, holed = run(a, b), run(_holed(a), b)
    keep = _windows_without_nan()
    assert np.isfinite(holed).all()
    np.testing.assert_array_equal(holed[keep], clean[keep])


def test_warp_sums_count_the_frames_with_data():
    frames = np.ones((3, 2, 2), np.float32)
    frames[0, 0, 0] = np.nan
    frames[:, 1, 1] = np.nan
    total, count = _sum_with_data(frames)
    np.testing.assert_array_equal(count, [[2, 3], [3, 0]])
    np.testing.assert_array_equal(total, [[2, 3], [3, 0]])
    mean = mean_over_frames_with_data(total, count)
    np.testing.assert_array_equal(mean[[0, 0, 1], [0, 1, 0]], [1.0, 1.0, 1.0])
    assert np.isnan(mean[1, 1])


def test_pixels_with_data_in_only_some_pairs_are_refused():
    n = 4
    count_a = np.full((3, 3), n, np.int32)
    count_b = count_a.copy()
    count_a[0, 0] = 0
    valid = _common_validity(count_a, count_b, n, pass_idx=0)
    assert not valid[0, 0] and valid[1:, 1:].all()
    count_b[2, 2] = 3
    with pytest.raises(ValueError, match="Pass 1: 1 pixels have data in some"):
        _common_validity(count_a, count_b, n, pass_idx=0)


def test_window_missing_counts_match_a_direct_count():
    rng = np.random.default_rng(3)
    valid = rng.random(FRAME) > 0.1
    counts = _window_missing_counts(valid, CENTRES, CENTRES, WINDOW)
    for jj, cy in enumerate(CENTRES):
        r0 = int(np.floor(cy - (WINDOW[0] - 1) / 2 + 0.5))
        for ii, cx in enumerate(CENTRES):
            c0 = int(np.floor(cx - (WINDOW[1] - 1) / 2 + 0.5))
            block = valid[r0 : r0 + WINDOW[0], c0 : c0 + WINDOW[1]]
            assert counts[jj, ii] == (~block).sum()


def test_window_missing_counts_place_windows_like_the_c_correlator():
    """The C correlator gets float32 centres and places a window at
    floor(c - (N - 1) / 2 + 0.5) in float arithmetic. A float64 centre just below a
    pixel boundary rounds up in float32, so the count must use the float32 centre."""
    centre = 15.99999999  # float32(centre) == 16.0
    valid = np.ones((64, 64), bool)
    valid[:, 0] = False  # a float64 placement starts its window on this column
    counts = _window_missing_counts(
        valid, np.array([centre]), np.array([centre]), WINDOW
    )
    assert counts[0, 0] == 0


SINGLE_FRAME = (128, 128)
SINGLE_A, SINGLE_SUM = (8, 8), (32, 32)
WALL_ROWS = 12  # rows 0-11 of the frame have no data


def _single_mode_accumulator(tmp_path):
    import tifffile
    from accuracy_fields import template_config

    from pivtools_cli.piv.piv_backend.single_pass_accumulator import (
        SinglePassAccumulator,
    )
    from pivtools_core.config import Config

    src = tmp_path / "src"
    src.mkdir()
    rng = np.random.default_rng(1)
    for f in "AB":
        frame = rng.integers(0, 4000, SINGLE_FRAME).astype(np.uint16)
        tifffile.imwrite(src / f"B00001_{f}.tif", frame)
    path = template_config(
        tmp_path,
        src,
        1,
        {
            "processing": {"instantaneous": False, "ensemble": True},
            "ensemble_piv": {
                "window_size": [list(SINGLE_A)],
                "overlap": [50],
                "type": ["single"],
                "runs": [1],
                "sum_window": list(SINGLE_SUM),
            },
        },
    )
    return SinglePassAccumulator(Config(path=str(path)), 1)


def test_single_mode_counts_missing_pixels_over_the_frame_a_window(tmp_path):
    """A vector is dropped when over a quarter of its own 8 x 8 frame-A window has
    no data; a vector whose 32 x 32 sum window reaches the band but whose frame-A
    window is clean is kept (it is correlated on the pixels both frames have)."""
    from pivtools_core.window_utils import compute_window_centers_single_mode

    acc = _single_mode_accumulator(tmp_path)
    valid = np.ones(SINGLE_FRAME, bool)
    valid[:WALL_ROWS, :] = False
    drop = acc._no_data_windows(0, valid, SINGLE_A)
    grid = compute_window_centers_single_mode(
        image_shape=SINGLE_FRAME,
        window_size=SINGLE_A,
        sum_window=SINGLE_SUM,
        overlap=50,
        validate=True,
    )
    image_y = np.asarray(grid.win_ctrs_y) - grid.padding[0]
    # Frame-A rows of each vector: the 8 pixel rows centred on its centre.
    a_top = np.floor(image_y - (SINGLE_A[0] - 1) / 2 + 0.5).astype(int)
    missing_rows = np.clip(WALL_ROWS - np.maximum(a_top, 0), 0, SINGLE_A[0])
    missing_rows -= np.clip(-a_top, 0, None)  # rows in the padding are data
    want_row = missing_rows * SINGLE_A[1] > 0.25 * SINGLE_A[0] * SINGLE_A[1]
    want = np.repeat(want_row[:, None], len(grid.win_ctrs_x), axis=1)
    np.testing.assert_array_equal(drop.reshape(want.shape), want)
    sum_top = image_y - (SINGLE_SUM[0] - 1) / 2
    reaches_wall = (sum_top < WALL_ROWS) & ~want_row
    assert reaches_wall.any(), "no kept vector has its sum window in the band"


def test_reason_7_labels_name_the_missing_fraction_limit():
    from pivtools_cli.piv.piv_backend.nan_reason_codes import (
        NAN_NO_DATA,
        NAN_REASON_LABELS,
    )
    from pivtools_cli.piv.piv_backend.single_pass_accumulator import (
        ENSEMBLE_NAN_REASON_LABELS,
    )
    from pivtools_core.config import MAX_MISSING_FRACTION, MAX_MISSING_PERCENT

    assert MAX_MISSING_PERCENT == f"{MAX_MISSING_FRACTION * 100:g} %"
    for labels in (NAN_REASON_LABELS, ENSEMBLE_NAN_REASON_LABELS):
        label = labels[NAN_NO_DATA]
        assert f"over {MAX_MISSING_PERCENT} of the window" in label, label
        assert label.endswith("outside the frame or under the mask"), label


def test_a_pass_without_its_vector_mask_is_refused():
    from pivtools_cli.piv.piv_backend.base import pass_vector_mask

    masks = [np.zeros((2, 2), bool)]
    assert pass_vector_mask(masks, 0) is masks[0]
    assert pass_vector_mask([], 3) is None
    assert pass_vector_mask(None, 3) is None
    with pytest.raises(ValueError, match="pass 2 has none"):
        pass_vector_mask(masks, 1)
