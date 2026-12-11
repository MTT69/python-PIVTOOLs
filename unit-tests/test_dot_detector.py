"""The calibration dot detector (`pivtools_gui.calibration.detection.dots.detect_dots`) on synthetic renders.

Every render comes from `dot_board_render.render_board`, whose truth is the exact projection of each circle centre
and its drawing label. A returned dot must carry its true label (index, lattice, level); a wrong label is a
whole-pitch error and fails the test outright.
"""

from __future__ import annotations

import time
from contextlib import contextmanager

import cv2
import numba
import numpy as np
import pytest
from dot_board_render import render_board
from threadpoolctl import threadpool_limits

from pivtools_gui.calibration.boards import load_preset
from pivtools_gui.calibration.detection.dots import NEEDS_CLICKS, OK, detect_dots
from pivtools_gui.calibration.detection.dots.api import (
    MIN_MISS_PX,
    OUTLIER_Z,
    consistent_marks,
)
from pivtools_gui.calibration.detection.dots.find import robust_sigma

# A returned centre must lie within this distance of the projected circle centre on a clean render (1 % noise, 1 px
# blur); the outline fit's centre error on such renders is a few hundredths of a pixel.
CENTRE_TOL_PX = 0.1
# Fraction of the wholly in-frame marks a clean render must return (the frame-edge and consistency rules drop a
# few).
MIN_RECALL = 0.9


def _board(name: str) -> dict:
    """A shipped board preset, as the package ships it."""
    return load_preset(name)


def _check_against_truth(det, r) -> None:
    """Every returned dot carries its true label and lies within CENTRE_TOL_PX of its truth; recall >= MIN_RECALL."""
    truth = {
        (tuple(i), lat, lev): p
        for i, lat, lev, p in zip(
            r.index.tolist(), r.lattice, r.level, r.px, strict=True
        )
    }
    errs = []
    for p, i, lat, lev in zip(
        det.points_px, det.index.tolist(), det.lattice, det.level, strict=True
    ):
        key = (tuple(i), str(lat), int(lev))
        assert key in truth, f"wrong label {key} at {p}"
        errs.append(float(np.hypot(*(p - truth[key]))))
    assert max(errs) < CENTRE_TOL_PX, f"worst centre error {max(errs):.3f} px"
    assert len(errs) >= MIN_RECALL * len(truth), (
        f"returned {len(errs)} of {len(truth)} marks"
    )


def test_flat_preset_is_anchored_by_its_rings_with_every_label_right():
    board = _board("lavision-qr7-560-21.2")
    r = render_board(board, size=(1600, 1200), bright=False, seed=1)
    det = detect_dots(r.image, board)
    assert det.status == OK, det.reason
    assert det.anchored
    assert det.info["anchored_by"] == "rings"
    assert set(det.lattice) == {"A"} and set(det.level.tolist()) == {0}
    _check_against_truth(det, r)


def test_stepped_preset_is_anchored_by_its_rings_with_both_levels_right():
    board = _board("lavision-309-15-3")
    r = render_board(board, size=(1800, 1600), seed=2)
    det = detect_dots(r.image, board)
    assert det.status == OK, det.reason
    assert det.info["anchored_by"] == "rings" and det.info["side"] == "front"
    assert set(det.lattice) == {"A", "B"} and set(det.level.tolist()) == {0, 1}
    _check_against_truth(det, r)


# Camera tilts about x, y and the viewing axis (degrees) for the boards read by their triangle and square. Square-on the
# two levels' predictions of a fiducial all but coincide, so parallax cannot say which level it is on; the quarter and
# half turns check that nothing depends on the board being upright in the image.
FIDUCIAL_TILTS = {
    "square_on": (0.0, 0.0, 0.0),
    "tilted": (12.0, -15.0, 4.0),
    "tilted_other_way": (-10.0, 14.0, -3.0),
    "quarter_turn": (3.0, 4.0, 90.0),
    "upside_down": (-4.0, 3.0, 178.0),
}


@pytest.mark.parametrize("tilt", FIDUCIAL_TILTS)
@pytest.mark.parametrize("side", ["front", "back"])
@pytest.mark.parametrize("name", ["lavision-type-11", "lavision-type-7"])
def test_a_board_is_labelled_by_its_triangle_and_square(name, side, tilt):
    board = _board(name)
    r = render_board(
        board, size=(1800, 1700), tilt_deg=FIDUCIAL_TILTS[tilt], side=side, seed=3
    )
    det = detect_dots(r.image, board)
    assert det.status == OK, det.reason
    assert det.info["anchored_by"] == "between_site_fiducials"
    assert det.info["side"] == side
    assert set(det.level.tolist()) == {0, 1}
    _check_against_truth(det, r)


def _between_dots(r, a: tuple[int, int], b: tuple[int, int], lattice: str):
    """Pixel midway between two neighbouring dots of a lattice in a render."""
    return 0.5 * (_px(r, a, lattice) + _px(r, b, lattice))


def test_a_speck_where_the_square_should_be_is_not_taken_for_it():
    """The square is painted out and a bright speck, 5 px across to its 27, put in its place: the triangle alone cannot
    label the board, so the view asks for clicks."""
    board = _board("lavision-type-11")
    r = render_board(board, size=(1800, 1700), tilt_deg=(0.0, 0.0, 0.0), seed=3)
    x, y = np.round(_between_dots(r, (4, 4), (5, 4), "B")).astype(int)
    half = 25  # px: the square is about 27 px wide here
    img = r.image.copy()
    background = np.median(img[y - half - 10 : y - half, x - half : x + half])
    img[y - half : y + half + 1, x - half : x + half + 1] = background
    img[y - 2 : y + 3, x - 2 : x + 3] = img.max()
    img = cv2.GaussianBlur(img, (0, 0), 1.0)

    det = detect_dots(img, board)

    assert det.status == NEEDS_CLICKS, (det.status, det.info.get("side"))


def test_a_board_whose_parallax_contradicts_its_fiducials_asks_for_clicks():
    """The drawing says the triangle's level is the near one on the front; this plate has it on the far one."""
    board = _board("lavision-type-11")
    r = render_board({**board, "step_mm": -board["step_mm"]}, size=(1800, 1700), seed=3)

    det = detect_dots(r.image, board)

    assert det.status == NEEDS_CLICKS
    assert "parallax" in det.reason


def test_a_drawing_without_a_pitch_asks_for_clicks_instead_of_reading_fiducials():
    """A drawing may leave its spacing out, because three clicks label its dots alone."""
    board = _board("lavision-type-11")
    r = render_board(board, size=(1400, 1300), seed=3)

    det = detect_dots(r.image, {**board, "pitch_mm": None})

    assert det.status == NEEDS_CLICKS, (det.status, det.reason)


@pytest.mark.parametrize(("side", "seed"), [("front", 0), ("front", 4), ("back", 32)])
def test_a_triangle_a_few_pixels_wide_is_not_trusted(side, seed):
    """18 px between dots, square-on: the triangle is about 4 px wide, its direction is lost in the pixels, and each of
    these views used to come back labelled as the plate's other face."""
    board = _board("lavision-type-11")
    r = render_board(
        board, size=(270, 225), tilt_deg=(0.0, 0.0, 0.0), side=side, seed=seed
    )

    det = detect_dots(r.image, board)

    assert det.status == NEEDS_CLICKS, (det.status, det.info.get("side"))


def test_a_face_that_is_neither_front_nor_back_asks_for_clicks():
    """Which way the triangle points is known for the two faces of a plate; a drawing may name a side anything."""
    board = _board("lavision-type-11")
    r = render_board(board, size=(1400, 1300), seed=3, side="back")
    one_side = {**board, "sides": {"lid": board["sides"]["back"]}}

    det = detect_dots(r.image, one_side)

    assert det.status == NEEDS_CLICKS, (det.status, det.reason)


def _custom_board(stepped: bool) -> dict:
    """A custom dot board as the user types it: spacing, dot diameter, flat or stepped, no fiducials, no size."""
    level_a = {
        "lattice": "A",
        "offset_mm": [0.0, 0.0],
        "nx": None,
        "ny": None,
        "fiducials": [],
    }
    levels = [level_a]
    if stepped:
        levels.append(
            {
                "lattice": "B",
                "offset_mm": [5.0, 5.0],
                "nx": None,
                "ny": None,
                "fiducials": [],
            }
        )
    return {
        "kind": "stepped" if stepped else "flat",
        "pitch_mm": 10.0,
        "step_mm": 2.0 if stepped else 0.0,
        "mark": {
            "form": "dot",
            "diameter_mm": 3.0 if stepped else 4.0,
            "polarity": None,
        },
        "sides": {"front": {"levels": levels}},
    }


def _px(r, index: tuple[int, int], lattice: str = "A") -> np.ndarray:
    """Truth pixel of the mark with this drawing label."""
    row = next(
        n
        for n, (i, lat) in enumerate(zip(r.index.tolist(), r.lattice, strict=True))
        if tuple(i) == index and lat == lattice
    )
    return r.px[row]


def test_custom_board_without_clicks_needs_clicks_and_says_what_to_click():
    board = _custom_board(stepped=False)
    r = render_board(board, size=(1400, 1100), extent={"A": (16, 12)}, seed=4)
    det = detect_dots(r.image, board)
    assert det.status == NEEDS_CLICKS
    assert (
        "fiducials not found" in det.reason
        and "click the origin, a dot along +x and a dot along +y" in det.reason
    )
    assert len(det.points_px) == 0 and not det.anchored


def test_custom_flat_board_is_labelled_from_three_clicks():
    board = _custom_board(stepped=False)
    r = render_board(board, size=(1400, 1100), extent={"A": (16, 12)}, seed=4)
    clicks = {
        "origin": _px(r, (3, 4)),
        "x_axis": _px(r, (8, 4)),
        "y_axis": _px(r, (3, 9)),
        "y_axis_along": "+j",
        "origin_mm": [30.0, 40.0],
    }
    det = detect_dots(r.image, board, clicks)
    assert det.status == OK, det.reason
    assert det.info["anchored_by"] == "clicks"
    _check_against_truth(det, r)


def test_a_y_click_up_the_drawing_is_read_along_minus_j():
    """y_axis_along "-j": the y click is a dot UP the drawing (decreasing second index), so a corner origin on the
    drawing's bottom row still names both axes."""
    board = _custom_board(stepped=False)
    r = render_board(board, size=(1400, 1100), extent={"A": (16, 12)}, seed=4)
    clicks = {
        "origin": _px(r, (3, 9)),
        "x_axis": _px(r, (8, 9)),
        "y_axis": _px(r, (3, 4)),
        "y_axis_along": "-j",
        "origin_mm": [30.0, 90.0],
    }
    det = detect_dots(r.image, board, clicks)
    assert det.status == OK, det.reason
    _check_against_truth(det, r)


def test_custom_stepped_board_is_labelled_from_three_clicks_with_both_levels_right():
    board = _custom_board(stepped=True)
    r = render_board(
        board, size=(1500, 1400), extent={"A": (15, 15), "B": (14, 14)}, seed=5
    )
    clicks = {
        "origin": _px(r, (2, 2)),
        "x_axis": _px(r, (6, 2)),
        "y_axis": _px(r, (2, 6)),
        "y_axis_along": "+j",
        "origin_mm": [20.0, 20.0],
        "clicked_level": "peak",
        "side": "front",
    }
    det = detect_dots(r.image, board, clicks)
    assert det.status == OK, det.reason
    assert set(det.level.tolist()) == {0, 1}
    _check_against_truth(det, r)


def test_preset_whose_rings_are_not_visible_names_the_missing_fiducials():
    board = _board("lavision-qr7-560-21.2")
    r = render_board(board, size=(1600, 1200), bright=False, rings_as_dots=True, seed=1)
    det = detect_dots(r.image, board)
    assert det.status == NEEDS_CLICKS
    assert det.reason.startswith(
        "fiducials not found or not matching the drawing (0 rings seen"
    )
    assert len(det.points_px) == 0


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16], ids=["8-bit", "16-bit"])
def test_eight_and_sixteen_bit_images_are_both_detected(dtype):
    board = _board("lavision-qr7-560-21.2")
    r = render_board(board, size=(1600, 1200), bright=False, dtype=dtype, seed=6)
    det = detect_dots(r.image, board)
    assert det.status == OK, det.reason
    _check_against_truth(det, r)


def test_a_float_image_of_the_same_values_gives_the_same_result():
    board = _board("lavision-qr7-560-21.2")
    r = render_board(board, size=(1600, 1200), bright=False, seed=6)
    a = detect_dots(r.image, board)
    b = detect_dots(r.image.astype(np.float32), board)
    assert a.status == b.status == OK
    np.testing.assert_array_equal(a.points_px, b.points_px)
    np.testing.assert_array_equal(a.index, b.index)


def _same(a, b) -> None:
    assert (a.status, a.reason, a.anchored) == (b.status, b.reason, b.anchored)
    for name in ("points_px", "index", "lattice", "level", "sigma_px"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)


def test_two_threads_detecting_at_once_give_the_serial_results():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    jobs = [
        (
            _board("lavision-309-15-3"),
            render_board(_board("lavision-309-15-3"), size=(1800, 1600), seed=2).image,
        ),
        (
            _board("lavision-type-11"),
            render_board(_board("lavision-type-11"), size=(1400, 1300), seed=3).image,
        ),
    ]
    serial = [detect_dots(img, board) for board, img in jobs]
    start = threading.Barrier(len(jobs))

    def run(job):
        start.wait()
        return detect_dots(job[1], job[0])

    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        concurrent = list(ex.map(run, jobs))
    for a, b in zip(serial, concurrent, strict=True):
        assert a.status == OK, a.reason
        _same(a, b)


def test_an_image_that_is_not_two_dimensional_is_refused_by_name():
    board = _board("lavision-qr7-560-21.2")
    det = detect_dots(np.zeros((10, 10, 3), np.uint8), board)
    assert det.status == "refused" and det.reason == "the image is not two-dimensional"


def test_a_board_that_is_not_a_drawing_dict_is_a_caller_error():
    with pytest.raises(ValueError, match="board must be a board drawing dict"):
        detect_dots(np.zeros((10, 10), np.uint8), None)


def test_clicks_missing_the_stepped_keys_are_a_caller_error():
    board = _board("lavision-309-15-3")
    with pytest.raises(ValueError, match=r"clicks lack \['clicked_level', 'side'\]"):
        detect_dots(
            np.zeros((10, 10), np.uint8),
            board,
            {
                "origin": (0, 0),
                "x_axis": (1, 0),
                "y_axis": (0, 1),
                "y_axis_along": "+j",
            },
        )


@pytest.mark.parametrize("along", ["down", ["+j"], None])
def test_a_y_click_sense_that_is_not_plus_or_minus_j_is_a_caller_error(along):
    board = _custom_board(stepped=False)
    clicks = {
        "origin": (0, 0),
        "x_axis": (1, 0),
        "y_axis": (0, 1),
        "y_axis_along": along,
    }
    with pytest.raises(
        ValueError, match=r"y_axis_along must be one of \['\+j', '-j'\]"
    ):
        detect_dots(np.zeros((10, 10), np.uint8), board, clicks)


def test_an_image_with_no_board_in_it_is_refused_by_name():
    board = _board("lavision-qr7-560-21.2")
    rng = np.random.default_rng(7)
    img = rng.integers(400, 600, size=(600, 800)).astype(np.uint16)
    det = detect_dots(img, board)
    assert (det.status, det.reason) == ("refused", "no lattice of marks was found")
    assert len(det.points_px) == 0


# The detector's time budget: one 25 MP view on one thread (OpenCV, numba and BLAS each pinned to one).
SINGLE_THREAD_BUDGET_S = 5.0
SIZE_25MP = (5800, 4350)
# The budget is judged on the median of three timed runs: one run slowed by other load on a shared machine does not
# fail the test, a detector that is slow on most runs does. Under two or more xdist workers the load is the suite
# itself on every run, so the ``timing`` marker skips the test there (see conftest.py).
TIMED_RUNS = 3
WARM_UP_CROP = (
    slice(0, 1200),
    slice(0, 1600),
)  # a small view that compiles or loads every kernel first


@contextmanager
def _one_thread():
    """Pin OpenCV, numba and the BLAS pools to one thread; restore them after."""
    cv_before, nb_before = cv2.getNumThreads(), numba.get_num_threads()
    cv2.setNumThreads(1)
    numba.set_num_threads(1)
    try:
        with threadpool_limits(1):
            yield
    finally:
        cv2.setNumThreads(cv_before)
        numba.set_num_threads(nb_before)


@pytest.mark.slow
@pytest.mark.timing
@pytest.mark.parametrize(
    ("name", "bright"),
    [
        ("lavision-qr7-560-21.2", False),
        ("lavision-309-15-3", None),
        ("lavision-type-11", None),
    ],
)
def test_a_25_megapixel_view_is_detected_within_the_single_thread_budget(name, bright):
    board = _board(name)
    r = render_board(board, size=SIZE_25MP, bright=bright, seed=11)
    times = []
    with _one_thread():
        detect_dots(r.image[WARM_UP_CROP], board)
        for _ in range(TIMED_RUNS):
            t = time.perf_counter()
            det = detect_dots(r.image, board)
            times.append(time.perf_counter() - t)
    assert det.status == OK, det.reason
    elapsed = float(np.median(times))
    assert elapsed <= SINGLE_THREAD_BUDGET_S, (
        f"median {elapsed:.2f} s on one thread (runs {[round(s, 2) for s in times]})"
    )


def _modified_z(v: float, vals: np.ndarray) -> float:
    """The consistency check's relative score of a miss among the view's misses."""
    return (v - np.median(vals)) / robust_sigma(vals)


def test_the_consistency_check_keeps_a_mark_missed_by_less_than_the_floor():
    """On a clean view every leave-one-out miss is tiny, so a miss well inside the noise
    level can still be an outlier among them; the check keeps it. A miss above the floor
    that is also an outlier is still dropped, and a mark with no prediction is dropped."""
    loo = {(i, 0): float(v) for i, v in enumerate(np.linspace(0.01, 0.03, 40))}
    small, large = 0.9 * MIN_MISS_PX, 1.5 * MIN_MISS_PX
    loo[(100, 0)] = small
    loo[(101, 0)] = large
    loo[(102, 0)] = float("nan")
    vals = np.array([v for v in loo.values() if np.isfinite(v)])
    assert _modified_z(small, vals) > OUTLIER_Z  # the relative test alone drops it
    assert _modified_z(large, vals) > OUTLIER_Z

    kept = consistent_marks(loo)

    assert (100, 0) in kept
    assert (101, 0) not in kept
    assert (102, 0) not in kept
    assert set(kept) == {k for k in loo if k[0] < 40} | {(100, 0)}
