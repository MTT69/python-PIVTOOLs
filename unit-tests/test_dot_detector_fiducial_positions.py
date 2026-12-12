"""Where the dot detector found each fiducial it labelled a view with (`DotDetection.fiducials`).

The calibration overlay draws these marks so the user can see the fiducials were read. Every render comes from
`dot_board_render.render_board`, which records the exact projection of each fiducial's drawing position: a ring's
circle centre, the middle of a triangle's or square's extent. A recorded fiducial must be one the render drew, of the
same form and level, near its true pixel; a view the fiducials did not label records none.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from dot_board_render import render_board

from pivtools_gui.calibration.boards import load_preset
from pivtools_gui.calibration.detection.base import DetectionResult
from pivtools_gui.calibration.detection.dot_board import (
    DotBoardDetector,
    DotBoardParams,
)
from pivtools_gui.calibration.detection.dots import (
    NEEDS_CLICKS,
    OK,
    Fiducial,
    detect_dots,
)

# A ring's recorded place is its outline-fit centre, which on a clean render (1 % noise, 1 px blur) is within a few
# hundredths of a pixel of the projected circle centre, as for a dot (test_dot_detector.CENTRE_TOL_PX).
RING_TOL_PX = 0.1
# A triangle's or square's recorded place is the middle of its pixel region's extent along the board axes. The region
# is the set of whole pixels beyond half the mark's contrast, so each end of the extent is a pixel centre, up to half a
# pixel from the true edge, and the middle of two such ends is within half a pixel of the truth: a square's is.
SQUARE_TOL_PX = 0.5
# A triangle's tip narrows below a pixel, so after the blur its last pixel or two fall under the half-contrast
# threshold: the extent is short at the tip end only and its middle moves toward the base. Over the 20 views of
# test_dot_detector's triangle-and-square test the largest miss was 1.26 px, on a triangle about 27 px tall.
TRIANGLE_TOL_PX = 1.5
TOL_PX = {
    "opencircle": RING_TOL_PX,
    "rectangle": SQUARE_TOL_PX,
    "triangle": TRIANGLE_TOL_PX,
}

# The views of test_dot_detector.test_a_board_is_labelled_by_its_triangle_and_square, front and back.
BETWEEN_SITE_VIEWS = {
    "square_on": (0.0, 0.0, 0.0),
    "tilted": (12.0, -15.0, 4.0),
    "upside_down": (-4.0, 3.0, 178.0),
}
RENDER_SIZE = (1800, 1700)
RENDER_SEED = 3


def _matched(det, r) -> None:
    """Every recorded fiducial is a drawn one of the same form and level, within its form's tolerance (``TOL_PX``) of
    its true pixel."""
    assert all(isinstance(f, Fiducial) for f in det.fiducials)
    for f in det.fiducials:
        d = np.hypot(r.fiducial_px[:, 0] - f.x, r.fiducial_px[:, 1] - f.y)
        k = int(np.argmin(d))
        assert d[k] < TOL_PX[f.kind], (
            f"{f} is {d[k]:.3f} px from the nearest drawn fiducial"
        )
        assert str(r.fiducial_kind[k]) == f.kind, (f, r.fiducial_kind[k])
        assert int(r.fiducial_level[k]) == f.level, (f, r.fiducial_level[k])


@pytest.mark.parametrize("tilt", BETWEEN_SITE_VIEWS)
@pytest.mark.parametrize("side", ["front", "back"])
@pytest.mark.parametrize("name", ["lavision-type-11", "lavision-type-7"])
def test_a_triangle_and_square_board_records_both_marks_where_they_were_drawn(
    name, side, tilt
):
    board = load_preset(name)
    r = render_board(
        board,
        size=RENDER_SIZE,
        tilt_deg=BETWEEN_SITE_VIEWS[tilt],
        side=side,
        seed=RENDER_SEED,
    )
    det = detect_dots(r.image, board)
    assert det.status == OK, det.reason
    assert det.info["anchored_by"] == "between_site_fiducials"
    assert sorted(f.kind for f in det.fiducials) == ["rectangle", "triangle"]
    _matched(det, r)


@pytest.mark.parametrize(
    ("name", "size", "bright", "seed"),
    [
        ("lavision-qr7-560-21.2", (1600, 1200), False, 1),
        ("lavision-309-15-3", (1800, 1600), None, 2),
    ],
    ids=["flat_qr7", "stepped_309-15-3"],
)
def test_a_ring_board_records_its_ring_centres(name, size, bright, seed):
    board = load_preset(name)
    r = render_board(board, size=size, bright=bright, seed=seed)
    det = detect_dots(r.image, board)
    assert det.status == OK, det.reason
    assert det.info["anchored_by"] == "rings"
    assert {f.kind for f in det.fiducials} == {"opencircle"}
    # every ring whose centre was fitted, and no other
    assert len(det.fiducials) == len(
        [v for v in det.info["ring_fits"].values() if v == "ok"]
    )
    assert len(det.fiducials) >= 2
    _matched(det, r)


def _px(r, index: tuple[int, int], lattice: str = "A") -> list[float]:
    """Truth pixel of the mark with this drawing label."""
    row = next(
        n
        for n, (i, lat) in enumerate(zip(r.index.tolist(), r.lattice, strict=True))
        if tuple(i) == index and lat == lattice
    )
    return [float(v) for v in r.px[row]]


def _clicks(r, pitch_mm: float, stepped: bool) -> dict:
    """Clicks on lattice A dots (3, 3), (7, 3) and (3, 7) whose origin_mm gives every dot its drawing label."""
    clicks = {
        "origin": _px(r, (3, 3)),
        "x_axis": _px(r, (7, 3)),
        "y_axis": _px(r, (3, 7)),
        "y_axis_along": "+j",
        "origin_mm": [3 * pitch_mm, 3 * pitch_mm],
    }
    if stepped:
        clicks.update(clicked_level="peak", side="front")
    return clicks


def _without_the_square(r) -> np.ndarray:
    """The square-on Type 11 render with its square painted out to the board level around it (the triangle stays)."""
    sq = r.fiducial_px[list(r.fiducial_kind).index("rectangle")]
    x, y = np.round(sq).astype(int)
    half = 25  # px: the square is about 27 px wide here
    img = r.image.copy()
    background = np.median(img[y - half - 10 : y - half, x - half : x + half])
    img[y - half : y + half + 1, x - half : x + half + 1] = background
    return cv2.GaussianBlur(img, (0, 0), 1.0)


def test_a_view_whose_square_is_not_read_records_no_fiducial():
    board = load_preset("lavision-type-11")
    r = render_board(
        board, size=RENDER_SIZE, tilt_deg=(0.0, 0.0, 0.0), seed=RENDER_SEED
    )
    det = detect_dots(_without_the_square(r), board)
    assert det.status == NEEDS_CLICKS
    assert det.fiducials == ()


def test_a_view_labelled_by_clicks_alone_records_none_of_the_marks_it_read():
    """The triangle is still in the image and is read, but without the square it labels nothing: the clicks do, and the
    view records no fiducial."""
    board = load_preset("lavision-type-11")
    r = render_board(
        board, size=RENDER_SIZE, tilt_deg=(0.0, 0.0, 0.0), seed=RENDER_SEED
    )
    det = detect_dots(
        _without_the_square(r), board, _clicks(r, board["pitch_mm"], stepped=True)
    )
    assert det.status == OK, det.reason
    assert det.info["anchored_by"] == "clicks"
    assert "asym" in str(det.info["between_site"]["observed"])  # the triangle was read
    assert det.fiducials == ()


def test_a_ring_board_whose_rings_are_hidden_and_clicked_records_none():
    board = load_preset("lavision-qr7-560-21.2")
    r = render_board(board, size=(1600, 1200), bright=False, rings_as_dots=True, seed=1)
    det = detect_dots(r.image, board, _clicks(r, board["pitch_mm"], stepped=False))
    assert det.status == OK, det.reason
    assert det.info["anchored_by"] == "clicks"
    assert det.fiducials == ()


@pytest.mark.parametrize(
    ("name", "size", "bright", "seed", "stepped", "read_by"),
    [
        ("lavision-qr7-560-21.2", (1600, 1200), False, 1, False, "rings"),
        (
            "lavision-type-11",
            RENDER_SIZE,
            None,
            RENDER_SEED,
            True,
            "between site fiducials",
        ),
    ],
    ids=["rings", "triangle_and_square"],
)
def test_clicks_that_agree_with_the_fiducials_keep_the_fiducials(
    name, size, bright, seed, stepped, read_by
):
    board = load_preset(name)
    r = render_board(
        board, size=size, bright=bright, seed=seed, tilt_deg=(0.0, 0.0, 0.0)
    )
    alone = detect_dots(r.image, board)
    det = detect_dots(r.image, board, _clicks(r, board["pitch_mm"], stepped))
    assert det.status == OK, det.reason
    assert det.info["anchored_by"] == f"clicks (agrees with {read_by})"
    assert det.fiducials == alone.fiducials != ()


def test_the_board_detector_result_carries_the_fiducials_and_what_anchored():
    """``diagnostics`` is stripped before storage and the frontend, so the fiducials are a field of their own."""
    board = load_preset("lavision-type-7")
    r = render_board(
        board, size=RENDER_SIZE, tilt_deg=(0.0, 0.0, 0.0), seed=RENDER_SEED
    )
    res = DotBoardDetector(DotBoardParams(board)).detect(r.image)
    assert res.status == OK, res.reason
    assert res.anchored_by == "between_site_fiducials"
    assert isinstance(res.fiducials, tuple) and len(res.fiducials) == 2
    assert res.fiducials == detect_dots(r.image, board).fiducials


def test_a_result_built_without_fiducials_has_none_and_refuses_anything_else():
    bare = DetectionResult(
        success=False,
        board_type="dotboard",
        image_points=np.empty((0, 2)),
        board_local_points=np.empty((0, 3)),
    )
    assert bare.fiducials == ()
    with pytest.raises(ValueError, match="fiducials"):
        DetectionResult(
            success=False,
            board_type="dotboard",
            image_points=np.empty((0, 2)),
            board_local_points=np.empty((0, 3)),
            fiducials=({"kind": "triangle", "x": 1.0, "y": 2.0, "level": 0},),
        )


def test_a_view_that_is_not_ok_cannot_carry_fiducials():
    """Only fiducials that labelled a view are listed, and a view that is not ok was not labelled."""
    with pytest.raises(ValueError, match="fiducials"):
        DetectionResult(
            success=False,
            board_type="stepped",
            image_points=np.empty((0, 2)),
            board_local_points=np.empty((0, 3)),
            status=NEEDS_CLICKS,
            reason="fiducials not found: click",
            fiducials=(Fiducial("opencircle", 1.0, 2.0, 0),),
        )
