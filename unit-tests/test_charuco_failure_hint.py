#!/usr/bin/env python3
"""
test_charuco_failure_hint.py

A failed ChArUco detection says WHY: wrong dictionary, wrong squares count, or no
markers at all.

Background: ``CharucoBoardDetector.detect`` discarded the marker ids and a failure
returned only ``{"n_corners": 0}``, so the GUI showed a bare "board not detected"
whether the dictionary, the board size or the image was wrong.
``diagnose_failure`` (run on the single-frame failure path only) re-detects the
markers and names the likely cause; detect_datum puts the hint in its ``error``
text.

Images are rendered per module by the repo's synthetic ChArUco generator
(``pivtools_cli/generate_synthetic_charuco.py``): one view of the detector's default
10x7 DICT_4X4_1000 board, and one of the same board printed with DICT_5X5_100.

Usage:
    pytest unit-tests/test_charuco_failure_hint.py -v
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from flask import Flask

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pivtools_gui.calibration.app.views as V  # noqa: E402
from pivtools_cli.generate_synthetic_charuco import (  # noqa: E402
    ARUCO_DICT_ID,
    SQUARE_SIZE,
    SQUARES_H,
    SQUARES_V,
    generate_charuco_images,
)
from pivtools_cli.synthetic_calibration_common import (  # noqa: E402
    make_camera_matrix,
    make_poses,
)
from pivtools_gui.calibration.detection.charuco import (  # noqa: E402
    GUI_ARUCO_DICTS,
    CharucoBoardDetector,
    CharucoParams,
)

RENDER_PX = 600


def _render_view(out: Path, dict_id: int) -> np.ndarray:
    """One synthetic view of the generator's 10x7 board printed with ``dict_id``."""
    cam = make_camera_matrix(RENDER_PX, RENDER_PX)
    board_w = SQUARES_H * SQUARE_SIZE
    centre = np.array([board_w / 2, SQUARES_V * SQUARE_SIZE / 2, 0.0])
    poses = make_poses(1, centre, cam[0, 0], RENDER_PX, board_w)
    generate_charuco_images(out, cam, poses, RENDER_PX, RENDER_PX, dict_id=dict_id)
    img = cv2.imread(str(out / "calib00001.png"), cv2.IMREAD_GRAYSCALE)
    assert img is not None, f"generator wrote no image into {out}"
    return img


@pytest.fixture(scope="module")
def default_board_image(tmp_path_factory) -> np.ndarray:
    """The board the detector's default parameters expect (10x7, DICT_4X4_1000)."""
    return _render_view(tmp_path_factory.mktemp("charuco4x4"), ARUCO_DICT_ID)


@pytest.fixture(scope="module")
def dict5x5_image(tmp_path_factory) -> np.ndarray:
    """The same 10x7 board printed with DICT_5X5_100."""
    return _render_view(tmp_path_factory.mktemp("charuco5x5"), cv2.aruco.DICT_5X5_100)


def _diagnose(params: CharucoParams, img: np.ndarray) -> dict:
    detector = CharucoBoardDetector(params)
    det = detector.detect(img)
    assert not det.success
    return detector.diagnose_failure(img, det)


def test_gui_dictionary_list_has_twelve_entries():
    assert len(GUI_ARUCO_DICTS) == 12


def test_control_default_board_view_detects(default_board_image):
    """Without this, a detector that always fails would satisfy the tests below."""
    assert CharucoBoardDetector(CharucoParams()).detect(default_board_image).success


def test_wrong_dictionary_names_the_right_one(dict5x5_image):
    diag = _diagnose(CharucoParams(), dict5x5_image)
    assert diag["n_markers"] == 0
    assert diag["marker_ids_max"] is None
    # A 10x7 board uses marker ids 0..34. DICT_5X5_50 holds the same first 50
    # markers as DICT_5X5_100, so the smallest dictionary that holds them all is
    # named; configuring it detects the board.
    assert diag["hint"] == (
        "no markers with DICT_4X4_1000; 35 found with DICT_5X5_50 — check the dictionary"
    )
    # The hint is actionable: the named dictionary detects the board.
    fixed = CharucoBoardDetector(CharucoParams(aruco_dict="DICT_5X5_50"))
    assert fixed.detect(dict5x5_image).success


def test_wrong_squares_count_gives_board_size_hint(default_board_image):
    diag = _diagnose(CharucoParams(squares_h=6, squares_v=5), default_board_image)
    assert diag["n_markers"] > 0
    assert diag["marker_ids_max"] >= 15
    assert diag["hint"] == (
        f"marker IDs up to {diag['marker_ids_max']} found but a 6x5 board has only "
        f"15 markers — check the squares count"
    )


def test_blank_image_found_nothing():
    diag = _diagnose(CharucoParams(), np.full((400, 400), 255, dtype=np.uint8))
    assert diag["n_markers"] == 0
    assert diag["hint"] == "no ArUco markers found (tried 12 dictionaries)"


class _PlanarConfig:
    """A config naming one calibration source, ``source``, with the planar method
    active: the route reads no config.yaml of the machine running the test."""

    camera_numbers = [1]

    def __init__(self, source: Path):
        self._source = source
        self.calibration = {"active": "planar"}

    def get_calibration_source(self, idx: int) -> Path:
        assert int(idx) == 0, idx
        return self._source


def test_the_datum_route_carries_the_hint(monkeypatch, tmp_path, dict5x5_image):
    """detect_datum says "board not detected — <hint>"."""
    detector = CharucoBoardDetector(CharucoParams())
    monkeypatch.setattr(V, "get_config", lambda: _PlanarConfig(tmp_path))
    monkeypatch.setattr(
        V,
        "_resolve_board",
        lambda get: (None, "charuco", CharucoParams(), detector),
    )
    monkeypatch.setattr(V, "_load_one", lambda *a, **k: dict5x5_image)
    app = Flask(__name__)
    app.register_blueprint(V.calibration_bp)
    client = app.test_client()
    body = {"method": "planar", "camera": 1, "source_path_idx": 0, "datum_frame": 1}

    out = client.post("/calibration/detect_datum", json=body).get_json()
    assert out["success"] is False
    assert out["error"].startswith("board not detected — no markers with DICT_4X4_1000")
    assert out["diagnostics"]["hint"] in out["error"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
