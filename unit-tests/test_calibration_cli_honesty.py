"""CLI honesty fixes (triage items A3, A4).

A3 — the datum view is the settings sidecar's ``rig.datum_frame`` (1-based, as the
GUI writes it); the CLI's 0-based view index is ``datum_frame - 1``.

A4 — board geometry (dot spacing, square count/size) has no safe default: a wrong value
silently rescales every world coordinate. The board params are built from the settings
``board`` block and raise an actionable error naming the unset ``board`` key instead of
defaulting; detector-tuning knobs come from the settings ``methods`` block.
"""

from pathlib import Path

import pytest
from fixtures.calibration_boards import charuco_board, dot_board, stepped_board

from pivtools_cli.calibration_cli import (
    _board_params,
    _build_detector,
    _cam_dir,
    _resolve_datum_index,
)
from pivtools_core import calibration_settings as cs
from pivtools_gui.calibration import boards
from pivtools_gui.calibration.detection.dot_board import (
    DotBoardDetector,
    detector_board,
)

# ---------------------------------------------------------------------------
# A3 — datum bridge
# ---------------------------------------------------------------------------


def test_datum_frame_bridges_to_index():
    # The sidecar's 1-based rig.datum_frame -> the 0-based view index.
    assert _resolve_datum_index({"datum_frame": 5}) == 4
    assert _resolve_datum_index({"datum_frame": 1}) == 0


# ---------------------------------------------------------------------------
# A4 — required board geometry, read from the settings board block
# ---------------------------------------------------------------------------


def _settings(board) -> dict:
    settings = cs.default_settings()
    settings["board"] = board
    return settings


def test_dotboard_missing_pitch_raises():
    with pytest.raises(ValueError, match="board.pitch_mm"):
        _board_params(_settings(dot_board(pitch_mm=None)), "dotboard")


def test_dotboard_present_builds_the_drawing_the_dot_detector_reads():
    board = dot_board(pitch_mm=15.0)
    p = _board_params(_settings(board), "dotboard")
    assert p.board == detector_board(board)
    assert p.dot_spacing_mm == 15.0
    assert isinstance(_build_detector("dotboard", p), DotBoardDetector)


def test_a_dot_board_takes_no_geometry_from_the_request():
    """The settings board block is the one source of a dot board's geometry."""
    with pytest.raises(ValueError, match="settings.yaml"):
        _board_params(
            _settings(dot_board(pitch_mm=15.0)),
            "dotboard",
            overrides={"pitch_mm": 10.0},
        )


def test_charuco_missing_squares_raises():
    board = charuco_board(squares_h=None, squares_v=7, square_size=0.03)
    with pytest.raises(ValueError, match="board.squares_h"):
        _board_params(_settings(board), "charuco")


def test_charuco_missing_square_size_raises():
    board = charuco_board(squares_h=10, squares_v=7, square_size=None)
    with pytest.raises(ValueError, match="board.square_size"):
        _board_params(_settings(board), "charuco")


def test_charuco_present_builds():
    board = charuco_board(squares_h=10, squares_v=7, square_size=0.03)
    p = _board_params(_settings(board), "charuco")
    assert (p.squares_h, p.squares_v, p.square_size_m) == (10, 7, 0.03)
    assert (p.marker_ratio, p.aruco_dict) == (0.5, "DICT_4X4_1000")
    assert p.min_corners == 6  # tuning knob, methods.charuco in the template


@pytest.mark.parametrize(
    "unset, board_key",
    [
        ({"pitch_mm": None}, "board.pitch_mm"),
        ({"step_mm": None}, "board.step_mm"),
        # thickness only bites transmission stereo, but a silent default there
        # corrupts the opposite-face Z — so it is required like the rest.
        ({"thickness_mm": None}, "board.thickness_mm"),
    ],
)
def test_stepped_missing_geometry_raises(unset, board_key):
    with pytest.raises(ValueError, match=board_key):
        _board_params(_settings(stepped_board(**unset)), "stepped")


def test_stepped_present_builds():
    board = stepped_board(pitch_mm=15.0, step_mm=3.0, thickness_mm=14.8)
    p = _board_params(_settings(board), "stepped")
    assert (p.dot_spacing_mm, p.step_height_mm, p.board_thickness_mm) == (
        15.0,
        3.0,
        14.8,
    )
    # level_offset unset stays unset: the stepped board derives it (half the pitch).
    assert p.level_offset_mm is None


def test_a_stepped_preset_gives_its_pitch_step_thickness_and_level_offset():
    """The 309-15-3 drawing: 15 mm pitch, 3 mm step, 14.8 mm plate, B lattice at
    (7.5, 7.5) mm from A."""
    p = _board_params(_settings(boards.preset_board("lavision-309-15-3")), "stepped")
    assert (
        p.dot_spacing_mm,
        p.step_height_mm,
        p.board_thickness_mm,
        p.level_offset_mm,
    ) == (15.0, 3.0, 14.8, 7.5)


def test_a_flat_preset_gives_its_drawing_unchanged():
    p = _board_params(
        _settings(boards.preset_board("lavision-qr7-560-21.2")), "dotboard"
    )
    assert p.board == boards.load_preset("lavision-qr7-560-21.2")
    assert p.dot_spacing_mm == 21.2


def test_a_preset_offset_unequally_in_x_and_y_is_refused():
    board = boards.preset_board("lavision-309-15-3")
    for side in board["geometry"]["sides"].values():
        for level in side["levels"]:
            if level["lattice"] == "B":
                level["offset_mm"] = [7.5, 5.0]
    with pytest.raises(ValueError, match="one offset for both axes"):
        _board_params(_settings(board), "stepped")


def test_a_board_of_another_backend_is_refused():
    """A detector never reads another board's geometry."""
    with pytest.raises(ValueError, match="is a charuco board"):
        _board_params(_settings(charuco_board()), "dotboard")


def test_no_board_is_refused_naming_the_choice():
    with pytest.raises(cs.CalibrationSettingsError, match="no calibration board"):
        _board_params(cs.default_settings(), "dotboard")


def test_a_geometry_override_wins_over_the_board():
    board = charuco_board(squares_h=10, squares_v=7, square_size=0.03)
    p = _board_params(_settings(board), "charuco", overrides={"squares_h": 12})
    assert p.squares_h == 12


# ---------------------------------------------------------------------------
# cam_subfolders convergence — _cam_dir delegates the folder name to the same
# resolver the image loader uses (path_utils.calibration_camera_folder), so the
# headless CLI and the GUI/PIV loaders land on the identical per-camera directory.
# ---------------------------------------------------------------------------

ROOT = Path("/data/calib")


def _scfg(**image_keys):
    return {"image_format": "calib%05d.tif", "image_type": "standard", **image_keys}


def test_cam_dir_joins_delegated_folder():
    scfg = _scfg(use_camera_subfolders=True, camera_subfolders=["cam1", "cam2"])
    assert _cam_dir(scfg, ROOT, 1, 2) == ROOT / "cam1"
    assert _cam_dir(scfg, ROOT, 2, 2) == ROOT / "cam2"


def test_cam_dir_default_camN_for_multicam():
    scfg = _scfg(use_camera_subfolders=True)
    assert _cam_dir(scfg, ROOT, 2, 2) == ROOT / "Cam2"


def test_cam_dir_empty_folder_returns_source():
    assert _cam_dir(_scfg(), ROOT, 1, 1) == ROOT  # subfolders off
    assert _cam_dir(_scfg(use_camera_subfolders=True), ROOT, 1, 1) == ROOT  # 1 cam
    # container formats never use subfolders
    scfg = _scfg(
        image_format="run.set",
        image_type="lavision_set",
        use_camera_subfolders=True,
    )
    assert _cam_dir(scfg, ROOT, 1, 2) == ROOT
