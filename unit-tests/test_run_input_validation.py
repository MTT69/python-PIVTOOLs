"""A run refuses inputs it cannot process before processing starts.

Frame files. ``validate_config`` (the gate before every CLI and GUI-spawned
job) must find every frame file each pair reads, by the name the reader opens,
on every active dataset, camera and loop. A missing B frame, a missing frame on
a second dataset, camera or later loop, or a gap hidden by an extra file, must
fail there and not mid-run. The lookup follows the filesystem's case rule, as
opening the file does. A pattern that cannot be filled with a frame number, a
config with no pair to process and a first frame that will not read are
refused by name.

Rectangular mask margins. ``masking.rectangular`` must name exactly top,
bottom, left and right, each a whole number of pixels, 0 or more, and must
leave a pixel of each camera's images unmasked. A bad or missing block is
refused when it is read, naming the allowed values.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile
from fixtures.diagnosis import write_config
from fixtures.lavision import write_dark_im7
from flask import Flask

from pivtools_core.config import Config
from pivtools_core.image_handling.load_images import create_rectangular_mask
from pivtools_core.validation import validate_config

N_PAIRS = 4
FRAME_SHAPE = (8, 12)
AB_FORMAT = ["B%05d_A.tif", "B%05d_B.tif"]


def _write_ab_pairs(folder: Path, n_pairs: int = N_PAIRS) -> None:
    """``n_pairs`` A/B TIFF pairs ``B00001_A.tif`` ... in ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    for pair in range(1, n_pairs + 1):
        for role in ("A", "B"):
            tifffile.imwrite(
                folder / f"B{pair:05d}_{role}.tif",
                np.full(FRAME_SHAPE, 10 * pair, np.uint16),
            )


def _ab_config(tmp_path: Path, sources: list, cameras: int = 1, **blocks) -> Config:
    """An A/B-format config over ``sources``, every one active."""
    paths = {
        "source_paths": [str(s) for s in sources],
        "base_paths": [str(tmp_path / f"out{i}") for i in range(len(sources))],
        "camera_count": cameras,
        "camera_numbers": list(range(1, cameras + 1)),
    }
    images = {
        "image_format": AB_FORMAT,
        "frame_stride": 0,
        "pair_stride": 1,
        "start_index": 1,
        "num_images": N_PAIRS,
    }
    images.update(blocks.pop("images", {}))
    paths.update(blocks.pop("paths", {}))
    return write_config(tmp_path, paths=paths, images=images, **blocks)


# --------------------------------------------------------------------- frame files


def test_complete_two_path_two_camera_dataset_validates(tmp_path):
    """Control: every file present on both paths and both cameras."""
    for run in ("run_a", "run_b"):
        for cam in (1, 2):
            _write_ab_pairs(tmp_path / run / f"Cam{cam}")
    cfg = _ab_config(tmp_path, [tmp_path / "run_a", tmp_path / "run_b"], cameras=2)
    valid, error, _ = validate_config(cfg)
    assert valid, error


def test_a_missing_b_frame_is_refused_by_name(tmp_path):
    """The B frame of pair 3 is gone: named with its pair and camera."""
    _write_ab_pairs(tmp_path / "run")
    (tmp_path / "run" / "B00003_B.tif").unlink()
    cfg = _ab_config(tmp_path, [tmp_path / "run"])

    valid, error, _ = validate_config(cfg)

    assert not valid
    assert "B00003_B.tif" in error
    assert "pair 3" in error
    assert "Camera 1" in error


def test_a_missing_frame_on_the_second_active_path_is_refused(tmp_path):
    """Only the first dataset used to be checked."""
    _write_ab_pairs(tmp_path / "run_a")
    _write_ab_pairs(tmp_path / "run_b")
    (tmp_path / "run_b" / "B00002_A.tif").unlink()
    cfg = _ab_config(tmp_path, [tmp_path / "run_a", tmp_path / "run_b"])

    valid, error, _ = validate_config(cfg)

    assert not valid
    assert "Source path 2" in error
    assert "B00002_A.tif" in error
    assert "Source path 1" not in error


def test_an_inactive_path_with_missing_frames_is_not_checked(tmp_path):
    """Only the datasets the job processes are held to their files."""
    _write_ab_pairs(tmp_path / "run_a")
    _write_ab_pairs(tmp_path / "run_b")
    (tmp_path / "run_b" / "B00002_A.tif").unlink()
    cfg = _ab_config(
        tmp_path,
        [tmp_path / "run_a", tmp_path / "run_b"],
        paths={"active_paths": [0]},
    )
    valid, error, _ = validate_config(cfg)
    assert valid, error


def test_a_missing_frame_on_the_second_camera_is_refused(tmp_path):
    for cam in (1, 2):
        _write_ab_pairs(tmp_path / "run" / f"Cam{cam}")
    (tmp_path / "run" / "Cam2" / "B00004_B.tif").unlink()
    cfg = _ab_config(tmp_path, [tmp_path / "run"], cameras=2)

    valid, error, _ = validate_config(cfg)

    assert not valid
    assert "Camera 2" in error and "B00004_B.tif" in error
    assert "Camera 1:" not in error


def test_a_gap_hidden_by_an_extra_file_is_refused(tmp_path):
    """The count check passed this: 4 B files present, but pair 2's is not one."""
    _write_ab_pairs(tmp_path / "run")
    (tmp_path / "run" / "B00002_B.tif").rename(tmp_path / "run" / "B00009_B.tif")
    cfg = _ab_config(tmp_path, [tmp_path / "run"])

    valid, error, _ = validate_config(cfg)

    assert not valid
    assert "B00002_B.tif" in error


def test_time_resolved_gap_hidden_by_an_extra_frame_is_refused(tmp_path):
    """One pattern, frame_stride 1: pair 2 reads frames 2 and 3; frame 3 is gone."""
    run = tmp_path / "run"
    run.mkdir()
    for frame in (1, 2, 4, 5, 9):
        tifffile.imwrite(run / f"B{frame:05d}.tif", np.zeros(FRAME_SHAPE, np.uint16))
    cfg = _ab_config(
        tmp_path,
        [run],
        images={"image_format": ["B%05d.tif"], "frame_stride": 1, "num_images": 5},
    )

    valid, error, _ = validate_config(cfg)

    assert not valid
    assert "B00003.tif" in error
    assert "pair 2" in error and "pair 3" in error


def test_a_missing_middle_frame_in_a_later_loop_is_refused(tmp_path):
    """Later loops were read at their first and last pair only."""
    _write_ab_pairs(tmp_path / "run_0")
    _write_ab_pairs(tmp_path / "run_1")
    (tmp_path / "run_1" / "B00002_B.tif").unlink()
    cfg = _ab_config(tmp_path, [tmp_path / "run_0"], images={"num_loops": 2})

    valid, error, _ = validate_config(cfg)

    assert not valid
    assert "Loop 1" in error and "B00002_B.tif" in error


def test_im7_gap_hidden_by_an_extra_file_is_refused(tmp_path):
    """Per-instant .im7 files are named per pair too (time-resolved, one camera)."""
    run = tmp_path / "run"
    run.mkdir()
    for frame in (1, 3, 4, 9):
        write_dark_im7(run / f"B{frame:05d}.im7", np.zeros(FRAME_SHAPE, np.uint16))
    cfg = _ab_config(
        tmp_path,
        [run],
        images={
            "image_format": ["B%05d.im7"],
            "image_type": "lavision_im7",
            "frame_stride": 1,
        },
    )

    valid, error, _ = validate_config(cfg)

    assert not valid
    assert "B00002.im7" in error


def _filesystem_ignores_case(folder: Path) -> bool:
    """True when ``folder``'s filesystem opens ``X.TIF`` for ``x.tif``."""
    probe = folder / "case_probe.tif"
    probe.write_bytes(b"")
    try:
        return (folder / "CASE_PROBE.TIF").is_file()
    finally:
        probe.unlink()


def test_a_pattern_whose_case_differs_from_the_files_validates(tmp_path):
    """Windows and macOS open ``B00001_A.TIF`` for ``B00001_A.tif``; so must the check."""
    if not _filesystem_ignores_case(tmp_path):
        pytest.skip("this filesystem is case-sensitive, so the reader would refuse too")
    _write_ab_pairs(tmp_path / "run")
    cfg = _ab_config(
        tmp_path,
        [tmp_path / "run"],
        images={"image_format": ["B%05d_A.TIF", "B%05d_B.TIF"]},
    )
    valid, error, _ = validate_config(cfg)
    assert valid, error


@pytest.mark.parametrize(
    "image_format",
    [["frame_A.tif", "frame_B.tif"], ["B%05d_%d_A.tif", "B%05d_%d_B.tif"]],
)
def test_a_pattern_without_exactly_one_frame_field_is_refused(tmp_path, image_format):
    """No frame-number field, or two: refused naming the key, never a TypeError."""
    _write_ab_pairs(tmp_path / "run")
    cfg = _ab_config(
        tmp_path, [tmp_path / "run"], images={"image_format": image_format}
    )

    valid, error, _ = validate_config(cfg)

    assert not valid
    assert "images.image_format" in error
    assert "exactly one frame-number field" in error


def test_a_config_with_no_pair_to_process_is_refused(tmp_path):
    """One image with frame_stride 1 gives 0 pairs; it must not pass as complete."""
    _write_ab_pairs(tmp_path / "run")
    cfg = _ab_config(
        tmp_path,
        [tmp_path / "run"],
        images={"image_format": ["B%05d_A.tif"], "frame_stride": 1, "num_images": 1},
    )

    valid, error, _ = validate_config(cfg)

    assert not valid
    assert "0 pairs" in error
    for key in ("images.num_images", "images.frame_stride", "images.pair_stride"):
        assert key in error


def test_an_unreadable_first_frame_is_refused_by_name(tmp_path):
    """A corrupt first TIFF used to be a log warning and validation passed."""
    _write_ab_pairs(tmp_path / "run")
    (tmp_path / "run" / "B00001_A.tif").write_bytes(b"this is not a TIFF")
    cfg = _ab_config(tmp_path, [tmp_path / "run"])

    valid, error, _ = validate_config(cfg)

    assert not valid
    assert f"Camera 1: The first pair in {tmp_path / 'run'} could not be read" in error


def test_an_unreadable_first_frame_with_rectangular_masking_is_a_finding(tmp_path):
    """The margin check needs the image size; an unreadable image must not crash it."""
    _write_ab_pairs(tmp_path / "run")
    (tmp_path / "run" / "B00001_A.tif").write_bytes(b"this is not a TIFF")
    cfg = _ab_config(
        tmp_path,
        [tmp_path / "run"],
        masking={"enabled": True, "mode": "rectangular", "rectangular": dict(RECT)},
    )

    valid, error, _ = validate_config(cfg)

    assert not valid
    assert "could not be read" in error


# ------------------------------------------------------------------------ margins

RECT = {"top": 0, "bottom": 0, "left": 0, "right": 0}


def _rect_config(tmp_path: Path, rect: Any) -> Config:
    """A one-path TIFF config with rectangular masking set to ``rect``."""
    _write_ab_pairs(tmp_path / "run")
    return _ab_config(
        tmp_path,
        [tmp_path / "run"],
        masking={"enabled": True, "mode": "rectangular", "rectangular": rect},
    )


@pytest.mark.parametrize(
    "rect",
    [
        {"top": -16, "bottom": 0, "left": 0, "right": 0},
        {"top": 8.5, "bottom": 0, "left": 0, "right": 0},
        {"top": "16", "bottom": 0, "left": 0, "right": 0},
        {"top": 16},
        {"top": 5, "bottom": 3, "left": 0, "right": 0},  # covers all 8 rows
    ],
)
def test_rectangular_margins_validated(tmp_path, rect):
    """Negative, fractional, string, partial, and covering all 8 rows."""
    cfg = _rect_config(tmp_path, rect)
    with pytest.raises(ValueError, match="masking.rectangular"):
        create_rectangular_mask(cfg, 1)


@pytest.mark.parametrize(
    "rect",
    [None, [0, 0, 0, 0], {**RECT, "top": True}, {**RECT, "centre": 0}],
)
def test_malformed_margins_are_refused_at_config_read(tmp_path, rect):
    cfg = _rect_config(tmp_path, rect)
    with pytest.raises(ValueError, match="masking.rectangular"):
        _ = cfg.mask_rectangular_settings


def test_a_missing_rectangular_block_is_refused_in_rectangular_mode(tmp_path):
    """A config without the block is stale; it is never read as zero margins."""
    _write_ab_pairs(tmp_path / "run")
    cfg = _ab_config(
        tmp_path, [tmp_path / "run"], masking={"enabled": True, "mode": "rectangular"}
    )

    with pytest.raises(ValueError, match="masking.rectangular is missing"):
        create_rectangular_mask(cfg, 1)
    valid, error, _ = validate_config(cfg)
    assert not valid
    assert "masking.rectangular is missing" in error


def test_no_rectangular_block_is_needed_with_masking_off(tmp_path):
    _write_ab_pairs(tmp_path / "run")
    cfg = _ab_config(tmp_path, [tmp_path / "run"], masking={"enabled": False})
    valid, error, _ = validate_config(cfg)
    assert valid, error


def test_a_negative_margin_names_the_side_and_the_allowed_values(tmp_path):
    cfg = _rect_config(tmp_path, {**RECT, "left": -3})
    with pytest.raises(ValueError) as info:
        _ = cfg.mask_rectangular_settings
    assert "masking.rectangular.left" in str(info.value)
    assert "-3" in str(info.value)
    assert "0 or more" in str(info.value)


def test_margins_covering_every_column_name_the_largest_allowed_sum(tmp_path):
    cfg = _rect_config(tmp_path, {**RECT, "left": 6, "right": 6})
    with pytest.raises(ValueError) as info:
        create_rectangular_mask(cfg, 1)
    message = str(info.value)
    assert "12" in message and "left + right" in message
    assert "at most 11" in message


def test_valid_margins_build_the_mask(tmp_path):
    """Control: 2 rows at the top, 1 column at the right, the rest unmasked."""
    cfg = _rect_config(tmp_path, {**RECT, "top": 2, "right": 1})
    mask = create_rectangular_mask(cfg, 1)
    expected = np.zeros(FRAME_SHAPE, bool)
    expected[:2, :] = True
    expected[:, -1:] = True
    np.testing.assert_array_equal(mask, expected)


def test_the_largest_margins_leaving_one_pixel_are_accepted(tmp_path):
    cfg = _rect_config(tmp_path, {"top": 4, "bottom": 3, "left": 5, "right": 6})
    assert int((~create_rectangular_mask(cfg, 1)).sum()) == 1


@pytest.mark.parametrize(
    "rect",
    [{**RECT, "top": "4"}, {"top": 5, "bottom": 3, "left": 0, "right": 0}],
)
def test_validate_config_refuses_bad_margins_before_processing(tmp_path, rect):
    """The CLI gate reports the margin error, before the cluster starts."""
    valid, error, _ = validate_config(_rect_config(tmp_path, rect))
    assert not valid
    assert "masking.rectangular" in error


def test_validate_config_ignores_margins_when_masking_is_off(tmp_path):
    """The margins are read only by rectangular masking."""
    _write_ab_pairs(tmp_path / "run")
    cfg = _ab_config(
        tmp_path,
        [tmp_path / "run"],
        masking={"enabled": False, "mode": "rectangular", "rectangular": {"top": -1}},
    )
    valid, error, _ = validate_config(cfg)
    assert valid, error


def test_gui_mask_preview_answers_a_bad_margin_with_400(tmp_path, monkeypatch):
    """The GUI's mask routes reach the margin check; the user sees its message."""
    import pivtools_gui.app as gui_app
    from pivtools_gui.errors import register_json_error_handlers

    cfg = _rect_config(tmp_path, {**RECT, "bottom": -2})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gui_app, "get_config", lambda: cfg)
    app = Flask(__name__)
    register_json_error_handlers(app)
    app.register_blueprint(gui_app.api_bp)

    response = app.test_client().post(
        "/backend/filter_single_frame",
        json={"camera": 1, "frame_idx": 1, "filters": [], "source_path_idx": 0},
    )

    assert response.status_code == 400
    assert "masking.rectangular.bottom" in response.get_json()["error"]


def test_gui_mask_status_reports_a_bad_margin_as_not_usable(tmp_path, monkeypatch):
    """The Masking tab's status check says the mask is refused, and why."""
    from pivtools_gui.masking.app import views as masking_views

    cfg = _rect_config(tmp_path, {**RECT, "top": 2.5})
    monkeypatch.setattr(masking_views, "_cfg", lambda: cfg)
    app = Flask(__name__)
    app.register_blueprint(masking_views.masking_bp, url_prefix="/backend")

    response = app.test_client().get("/backend/mask_status?basepath_idx=0&camera=1")

    assert response.status_code == 200
    body = response.get_json()
    assert body["ok"] is False
    assert "masking.rectangular.top" in body["message"]
