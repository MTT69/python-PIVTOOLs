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
bottom, left and right, each a whole number of pixels, 0 or more: a bad or
missing block is refused when config.yaml is read, whether masking is on or
off, naming the key and the allowed values. The margins must also leave a pixel
of each camera's images unmasked, which only the image size can tell, so that
is refused when the mask is built and by the check before processing.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile
from fixtures.configs import Whole, make_refused_test_config, make_test_config
from fixtures.diagnosis import write_config
from fixtures.lavision import write_dark_im7
from fixtures.refusals import issues_at_read, write_without
from flask import Flask

from pivtools_core.config import Config
from pivtools_core.config_schema import Issue, refusal_text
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


def _ab_blocks(tmp_path: Path, sources: list, cameras: int = 1, **blocks) -> dict:
    """The config sections of an A/B-format setup over ``sources``, every one active.

    ``blocks`` update the ``paths`` and ``images`` sections key by key and add any
    other section whole.
    """
    paths = {
        "source_paths": [str(s) for s in sources],
        "base_paths": [str(tmp_path / f"out{i}") for i in range(len(sources))],
        "camera_count": cameras,
        "camera_numbers": list(range(1, cameras + 1)),
        "active_paths": None,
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
    return {"paths": paths, "images": images, **blocks}


def _ab_config(tmp_path: Path, sources: list, cameras: int = 1, **blocks) -> Config:
    """An A/B-format config over ``sources``, every one active."""
    return write_config(tmp_path, **_ab_blocks(tmp_path, sources, cameras, **blocks))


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


def test_a_pattern_whose_case_differs_from_the_files_is_refused_where_case_counts(
    tmp_path,
):
    """Linux (or case-sensitive APFS) opens no ``B00001_A.TIF`` for ``B00001_A.tif``."""
    if _filesystem_ignores_case(tmp_path):
        pytest.skip("this filesystem ignores case, so the reader would open the files")
    _write_ab_pairs(tmp_path / "run")
    cfg = _ab_config(
        tmp_path,
        [tmp_path / "run"],
        images={"image_format": ["B%05d_A.TIF", "B%05d_B.TIF"]},
    )
    valid, error, _ = validate_config(cfg)
    assert not valid
    assert "First frame not found. Looking for: B00001_A.TIF" in error


def test_a_pattern_with_two_frame_fields_is_refused(tmp_path):
    """Two frame-number fields: refused naming the key, never a TypeError.

    A pattern with no field is a fixed frame (test_fixed_reference_frame.py).
    """
    _write_ab_pairs(tmp_path / "run")
    cfg = _ab_config(
        tmp_path,
        [tmp_path / "run"],
        images={"image_format": ["B%05d_%d_A.tif", "B%05d_%d_B.tif"]},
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
RECTANGULAR_MODE = {"enabled": True, "mode": "rectangular"}


def _masked_blocks(tmp_path: Path, masking: dict) -> dict:
    """The config sections of a one-path A/B dataset with ``masking`` set."""
    return _ab_blocks(tmp_path, [tmp_path / "run"], masking=masking)


def _write_rect_config(
    tmp_path: Path, rect: dict, masking: dict = RECTANGULAR_MODE
) -> Path:
    """Write a one-path TIFF dataset and its config, ``masking.rectangular`` = ``rect``."""
    _write_ab_pairs(tmp_path / "run")
    return make_test_config(
        tmp_path, _masked_blocks(tmp_path, {**masking, "rectangular": rect})
    )


def _write_refused_rect_config(
    tmp_path: Path, rect: Any, masking: dict = RECTANGULAR_MODE
) -> Path:
    """As :func:`_write_rect_config`, with a ``rect`` the schema refuses set as
    written, so a partial or malformed block is the only problem in the file."""
    _write_ab_pairs(tmp_path / "run")
    return make_refused_test_config(
        tmp_path,
        _masked_blocks(tmp_path, masking),
        {"masking": {"rectangular": Whole(rect)}},
    )


def _rect_config(tmp_path: Path, rect: Any) -> Config:
    """A one-path TIFF config with rectangular masking set to ``rect``."""
    return Config(path=str(_write_rect_config(tmp_path, rect)))


def test_margins_covering_every_row_are_refused_when_the_mask_is_built(tmp_path):
    """5 + 3 rows mask all 8: only the image size tells, so the mask builder refuses."""
    cfg = _rect_config(tmp_path, {"top": 5, "bottom": 3, "left": 0, "right": 0})
    with pytest.raises(ValueError, match="masking.rectangular"):
        create_rectangular_mask(cfg, 1)


@pytest.mark.parametrize(
    ("rect", "issue_paths"),
    [
        ({**RECT, "top": -16}, ["masking.rectangular.top"]),
        ({**RECT, "top": 8.5}, ["masking.rectangular.top"]),
        ({**RECT, "top": "16"}, ["masking.rectangular.top"]),
        (
            {"top": 16},
            [
                "masking.rectangular.bottom",
                "masking.rectangular.left",
                "masking.rectangular.right",
            ],
        ),
        (None, ["masking.rectangular"]),
        ([0, 0, 0, 0], ["masking.rectangular"]),
        ({**RECT, "top": True}, ["masking.rectangular.top"]),
        ({**RECT, "centre": 0}, ["masking.rectangular.centre"]),
    ],
    ids=[
        "negative",
        "fractional",
        "string",
        "partial",
        "null",
        "list",
        "bool",
        "unknown-side",
    ],
)
def test_malformed_margins_are_refused_at_config_read(tmp_path, rect, issue_paths):
    """Each bad block is refused naming the key at fault, and nothing else."""
    issues = issues_at_read(_write_refused_rect_config(tmp_path, rect))
    assert sorted(issue.path for issue in issues) == issue_paths


@pytest.mark.parametrize("enabled", [True, False], ids=["masking-on", "masking-off"])
def test_a_missing_rectangular_block_is_refused_at_config_read(tmp_path, enabled):
    """A config without the block is stale, with masking on or off; it is never
    read as zero margins."""
    path = write_without(
        tmp_path,
        ("masking", "rectangular"),
        _masked_blocks(tmp_path, {"enabled": enabled, "mode": "rectangular"}),
    )
    assert issues_at_read(path) == [
        Issue(
            "masking.rectangular",
            "required section is missing",
            "a fresh config from `pivtools-cli init` has it",
        )
    ]


def test_a_negative_margin_names_the_side_and_the_allowed_values(tmp_path):
    issues = issues_at_read(_write_refused_rect_config(tmp_path, {**RECT, "left": -3}))
    [issue] = issues
    assert issue.path == "masking.rectangular.left"
    assert "-3" in issue.message
    assert ">= 0" in issue.message
    assert "masking.rectangular.left" in refusal_text(issues)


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


def test_validate_config_refuses_margins_covering_the_image_before_processing(
    tmp_path,
):
    """The CLI gate reports the margin error, before the cluster starts."""
    cfg = _rect_config(tmp_path, {"top": 5, "bottom": 3, "left": 0, "right": 0})
    valid, error, _ = validate_config(cfg)
    assert not valid
    assert "masking.rectangular" in error


def test_a_bad_margin_is_refused_at_config_read_with_masking_off(tmp_path):
    """Every key of the file is checked on every read, including the margins of
    a masking mode that is off."""
    path = _write_refused_rect_config(
        tmp_path, {**RECT, "top": -1}, {"enabled": False, "mode": "rectangular"}
    )
    assert [issue.path for issue in issues_at_read(path)] == ["masking.rectangular.top"]


def test_gui_mask_preview_refuses_a_config_with_a_bad_margin_naming_it(
    tmp_path, monkeypatch
):
    """The GUI's mask preview route refuses the file and names the margin at fault."""
    import pivtools_gui.app as gui_app
    from pivtools_gui.errors import register_json_error_handlers

    _write_refused_rect_config(tmp_path, {**RECT, "bottom": -2})
    monkeypatch.chdir(tmp_path)
    app = Flask(__name__)
    register_json_error_handlers(app)
    app.register_blueprint(gui_app.api_bp)

    response = app.test_client().post(
        "/backend/filter_single_frame",
        json={"camera": 1, "frame_idx": 1, "filters": [], "source_path_idx": 0},
    )

    assert response.status_code == 503
    body = response.get_json()
    assert body["status"] == "CONFIG_REFUSED"
    assert [issue["path"] for issue in body["issues"]] == ["masking.rectangular.bottom"]


def test_gui_mask_status_refuses_a_config_with_a_bad_margin_naming_it(
    tmp_path, monkeypatch
):
    """The Masking tab's status check refuses the file and names the margin at fault."""
    from pivtools_gui.errors import register_json_error_handlers
    from pivtools_gui.masking.app import views as masking_views

    _write_refused_rect_config(tmp_path, {**RECT, "top": 2.5})
    monkeypatch.chdir(tmp_path)
    app = Flask(__name__)
    register_json_error_handlers(app)
    app.register_blueprint(masking_views.masking_bp, url_prefix="/backend")

    response = app.test_client().get("/backend/mask_status?basepath_idx=0&camera=1")

    assert response.status_code == 503
    body = response.get_json()
    assert body["status"] == "CONFIG_REFUSED"
    assert [issue["path"] for issue in body["issues"]] == ["masking.rectangular.top"]


# ------------------------------------------------------------------ start index

# Digits before the frame-number field (a run number) are not the frame index.
RUN_FORMAT = ["run2_%05d_A.tif", "run2_%05d_B.tif"]


def _write_run_pairs(folder: Path, first: int, last: int) -> None:
    """A/B pairs ``run2_<first>_A.tif`` ... ``run2_<last>_B.tif`` in ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    for pair in range(first, last + 1):
        for pattern in RUN_FORMAT:
            tifffile.imwrite(folder / (pattern % pair), np.full(FRAME_SHAPE, pair))


def _start_index_warnings(warnings: list) -> list:
    """The start-index warnings, in the Setup check's and the old run check's wording."""
    return [w for w in warnings if "the start index is" in w or "start_index is" in w]


def test_the_start_index_is_read_from_the_frame_field_not_the_first_digits(tmp_path):
    """Files numbered from 1 with start_index 1: no start-index warning."""
    _write_run_pairs(tmp_path / "run", 1, N_PAIRS)
    cfg = _ab_config(tmp_path, [tmp_path / "run"], images={"image_format": RUN_FORMAT})

    valid, error, warnings = validate_config(cfg)

    assert valid, error
    assert _start_index_warnings(warnings) == []


def test_files_numbered_from_0_under_start_index_1_are_named_as_the_setup_check_does(
    tmp_path,
):
    """Every frame 1..N exists, so the run passes; the 0-based switch is offered."""
    _write_run_pairs(tmp_path / "run", 0, N_PAIRS)
    cfg = _ab_config(tmp_path, [tmp_path / "run"], images={"image_format": RUN_FORMAT})

    valid, error, warnings = validate_config(cfg)

    assert valid, error
    assert _start_index_warnings(warnings) == [
        "Camera 1: Files start at 0 but the start index is 1 — switch to 0-based "
        "indexing"
    ]
