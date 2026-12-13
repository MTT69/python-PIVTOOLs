# ruff: noqa: F811  (the imported clean_set_cache fixture is re-bound as a test argument)
"""Silent source detection: what ``detect_source`` fills for each folder layout.

Every layout of ``fixtures.detection_layouts`` is checked for its status and its
whole ``apply`` (the settings the GUI writes on pick), so a field left stale by a
previous source shows as a failure. The tests below it check what else a layout's
detection says: the summary line, the counts, the reason nothing was filled.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402
from fixtures import detection_layouts as L  # noqa: E402
from fixtures.diagnosis import touch  # noqa: E402
from fixtures.lavision import clean_set_cache  # noqa: E402,F401

import pivtools_core.image_handling.source_diagnosis as SD  # noqa: E402
from pivtools_core.image_handling.source_detection import (  # noqa: E402
    MAX_ROUNDS,
    detect_source,
)


@pytest.mark.parametrize(
    "layout", L.DETECTION_LAYOUTS, ids=[layout.id for layout in L.DETECTION_LAYOUTS]
)
def test_each_layout_fills_its_settings(tmp_path, clean_set_cache, layout):
    picked, apply = layout.build(tmp_path)
    result = detect_source(picked, calibration=layout.calibration)
    assert result.status == layout.status, result.reason
    assert result.apply == apply


def test_flat_ab_tiff_summary_counts_pairs(tmp_path):
    picked, _ = L.flat_ab_tiff(tmp_path)
    result = detect_source(picked, calibration=False)
    assert result.summary.image_count == 3
    assert result.summary.text == (
        "Standard (TIFF/PNG/JPG), 1 camera, A/B image pairs, 3 pairs"
    )


def test_single_tiff_sequence_summary_is_time_resolved(tmp_path):
    picked, _ = L.single_tiff_sequence(tmp_path)
    assert detect_source(picked, calibration=False).summary.text == (
        "Standard (TIFF/PNG/JPG), 1 camera, time-resolved, 5 images"
    )


@pytest.mark.parametrize(
    "build, count",
    [
        (L.tiff_camera_folders, 4),
        (L.tiff_from_zero, 5),
        (L.flat_im7(1, "time_resolved"), 3),
        (L.pivraw_run("df_2cam_clean", "Camera%d.pivraw", [1, 2], "skip_frames"), 4),
        (L.pivraw_run("tr_bayer_clean", "Camera%d.pivraw", [1], "time_resolved"), 3),
    ],
    ids=["camera folders", "files from 0", "flat im7", "pivraw df", "pivraw tr"],
)
def test_the_summary_counts_camera_1s_images(tmp_path, build, count):
    picked, _ = build(tmp_path)
    assert detect_source(picked, calibration=False).summary.image_count == count


def test_cine_frames_are_not_counted(tmp_path):
    picked, _ = L.cine_files(["run.cine"], "run.cine", [1])(tmp_path)
    assert detect_source(picked, calibration=False).summary.image_count is None


def test_flat_im7_with_four_frames_says_what_it_left_unset(tmp_path):
    picked, _ = L.flat_im7_four_frames(tmp_path)
    assert detect_source(picked, calibration=False).summary.text.endswith(
        "not set: B00001.im7 holds 4 frames, so the cameras and pairing cannot "
        "be told from it"
    )


@pytest.mark.parametrize(
    "pick",
    [pick for _, pick in L.RECORDING_PICKS],
    ids=[n for n, _ in L.RECORDING_PICKS],
)
def test_a_recording_summary_names_its_cameras_and_entries(
    tmp_path, clean_set_cache, pick
):
    picked, _ = L.recording_picked(pick)(tmp_path)
    assert detect_source(picked, calibration=False).summary.text == (
        "LaVision recording (.set + .ims folder), 2 cameras, pre-paired A+B, 3 entries"
    )


def test_a_folder_of_several_recordings_asks_which(tmp_path, clean_set_cache):
    picked, _ = L.several_recordings(tmp_path)
    result = detect_source(picked, calibration=False)
    assert result.recordings == (
        str(tmp_path / "run2.set"),
        str(tmp_path / "run10.set"),
    )
    assert result.reason == "This folder holds 2 recordings. Pick one."


@pytest.mark.parametrize(
    "build, reason",
    [
        (L.project_set_without_folder, "no data folder Properties/ beside it"),
        (
            L.project_set_with_folder_without_streams,
            "its folder Properties/ holds no frame streams (StreamSet.xml or *-0.ims)",
        ),
    ],
    ids=["no folder", "folder without streams"],
)
def test_a_set_that_is_not_a_recording_says_why(tmp_path, build, reason):
    picked, _ = build(tmp_path)
    assert detect_source(picked, calibration=False).reason == (
        f"Properties.set is not a recording: {reason}. It is a DaVis project file, "
        "or a recording whose data folder was not copied with it."
    )


def test_single_frame_cameras_beside_piv_cameras_are_left_out(
    tmp_path, clean_set_cache
):
    picked, _ = L.piv_beside_plif(tmp_path)
    summary = detect_source(picked, calibration=False).summary
    assert summary.left_out == (3, 4)
    assert summary.text == (
        "LaVision recording (.set + .ims folder), 4 cameras, processing 1 and 2 "
        "(3 and 4 single-frame, left out), pre-paired A+B, 1 entry"
    )


def test_an_unlabelled_recording_split_several_ways_says_why(tmp_path, clean_set_cache):
    picked, _ = L.unlabelled_several_splits(tmp_path)
    assert detect_source(picked, calibration=False).summary.text.endswith(
        "not set: the recording has no camera labels and its 2 streams split "
        "into cameras 2 ways"
    )


def _two_extensions(folder, counts, where=""):
    return (
        f"{folder.as_posix()} holds image files with 2 extensions{where} ({counts}), "
        "so which files to read cannot be told. Pick a folder whose images share "
        "one extension."
    )


@pytest.mark.parametrize("tifs", [3, 2], ids=["as many", "fewer"])
def test_a_folder_holding_two_image_types_names_both_counts(tmp_path, tifs):
    """However the counts fall, neither type is the folder's: the user picks."""
    picked, _ = L.tif_and_im7(tifs)(tmp_path)
    assert detect_source(picked, calibration=False).reason == _two_extensions(
        tmp_path, f"3 .im7 files, {tifs} .tif files"
    )


def test_camera_folders_holding_two_image_types_name_both_counts(tmp_path):
    picked, _ = L.camera_folders_of_tif_and_im7(tmp_path)
    assert detect_source(picked, calibration=False).reason == _two_extensions(
        tmp_path, "2 .im7 files, 4 .tif files", " in its camera folders"
    )


@pytest.mark.parametrize("calibration", [False, True], ids=["setup", "calibration"])
@pytest.mark.parametrize("pick", ["", "img_00002.tif"], ids=["folder", "a tif"])
@pytest.mark.parametrize(
    "second, counts",
    [(".png", "3 .png files, 6 .tif files"), (".tiff", "6 .tif files, 3 .tiff files")],
    ids=["png", "tiff"],
)
def test_two_raster_extensions_name_each_count(
    tmp_path, calibration, pick, second, counts
):
    """A .tif pattern reads no .png or .tiff, so neither run may be left out silently."""
    picked, _ = L.two_raster_extensions(".tif", second, pick)(tmp_path)
    assert detect_source(picked, calibration=calibration).reason == _two_extensions(
        tmp_path, counts
    )


def test_an_empty_folder_says_so(tmp_path):
    picked, _ = L.empty_folder(tmp_path)
    assert detect_source(picked, calibration=False).reason == (
        "No image files PIVTOOLs can read here."
    )


def test_a_missing_path_says_so(tmp_path):
    picked, _ = L.missing_path(tmp_path)
    assert detect_source(picked, calibration=False).reason == (
        f"{picked.as_posix()} does not exist."
    )


def test_rules_that_never_settle_fill_nothing_and_list_their_steps(
    tmp_path, monkeypatch
):
    """Two fixes that undo each other stop at the round cap, never a partial fill."""
    a, b = tmp_path / "a", tmp_path / "b"
    touch(a, ["B00001.tif"])
    touch(b, ["B00001.tif"])

    def swap(inp):
        other = b if inp.ctx.source_path == a else a
        return [
            SD.make_suggestion(
                "swap", "", f"Use {other.name}", {"source_path": str(other)}
            )
        ]

    monkeypatch.setattr(SD, "RULES", (("swap", swap),))
    result = detect_source(a, calibration=False)
    assert result.status == "none"
    assert result.apply == {}
    assert result.reason == f"The rules did not settle after {MAX_ROUNDS} rounds."
    assert result.steps == tuple(
        f"swap: Use {'b' if i % 2 == 0 else 'a'}" for i in range(MAX_ROUNDS)
    )


def test_a_fix_that_changes_nothing_fills_nothing(tmp_path, monkeypatch):
    touch(tmp_path, ["B00001.tif"])

    def same(inp):
        return [SD.make_suggestion("same", "", "Stay", {"image_type": "standard"})]

    monkeypatch.setattr(SD, "RULES", (("same", same),))
    result = detect_source(tmp_path, calibration=False)
    assert result.status == "none"
    assert result.reason == (
        "The same rule keeps offering a fix that changes nothing (Stay)."
    )
    assert result.steps == ("same: Stay",)


def test_calibration_refuses_a_pivraw_run(tmp_path):
    picked, _ = L.calibration_pivraw(tmp_path)
    reason = detect_source(picked, calibration=True).reason
    assert "'pivraw' is not a calibration image type" in reason


def test_calibration_refuses_files_numbered_from_other_than_0_or_1(tmp_path):
    picked, _ = L.tiff_from_five(tmp_path)
    assert detect_source(picked, calibration=True).reason == (
        "The files start at 5, but calibration reads files numbered from 0 or 1."
    )
