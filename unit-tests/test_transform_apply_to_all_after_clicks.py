"""Applying a transform to every frame after transforms were clicked on several.

The vector viewer previews a transform on the frame on screen: the frame keeps a
backup of its result and its own pending list, and the run's coordinates.mat (shared
by every frame of the camera) is turned with it, so one frame of a camera at a time may
hold a preview. A user may click transforms on a frame of each of several cameras
before pressing "apply to all". The source frame's list is then the one that counts:
every frame of every camera transformed, and each camera's coordinates, must end as one
application of that list to the original data, whatever was clicked before, and
config.yaml must hold that list for every camera transformed.

The reference is the same run made again from the same seed and transformed once, from
its originals, by ``pivtools-cli transform``'s processor with the source frame's list.
Runs are made the way PIVTOOLs makes them (the PIV saver, then the calibration apply,
which writes the grid layout record), and compared field by field, coordinates and
grid layout record included.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List
from unittest import mock

import numpy as np
import pytest
import scipy.io
from fixtures.configs import make_test_config
from fixtures.vector_sets import write_coordinates

from pivtools_cli import cli
from pivtools_cli.piv.piv_result import PIVPassResult, PIVResult
from pivtools_cli.piv.save_results import save_piv_result_distributed
from pivtools_core.config import Config, get_config
from pivtools_gui.calibration import runio
from pivtools_gui.calibration.pipeline import build_scale_factor_record
from pivtools_gui.transforms import VectorTransformProcessor
from pivtools_gui.transforms.transform_operations import (
    APPLIED_KEY,
    COORDINATES_FILENAME,
    GRID_PERMUTATION_BACKUP,
    PREVIEW_HELD,
    TRANSFORM_RULES_KEY,
    TRANSFORM_RULES_VERSION,
    coords_mat_to_saveable,
    load_coords_for_transform,
    load_mat_for_transform,
    mat_dict_to_saveable,
    save_mat_from_transform,
)
from pivtools_gui.transforms.transform_production import TransformProcessor

N_FRAMES = 3
VECTOR_FORMAT = "B%05d.mat"
CAMERAS = (1, 2)
# rows, cols: not square, so a transform applied twice or not at all changes the
# shape as well as the values.
GRID = (4, 6)
PX_PER_MM = 10.0
DT_S = 1e-3
# Camera 1 has +X up the image, so the calibration apply turns its grid a quarter
# turn and records it; camera 2 is laid out like the image.
CAMERA_AXES = {1: ("up", "left"), 2: ("right", "up")}
CAMERA_ORIGIN_PX = {1: (0.0, 0.0), 2: (64.0, 0.0)}
SEED = 11


def _uncal_dir(base: Path, cam: int) -> Path:
    return base / "uncalibrated_piv" / str(N_FRAMES) / f"Cam{cam}" / "instantaneous"


def _cal_dir(base: Path, cam: int) -> Path:
    return base / "calibrated_piv" / str(N_FRAMES) / f"Cam{cam}" / "instantaneous"


def _make_run(base: Path) -> None:
    """Two calibrated cameras of N_FRAMES frames, as the PIV saver and the
    calibration apply write them; the same seed gives the same run."""
    for cam in CAMERAS:
        rng = np.random.default_rng(SEED + cam)
        uncal = _uncal_dir(base, cam)
        for frame in range(1, N_FRAMES + 1):
            ux = rng.normal(3.0, 1.0, GRID).astype(np.float32)
            ux[0, 1] = np.nan
            result = PIVResult()
            result.add_pass(
                PIVPassResult(
                    ux_mat=ux,
                    uy_mat=rng.normal(-1.0, 1.0, GRID).astype(np.float32),
                    b_mask=rng.random(GRID) < 0.2,
                    window_size=(32, 32),
                )
            )
            save_piv_result_distributed(
                result, uncal, frame, vector_fmt=VECTOR_FORMAT, save_mode="minimal"
            )
        write_coordinates(uncal, (GRID,))
        record = build_scale_factor_record(
            camera=cam,
            origin_px=CAMERA_ORIGIN_PX[cam],
            px_per_mm=PX_PER_MM,
            dt=DT_S,
            x_dir=CAMERA_AXES[cam][0],
            y_dir=CAMERA_AXES[cam][1],
        )
        runio.calibrate_mono_run(
            record, uncal, _cal_dir(base, cam), dt=DT_S, vector_glob="B*.mat"
        )


def _workspace(base: Path, monkeypatch) -> Path:
    """A run in ``base``, with config.yaml in the working folder, which every
    transform reads and writes."""
    base.mkdir(parents=True, exist_ok=True)
    make_test_config(
        base,
        {
            "paths": {
                "base_paths": [str(base)],
                "camera_count": len(CAMERAS),
                "camera_numbers": list(CAMERAS),
            },
            "images": {"num_images": N_FRAMES, "vector_format": [VECTOR_FORMAT]},
        },
    )
    monkeypatch.chdir(base)
    _make_run(base)
    return base


def _click(base: Path, cam: int, frame: int, name: str) -> None:
    """A transform clicked in the viewer on one frame."""
    res = VectorTransformProcessor(
        base_path=base, transformations=[name], camera=cam
    ).transform_single_frame(frame=frame, camera=cam, transformation=name)
    assert res["success"], res


def _apply_to_all(base: Path, source_frame: int, source_camera: int) -> Dict:
    return VectorTransformProcessor(
        base_path=base, transformations=[]
    ).transform_all_frames(
        source_frame=source_frame, source_camera=source_camera, cameras=list(CAMERAS)
    )


def _contents(path: Path) -> Dict[str, np.ndarray]:
    """Every array a .mat file holds, keyed ``variable[index].field``, the record of
    the transform rules left out."""
    out: Dict[str, np.ndarray] = {}
    for var, value in scipy.io.loadmat(str(path)).items():
        value = np.asarray(value)
        if var.startswith("__") or var == TRANSFORM_RULES_KEY:
            continue
        if value.dtype.names is None:
            out[var] = value
            continue
        for i, element in enumerate(value.flat):
            for field in value.dtype.names:
                out[f"{var}[{i}].{field}"] = np.asarray(element[field])
    return out


def _tree(base: Path) -> Dict[str, Dict[str, np.ndarray]]:
    """Every file of every camera's calibrated run, by camera and file name."""
    return {
        f"Cam{cam}/{p.name}": _contents(p)
        for cam in CAMERAS
        for p in sorted(_cal_dir(base, cam).glob("*.mat"))
    }


def _assert_same_tree(got, want) -> None:
    """Every field of ``want`` equal in ``got``, then no field beside them (a backup
    or a pending list left behind)."""
    assert got.keys() == want.keys()
    for name, fields in want.items():
        for key, arr in fields.items():
            assert key in got[name], (name, key)
            assert got[name][key].dtype == arr.dtype, (name, key)
            np.testing.assert_array_equal(got[name][key], arr, err_msg=f"{name} {key}")
    for name, fields in want.items():
        extra = sorted(set(got[name]) - set(fields))
        assert not extra, f"{name} keeps {extra}"


def _applied_once(tmp_path: Path, monkeypatch, ops: List[str]) -> Dict:
    """The run made again and transformed once from its originals with ``ops``."""
    base = _workspace(tmp_path / "reference", monkeypatch)
    original = _tree(base)
    res = TransformProcessor(
        base_dir=base, camera_transforms={cam: list(ops) for cam in CAMERAS}
    ).process_all_cameras()
    assert res["success"], res
    transformed = _tree(base)
    # The verifier: the list changes every file, so a frame left untransformed or
    # transformed twice cannot match the reference by accident.
    for name in original:
        assert original[name].keys() != transformed[name].keys() or any(
            original[name][k].shape != transformed[name][k].shape
            or not np.array_equal(
                original[name][k], transformed[name][k], equal_nan=True
            )
            for k in original[name]
        ), f"{name} is unchanged by {ops}"
    return transformed


@pytest.mark.parametrize(
    "clicks",
    [
        [(1, 1, "rotate_90_cw"), (2, 2, "flip_ud")],
        [(1, 1, "rotate_90_cw"), (2, 2, "rotate_90_cw")],
        [(2, 3, "flip_lr"), (1, 1, "rotate_90_cw")],
    ],
    ids=[
        "different_transforms_on_two_cameras",
        "the_same_transform_on_two_cameras",
        "a_transform_on_another_camera_first",
    ],
)
def test_apply_to_all_after_clicks_on_several_frames_applies_the_list_once(
    tmp_path, monkeypatch, clicks
):
    want = _applied_once(tmp_path, monkeypatch, ["rotate_90_cw"])

    base = _workspace(tmp_path / "viewer", monkeypatch)
    for cam, frame, name in clicks:
        _click(base, cam, frame, name)
    res = _apply_to_all(base, source_frame=1, source_camera=1)
    assert res["success"], res

    _assert_same_tree(_tree(base), want)


def _files(base: Path) -> Dict[str, bytes]:
    """Every file a transform could write, as bytes."""
    paths = [base / "config.yaml"] + [
        p for cam in CAMERAS for p in sorted(_cal_dir(base, cam).glob("*.mat"))
    ]
    return {str(p): p.read_bytes() for p in paths}


def _preview(base: Path, cam: int, frame: int, name: str) -> Dict:
    return VectorTransformProcessor(
        base_path=base, transformations=[name], camera=cam
    ).transform_single_frame(frame=frame, camera=cam, transformation=name)


def test_a_preview_on_a_second_frame_of_a_camera_is_refused_naming_the_first(
    tmp_path, monkeypatch
):
    """The coordinates are shared by every frame of a camera: a preview on a second
    frame would turn them again, so they would match neither frame. Nothing is
    written."""
    base = _workspace(tmp_path / "viewer", monkeypatch)
    _click(base, 1, 1, "rotate_90_cw")
    before = _files(base)

    res = _preview(base, 1, 2, "flip_ud")

    assert res == {
        "success": False,
        "error": PREVIEW_HELD.format(frames="frame 1 holds"),
    }
    assert _files(base) == before


def test_a_preview_on_the_frame_holding_one_or_on_another_camera_is_accepted(
    tmp_path, monkeypatch
):
    base = _workspace(tmp_path / "viewer", monkeypatch)
    _click(base, 1, 1, "rotate_90_cw")

    assert _preview(base, 1, 1, "flip_ud")["success"]
    assert _preview(base, 2, 2, "flip_lr")["success"]


def test_a_preview_on_another_frame_is_accepted_once_the_first_is_cleared(
    tmp_path, monkeypatch
):
    base = _workspace(tmp_path / "viewer", monkeypatch)
    _click(base, 1, 1, "rotate_90_cw")
    cleared = VectorTransformProcessor(
        base_path=base, transformations=[], camera=1
    ).clear_transformations(frame=1, camera=1)
    assert cleared["success"], cleared

    assert _preview(base, 1, 2, "flip_ud")["success"]


def test_a_frame_refused_in_the_check_writes_nothing(tmp_path, monkeypatch):
    """Frames and coordinates are restored and transformed in memory first; a frame
    refused there leaves every file, and config.yaml, as it was."""
    base = _workspace(tmp_path / "viewer", monkeypatch)
    _click(base, 1, 1, "rotate_90_cw")
    _click(base, 2, 2, "flip_ud")
    refused = _cal_dir(base, 2) / (VECTOR_FORMAT % N_FRAMES)
    mat = load_mat_for_transform(refused)
    mat[TRANSFORM_RULES_KEY] = np.int32(TRANSFORM_RULES_VERSION + 1)
    save_mat_from_transform(refused, mat_dict_to_saveable(mat, refused))
    before = _files(base)

    res = _apply_to_all(base, source_frame=1, source_camera=1)

    assert not res["success"]
    assert str(refused) in res["error"]
    assert "newer PIVTOOLs" in res["error"]
    after = _files(base)
    assert after.keys() == before.keys()
    changed = [p for p in before if after[p] != before[p]]
    assert not changed, f"written despite the refusal: {changed}"


# ---------------------------------------------------------------------------
# pivtools-cli transform after the viewer: config.yaml holds the list the viewer
# applied, so the command line must find the files already transformed with it.
# ---------------------------------------------------------------------------


def _cli_transform(capsys) -> tuple:
    """Run ``pivtools-cli transform`` with the lists in config.yaml; its exit code
    and what it printed."""
    with mock.patch.object(sys, "argv", ["pivtools-cli", "transform"]):
        with pytest.raises(SystemExit) as info:
            cli.main()
    return info.value.code, capsys.readouterr().out


@pytest.mark.parametrize(
    "clicks",
    [
        [(1, 1, "rotate_90_cw"), (2, 2, "flip_ud")],
        [(1, 1, "rotate_90_cw"), (2, 2, "rotate_90_cw")],
    ],
    ids=["different_transforms_on_two_cameras", "the_same_transform_on_two_cameras"],
)
def test_the_cli_after_apply_to_all_leaves_one_application(
    tmp_path, monkeypatch, capsys, clicks
):
    want = _applied_once(tmp_path, monkeypatch, ["rotate_90_cw"])
    base = _workspace(tmp_path / "viewer", monkeypatch)
    for cam, frame, name in clicks:
        _click(base, cam, frame, name)
    assert _apply_to_all(base, source_frame=1, source_camera=1)["success"]

    code, out = _cli_transform(capsys)

    assert code == 0, out
    assert "already transformed" in out
    _assert_same_tree(_tree(base), want)


def test_the_cli_finds_every_camera_done_after_a_preview_on_another_camera(
    tmp_path, monkeypatch, capsys
):
    """A preview clicked on camera 2 saved its own list for camera 2; camera 1's list
    applied to every camera replaces the preview, and every transformed camera's
    list in config.yaml follows what its files now hold."""
    want = _applied_once(tmp_path, monkeypatch, ["rotate_90_cw"])
    base = _workspace(tmp_path / "viewer", monkeypatch)
    _click(base, 2, 3, "flip_lr")
    _click(base, 1, 1, "rotate_90_cw")
    assert _apply_to_all(base, source_frame=1, source_camera=1)["success"]
    config = Config(str(base / "config.yaml"))
    assert [config.get_camera_transforms(cam) for cam in CAMERAS] == [
        ["rotate_90_cw"],
        ["rotate_90_cw"],
    ]

    code, out = _cli_transform(capsys)

    assert code == 0, out
    for cam in CAMERAS:
        assert f"Camera {cam}: {N_FRAMES} files already transformed" in out
    _assert_same_tree(_tree(base), want)


def test_the_cli_after_two_rounds_in_the_viewer_leaves_one_application(
    tmp_path, monkeypatch, capsys
):
    """A transform applied to every frame, then another clicked on a frame and
    applied to every frame: config.yaml holds the two together, as the command line
    applies a list to the original data."""
    both = ["rotate_90_cw", "flip_ud"]
    want = _applied_once(tmp_path, monkeypatch, both)
    base = _workspace(tmp_path / "viewer", monkeypatch)
    _click(base, 1, 1, "rotate_90_cw")
    assert _apply_to_all(base, source_frame=1, source_camera=1)["success"]
    _click(base, 1, 2, "flip_ud")
    assert _apply_to_all(base, source_frame=2, source_camera=1)["success"]
    _assert_same_tree(_tree(base), want)

    code, out = _cli_transform(capsys)

    assert code == 0, out
    _assert_same_tree(_tree(base), want)


def test_the_cli_refuses_files_transformed_with_another_list(
    tmp_path, monkeypatch, capsys
):
    base = _workspace(tmp_path / "viewer", monkeypatch)
    _click(base, 1, 1, "rotate_90_cw")
    assert _apply_to_all(base, source_frame=1, source_camera=1)["success"]
    config = get_config()
    config.set_camera_transforms(1, ["flip_ud"])
    config.save()
    before = _files(base)

    code, out = _cli_transform(capsys)

    assert code == 1, out
    # coordinates.mat is checked first, before the frames.
    assert str(_cal_dir(base, 1) / COORDINATES_FILENAME) in out
    assert "transformed with rotate_90_cw" in out
    assert "asks for flip_ud" in out
    changed = [p for p in before if _files(base)[p] != before[p]]
    assert not changed, f"written despite the refusal: {changed}"


def test_the_cli_refuses_coordinates_it_cannot_restore_before_writing_a_frame(
    tmp_path, monkeypatch, capsys
):
    """coordinates.mat is restored and transformed in memory before any frame is
    written: one whose grid layout record lost its copy from before the click stops
    the command with every file as it was."""
    base = _workspace(tmp_path / "viewer", monkeypatch)
    _click(base, 1, 1, "rotate_90_cw")
    coords_file = _cal_dir(base, 1) / COORDINATES_FILENAME
    coords_mat = load_coords_for_transform(coords_file)
    del coords_mat[GRID_PERMUTATION_BACKUP]
    save_mat_from_transform(
        coords_file, coords_mat_to_saveable(coords_mat, coords_file)
    )
    before = _files(base)

    code, out = _cli_transform(capsys)

    assert code == 1, out
    changed = [p for p in before if _files(base)[p] != before[p]]
    assert not changed, f"written despite the refusal: {changed}"
    assert "grid layout record" in out
    assert str(coords_file) in out


def test_a_file_stamped_without_its_applied_list_is_refused(
    tmp_path, monkeypatch, capsys
):
    """Every file a transform writes records the list applied to it beside the
    rules; one with the rules and no list was written before the list was
    recorded, so whether it is transformed cannot be told."""
    base = _workspace(tmp_path / "viewer", monkeypatch)
    stamped = _cal_dir(base, 1) / (VECTOR_FORMAT % 2)
    mat = load_mat_for_transform(stamped)
    mat[TRANSFORM_RULES_KEY] = np.int32(TRANSFORM_RULES_VERSION)
    save_mat_from_transform(stamped, mat_dict_to_saveable(mat, stamped))
    config = get_config()
    config.set_camera_transforms(1, ["rotate_90_cw"])
    config.save()
    before = _files(base)

    code, out = _cli_transform(capsys)

    assert code == 1, out
    assert str(stamped) in out
    assert APPLIED_KEY in out
    changed = [p for p in before if _files(base)[p] != before[p]]
    assert not changed, f"written despite the refusal: {changed}"
