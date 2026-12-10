"""A calibration proof figure that cannot be written is named; a fault of the code fails.

Each figure-set writer (mono, stepped, polynomial, stereo, joint, joint polynomial, scale
factor) returns ``{"<figure file name>": "<Type>: <message>"}`` for every figure it could
not write (an ``OSError``: no permission, a full disk, a folder where the file goes) and
writes the others; a figure folder it cannot make is one entry under the folder's path. A
stale per-camera dewarp panel it cannot remove is named the same way, since it would
otherwise sit in the folder looking current. Any other error inside a figure is a fault of
the code and propagates, so the job fails by name. An empty dict means every figure was
written.

An unwritable output is made by putting a non-empty folder where the file goes: saving
over it, or removing it as a file, raises an ``OSError`` on every platform.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from test_calibration_joint import (  # noqa: E402  (sibling-test reuse)
    _IMG_SIZES,
    SPACING,
    _dataset,
    _gradient_image,
)

from pivtools_gui.calibration import figures as FIG
from pivtools_gui.calibration.detection.charuco import (
    CharucoBoardDetector,
    CharucoParams,
)
from pivtools_gui.calibration.joint import run_joint, run_joint_polynomial
from pivtools_gui.calibration.pipeline import Calibrator
from pivtools_gui.calibration.stepped_calibrate import (
    calibrate_stepped_mono,
    calibrate_stepped_stereo,
)
from pivtools_gui.calibration.stereo_model import StereoCalibrator

CHARUCO = CharucoParams(10, 7, 0.030, 0.5, "DICT_4X4_1000", 6)


def _block(path: Path) -> None:
    """Put a non-empty folder where ``path`` goes, so writing or unlinking it fails."""
    path.mkdir(parents=True)
    (path / "keep.txt").write_text("a folder where a figure goes")


@pytest.fixture(scope="module")
def joint_solve():
    detections, gi, _ = _dataset(seed=0)
    res = run_joint(
        detections,
        gi,
        SPACING,
        datum_camera=1,
        datum_view=0,
        board_release="full3d",
        image_size_by_cam=_IMG_SIZES,
    )
    return res, detections, gi


def _joint_figures(figd: Path, joint_solve) -> dict:
    res, detections, gi = joint_solve
    return FIG.write_joint_figures(
        figd,
        result=res,
        detections_by_cam=detections,
        global_index=gi,
        spacing=SPACING,
        board_type="dotboard",
        datum_view=0,
        image_loader=_gradient_image,
    )


def _joint_polynomial_figures(figd: Path) -> dict:
    detections, gi, _ = _dataset(seed=7, flat=True)
    polys = run_joint_polynomial(
        detections,
        gi,
        SPACING,
        cameras=[1, 2, 3],
        datum_view=0,
        origin_mm=(0.0, 0.0),
        image_size_by_cam=_IMG_SIZES,
    )
    return FIG.write_joint_polynomial_figures(
        figd,
        models_by_cam=polys,
        detections_by_cam=detections,
        global_index=gi,
        spacing=SPACING,
        origin_mm=(0.0, 0.0),
        datum_view=0,
        image_loader=_gradient_image,
    )


def test_a_figure_set_written_in_full_names_nothing(tmp_path, joint_solve):
    figd = tmp_path / "figures"

    assert _joint_figures(figd, joint_solve) == {}
    assert (figd / "boards_3d.png").is_file()


def test_a_figure_that_cannot_be_written_is_named_and_the_others_are_written(
    tmp_path, joint_solve
):
    figd = tmp_path / "figures"
    _block(figd / "boards_3d.png")

    unwritten = _joint_figures(figd, joint_solve)

    assert list(unwritten) == ["boards_3d.png"]
    assert unwritten["boards_3d.png"].split(":")[0] in {
        "PermissionError",
        "IsADirectoryError",
    }
    for name in ("reprojection_cam1.png", "detection_cam2_00.png", "dewarp_dots.png"):
        assert (figd / name).is_file(), name


def test_a_figure_folder_that_cannot_be_made_is_named_once(tmp_path, joint_solve):
    figd = tmp_path / "figures"
    figd.write_text("a file where the figure folder goes")

    unwritten = _joint_figures(figd, joint_solve)

    assert list(unwritten) == [str(figd)]
    assert unwritten[str(figd)].startswith("FileExistsError: ")


def test_a_fault_of_the_code_inside_a_figure_propagates(
    tmp_path, joint_solve, monkeypatch
):
    def broken(*args, **kwargs):
        raise TypeError("a coding fault")

    monkeypatch.setattr(FIG, "_draw_cameras_scene", broken)

    with pytest.raises(TypeError, match="a coding fault"):
        _joint_figures(tmp_path / "figures", joint_solve)


def test_a_stale_dewarp_panel_that_cannot_be_removed_is_named(tmp_path):
    figd = tmp_path / "figures"
    _block(figd / "dewarp_cam1.png")
    (figd / "dewarp_cam2.png").write_bytes(b"left by an earlier run")

    unwritten = _joint_polynomial_figures(figd)

    assert list(unwritten) == ["dewarp_cam1.png"]
    assert unwritten["dewarp_cam1.png"].startswith(
        "left by an earlier run and not removed: "
    )
    assert not (figd / "dewarp_cam2.png").exists()
    assert (figd / "dewarp_dots.png").is_file()


@pytest.mark.parametrize(
    "calibrate",
    [
        lambda figd: Calibrator(CharucoBoardDetector(CHARUCO), "charuco").run_mono(
            [], figure_dir=figd
        ),
        lambda figd: StereoCalibrator(
            CharucoBoardDetector(CHARUCO), "charuco"
        ).run_stereo([], [], figure_dir=figd),
        lambda figd: calibrate_stepped_mono(
            detections=[], board={}, image_size=(64, 48), figure_dir=figd
        ),
        lambda figd: calibrate_stepped_stereo(
            detections1=[],
            detections2=[],
            board={},
            image_size1=(64, 48),
            image_size2=(64, 48),
            figure_dir=figd,
        ),
    ],
    ids=["mono", "stereo", "stepped mono", "stepped stereo"],
)
def test_a_figure_folder_without_a_dict_to_name_unwritten_figures_is_refused(
    tmp_path, calibrate
):
    with pytest.raises(
        ValueError, match="figure_dir is given without figures_unwritten"
    ):
        calibrate(tmp_path / "figures")


def test_a_scale_factor_figure_that_cannot_be_written_is_named(tmp_path):
    figd = tmp_path / "figures"
    _block(figd / "scale_factor.png")
    image = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (48, 1))

    unwritten = FIG.write_scale_factor_figure(
        figd,
        image=image,
        origin_px=(10.0, 10.0),
        x_dir="right",
        y_dir="up",
        mm_per_pixel=0.1,
        dt=1.0,
    )

    assert list(unwritten) == ["scale_factor.png"]
