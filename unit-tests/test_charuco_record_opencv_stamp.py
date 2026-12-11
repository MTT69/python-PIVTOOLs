"""ChArUco calibration records carry the OpenCV version that made them.

OpenCV before 4.14 reported every ChArUco corner 0.5 px off in x and y, so a ChArUco
model made with it is offset by half a pixel. A ChArUco record therefore stores the
OpenCV version it was written with, and loading one made below 4.14 (or with no stamp)
refuses with one sentence asking for a recalibration (an ``OutdatedRecordError``, a
``ValueError``). Dot-board detection did not change between those versions, so
dot-board records carry no stamp.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pytest
import scipy.io
from fixtures.pose_diversity import pose_diversity_meta
from fixtures.stale import rewrite_mat

from pivtools_gui.calibration import record as REC
from pivtools_gui.calibration.camera_model import CameraModel

OLD_OPENCV = "4.12.0"
REFUSAL = "made by an older PIVTOOLs, please recalibrate"

_K = np.array([[1500.0, 0.0, 640.0], [0.0, 1500.0, 512.0], [0.0, 0.0, 1.0]])
_IMAGE_SIZE = (1280, 1024)


def _pinhole(yaw: float = 0.0) -> CameraModel:
    c, s = np.cos(yaw), np.sin(yaw)
    return CameraModel(
        K=_K.copy(),
        dist=np.zeros(5),
        R=np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]),
        t=np.array([[1.0], [2.0], [700.0]]),
        image_size=_IMAGE_SIZE,
        rms=0.2,
    )


def _save_mono(model_dir: Path, board_type: str) -> Path:
    rec = REC.MonoRecord(
        world_frame=REC.WorldFrame(mode="image"),
        camera=1,
        board_type=board_type,
        camera_model=_pinhole(),
    )
    return REC.save_mono(rec, model_dir)


def _save_stereo(model_dir: Path, board_type: str) -> Path:
    m1, m2 = _pinhole(0.2), _pinhole(-0.2)
    R = m2.R @ m1.R.T
    rec = REC.StereoRecord(
        world_frame=REC.WorldFrame(mode="image"),
        cam1=1,
        cam2=2,
        board_type=board_type,
        model1=m1,
        model2=m2,
        R_stereo=R,
        T_stereo=m2.t - R @ m1.t,
    )
    return REC.save_stereo(rec, model_dir)


def _save_joint(model_dir: Path, board_type: str) -> Path:
    rec = REC.JointRecord(
        world_frame=REC.WorldFrame(mode="image"),
        cameras=[1, 2],
        board_type=board_type,
        models={1: _pinhole(0.2), 2: _pinhole(-0.2)},
        board={(0, 0): np.zeros(3), (1, 0): np.array([15.0, 0.0, 0.0])},
        spacing_mm=15.0,
        per_camera_rms={1: 0.2, 2: 0.2},
        rms_px=0.2,
        pose_diversity=pose_diversity_meta((1, 2)),
    )
    return REC.save_joint(rec, model_dir)


KINDS: dict[str, tuple[Callable[[Path, str], Path], Callable[[Path], object]]] = {
    "mono": (_save_mono, REC.load_mono),
    "stereo": (_save_stereo, REC.load_stereo),
    "joint": (_save_joint, REC.load_joint),
}


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_charuco_record_is_stamped_with_the_writing_opencv(kind, tmp_path):
    save, load = KINDS[kind]
    path = save(tmp_path, "charuco")
    mat = scipy.io.loadmat(str(path), squeeze_me=True)
    assert str(mat["opencv_version"]) == cv2.__version__
    load(path)


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_charuco_record_from_old_opencv_is_refused(kind, tmp_path, monkeypatch):
    save, load = KINDS[kind]
    monkeypatch.setattr(cv2, "__version__", OLD_OPENCV)
    path = save(tmp_path, "charuco")
    monkeypatch.undo()
    with pytest.raises(REC.OutdatedRecordError, match=REFUSAL) as exc:
        load(path)
    assert path.name in str(exc.value)


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_charuco_record_without_a_stamp_is_refused(kind, tmp_path):
    save, load = KINDS[kind]
    path = rewrite_mat(save(tmp_path, "charuco"), drop="opencv_version")
    with pytest.raises(REC.OutdatedRecordError, match=REFUSAL):
        load(path)


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_dotboard_record_is_not_stamped(kind, tmp_path):
    save, load = KINDS[kind]
    path = save(tmp_path, "dotboard")
    assert "opencv_version" not in scipy.io.loadmat(str(path))
    load(path)
