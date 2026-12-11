"""A model record with an unknown or missing ``model_type`` tag is refused.

``record`` must raise on an unrecognized ``model_type`` tag instead of
silently loading the record as pinhole (no-silent-fallback rule). Files merely
MISSING the tag (pre-tag era) now also raise — the legacy pinhole default was
removed, so a tagless file is not a valid per-type record.
"""

import numpy as np
import pytest
from scipy.io import savemat

from pivtools_gui.calibration import record as rec
from pivtools_gui.calibration.camera_model import CameraModel, DistortionModel

# ---------------------------------------------------------------------------
# Unknown model_type tag
# ---------------------------------------------------------------------------


def _pinhole() -> CameraModel:
    K = np.array([[1000.0, 0, 512], [0, 1000.0, 512], [0, 0, 1]])
    return CameraModel(
        K=K,
        dist=np.zeros(4),
        R=np.eye(3),
        t=np.zeros((3, 1)),
        image_size=(1024, 1024),
        distortion_model=DistortionModel.STANDARD,
        rms=0.1,
    )


def test_load_mono_raises_on_unknown_model_type(tmp_path):
    # The contract is checked first, then the tag is dispatched before any other
    # field is read, so a stamped tag-only file proves the unknown-tag path raises.
    path = tmp_path / "model.mat"
    savemat(
        str(path),
        {"contract_version": rec.CONTRACT_VERSION, "model_type": "bogus_future_model"},
    )
    with pytest.raises(ValueError, match="bogus_future_model"):
        rec.load_mono(path)


def test_load_stereo_raises_on_unknown_model_type(tmp_path):
    path = tmp_path / "stereo_model.mat"
    savemat(
        str(path), {"contract_version": rec.CONTRACT_VERSION, "model_type": "bogus"}
    )
    with pytest.raises(ValueError, match="bogus"):
        rec.load_stereo(path)


def test_load_mono_missing_tag_raises(tmp_path):
    # Forward-looking: a pre-tag-era file written WITHOUT model_type is no longer
    # silently assumed pinhole — it fails loudly as not-a-per-type-record.
    path = tmp_path / "model.mat"
    data = {
        "contract_version": rec.CONTRACT_VERSION,
        "board_type": "dotboard",
        "camera": 1,
        "world_frame": rec._world_frame_to_dict(rec.WorldFrame(mode="image")),
        "per_view_rms": np.zeros((1, 1)),
        "board_meta": {"_empty": 0},
        "camera_model": rec._camera_to_dict(_pinhole()),
    }
    savemat(str(path), data, oned_as="row")
    with pytest.raises(ValueError, match="no model_type tag"):
        rec.load_mono(path)
