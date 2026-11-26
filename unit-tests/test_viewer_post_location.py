"""The vector viewer's POST routes and the transform batch act on the right tree, once.

``/calibration/set_datum``, ``/plot/transform_frame``, ``/plot/clear_transform`` and
``/plot/transform_all_frames`` take the location every viewer GET carries
(``camera``, ``merged``, ``is_uncalibrated``, ``type_name``, ``is_stereo`` and, on
stereo data, ``camera_pair``) as a JSON body. They used to read only camera, merged
and type_name and fall back to config defaults, so a transform on a stereo view
rewrote the mono ``calibrated_piv/<n>/Cam1`` tree.

Transforms on stereo and uncalibrated trees are refused: the operations are written
for 2C calibrated fields (uz and the stereo handedness are unverified, and the
uncalibrated tree uses another y convention). The batch is checked for the source
tree's coordinates (rotated once), the Merged tree (one tree, transformed once) and
partial failure (reported, source backups kept).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.io
from flask import Flask

import pivtools_gui.calibration.app.views as CV
import pivtools_gui.plotting.app.transform_views as TV
from pivtools_cli.piv.piv_result import PIVPassResult, PIVResult
from pivtools_cli.piv.save_results import save_piv_result_distributed
from pivtools_core.paths import get_data_paths
from pivtools_gui.transforms import VectorTransformProcessor

NUM_FRAME_PAIRS = 3
VECTOR_FORMAT = "%05d.mat"
GRID = (3, 4)
TRANSFORM_ROUTES = (
    "/plot/transform_frame",
    "/plot/clear_transform",
    "/plot/transform_all_frames",
)


class _FakeConfig:
    def __init__(self, base):
        self.base_paths = [str(base)]
        self.num_frame_pairs = NUM_FRAME_PAIRS
        self.vector_format = VECTOR_FORMAT
        self.camera_numbers = [1, 2]

    # The processor records a frame's transforms for the CLI; nothing to keep here.
    def set_camera_transforms(self, camera, operations):
        pass

    def clear_camera_transforms(self, camera):
        pass

    def save(self):
        pass


def _ux() -> np.ndarray:
    """Asymmetric in rows and columns, so a flip or rotation is visible."""
    return np.arange(GRID[0] * GRID[1], dtype=float).reshape(GRID)


def _coords():
    return np.meshgrid(
        np.arange(GRID[1], dtype=float), np.arange(GRID[0], dtype=float) * 10.0
    )


def _write_frames(data_dir: Path) -> None:
    for f in range(1, NUM_FRAME_PAIRS + 1):
        result = PIVResult()
        result.add_pass(
            PIVPassResult(
                ux_mat=_ux(),
                uy_mat=_ux(),
                b_mask=np.zeros(GRID, dtype=bool),
                window_size=(32, 32),
            )
        )
        save_piv_result_distributed(
            result, data_dir, f, vector_fmt=VECTOR_FORMAT, save_mode="minimal"
        )
    coords = np.empty((1,), dtype=[("x", object), ("y", object)])
    coords["x"][0], coords["y"][0] = _coords()
    scipy.io.savemat(str(data_dir / "coordinates.mat"), {"coordinates": coords})


def _mat(data_dir: Path, frame: int) -> dict:
    return scipy.io.loadmat(
        str(data_dir / (VECTOR_FORMAT % frame)), struct_as_record=False, squeeze_me=True
    )


def _ux_of(data_dir: Path, frame: int) -> np.ndarray:
    return np.asarray(_mat(data_dir, frame)["piv_result"].ux, dtype=float)


def _coords_of(data_dir: Path):
    mat = scipy.io.loadmat(
        str(data_dir / "coordinates.mat"), struct_as_record=False, squeeze_me=True
    )
    c = mat["coordinates"]
    return np.asarray(c.x, dtype=float), np.asarray(c.y, dtype=float)


def _tree(base: Path, cam=1, **kw) -> Path:
    return Path(
        get_data_paths(base, NUM_FRAME_PAIRS, cam, "instantaneous", **kw)["data_dir"]
    )


def _location(**overrides) -> dict:
    """What the viewer's locationOf sends: mono calibrated Cam1, instantaneous."""
    loc = {
        "camera": 1,
        "merged": False,
        "is_uncalibrated": False,
        "type_name": "instantaneous",
        "is_stereo": False,
    }
    loc.update(overrides)
    return loc


STEREO = {"is_stereo": True, "camera_pair": [1, 2]}
UNCALIBRATED = {"is_uncalibrated": True}


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Stereo, uncalibrated, Merged and mono Cam1/Cam2 trees, all ux = _ux()."""
    _write_frames(_tree(tmp_path, use_stereo=True, stereo_camera_pair=(1, 2)))
    _write_frames(_tree(tmp_path, use_uncalibrated=True))
    _write_frames(_tree(tmp_path, use_merged=True))
    for cam in (1, 2):
        _write_frames(_tree(tmp_path, cam))
    monkeypatch.setattr(CV, "get_config", lambda: _FakeConfig(tmp_path))
    monkeypatch.setattr(
        "pivtools_gui.transforms.vector_transform_processor.get_config",
        lambda: _FakeConfig(tmp_path),
    )
    app = Flask(__name__)
    app.register_blueprint(CV.calibration_bp)
    app.register_blueprint(TV.transform_bp, url_prefix="/plot")
    return app.test_client(), tmp_path


def _processor(base, **kw) -> VectorTransformProcessor:
    return VectorTransformProcessor(
        base_path=base,
        transformations=[],
        type_name="instantaneous",
        config=_FakeConfig(base),
        **kw,
    )


# --------------------------------------------------------------------------
# Refusals: stereo and uncalibrated trees are not transformed
# --------------------------------------------------------------------------


@pytest.mark.parametrize("url", TRANSFORM_ROUTES)
@pytest.mark.parametrize(
    ("tree", "extra"), [("stereo", STEREO), ("uncalibrated", UNCALIBRATED)]
)
def test_a_transform_on_stereo_or_uncalibrated_data_is_refused_and_writes_nothing(
    run, url, tree, extra
):
    client, base = run
    trees = [
        _tree(base, use_stereo=True, stereo_camera_pair=(1, 2)),
        _tree(base, use_uncalibrated=True),
        _tree(base, 1),
    ]

    res = client.post(
        url,
        json={
            "base_path": str(base),
            "frame": 1,
            "transformation": "flip_ud",
            **_location(**extra),
        },
    )

    assert res.status_code == 400
    error = res.get_json()["error"]
    assert tree in error and "not supported" in error
    for data_dir in trees:
        np.testing.assert_array_equal(_ux_of(data_dir, 1), _ux())


# --------------------------------------------------------------------------
# Batch: source coordinates once, Merged once, partial failure reported
# --------------------------------------------------------------------------


def test_a_batch_rotation_rotates_the_source_trees_coordinates_once(run):
    """Cam1 holds the source frame (rotated by the single-frame call), Cam2 does not.

    Both trees' coordinates.mat must end up rotated exactly once, so they match.
    """
    _, base = run
    processor = _processor(base)
    processor.transform_single_frame(frame=1, camera=1, transformation="rotate_90_cw")

    result = processor.transform_all_frames(source_frame=1, source_camera=1)

    assert result["success"], result
    cam1, cam2 = _coords_of(_tree(base, 1)), _coords_of(_tree(base, 2))
    np.testing.assert_array_equal(cam1[0], cam2[0])
    np.testing.assert_array_equal(cam1[1], cam2[1])
    assert cam1[0].shape == (GRID[1], GRID[0])


def test_a_merged_batch_transforms_the_merged_tree_once(run):
    """The Merged tree is one tree: looping over cameras 1 and 2 flipped it twice."""
    _, base = run
    merged = _tree(base, use_merged=True)
    processor = _processor(base, use_merged=True)
    processor.transform_single_frame(frame=1, camera=1, transformation="flip_ud")

    result = processor.transform_all_frames(source_frame=1, source_camera=1)

    assert result["success"], result
    for frame in (2, 3):
        np.testing.assert_array_equal(_ux_of(merged, frame), np.flipud(_ux()))


def test_a_merged_batch_refuses_a_camera_selection(run):
    client, base = run

    res = client.post(
        "/plot/transform_all_frames",
        json={
            "base_path": str(base),
            "frame": 1,
            "cameras": [1],
            **_location(merged=True),
        },
    )

    assert res.status_code == 400
    assert "Merged" in res.get_json()["error"]


def test_a_batch_with_a_frame_not_written_fails_naming_it_and_keeps_the_source_backup(
    run,
):
    _, base = run
    cam2 = _tree(base, 2)
    (cam2 / (VECTOR_FORMAT % 2)).write_bytes(b"not a mat file")
    processor = _processor(base)
    processor.transform_single_frame(frame=1, camera=1, transformation="flip_ud")

    result = processor.transform_all_frames(source_frame=1, source_camera=1)

    assert not result["success"]
    assert str(cam2 / (VECTOR_FORMAT % 2)) in result["error"]
    source = _mat(_tree(base, 1), 1)
    assert "piv_result_original" in source
    assert "flip_ud" in np.atleast_1d(source["pending_transformations"]).tolist()


# --------------------------------------------------------------------------
# set_datum keeps the location fix
# --------------------------------------------------------------------------


def test_set_datum_on_a_stereo_ensemble_view_uses_the_ensemble_pair(run):
    client, base = run
    coords_dir = Path(
        get_data_paths(
            base,
            NUM_FRAME_PAIRS,
            1,
            "ensemble",
            use_stereo=True,
            stereo_camera_pair=(1, 3),
        )["data_dir"]
    )
    _write_frames(coords_dir)

    res = client.post(
        "/calibration/set_datum",
        json={
            "base_path": str(base),
            "x_offset": 5.0,
            "y_offset": 0.0,
            **_location(type_name="ensemble", is_stereo=True, camera_pair=[1, 3]),
        },
    )

    assert res.status_code == 200, res.get_data(as_text=True)
    assert "Cam1_Cam3" in res.get_json()["coords_path"]


@pytest.mark.parametrize("url", ("/calibration/set_datum", *TRANSFORM_ROUTES))
@pytest.mark.parametrize("field", ["is_uncalibrated", "type_name", "is_stereo"])
def test_a_post_without_its_location_is_refused_naming_the_field(run, url, field):
    client, base = run
    body = {
        "base_path": str(base),
        "frame": 1,
        "transformation": "flip_ud",
        **_location(),
    }
    del body[field]

    res = client.post(url, json=body)

    assert res.status_code == 400
    assert field in res.get_json()["error"]


def test_the_unused_transform_status_route_is_gone(run):
    client, base = run

    res = client.get(f"/plot/check_transform_status?base_path={base}")

    assert res.status_code == 404
