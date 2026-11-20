"""The vector viewer's POST routes act on the result tree on screen.

``/calibration/set_datum``, ``/plot/transform_frame``, ``/plot/clear_transform`` and
``/plot/transform_all_frames`` take the same location every viewer GET carries
(``camera``, ``merged``, ``is_uncalibrated``, ``type_name``, ``is_stereo`` and, on
stereo data, ``camera_pair``), as a JSON body. They used to read only camera,
merged and type_name, falling back to config defaults, so a transform on a stereo
view rewrote the mono ``calibrated_piv/<n>/Cam1`` tree instead of the stereo one.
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

NUM_FRAME_PAIRS = 2
VECTOR_FORMAT = "%05d.mat"
GRID = (3, 4)


class _FakeConfig:
    def __init__(self, base):
        self.base_paths = [str(base)]
        self.num_frame_pairs = NUM_FRAME_PAIRS
        self.vector_format = VECTOR_FORMAT
        self.camera_numbers = [1, 2]
        self.transforms_type_name = "instantaneous"
        self.transforms_source_endpoint = "regular"

    # The processor records a frame's transforms for the CLI; nothing to keep here.
    def set_camera_transforms(self, camera, operations):
        pass

    def clear_camera_transforms(self, camera):
        pass

    def save(self):
        pass


def _ux() -> np.ndarray:
    """Asymmetric in rows, so a flip_ud is visible."""
    return np.arange(GRID[0] * GRID[1], dtype=float).reshape(GRID)


def _write_frames(data_dir: Path) -> None:
    for f in range(1, NUM_FRAME_PAIRS + 1):
        result = PIVResult()
        result.add_pass(
            PIVPassResult(ux_mat=_ux(), uy_mat=_ux(), b_mask=np.zeros(GRID, dtype=bool))
        )
        save_piv_result_distributed(
            result, data_dir, f, vector_fmt=VECTOR_FORMAT, save_mode="minimal"
        )
    coords = np.empty((1,), dtype=[("x", object), ("y", object)])
    coords["x"][0], coords["y"][0] = np.meshgrid(
        np.arange(GRID[1], dtype=float), np.arange(GRID[0], dtype=float)
    )
    scipy.io.savemat(str(data_dir / "coordinates.mat"), {"coordinates": coords})


def _ux_of(data_dir: Path, frame: int) -> np.ndarray:
    mat = scipy.io.loadmat(
        str(data_dir / (VECTOR_FORMAT % frame)), struct_as_record=False, squeeze_me=True
    )
    return np.asarray(mat["piv_result"].ux, dtype=float)


def _stereo_dir(base: Path, pair=(1, 2), type_name="instantaneous") -> Path:
    return Path(
        get_data_paths(
            base,
            NUM_FRAME_PAIRS,
            pair[0],
            type_name,
            use_stereo=True,
            stereo_camera_pair=pair,
        )["data_dir"]
    )


def _mono_dir(base: Path, cam=1) -> Path:
    return Path(get_data_paths(base, NUM_FRAME_PAIRS, cam, "instantaneous")["data_dir"])


def _stereo_location(pair=(1, 2), type_name="instantaneous") -> dict:
    """What the viewer's locationOf sends on a stereo view."""
    return {
        "camera": 1,
        "merged": False,
        "is_uncalibrated": False,
        "type_name": type_name,
        "is_stereo": True,
        "camera_pair": list(pair),
    }


@pytest.fixture
def run(tmp_path, monkeypatch):
    """A stereo pair tree and the mono Cam1/Cam2 trees beside it, all ux = _ux()."""
    _write_frames(_stereo_dir(tmp_path))
    for cam in (1, 2):
        _write_frames(_mono_dir(tmp_path, cam))
    monkeypatch.setattr(CV, "get_config", lambda: _FakeConfig(tmp_path))
    monkeypatch.setattr(
        "pivtools_gui.transforms.vector_transform_processor.get_config",
        lambda: _FakeConfig(tmp_path),
    )
    monkeypatch.setattr(TV, "get_config", lambda: _FakeConfig(tmp_path))
    app = Flask(__name__)
    app.register_blueprint(CV.calibration_bp)
    app.register_blueprint(TV.transform_bp, url_prefix="/plot")
    return app.test_client(), tmp_path


def test_a_transform_on_a_stereo_view_rewrites_the_stereo_tree_only(run):
    client, base = run

    res = client.post(
        "/plot/transform_frame",
        json={
            "base_path": str(base),
            "frame": 1,
            "transformation": "flip_ud",
            **_stereo_location(),
        },
    )

    assert res.status_code == 200, res.get_data(as_text=True)
    np.testing.assert_array_equal(_ux_of(_stereo_dir(base), 1), np.flipud(_ux()))
    np.testing.assert_array_equal(_ux_of(_mono_dir(base, 1), 1), _ux())


def test_clearing_a_transform_on_a_stereo_view_restores_the_stereo_tree(run):
    client, base = run
    body = {"base_path": str(base), "frame": 1, **_stereo_location()}
    client.post("/plot/transform_frame", json={**body, "transformation": "flip_ud"})

    res = client.post("/plot/clear_transform", json=body)

    assert res.status_code == 200, res.get_data(as_text=True)
    np.testing.assert_array_equal(_ux_of(_stereo_dir(base), 1), _ux())


def test_a_stereo_batch_transform_rewrites_the_pair_tree_once(run):
    """The pair is one tree: looping over cameras 1 and 2 would flip it twice."""
    _, base = run
    stereo = _stereo_location()
    processor = VectorTransformProcessor(
        base_path=base,
        transformations=["flip_ud"],
        type_name="instantaneous",
        use_stereo=True,
        stereo_camera_pair=tuple(stereo["camera_pair"]),
        config=_FakeConfig(base),
    )
    processor.transform_single_frame(frame=1, camera=1, transformation="flip_ud")

    result = processor.transform_all_frames(source_frame=1, source_camera=1)

    assert result["success"], result
    np.testing.assert_array_equal(_ux_of(_stereo_dir(base), 2), np.flipud(_ux()))
    for cam in (1, 2):
        np.testing.assert_array_equal(_ux_of(_mono_dir(base, cam), 2), _ux())


def test_set_datum_on_a_stereo_ensemble_view_uses_the_ensemble_pair(run):
    client, base = run
    coords_dir = _stereo_dir(base, pair=(1, 3), type_name="ensemble")
    _write_frames(coords_dir)

    res = client.post(
        "/calibration/set_datum",
        json={
            "base_path": str(base),
            "x_offset": 5.0,
            "y_offset": 0.0,
            **_stereo_location(pair=(1, 3), type_name="ensemble"),
        },
    )

    assert res.status_code == 200, res.get_data(as_text=True)
    assert "Cam1_Cam3" in res.get_json()["coords_path"]


@pytest.mark.parametrize(
    "url",
    [
        "/calibration/set_datum",
        "/plot/transform_frame",
        "/plot/clear_transform",
        "/plot/transform_all_frames",
    ],
)
@pytest.mark.parametrize("field", ["is_uncalibrated", "type_name", "is_stereo"])
def test_a_post_without_its_location_is_refused_naming_the_field(run, url, field):
    client, base = run
    body = {
        "base_path": str(base),
        "frame": 1,
        "transformation": "flip_ud",
        **_stereo_location(),
    }
    del body[field]

    res = client.post(url, json=body)

    assert res.status_code == 400
    assert field in res.get_json()["error"]


def test_a_stereo_post_without_a_camera_pair_is_refused(run):
    client, base = run
    body = {"base_path": str(base), "frame": 1, **_stereo_location()}
    del body["camera_pair"]

    res = client.post("/plot/clear_transform", json=body)

    assert res.status_code == 400
    assert "camera_pair" in res.get_json()["error"]
