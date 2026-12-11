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

A frame's pending list is saved to config.yaml before its vector files are written,
so a list the config refuses writes nothing and the route answers the app's
CONFIG_REFUSED body. Every config read is of a test config.yaml in the test's own
folder.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.io
import yaml
from fixtures.configs import make_test_config
from flask import Flask

import pivtools_gui.calibration.app.views as CV
import pivtools_gui.plotting.app.transform_views as TV
from pivtools_cli.piv.piv_result import PIVPassResult, PIVResult
from pivtools_cli.piv.save_results import save_piv_result_distributed
from pivtools_core.config import ConfigUpdateRefused
from pivtools_core.paths import get_data_paths
from pivtools_gui.errors import (
    CONFIG_REFUSED,
    REFUSED_CHANGE_STATUS,
    register_json_error_handlers,
)
from pivtools_gui.transforms import VectorTransformProcessor
from pivtools_gui.transforms.transform_operations import (
    load_mat_for_transform,
    mat_dict_to_saveable,
    save_mat_from_transform,
    stamp_transform_rules,
)

NUM_FRAME_PAIRS = 3
VECTOR_FORMAT = "%05d.mat"
GRID = (3, 4)
TRANSFORM_ROUTES = (
    "/plot/transform_frame",
    "/plot/clear_transform",
    "/plot/transform_all_frames",
)


def _write_config(base: Path) -> None:
    """config.yaml in ``base`` (the test's working folder) for the trees written here.

    Every config read of the routes and the processor (the read before each route,
    the worker count, the save of a frame's transforms) is of this file, never of
    the repository's own config.yaml.
    """
    make_test_config(
        base,
        {
            "paths": {
                "base_paths": [str(base)],
                "camera_count": 2,
                "camera_numbers": [1, 2],
            },
            "images": {"num_images": NUM_FRAME_PAIRS, "vector_format": [VECTOR_FORMAT]},
        },
    )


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
    _write_config(tmp_path)
    monkeypatch.chdir(tmp_path)
    app = Flask(__name__)
    app.register_blueprint(CV.calibration_bp)
    app.register_blueprint(TV.transform_bp, url_prefix="/plot")
    return app.test_client(), tmp_path


def _processor(base, **kw) -> VectorTransformProcessor:
    return VectorTransformProcessor(
        base_path=base,
        transformations=[],
        type_name="instantaneous",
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
# config.yaml and the vector files agree: the config change is checked first
# --------------------------------------------------------------------------

# Passes the processor's own name check but not the config schema, which takes
# finite scale factors only.
REFUSED_OPERATION = "scale_velocity:inf"


def _bytes_of(data_dir: Path, base: Path) -> dict:
    """The bytes of frame 1, coordinates.mat and config.yaml, to show nothing moved."""
    return {
        name: path.read_bytes()
        for name, path in (
            ("frame", data_dir / (VECTOR_FORMAT % 1)),
            ("coordinates", data_dir / "coordinates.mat"),
            ("config", base / "config.yaml"),
        )
    }


def _saved_operations(base: Path, camera: int) -> list:
    cameras = yaml.safe_load((base / "config.yaml").read_text(encoding="utf-8"))[
        "transforms"
    ]["cameras"]
    return cameras[camera]["operations"]


def test_a_transform_the_config_refuses_writes_no_vector_file(run):
    _, base = run
    cam1 = _tree(base, 1)
    before = _bytes_of(cam1, base)

    with pytest.raises(ConfigUpdateRefused, match="transforms.cameras"):
        _processor(base).transform_single_frame(
            frame=1, camera=1, transformation=REFUSED_OPERATION
        )

    assert _bytes_of(cam1, base) == before


def test_a_transform_saves_the_frames_pending_list_to_the_config(run):
    _, base = run
    processor = _processor(base)

    processor.transform_single_frame(frame=1, camera=1, transformation="flip_ud")
    result = processor.transform_single_frame(
        frame=1, camera=1, transformation="rotate_90_cw"
    )

    assert len(result["pending_transformations"]) == 2
    assert _saved_operations(base, 1) == result["pending_transformations"]


def test_the_transform_route_answers_a_refused_list_with_the_config_refusal(run):
    """A frame whose stored list the config refuses: the route answers the app's
    400 CONFIG_REFUSED body, not its own error, and writes nothing."""
    _, base = run
    cam1 = _tree(base, 1)
    frame = cam1 / (VECTOR_FORMAT % 1)
    mat = load_mat_for_transform(frame)
    mat["pending_transformations"] = [REFUSED_OPERATION]
    stamp_transform_rules(mat, [])
    save_mat_from_transform(frame, mat_dict_to_saveable(mat, frame))
    before = _bytes_of(cam1, base)
    app = Flask(__name__)
    register_json_error_handlers(app)
    app.register_blueprint(TV.transform_bp, url_prefix="/backend/plot")

    res = app.test_client().post(
        "/backend/plot/transform_frame",
        json={
            "base_path": str(base),
            "frame": 1,
            "transformation": "flip_ud",
            **_location(),
        },
    )

    assert res.status_code == REFUSED_CHANGE_STATUS, res.get_data(as_text=True)
    assert res.get_json()["status"] == CONFIG_REFUSED
    assert _bytes_of(cam1, base) == before


def test_a_cleared_transform_clears_the_config(run):
    _, base = run
    processor = _processor(base)
    processor.transform_single_frame(frame=1, camera=1, transformation="flip_ud")

    processor.clear_transformations(frame=1, camera=1)

    assert _saved_operations(base, 1) == []
    np.testing.assert_array_equal(_ux_of(_tree(base, 1), 1), _ux())


# --------------------------------------------------------------------------
# The pending list keeps every name exactly, and an unreadable one is refused
# --------------------------------------------------------------------------

# Three names of different lengths that stay three steps once simplified: any
# flips and rotations together are one of the eight turns and mirrors of the
# plane, at most two steps, so the third is a velocity operation.
THREE_OPERATIONS = ("rotate_90_cw", "flip_lr", "invert_uy")


def _uy_of(data_dir: Path, frame: int) -> np.ndarray:
    return np.asarray(_mat(data_dir, frame)["piv_result"].uy, dtype=float)


def _write_pending(data_dir: Path, value) -> None:
    """Store ``value`` as frame 1's pending list with plain savemat, as it lands,
    on a frame stamped with the current transform rules."""
    frame = data_dir / (VECTOR_FORMAT % 1)
    mat = load_mat_for_transform(frame)
    stamp_transform_rules(mat, [])
    saveable = mat_dict_to_saveable(
        {k: v for k, v in mat.items() if k != "pending_transformations"}, frame
    )
    saveable["pending_transformations"] = value
    scipy.io.savemat(str(frame), saveable, oned_as="row")


def test_three_transforms_on_one_frame_keep_all_three_names_pending(run):
    """Names of different lengths: a text array pads the shorter ones on save."""
    _, base = run
    processor = _processor(base)
    for operation in THREE_OPERATIONS:
        result = processor.transform_single_frame(
            frame=1, camera=1, transformation=operation
        )

    assert sorted(result["pending_transformations"]) == sorted(THREE_OPERATIONS)
    assert (
        processor.get_transform_status(frame=1, camera=1)["pending_transformations"]
        == result["pending_transformations"]
    )
    assert _saved_operations(base, 1) == result["pending_transformations"]


def test_apply_to_all_applies_exactly_the_three_pending_transforms(run):
    """Every frame started equal, so each must end equal to the source frame."""
    _, base = run
    processor = _processor(base)
    for operation in THREE_OPERATIONS:
        processor.transform_single_frame(frame=1, camera=1, transformation=operation)
    source = _tree(base, 1)
    expected_ux, expected_uy = _ux_of(source, 1), _uy_of(source, 1)

    result = processor.transform_all_frames(source_frame=1, source_camera=1)

    assert result["success"], result
    for data_dir, frame in [
        (source, 2),
        (source, 3),
        *((_tree(base, 2), f) for f in (1, 2, 3)),
    ]:
        np.testing.assert_array_equal(_ux_of(data_dir, frame), expected_ux)
        np.testing.assert_array_equal(_uy_of(data_dir, frame), expected_uy)


def test_a_pending_list_saved_as_a_text_array_is_refused_naming_clear_transforms(run):
    """A text array pads its names, so they cannot be read back exactly."""
    _, base = run
    cam1 = _tree(base, 1)
    _write_pending(cam1, ["rotate_180", "flip_ud"])
    before = _bytes_of(cam1, base)
    processor = _processor(base)

    single = processor.transform_single_frame(
        frame=1, camera=1, transformation="flip_lr"
    )
    batch = processor.transform_all_frames(source_frame=1, source_camera=1)

    for result in (single, batch):
        assert not result["success"]
        assert "text array" in result["error"]
        assert "Press Clear Transforms" in result["error"]
    assert _bytes_of(cam1, base) == before
    np.testing.assert_array_equal(_ux_of(_tree(base, 2), 2), _ux())


def test_a_pending_name_that_is_no_transformation_is_refused_naming_it(run):
    _, base = run
    cam1 = _tree(base, 1)
    cell = np.empty(2, dtype=object)
    cell[:] = ["flip_ud", "flip_sideways"]
    _write_pending(cam1, cell)
    before = _bytes_of(cam1, base)

    result = _processor(base).transform_single_frame(
        frame=1, camera=1, transformation="flip_lr"
    )

    assert not result["success"]
    assert "flip_sideways" in result["error"]
    assert _bytes_of(cam1, base) == before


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
