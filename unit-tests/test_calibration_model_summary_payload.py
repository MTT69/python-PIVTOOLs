"""The model summary routes answer what the record stores, never a stand-in.

- A world frame's ``origin_mm`` is the record's: every record stores it.
- A scale factor built without a calibration image names no datum view: its world frame
  answers ``image_used: false`` with ``datum_frame`` and ``datum_camera`` null, and the
  record stores ``use_image`` 0 and no frame. One built on an image names the frame and
  camera the origin was picked on. A record that does not say whether an image was used
  is refused with the regenerate sentence.
- Every model fitted to a board carries its board geometry; a record without it is refused
  with the regenerate sentence (the GUI no longer falls back to its panel defaults). A scale
  factor has no board, and answers ``geometry: null``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pytest
import scipy.io
from fixtures.backend_app import backend_client
from fixtures.stale import rewrite_mat
from test_calibration_joint_diversity import _BOARD, _rig, pose_diversity
from test_charuco_record_opencv_stamp import _pinhole  # noqa: E402  (sibling reuse)

import pivtools_cli.calibration_cli as c2
import pivtools_gui.calibration.app.views as V
from pivtools_core import calibration_settings as cs
from pivtools_gui.calibration import record as rec
from pivtools_gui.calibration.camera_model import PolynomialModel
from pivtools_gui.calibration.joint import pose_diversity_to_meta
from pivtools_gui.calibration.pipeline import build_scale_factor_record


class _FakeConfig:
    camera_count = 1
    camera_numbers = [1, 2]

    def __init__(self, base):
        self._base = base
        self.calibration = {}

    def get_calibration_source(self, idx):
        return self._base


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "get_config", lambda: _FakeConfig(tmp_path))
    return backend_client(V.calibration_bp), tmp_path


_SCALE_FACTOR_BODY = {
    "source_path_idx": 0,
    "px_per_mm": 4.0,
    "origin_px": [30.0, 40.0],
    "x_dir": "right",
    "y_dir": "up",
    "dt": 0.5,
    "no_figures": True,
}


def _scale_factor_model(client, camera: int) -> dict:
    return client.get(
        "/calibration/model",
        query_string={"method": "scale_factor", "camera": camera, "source_path_idx": 0},
    ).get_json()


def _scale_factor_dir(base: Path, camera: int) -> Path:
    return rec.mono_model_dir_for_source(base, camera, "scale_factor")


# ---------------------------------------------------------------------------
# Scale factor: with and without a calibration image
# ---------------------------------------------------------------------------


def test_an_image_less_scale_factor_names_no_datum_view(env):
    client, base = env
    r = client.post(
        "/calibration/scale_factor/generate",
        json={**_SCALE_FACTOR_BODY, "camera": 2, "frame_idx": 3, "use_image": False},
    )
    assert r.get_json()["success"] is True, r.get_json()

    m = _scale_factor_model(client, 2)

    frame = m["world_frame"]
    assert frame["image_used"] is False
    assert frame["datum_frame"] is None and frame["datum_camera"] is None
    assert m["frame_idx"] is None
    meta = rec.load_mono(_scale_factor_dir(base, 2), "scale_factor").board_meta
    assert int(meta["use_image"]) == 0
    assert "frame_idx" not in meta


def test_a_scale_factor_on_an_image_names_the_frame_its_origin_was_picked_on(
    env, monkeypatch
):
    client, base = env
    monkeypatch.setattr(
        V, "read_calibration_image", lambda *a, **k: np.zeros((300, 400), np.uint8)
    )
    r = client.post(
        "/calibration/scale_factor/generate",
        json={**_SCALE_FACTOR_BODY, "camera": 2, "frame_idx": 3},
    )
    assert r.get_json()["success"] is True, r.get_json()

    m = _scale_factor_model(client, 2)

    frame = m["world_frame"]
    assert frame["image_used"] is True
    assert (frame["datum_frame"], frame["datum_camera"]) == (3, 2)
    assert m["frame_idx"] == 3
    meta = rec.load_mono(_scale_factor_dir(base, 2), "scale_factor").board_meta
    assert (int(meta["use_image"]), int(meta["frame_idx"])) == (1, 3)


def test_a_scale_factor_answers_its_origin_mm_and_no_board_geometry(env):
    client, _base = env
    r = client.post(
        "/calibration/scale_factor/generate",
        json={
            **_SCALE_FACTOR_BODY,
            "camera": 1,
            "use_image": False,
            "origin_mm": [2.5, -1.0],
        },
    )
    assert r.get_json()["success"] is True, r.get_json()

    m = _scale_factor_model(client, 1)

    assert m["world_frame"]["origin_mm"] == [2.5, -1.0]
    assert m["origin_mm"] == [2.5, -1.0]
    assert m["geometry"] is None


def test_a_scale_factor_record_that_does_not_say_whether_an_image_was_used_is_refused(
    env,
):
    client, base = env
    record = build_scale_factor_record(
        camera=1,
        origin_px=(10.0, 20.0),
        px_per_mm=2.0,
        dt=1.0,
        x_dir="right",
        y_dir="up",
        frame_idx=1,
    )
    del record.board_meta["use_image"]
    path = rec.save_mono(record, _scale_factor_dir(base, 1))

    m = _scale_factor_model(client, 1)

    assert m["exists"] is False
    assert m["error"] == rec.DATUM_VIEW_NOT_RECORDED.format(path=path)


def test_an_image_scale_factor_record_without_its_frame_is_refused(env):
    client, base = env
    record = build_scale_factor_record(
        camera=1,
        origin_px=(10.0, 20.0),
        px_per_mm=2.0,
        dt=1.0,
        x_dir="right",
        y_dir="up",
        frame_idx=1,
    )
    del record.board_meta["frame_idx"]
    path = rec.save_mono(record, _scale_factor_dir(base, 1))

    m = _scale_factor_model(client, 1)

    assert m["exists"] is False
    assert m["error"] == rec.DATUM_VIEW_NOT_RECORDED.format(path=path)


def _cli_args(source, **overrides):
    base = dict(
        source=str(source),
        camera=1,
        image_format="calib%05d.png",
        frame=4,
        px_per_mm=4.0,
        dt=0.5,
        origin=[30.0, 40.0],
        origin_mm=None,
        x_dir="right",
        y_dir="up",
        no_figures=True,
        no_image=False,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def test_the_cli_image_less_scale_factor_stores_no_frame(tmp_path, monkeypatch):
    monkeypatch.setattr(c2, "get_config", lambda: _FakeConfig(tmp_path))

    path = c2.scale_factor_command(_cli_args(tmp_path, no_image=True))

    meta = rec.load_mono(path, "scale_factor").board_meta
    assert int(meta["use_image"]) == 0
    assert "frame_idx" not in meta


def test_the_cli_scale_factor_on_an_image_stores_its_frame(tmp_path, monkeypatch):
    monkeypatch.setattr(c2, "get_config", lambda: _FakeConfig(tmp_path))
    monkeypatch.setattr(c2, "_load_one", lambda *a, **k: np.zeros((30, 40), np.uint8))

    path = c2.scale_factor_command(_cli_args(tmp_path))

    meta = rec.load_mono(path, "scale_factor").board_meta
    assert (int(meta["use_image"]), int(meta["frame_idx"])) == (1, 4)


# ---------------------------------------------------------------------------
# Board geometry: required on every board model
# ---------------------------------------------------------------------------


_JOINT_META = {
    "excluded_views": "",
    "converged": 1,
    "cross_camera_board_agreement_mm": 0.01,
    "n_board_dots": 2,
    "image_rows": rec.format_image_rows([]),
}
# Every joint model reply carries the saved multi-camera inputs, and whether they were
# read: none are saved here, which reads.
_NO_INPUTS = {
    "datum_clicks": None,
    "origin_mm": None,
    "pairings": [],
    "skipped": [],
    "placements": [],
    "inputs_error": None,
}


def _save_joint(
    model_dir: Path, meta: dict, per_camera_rms=None, pose_diversity=None
) -> Path:
    record = rec.JointRecord(
        world_frame=rec.WorldFrame(mode="image"),
        cameras=[1, 2],
        board_type="charuco",
        models={1: _pinhole(0.2), 2: _pinhole(-0.2)},
        board={(0, 0): np.zeros(3), (1, 0): np.array([15.0, 0.0, 0.0])},
        spacing_mm=15.0,
        per_camera_rms=per_camera_rms or {1: 0.2, 2: 0.2},
        rms_px=0.2,
        board_meta=dict(meta),
        pose_diversity=pose_diversity or {"n_views": np.array([3, 3])},
    )
    return rec.save_joint(record, model_dir)


def _measured_pose_diversity() -> dict:
    """The pose-diversity block a solve of cameras 1 and 2 over three tilted views writes."""
    specs = {c: [(20.0, 90.0 * i, 700.0 + 40 * i) for i in range(3)] for c in (1, 2)}
    return pose_diversity_to_meta(pose_diversity(_BOARD, *_rig(specs)))


def _joint_model(client, model_type: str) -> dict:
    return client.get(
        "/calibration/joint/model",
        query_string={"source_path_idx": 0, "model_type": model_type},
    ).get_json()


@pytest.fixture
def joint_env(env, monkeypatch):
    monkeypatch.setattr(V, "_request_board", lambda get: ("charuco", False))
    # The pose-diversity block is not what these tests read.
    monkeypatch.setattr(V, "pose_diversity_from_meta", lambda meta: meta)
    monkeypatch.setattr(V, "_pose_diversity_payload", lambda pd: None)
    return env


def test_a_joint_pinhole_model_always_answers_its_pose_diversity(env, monkeypatch):
    """Every joint solve measures its pose diversity, so the reply always carries it."""
    monkeypatch.setattr(V, "_request_board", lambda get: ("charuco", False))
    client, base = env
    _save_joint(
        rec.joint_model_dir_for_source(base, "charuco"),
        {**_JOINT_META, "geometry": _JOINT_GEOMETRY},
        pose_diversity=_measured_pose_diversity(),
    )

    body = _joint_model(client, "pinhole")

    assert body["exists"] is True
    assert body["pose_diversity"]["cameras"] == [1, 2]
    assert set(body["pose_diversity"]["view_rms_px"]) == {
        f"{c}-{v}" for c in (1, 2) for v in range(3)
    }


def test_a_joint_pinhole_model_with_an_empty_pose_diversity_is_refused_as_stale(
    joint_env,
):
    client, base = joint_env
    path = _save_joint(
        rec.joint_model_dir_for_source(base, "charuco"),
        {**_JOINT_META, "geometry": _JOINT_GEOMETRY},
    )
    rewrite_mat(path, replace={"pose_diversity": {"_empty": 0}})

    body = _joint_model(client, "pinhole")

    assert (body["exists"], body["error"]) == (
        False,
        f"{path}: missing field 'pose_diversity' — written by an older build; "
        "regenerate it",
    )


def test_a_joint_model_answers_its_board_geometry(joint_env):
    client, base = joint_env
    geometry = {"board_type": "charuco", "squares_h": 10, "datum_frame": 1}
    _save_joint(
        rec.joint_model_dir_for_source(base, "charuco"),
        {**_JOINT_META, "geometry": geometry},
    )

    m = _joint_model(client, "pinhole")

    assert m["exists"] is True, m
    assert m["geometry"] == geometry


def test_a_joint_model_without_its_board_geometry_is_refused(joint_env):
    client, base = joint_env
    path = _save_joint(rec.joint_model_dir_for_source(base, "charuco"), _JOINT_META)

    m = _joint_model(client, "pinhole")

    assert m["exists"] is False
    assert m["error"] == rec.GEOMETRY_NOT_RECORDED.format(path=path)


def test_a_joint_model_without_its_image_rows_is_refused(joint_env):
    """A record made before the per-image rows were saved is named as such, never shown without them."""
    client, base = joint_env
    meta = {k: v for k, v in _JOINT_META.items() if k != "image_rows"}
    path = _save_joint(
        rec.joint_model_dir_for_source(base, "charuco"),
        {**meta, "geometry": _JOINT_GEOMETRY},
    )

    m = _joint_model(client, "pinhole")

    assert m["exists"] is False
    assert m["error"] == rec.IMAGE_ROWS_MISSING.format(path=path)


def _row(**residual) -> dict:
    """One per-image row of camera 2 image 3 with ``residual`` (``rms_px``/``rms_mm``)."""
    return {
        "camera": 2,
        "frame": 3,
        "labelled_by": "fiducials",
        "partner": None,
        "moved_board": False,
        "n": 40,
        "rms_px": None,
        "rms_mm": None,
        "reason": None,
        **residual,
    }


@pytest.mark.parametrize("units", ["px", "mm"])
def test_rows_with_a_residual_that_is_not_a_number_are_not_saved(units):
    with pytest.raises(ValueError) as refusal:
        rec.format_image_rows([_row(**{f"rms_{units}": float("nan")})])

    assert str(refusal.value) == rec.IMAGE_ROW_RESIDUAL_NOT_FINITE.format(
        camera=2, frame=3, value=float("nan"), units=units
    )


def test_a_joint_model_whose_rows_hold_a_residual_that_is_not_a_number_is_refused(
    joint_env,
):
    """Never answered as a row with no residual: the record is named."""
    client, base = joint_env
    stored = json.dumps([_row(rms_px=float("nan"))])
    path = _save_joint(
        rec.joint_model_dir_for_source(base, "charuco"),
        {**_JOINT_META, "image_rows": stored, "geometry": _JOINT_GEOMETRY},
    )

    m = _joint_model(client, "pinhole")

    assert (m["exists"], m["error"]) == (
        False,
        rec.IMAGE_ROWS_MALFORMED.format(
            path=path,
            why=rec.IMAGE_ROW_RESIDUAL_NOT_FINITE.format(
                camera=2, frame=3, value=float("nan"), units="px"
            ),
        ),
    )


def _save_polynomial(model_dir: Path, camera: int, meta: dict) -> Path:
    poly = PolynomialModel(
        coeffs_x=np.zeros(10),
        coeffs_y=np.zeros(10),
        x0=100.0,
        sx=100.0,
        y0=50.0,
        sy=50.0,
        image_size=(200, 100),
        rms_x_mm=0.01,
        rms_y_mm=0.01,
    )
    record = rec.MonoRecord(
        camera=camera,
        board_type="charuco",
        camera_model=poly,
        world_frame=rec.WorldFrame(mode="image"),
        board_meta=dict(meta),
    )
    return rec.save_mono(record, model_dir)


def test_a_joint_polynomial_camera_without_its_board_geometry_is_refused(joint_env):
    client, base = joint_env
    path = _save_polynomial(
        rec.mono_model_dir_for_source(base, 1, "charuco"),
        1,
        {"excluded_views": ""},
    )

    m = _joint_model(client, "polynomial")

    assert m["exists"] is False
    assert rec.GEOMETRY_NOT_RECORDED.format(path=path) in m["error"]


# ---------------------------------------------------------------------------
# The joint model: the types it serves, and the cameras the request names
# ---------------------------------------------------------------------------

_JOINT_GEOMETRY = {"board_type": "charuco", "squares_h": 10, "datum_frame": 1}


def _joint_query(client, **query) -> tuple:
    r = client.get(
        "/calibration/joint/model", query_string={"source_path_idx": 0, **query}
    )
    return r.status_code, r.get_json()


@pytest.mark.parametrize("model_type", ["polynomial3d", "scale_factor"])
def test_a_joint_model_request_for_a_type_it_does_not_serve_is_refused(
    joint_env, model_type
):
    """A joint model is a pinhole or a per-camera polynomial: another type is refused by
    name, never loaded as the pinhole record."""
    client, base = joint_env
    _save_joint(
        rec.joint_model_dir_for_source(base, "charuco"),
        {**_JOINT_META, "geometry": _JOINT_GEOMETRY},
    )

    status, body = _joint_query(client, model_type=model_type)

    assert status == 400, body
    assert body["error"] == V.JOINT_MODEL_TYPE_REFUSED.format(
        known="pinhole, polynomial", value=model_type
    )


def test_a_settings_model_type_the_joint_model_does_not_serve_is_named(
    joint_env, monkeypatch
):
    """The settings' planar type on a stepped board is the 3D polynomial, which no joint
    model is: the answer says so, never the pinhole record."""
    client, base = joint_env
    _save_joint(
        rec.joint_model_dir_for_source(base, "charuco"),
        {**_JOINT_META, "geometry": _JOINT_GEOMETRY},
    )
    monkeypatch.setattr(V, "_stored_model_type", lambda *a, **k: "polynomial3d")

    status, body = _joint_query(client)

    assert status == 200, body
    assert body == {
        "exists": False,
        "error": V.JOINT_STORED_MODEL_TYPE_REFUSED.format(
            known="pinhole, polynomial", value="polynomial3d"
        ),
        **_NO_INPUTS,
    }


@pytest.mark.parametrize("cameras", ["1,2", "2,1"])
def test_a_joint_pinhole_model_of_the_requested_cameras_is_answered(joint_env, cameras):
    client, base = joint_env
    _save_joint(
        rec.joint_model_dir_for_source(base, "charuco"),
        {**_JOINT_META, "geometry": _JOINT_GEOMETRY},
    )

    status, body = _joint_query(client, model_type="pinhole", cameras=cameras)

    assert status == 200, body
    assert body["exists"] is True and body["cameras"] == [1, 2], body


def test_a_joint_pinhole_model_answers_each_cameras_rms_and_size_in_per_camera_only(
    joint_env,
):
    client, base = joint_env
    _save_joint(
        rec.joint_model_dir_for_source(base, "charuco"),
        {**_JOINT_META, "geometry": _JOINT_GEOMETRY},
        per_camera_rms={1: 0.2, 2: 0.3},
    )

    body = _joint_model(client, "pinhole")

    assert body["exists"] is True, body
    assert {
        c: (v["rms_px"], v["image_size"]) for c, v in body["per_camera"].items()
    } == {"1": (0.2, [1280, 1024]), "2": (0.3, [1280, 1024])}
    assert "per_camera_rms" not in body and "image_sizes" not in body


def _store_camera_rms(path, camera_row: int, value: float) -> None:
    """Rewrite the saved joint model with ``value`` as the RMS of its camera at
    ``camera_row``, as a damaged file or another writer would hold it: the writer
    itself refuses a residual that is not a number."""
    models = scipy.io.loadmat(str(path))["camera_models"]
    models[0, camera_row]["cam_rms"] = np.array([[value]])
    rewrite_mat(path, replace={"camera_models": models})


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_joint_pinhole_model_whose_camera_rms_is_not_a_number_is_refused(
    joint_env, value
):
    """Never answered as a camera with no residual: the record and camera are named."""
    client, base = joint_env
    path = _save_joint(
        rec.joint_model_dir_for_source(base, "charuco"),
        {**_JOINT_META, "geometry": _JOINT_GEOMETRY},
    )
    _store_camera_rms(path, 1, value)

    body = _joint_model(client, "pinhole")

    assert (body["exists"], body["error"]) == (
        False,
        V.JOINT_CAMERA_RMS_NOT_FINITE.format(path=path, camera=2, value=value),
    )


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_joint_pinhole_model_whose_rms_is_not_a_number_is_refused(joint_env, value):
    """Never answered as a rig with no residual: the record is named."""
    client, base = joint_env
    path = _save_joint(
        rec.joint_model_dir_for_source(base, "charuco"),
        {**_JOINT_META, "geometry": _JOINT_GEOMETRY},
    )
    rewrite_mat(path, replace={"rms_px": np.array([[value]])})

    body = _joint_model(client, "pinhole")

    assert (body["exists"], body["error"]) == (
        False,
        V.JOINT_RMS_NOT_FINITE.format(path=path, value=value),
    )


@pytest.mark.parametrize("cameras", ["1", "1,2,3"])
def test_a_joint_pinhole_model_of_other_cameras_is_not_answered_as_these(
    joint_env, cameras
):
    """The request's cameras are the ones the panel shows: a pinhole record solved over
    another set is named as such, never shown as a model of these."""
    client, base = joint_env
    path = _save_joint(
        rec.joint_model_dir_for_source(base, "charuco"),
        {**_JOINT_META, "geometry": _JOINT_GEOMETRY},
    )

    status, body = _joint_query(client, model_type="pinhole", cameras=cameras)

    assert status == 200, body
    requested = [int(c) for c in cameras.split(",")]
    assert body == {
        "exists": False,
        "error": V.JOINT_CAMERAS_DIFFER.format(
            path=path, solved=[1, 2], requested=requested
        ),
        **_NO_INPUTS,
    }


@pytest.mark.parametrize("cameras", ["x", "1,0"])
def test_a_joint_pinhole_request_refuses_cameras_that_are_not_cameras(
    joint_env, cameras
):
    client, _base = joint_env

    status, body = _joint_query(client, model_type="pinhole", cameras=cameras)

    assert status == 400, body
    assert body["error"] == V.CAMERAS_REFUSED.format(value=cameras)


# ---------------------------------------------------------------------------
# The stereo camera pair: one reader, refusing a pair that is not two cameras
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pair", ["1", "1,2,3"])
def test_a_stereo_model_request_naming_a_pair_that_is_not_two_cameras_is_refused(
    joint_env, pair
):
    client, _base = joint_env

    r = client.get(
        "/calibration/model",
        query_string={"method": "stereo", "camera_pair": pair, "source_path_idx": 0},
    )

    body = r.get_json()
    assert r.status_code == 400, body
    assert body["error"] == V.CAMERA_PAIR_NOT_TWO.format(pair=pair.split(","))


def test_the_cli_image_less_scale_factor_needs_no_image_settings(tmp_path, monkeypatch):
    """A source whose settings.yaml exists with its image format and type unset (the
    state the GUI leaves for a scale factor built without images) still builds an
    image-less scale factor: no image key is read."""
    monkeypatch.setattr(c2, "get_config", lambda: _FakeConfig(tmp_path))
    monkeypatch.setattr(
        c2,
        "_load_one",
        lambda *a, **k: pytest.fail("no frame is read without an image"),
    )
    cs.save_settings(tmp_path, {"rig": {"dt": 0.25}})
    assert cs.read_stored_settings(tmp_path)["image"]["image_format"] is None

    path = c2.scale_factor_command(_cli_args(tmp_path, no_image=True, dt=None))

    record = rec.load_mono(path, "scale_factor")
    assert float(record.board_meta["dt"]) == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# A number the record stores: missing is an older record, malformed is a damaged one
# ---------------------------------------------------------------------------


def _scale_factor_with(base: Path, **meta) -> Path:
    """A camera 1 scale factor record whose board_meta carries ``meta`` (None deletes)."""
    record = build_scale_factor_record(
        camera=1,
        origin_px=(10.0, 20.0),
        px_per_mm=2.0,
        dt=1.0,
        x_dir="right",
        y_dir="up",
        frame_idx=1,
    )
    for key, value in meta.items():
        if value is None:
            del record.board_meta[key]
        else:
            record.board_meta[key] = value
    return rec.save_mono(record, _scale_factor_dir(base, 1))


def test_a_scale_factor_that_records_no_dt_was_made_by_an_older_pivtools(env):
    client, base = env
    path = _scale_factor_with(base, dt=None)
    m = _scale_factor_model(client, 1)
    assert m == {"exists": False, "error": rec.DT_NOT_RECORDED.format(path=path)}


@pytest.mark.parametrize(
    "field, value",
    [
        ("dt", "abc"),
        ("dt", np.array([0.5, 0.5])),
        ("spacing_mm", "abc"),
        ("n_views", "abc"),
        ("n_views", 2.5),
    ],
    ids=["dt-text", "dt-two-values", "spacing-text", "n_views-text", "n_views-half"],
)
def test_a_number_the_record_stores_malformed_is_refused_as_damage_naming_it(
    env, field, value
):
    """A stored number that is not one is damage, named with its field and the file:
    never a model summary with the number missing, never a 500."""
    client, base = env
    path = _scale_factor_with(base, **{field: value})
    stored = rec.load_mono(path, "scale_factor").board_meta[field]
    m = _scale_factor_model(client, 1)
    assert m == {
        "exists": False,
        "error": V.BOARD_META_DAMAGED.format(path=path, field=field, value=stored),
    }


def test_a_stereo_record_whose_board_spacing_is_malformed_is_refused_as_damage(
    tmp_path, monkeypatch
):
    from test_calibration_stereo_pair_order import BOARD, _save_reversed
    from test_calibration_stereo_pair_order import _FakeConfig as _StereoConfig

    record = _save_reversed(tmp_path)
    record.board_meta["spacing_mm"] = "abc"
    path = rec.save_stereo(
        record, rec.stereo_model_dir_for_source(tmp_path, 2, 1, BOARD)
    )
    monkeypatch.setattr(V, "get_config", lambda: _StereoConfig(tmp_path))
    m = (
        backend_client(V.calibration_bp)
        .get(
            "/calibration/model",
            query_string={
                "source_path_idx": 0,
                "method": "stereo",
                "camera_pair": "1,2",
            },
        )
        .get_json()
    )
    assert m == {
        "exists": False,
        "error": V.BOARD_META_DAMAGED.format(
            path=path, field="spacing_mm", value="abc"
        ),
    }
