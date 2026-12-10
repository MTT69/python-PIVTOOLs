"""Generate / detect / restore routes: no fabricated values, no silent fallbacks.

Drives the REAL Flask handlers against a tmp workspace with ``get_config``, image loading
and the board detector mocked (the ``env`` fixture of the ``detect_views`` suite):

- The world frame is read from what the click route saved: camera 1's datum clicks
  (kept with the drawing's labels on a view the detector labelled), else a typed
  ``origin_mm``. A generate request naming clicks, camera 2's clicks or origin_mm is
  refused by name; clicks on a labelled view other than camera 1's datum are refused on
  a mono save and kept (with the drawing's labels) on a stereo one, where they tie the
  other camera's clicks;
  a typed origin_mm beside saved datum clicks is refused; ``load_model`` returns the
  saved clicks and origin_mm, with or without a model.
- Stereo responses take ``method`` / ``num_pairs_used`` from the record or raise; every
  mono/stereo generate and load states ``rms_units`` (``px``, or ``mm`` for a planar
  polynomial).
- ``snap_fiducial`` requires the click, resolves the camera like ``detect_datum`` and
  refuses a datum detection made for another source/board/frame.
- the model is the settings sidecar's ``methods.planar.model_type``; a request
  naming a ``model_type`` is refused. ``camera_pair`` absent from request and rig is
  an error.
- A frame input saved while the model was solving refuses the generate: the model would
  carry a frame the sidecar no longer holds.
- A stereo generate with a view one camera labels by its clicks and the other camera has
  no clicks at is refused before any solve, naming the camera and the view, from fresh
  or stored detections.
- ``_joint_detect``: a read-only sidecar write is reported, a ValueError raises.
- The joint origin: ``joint/inputs/save`` stores a typed ``origin_mm`` alone or with the
  coords (absent keeps it, null clears it), refuses it beside the datum's clicks either
  way round, and ``joint/inputs`` returns it; the overlay and the solve read it.
- Joint datum clicks are saved only on a datum view its detection labelled.
- The joint coords save is a partial: each key it names replaces the stored key, null
  removes it, the rest are kept, per source; every check runs on the merged block; a
  key the wizard does not save (``board_release`` among them) is refused by name.
- ``DETECTOR_VERSION`` 5: detections cached by an older detector are stale.
"""

from __future__ import annotations

# ruff: noqa: F811  (the imported ``env`` pytest fixture is re-bound by every test's parameter)
import dataclasses
import time

import numpy as np
import pytest
from fixtures.calibration_boards import charuco_board, dot_board
from fixtures.frames import corner_clicks
from flask import Flask
from test_calibration_detect_views_routes import (  # noqa: E402  (sibling-test reuse)
    FMT,
    N_VIEWS,
    TILTS,
    H,
    W,
    _FakeConfig,
    _frame_image,
    _mono_key,
    _post_views,
    _RefusesFrameTwo,
    _tilt,
    env,  # noqa: F401  (pytest fixture)
)
from test_calibration_sidecar_resolve import (  # noqa: E402
    SPACING_MM,
    _clicks_from_detection,
    _detection,
)

import pivtools_gui.calibration.app.views as V
from pivtools_core import calibration_settings as cs
from pivtools_core.config import CALIBRATION_SOURCE_OUT_OF_RANGE, CalibrationSourceError
from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration import inputs_store as INP
from pivtools_gui.calibration import record as rec
from pivtools_gui.calibration.detection import dots
from pivtools_gui.calibration.detection.base import DetectionResult
from pivtools_gui.calibration.detection.dot_board import DotBoardParams, detector_board
from pivtools_gui.calibration.pipeline import Calibrator
from pivtools_gui.calibration.stereo_model import StereoCalibrator

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _gen(client, **extra):
    """POST generate_model with the suite's defaults (figures off, dt given)."""
    body = {
        "source_path_idx": 0,
        "image_format": FMT,
        "frame_total": N_VIEWS,
        "datum_frame": 1,
        "dt": 1.0,
        "no_figures": True,
        **extra,
    }
    return client.post("/calibration/generate_model", json=body)


def _frame_request(camera: int = 1, origin_mm=(2.5, 5.0)) -> dict:
    """``camera``'s world-frame clicks on its datum view (frame 1), as the GUI sends them:
    origin on the bottom-left dot, +X along the bottom row, +Y up the first column."""
    px = _clicks_from_detection(_detection(_tilt(1, camera))[0])
    return {
        **{role: {"px": px[role]} for role in CR.CLICK_ROLES},
        "origin_mm": None if origin_mm is None else list(origin_mm),
    }


def _save_frame(client, stereo: bool = False, **body):
    """POST the click route: camera 1's datum clicks unless ``body`` names its own."""
    where = {"method": "stereo", "camera_pair": [1, 2]} if stereo else {"camera": 1}
    payload = {
        "source_path_idx": 0,
        "image_format": FMT,
        "frame_total": N_VIEWS,
        "datum_frame": 1,
        **where,
        "clicks": {"1": {"1": _frame_request()}},
        **body,
    }
    return client.post("/calibration/clicks/save", json=payload)


def _mono_dir(base):
    return rec.mono_model_dir_for_source(base, 1, "dotboard")


def _stereo_dir(base):
    return rec.stereo_model_dir_for_source(base, 1, 2, "dotboard")


def _load_model(client, **query):
    q = {"source_path_idx": 0, **query}
    return client.get("/calibration/model", query_string=q).get_json()


# The drawing labels of the corner dots the clicks name (15 x 12 dots, row 0 at the top).
CORNER_LABELS = [[0, 11], [14, 11], [0, 0]]


# ---------------------------------------------------------------------------
# The world frame comes from the saved clicks
# ---------------------------------------------------------------------------


def test_clicks_saved_on_camera_1s_labelled_datum_keep_the_drawing_labels(env):
    client, base, _params = env

    r = _save_frame(client)

    assert r.status_code == 200, r.get_json()
    view = r.get_json()["views"]["1"]["1"]
    assert view["status"] == "ok", view
    assert [view["record"][k]["index"] for k in CR.CLICK_ROLES] == CORNER_LABELS
    assert view["record"]["origin_mm"] == [2.5, 5.0]
    assert INP.load_inputs(_mono_dir(base)).clicks == {1: {1: view["record"]}}


def test_clicks_on_a_labelled_view_that_does_not_set_the_frame_are_refused(env):
    client, base, _params = env

    body = _save_frame(client, clicks={"1": {"2": _frame_request()}}).get_json()

    ((camera, views),) = body["views"].items()
    (view,) = views.values()
    assert (view["status"], view["reason"]) == ("refused", CR.LABELLED_VIEW_NOT_FRAME)
    assert INP.load_inputs(_mono_dir(base)).clicks == {}


@pytest.mark.parametrize("camera, frame", [(2, 1), (2, 3), (1, 3)])
def test_a_stereo_pair_keeps_clicks_on_a_labelled_view_as_the_dots_it_is_tied_by(
    env, camera, frame
):
    """Every view of a flat pair is matched across the cameras, so clicks on a labelled
    view of either camera are the dots the other camera's clicks there are tied to."""
    client, base, _params = env
    px = _clicks_from_detection(_detection(_tilt(frame, camera))[0])
    request = {**{role: {"px": px[role]} for role in CR.CLICK_ROLES}, "origin_mm": None}
    clicks = {str(camera): {str(frame): request}}

    body = _save_frame(client, stereo=True, clicks=clicks).get_json()

    view = body["views"][str(camera)][str(frame)]
    assert view["status"] == "ok", view
    assert [view["record"][k]["index"] for k in CR.CLICK_ROLES] == CORNER_LABELS
    assert INP.load_inputs(_stereo_dir(base)).clicks == {
        camera: {frame: view["record"]}
    }


@pytest.mark.parametrize("stereo", [False, True])
def test_generate_reads_camera_1s_saved_datum_clicks(env, stereo):
    client, _base, _params = env
    assert _save_frame(client, stereo=stereo).get_json()["success"]
    where = {"method": "stereo", "camera_pair": [1, 2]} if stereo else {"camera": 1}

    body = _gen(client, **where).get_json()

    assert body["success"] is True, body
    query = {"method": "stereo", "camera_pair": "1,2"} if stereo else {"camera": 1}
    frame = _load_model(client, **query)["world_frame"]
    assert frame["mode"] == "clicks" and frame["origin_mm"] == [2.5, 5.0]


@pytest.mark.parametrize("stereo", [False, True])
def test_the_model_names_the_view_its_world_frame_was_set_on(env, stereo):
    """The GUI draws the frame's arrows on the datum view the RECORD names, whatever the
    form's datum is now: camera 1's view 1 here (frame numbers count from 1)."""
    client, _base, _params = env
    assert _save_frame(client, stereo=stereo).get_json()["success"]
    where = {"method": "stereo", "camera_pair": [1, 2]} if stereo else {"camera": 1}
    assert _gen(client, **where).get_json()["success"]

    query = {"method": "stereo", "camera_pair": "1,2"} if stereo else {"camera": 1}
    frame = _load_model(client, **query)["world_frame"]
    assert frame["image_used"] is True
    assert (frame["datum_frame"], frame["datum_camera"]) == (1, 1)


@pytest.mark.parametrize("stereo", [False, True])
def test_a_model_that_does_not_name_its_datum_view_is_refused(env, stereo):
    client, base, _params = env
    assert _save_frame(client, stereo=stereo).get_json()["success"]
    where = {"method": "stereo", "camera_pair": [1, 2]} if stereo else {"camera": 1}
    assert _gen(client, **where).get_json()["success"]
    if stereo:
        path = rec.resolve_stereo_path(_stereo_dir(base))
        record = rec.load_stereo(path)
    else:
        path = rec.resolve_mono_path(_mono_dir(base))
        record = rec.load_mono(path)
    del record.board_meta["geometry"]["datum_frame"]
    if stereo:
        rec.save_stereo(record, _stereo_dir(base))
    else:
        rec.save_mono(record, _mono_dir(base))

    query = {"method": "stereo", "camera_pair": "1,2"} if stereo else {"camera": 1}
    body = _load_model(client, **query)
    assert body["exists"] is False
    assert body["error"] == rec.DATUM_VIEW_NOT_RECORDED.format(path=path)


def test_generate_without_saved_datum_clicks_on_a_board_without_fiducials_says_to_click(
    env,
):
    client, _base, _params = env

    body = _gen(client, camera=1).get_json()

    assert body["success"] is False
    assert "click the origin, +X and +Y dots" in body["error"]


@pytest.mark.parametrize("stereo", [False, True])
@pytest.mark.parametrize("key", ["clicks", "clicks2"])
def test_a_generate_request_naming_clicks_is_refused(env, key, stereo):
    """Whatever its value: clicks are saved with the click route only."""
    client, _base, _params = env
    where = {"method": "stereo", "camera_pair": [1, 2]} if stereo else {"camera": 1}

    r = _gen(client, **where, **{key: None})

    assert r.status_code == 400
    assert r.get_json()["error"] == V.REQUEST_FRAME_INPUT_REFUSED.format(key=key)


def _spy_mono(monkeypatch) -> list:
    """Record each mono solve's frame inputs, and stop there."""
    seen: list = []

    def _spy(self, images, **kwargs):
        seen.append((kwargs["clicks"], kwargs["origin_mm"]))
        raise RuntimeError("stop after the frame inputs")

    monkeypatch.setattr(Calibrator, "run_mono", _spy)
    return seen


def test_a_generate_requests_origin_mm_is_stored_and_read_by_every_regenerate(
    env, monkeypatch
):
    """The request's origin_mm is a user input: it lives in inputs.mat, so a regenerate
    without it never drops back to (0, 0)."""
    client, base, _params = env
    seen = _spy_mono(monkeypatch)

    _gen(client, camera=1, origin_mm=[7.0, -2.0])
    _gen(client, camera=1)

    assert seen == [(None, [7.0, -2.0]), (None, [7.0, -2.0])]
    assert INP.load_inputs(_mono_dir(base)).origin_mm == [7.0, -2.0]


@pytest.mark.parametrize("stereo", [False, True])
def test_a_generate_requests_origin_mm_beside_saved_datum_clicks_is_refused(
    env, stereo
):
    client, base, _params = env
    _save_frame(client, stereo=stereo)
    where = {"method": "stereo", "camera_pair": [1, 2]} if stereo else {"camera": 1}

    body = _gen(client, **where, origin_mm=[7.0, -2.0]).get_json()

    assert body["success"] is False
    assert body["error"] == CR.TYPED_ORIGIN_BESIDE_CLICKS
    side = INP.load_inputs(_stereo_dir(base) if stereo else _mono_dir(base))
    assert side.origin_mm is None


def test_a_generate_requests_malformed_origin_mm_is_a_caller_error(env):
    client, _base, _params = env

    r = _gen(client, camera=1, origin_mm=[7.0])

    assert r.status_code == 400
    assert "origin_mm" in r.get_json()["error"]


def test_generate_uses_the_typed_origin_mm_of_a_datum_without_clicks(env, monkeypatch):
    client, _base, _params = env
    saved = _save_frame(client, clicks={}, origin_mm=[7.0, -2.0]).get_json()
    assert saved["success"] is True and saved["origin_mm"] == [7.0, -2.0], saved
    seen = {}

    def _spy(self, images, **kwargs):
        seen.update(clicks=kwargs["clicks"], origin_mm=kwargs["origin_mm"])
        raise RuntimeError("stop after the frame inputs")

    monkeypatch.setattr(Calibrator, "run_mono", _spy)

    _gen(client, camera=1)

    assert seen == {"clicks": None, "origin_mm": [7.0, -2.0]}


@pytest.mark.parametrize("typed_first", [False, True])
def test_a_typed_origin_mm_beside_saved_datum_clicks_is_refused(env, typed_first):
    """The datum's clicks carry their own origin_mm: one of the two names the origin."""
    client, base, _params = env
    first, second = (
        ({"clicks": {}, "origin_mm": [7.0, -2.0]}, {})
        if typed_first
        else ({}, {"clicks": {}, "origin_mm": [7.0, -2.0]})
    )
    assert _save_frame(client, **first).get_json()["success"]
    before = INP.load_inputs(_mono_dir(base))

    body = _save_frame(client, **second).get_json()

    assert body["success"] is False
    assert body["error"] == CR.TYPED_ORIGIN_BESIDE_CLICKS
    after = INP.load_inputs(_mono_dir(base))
    assert (after.clicks, after.origin_mm) == (before.clicks, before.origin_mm)


def test_load_model_returns_the_saved_frame_inputs_with_or_without_a_model(env):
    client, base, _params = env
    record = _save_frame(client, stereo=True).get_json()["views"]["1"]["1"]["record"]
    assert _gen(client, method="stereo", camera_pair=[1, 2]).get_json()["success"]

    live = _load_model(client, method="stereo", camera_pair="1,2")
    assert live["exists"] is True
    assert live["clicks"] == {"1": {"1": record}} and live["origin_mm"] is None
    assert "world_frame2" not in live

    for path in _stereo_dir(base).glob("*.mat"):
        if path.name != INP.INPUTS_FILENAME:
            path.unlink()
    gone = _load_model(client, method="stereo", camera_pair="1,2")
    assert gone["exists"] is False
    assert gone["clicks"] == {"1": {"1": record}} and gone["origin_mm"] is None


def test_stereo_regenerates_from_the_saved_clicks_and_detections(env):
    client, _base, _params = env
    _save_frame(client, stereo=True)
    first = _gen(client, method="stereo", camera_pair=[1, 2]).get_json()
    assert first["success"] is True, first

    again = _gen(client, method="stereo", camera_pair=[1, 2]).get_json()

    assert again["success"] is True, again
    assert again["detections_cached"] is True


def _tie_clicks(*views) -> dict:
    """The click route's ``clicks`` with each ``(camera, frame)`` in ``views`` clicked on its
    corner dots, and camera 1's datum clicks."""
    clicks: dict = {"1": {"1": _frame_request()}}
    for camera, frame in views:
        px = _clicks_from_detection(_detection(_tilt(frame, camera))[0])
        request = {**{r: {"px": px[r]} for r in CR.CLICK_ROLES}, "origin_mm": None}
        clicks.setdefault(str(camera), {})[str(frame)] = request
    return clicks


def _clicked(det):
    """``det`` as its clicks alone would have labelled it."""
    return dataclasses.replace(det, anchored_by=CR.ANCHORED_BY_CLICKS)


def _label_by_clicks(monkeypatch, *views) -> None:
    """Detect each ``(camera, frame)`` in ``views`` as a view its clicks alone label."""
    detect = V._detect_parallel

    def _detect(board, p, imgs, spacing_mm=None, on_done=None):
        dets = detect(board, p, imgs, spacing_mm, on_done)
        return [
            _clicked(det) if (int(img[0, 1]), int(img[0, 0])) in views else det
            for img, det in zip(imgs, dets, strict=True)
        ]

    monkeypatch.setattr(V, "_detect_parallel", _detect)


@pytest.mark.parametrize(
    "clicked, problem",
    [
        (
            [(2, 2)],
            CR.CLICKS_MISSING.format(where="view 2", clicked=2, other=1),
        ),
        (
            [(1, 1), (2, 2), (2, 3)],
            "; ".join(
                [
                    CR.CLICKS_MISSING.format(where="view 1", clicked=1, other=2),
                    CR.CLICKS_MISSING.format(
                        where="view 2 and view 3", clicked=2, other=1
                    ),
                ]
            ),
        ),
    ],
    ids=["one-view", "views-in-both-cameras"],
)
def test_a_stereo_generate_refuses_views_clicked_in_one_camera_only_before_any_solve(
    env, monkeypatch, clicked, problem
):
    client, _base, _params = env
    saved = _save_frame(client, stereo=True, clicks=_tie_clicks(*clicked)).get_json()
    assert saved["success"], saved
    _label_by_clicks(monkeypatch, *clicked)
    seen = _spy_mono(monkeypatch)

    body = _gen(client, method="stereo", camera_pair=[1, 2]).get_json()

    assert body == {
        "success": False,
        "error": CR.STEREO_LABELLING_REFUSED.format(problems=problem),
    }
    assert seen == []


def test_a_stereo_regenerate_refuses_stored_detections_clicked_in_one_camera_only(
    env, monkeypatch
):
    """The stored detections keep what labelled them, so a regenerate from them is
    refused the same way."""
    client, base, _params = env
    saved = _save_frame(client, stereo=True, clicks=_tie_clicks((2, 2))).get_json()
    assert saved["success"], saved
    assert _gen(client, method="stereo", camera_pair=[1, 2]).get_json()["success"]
    side = INP.load_inputs(_stereo_dir(base))
    side.detections[2][1] = _clicked(side.detections[2][1])
    INP.save_inputs(
        _stereo_dir(base),
        path_type="stereo",
        board_type="dotboard",
        detections=side.detections,
    )
    seen = _spy_mono(monkeypatch)

    body = _gen(client, method="stereo", camera_pair=[1, 2]).get_json()

    assert body["error"] == CR.STEREO_LABELLING_REFUSED.format(
        problems=CR.CLICKS_MISSING.format(where="view 2", clicked=2, other=1)
    )
    assert seen == []


# ---------------------------------------------------------------------------
# nothing fabricated in the responses; rms units stated
# ---------------------------------------------------------------------------


def test_stereo_generate_response_states_method_and_units(env):
    client, _base, _params = env
    _save_frame(client, stereo=True)

    body = _gen(client, method="stereo", camera_pair=[1, 2]).get_json()

    assert body["success"] is True, body
    assert body["method"] == "stereoCalibrate"
    assert body["num_pairs_used"] == N_VIEWS
    assert body["rms_units"] == "px"


def test_stereo_generate_refuses_record_without_n_stereo_views(env, monkeypatch):
    client, _base, _params = env
    _save_frame(client, stereo=True)
    real = StereoCalibrator.run_stereo

    def _no_count(self, *a, **k):
        record = real(self, *a, **k)
        record.board_meta.pop("n_stereo_views")
        return record

    monkeypatch.setattr(StereoCalibrator, "run_stereo", _no_count)

    body = _gen(client, method="stereo", camera_pair=[1, 2]).get_json()

    assert body["success"] is False
    assert "n_stereo_views" in body["error"]


def test_load_model_stereo_without_stereo_method_reports_it(env):
    client, base, _params = env
    _save_frame(client, stereo=True)
    body = _gen(client, method="stereo", camera_pair=[1, 2]).get_json()
    record = rec.load_stereo(body["model_path"])
    record.board_meta.pop("stereo_method")
    rec.save_stereo(record, _stereo_dir(base))

    loaded = _load_model(client, method="stereo", camera_pair="1,2")

    assert loaded["exists"] is False
    assert "stereo_method" in loaded["error"]


def test_mono_generate_and_load_state_rms_units(env):
    client, _base, _params = env
    _save_frame(client)

    gen = _gen(client, camera=1).get_json()
    assert gen["success"] is True, gen
    assert gen["model_type"] == "pinhole" and gen["rms_units"] == "px"

    loaded = _load_model(client, camera=1)
    assert loaded["exists"] is True and loaded["rms_units"] == "px"


# ---------------------------------------------------------------------------
# snap_fiducial
# ---------------------------------------------------------------------------


def _detect_datum(client, **extra):
    body = {
        "source_path_idx": 0,
        "camera": 1,
        "datum_frame": 1,
        "image_format": FMT,
        **extra,
    }
    r = client.post("/calibration/detect_datum", json=body).get_json()
    assert r["success"] is True, r
    return r


def _snap(client, **extra):
    body = {"source_path_idx": 0, "datum_frame": 1, **extra}
    return client.post("/calibration/snap_fiducial", json=body)


def test_snap_fiducial_requires_the_click(env):
    client, _base, _params = env
    _detect_datum(client)

    r = _snap(client, camera=1, click_y=10.0)

    assert r.status_code == 400 and "click_x" in r.get_json()["error"]


def test_snap_fiducial_snaps_the_click_on_the_named_camera(env):
    client, _base, _params = env
    datum = _detect_datum(client)
    px = datum["image_points"][0]

    r = _snap(client, camera=1, click_x=px[0] + 0.4, click_y=px[1] - 0.4)

    assert r.status_code == 200, r.get_json()
    assert r.get_json()["snapped_x"] == pytest.approx(px[0])


def test_snap_fiducial_without_a_camera_is_refused_not_read_as_the_rigs(env):
    client, _base, _params = env
    datum = _detect_datum(client)
    px = datum["image_points"][0]

    r = _snap(client, click_x=px[0], click_y=px[1])

    assert r.status_code == 400
    assert r.get_json() == {"error": V.CAMERA_REQUIRED.format(field="camera")}


def test_snap_fiducial_refuses_a_datum_detected_for_another_frame(env):
    client, _base, _params = env
    _detect_datum(client, datum_frame=1)

    r = _snap(client, camera=1, datum_frame=2, click_x=10.0, click_y=10.0)

    assert r.status_code == 400
    assert "detect the datum first" in r.get_json()["error"]


def test_two_cameras_keep_separate_datum_detections(env):
    """Design A picks on both cameras at once: camera 2's detect must not evict camera 1's."""
    client, _base, _params = env
    d1 = _detect_datum(client, camera=1)
    _detect_datum(client, camera=2)

    px = d1["image_points"][5]
    r = _snap(client, camera=1, click_x=px[0], click_y=px[1])

    assert r.status_code == 200 and r.get_json()["snapped_x"] == pytest.approx(px[0])


@pytest.mark.parametrize("failure", ["refused", "unreadable"])
def test_a_datum_detect_that_fails_drops_the_cameras_earlier_datum(
    env, monkeypatch, failure
):
    """Snap must never use a datum detected before a later detect of the same datum
    failed: the image may have changed in between."""
    client, _base, _params = env
    datum = _detect_datum(client)
    px = datum["image_points"][0]
    assert _snap(client, camera=1, click_x=px[0], click_y=px[1]).status_code == 200

    def _load(cam, frame, src, fmt=None, typ=None, normalize_uint8=True):
        if failure == "unreadable":
            raise FileNotFoundError("calibration image not found: cal_001.tif")
        return _frame_image(2, cam)  # a view the refusing detector finds no board in

    monkeypatch.setattr(V, "_load_one", _load)
    board = V._resolve_board(None)
    monkeypatch.setattr(
        V, "_resolve_board", lambda get: (*board[:3], _RefusesFrameTwo())
    )
    body = {"source_path_idx": 0, "camera": 1, "datum_frame": 1, "image_format": FMT}
    failed = client.post("/calibration/detect_datum", json=body).get_json()
    assert failed["success"] is False, failed

    r = _snap(client, camera=1, click_x=px[0], click_y=px[1])
    assert r.status_code == 400 and "detect the datum first" in r.get_json()["error"]


# ---------------------------------------------------------------------------
# a cached re-solve that needs images raises naming the frame
# ---------------------------------------------------------------------------


def test_cached_resolve_with_figures_and_missing_image_raises(env, monkeypatch):
    client, base, params = env
    INP.save_inputs(
        rec.mono_model_dir_for_source(base, 1, "dotboard"),
        path_type="mono",
        board_type="dotboard",
        detections={1: [_detection(t)[0] for t in TILTS]},
        image_size_by_cam={1: (W, H)},
        det_key=_mono_key(params),
        clicks={1: {1: corner_clicks(_detection(TILTS[0])[0], [2.5, 5.0])}},
    )

    def _load(cam, frame, src, fmt=None, typ=None, normalize_uint8=True):
        if frame == 2:
            raise FileNotFoundError("calibration image not found: cal_002.tif")
        return _frame_image(frame, cam)

    monkeypatch.setattr(V, "_load_one", _load)

    body = _gen(client, camera=1, no_figures=False).get_json()

    assert body["success"] is False
    assert "cal_002.tif" in body["error"]


# ---------------------------------------------------------------------------
# model_type resolution
# ---------------------------------------------------------------------------


def test_generate_model_type_absent_uses_settings(env):
    client, base, _params = env
    settings = cs.default_settings()
    settings["image"].update(image_format=FMT, image_type="standard")
    settings["board"] = dot_board(pitch_mm=SPACING_MM)
    settings["methods"]["planar"]["model_type"] = "polynomial"
    cs.save_settings(base, settings)
    _save_frame(client)

    body = _gen(client, camera=1).get_json()

    assert body["success"] is True, body
    assert body["model_type"] == "polynomial"
    assert body["rms_units"] == "mm"


@pytest.mark.parametrize("model_type", ["pinhole", "polynomial", None])
def test_a_request_model_type_is_refused(env, model_type):
    """The model is the settings sidecar's: the route reads no model_type of its own."""
    client, _base, _params = env

    r = _gen(client, camera=1, model_type=model_type)

    assert r.status_code == 400
    assert r.get_json()["error"] == V.REQUEST_MODEL_TYPE_REFUSED


# ---------------------------------------------------------------------------
# camera_pair is required (request, else rig)
# ---------------------------------------------------------------------------


def test_detect_views_stereo_without_camera_pair_is_an_error(env, monkeypatch):
    client, _base, _params = env
    monkeypatch.setattr(V, "_sidecar_rig", lambda get: {})

    r = client.post(
        "/calibration/detect_views",
        json={
            "source_path_idx": 0,
            "image_format": FMT,
            "frame_total": N_VIEWS,
            "method": "stereo",
        },
    )

    assert r.status_code == 400
    assert "camera_pair is required" in r.get_json()["error"]


def test_generate_stereo_without_camera_pair_is_an_error(env, monkeypatch):
    client, _base, _params = env
    monkeypatch.setattr(V, "_sidecar_rig", lambda get: {})

    r = _gen(_json_app_client(), method="stereo")
    body = r.get_json()

    assert r.status_code == 400, body
    assert body["success"] is False
    assert "camera_pair is required" in body["error"]


def test_stereo_pair_never_comes_from_the_defaults_template(env, monkeypatch):
    """No sidecar + no request pair is an error even though the defaults template
    carries ``rig.camera_pair = [1, 2]`` (the pair must be a user choice)."""
    client, _base, _params = env
    monkeypatch.setattr(V, "_rig", lambda get: {"camera_pair": [1, 2]})
    monkeypatch.setattr(V.cs, "try_load_settings", lambda source: None)

    r = client.post(
        "/calibration/detect_views",
        json={
            "source_path_idx": 0,
            "image_format": FMT,
            "frame_total": N_VIEWS,
            "method": "stereo",
        },
    )

    assert r.status_code == 400
    assert "no settings sidecar" in r.get_json()["error"]


def test_restore_detections_stereo_rig_pair_is_used(env, monkeypatch):
    """The rig pair (not a literal [1, 2]) decides which sidecar is restored."""
    client, base, _params = env
    monkeypatch.setattr(V, "_sidecar_rig", lambda get: {"camera_pair": [2, 3]})

    r = client.post(
        "/calibration/restore_detections",
        json={
            "source_path_idx": 0,
            "image_format": FMT,
            "frame_total": N_VIEWS,
            "method": "stereo",
        },
    ).get_json()

    assert r["exists"] is False


# ---------------------------------------------------------------------------
# a frame input saved while the model was solving refuses the generate
# ---------------------------------------------------------------------------


def test_frame_clicks_saved_while_solving_refuse_the_generate(env, monkeypatch):
    client, base, _params = env
    record = _save_frame(client).get_json()["views"]["1"]["1"]["record"]
    moved = {**record, "origin_mm": [40.0, 50.0]}
    real = Calibrator.run_mono

    def _commit_during_solve(self, *a, **k):
        solved = real(self, *a, **k)
        INP.save_inputs(
            _mono_dir(base),
            path_type="mono",
            board_type="dotboard",
            clicks={1: {1: moved}},
        )
        return solved

    monkeypatch.setattr(Calibrator, "run_mono", _commit_during_solve)

    body = _gen(client, camera=1).get_json()

    assert body["success"] is False
    assert "changed while" in body["error"]
    assert INP.load_inputs(_mono_dir(base)).clicks == {1: {1: moved}}
    assert sorted(q.name for q in _mono_dir(base).glob("*.mat")) == [
        INP.INPUTS_FILENAME
    ]


# ---------------------------------------------------------------------------
# _joint_detect persist
# ---------------------------------------------------------------------------


def _joint_env(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "get_config", lambda: _FakeConfig(tmp_path))
    monkeypatch.setattr(V, "_source_path", lambda idx: tmp_path)
    monkeypatch.setattr(
        V,
        "_load_views",
        lambda cam, n, src, fmt, typ: [_frame_image(k + 1, cam) for k in range(n)],
    )
    monkeypatch.setattr(
        V,
        "_detect_parallel",
        lambda board, p, imgs, spacing_mm=None, on_done=None: [
            _detection(TILTS[0])[0] for _ in imgs
        ],
    )
    V._joint_detect_cache.clear()
    params = DotBoardParams(detector_board(dot_board(pitch_mm=SPACING_MM)))
    return ("dotboard", params, [1], 2, 0, FMT, "standard", SPACING_MM)


def test_joint_detect_read_only_persist_is_reported(tmp_path, monkeypatch):
    args = _joint_env(tmp_path, monkeypatch)

    def _read_only(*a, **k):
        raise PermissionError("read-only file system")

    monkeypatch.setattr(V, "save_inputs", _read_only)

    dets, sizes, persist_skipped = V._joint_detect(*args)

    assert len(dets[1]) == 2
    assert "read-only file system" in persist_skipped


def test_joint_detect_persist_value_error_raises(tmp_path, monkeypatch):
    args = _joint_env(tmp_path, monkeypatch)

    def _bad(*a, **k):
        raise ValueError("cannot serialise detections")

    monkeypatch.setattr(V, "save_inputs", _bad)

    with pytest.raises(ValueError, match="cannot serialise"):
        V._joint_detect(*args)


def test_joint_detect_persisted_reports_none(tmp_path, monkeypatch):
    args = _joint_env(tmp_path, monkeypatch)
    _dets, _sizes, persist_skipped = V._joint_detect(*args)
    assert persist_skipped is None


# ---------------------------------------------------------------------------
# Joint generate / model: views excluded from the solve are reported
# ---------------------------------------------------------------------------

# The synthetic ChArUco rig of test_calibration_joint_charuco (corner ids link the cameras, so
# no click spec is needed). (camera, 0-based view) whose detection fails in the route tests.
_JOINT_FAILED_VIEW = (2, 3)
_JOINT_WAIT_S = 120.0
_JOINT_FAILED_REASON = "too few ChArUco corners"


def _joint_route(tmp_path, monkeypatch, failed_view=_JOINT_FAILED_VIEW):
    """Real joint routes over the synthetic ChArUco rig with one failed view (``failed_view``,
    (camera, 0-based view)).

    ``_joint_env`` supplies the source path and the per-(frame, camera) tagged images;
    ``_detect_parallel`` is replaced to hand back the rig's detection for each tagged image.
    Figure writing is stubbed to write nothing (it is orthogonal to the reported fields).
    """
    from test_calibration_joint_charuco import _N_VIEWS as CH_VIEWS
    from test_calibration_joint_charuco import SPACING as CH_SPACING
    from test_calibration_joint_charuco import _dataset

    from pivtools_gui.calibration import figures as FIG
    from pivtools_gui.calibration.detection.base import DetectionResult

    _joint_env(tmp_path, monkeypatch)
    cs.save_settings(
        tmp_path,
        {
            "image": {"image_format": FMT, "image_type": "standard"},
            "board": charuco_board(
                squares_h=15, squares_v=10, square_size=CH_SPACING / 1000.0
            ),
        },
    )
    dets = _dataset(seed=3, flat=False)
    cam, view = failed_view
    dets[cam][view] = DetectionResult(
        success=False,
        board_type="charuco",
        image_points=np.empty((0, 2)),
        board_local_points=np.empty((0, 3)),
        reason=_JOINT_FAILED_REASON,
    )
    monkeypatch.setattr(
        V,
        "_detect_parallel",
        # _frame_image tags pixel (0,0) with the 1-based frame and (0,1) with the camera.
        lambda board, p, imgs, spacing_mm=None, on_done=None: [
            dets[int(i[0, 1])][int(i[0, 0]) - 1] for i in imgs
        ],
    )
    monkeypatch.setattr(FIG, "write_joint_figures", lambda *a, **k: {})
    app = Flask(__name__)
    app.register_blueprint(V.calibration_bp)
    body = {
        "source_path_idx": 0,
        "method": "planar",
        "model_type": "pinhole",
        "cameras": [1, 2, 3],
        "n_views": CH_VIEWS,
        "image_format": FMT,
        "datum_camera": 1,
        "datum_view": 0,
        "dt": 1.0,
    }
    return app.test_client(), body


def test_joint_resolve_grid_gives_each_views_status_and_the_detectors_reason(
    tmp_path, monkeypatch
):
    client, body = _joint_route(tmp_path, monkeypatch)
    out = client.post("/calibration/joint/resolve_grid", json=body).get_json()
    assert out["success"], out
    by_view = {(v["camera"], v["view"]): v for v in out["views"]}
    failed = by_view[_JOINT_FAILED_VIEW]
    assert failed["status"] == "refused"
    assert failed["reason"] == f"refused: {_JOINT_FAILED_REASON}"
    assert {v["status"] for k, v in by_view.items() if k != _JOINT_FAILED_VIEW} == {
        "ok"
    }


def test_joint_resolve_grid_on_a_damaged_sidecar_answers_its_sentence(
    tmp_path, monkeypatch
):
    """Without refresh the sidecar is read, not replaced: a damaged one is named."""
    from pivtools_gui.calibration import inputs_store as INP
    from pivtools_gui.calibration import record as rec

    client, body = _joint_route(tmp_path, monkeypatch)
    joint_dir = rec.joint_model_dir_for_source(tmp_path, "charuco")
    joint_dir.mkdir(parents=True)
    INP.inputs_path(joint_dir).write_bytes(b"not a MAT file" * 16)
    r = client.post("/calibration/joint/resolve_grid", json=body)
    assert r.status_code == 200
    out = r.get_json()
    assert out["success"] is False
    assert out["error"].startswith(
        f"inputs.mat unreadable at {INP.inputs_path(joint_dir)}"
    )


def test_joint_resolve_grid_on_a_sidecar_the_disk_will_not_give_up_says_so(
    tmp_path, monkeypatch
):
    from pivtools_gui.calibration import inputs_store as INP

    client, body = _joint_route(tmp_path, monkeypatch)

    def _locked(model_dir):
        raise INP.InputsReadError("could not read inputs.mat at X: the file is locked")

    monkeypatch.setattr(V, "try_load_inputs", _locked)
    r = client.post("/calibration/joint/resolve_grid", json=body)
    assert r.status_code == 200
    assert r.get_json() == {
        "success": False,
        "error": "could not read inputs.mat at X: the file is locked",
    }


def test_joint_resolve_grid_reports_an_undetected_datum_view_as_its_reason(
    tmp_path, monkeypatch
):
    """The datum view failed detection: the overlay still answers with every view's dots,
    nothing is placed, and the datum view's reason says to pick another datum view."""
    client, body = _joint_route(tmp_path, monkeypatch, failed_view=(1, 0))
    out = client.post(
        "/calibration/joint/resolve_grid",
        json={**body, "datum_camera": 1, "datum_view": 0},
    ).get_json()
    assert out["success"], out
    assert out["errors"] == []
    assert out["n_resolved"] == 0
    by_view = {(v["camera"], v["view"]): v for v in out["views"]}
    datum = by_view[(1, 0)]
    assert datum["status"] == "refused"
    assert "camera 1 frame 1 was not detected" in datum["reason"]
    assert "pick another datum view" in datum["reason"]
    assert all(v["n"] > 0 for k, v in by_view.items() if k != (1, 0))


def test_joint_resolve_grid_reports_a_datum_on_another_camera_as_its_reason(
    tmp_path, monkeypatch
):
    client, body = _joint_route(tmp_path, monkeypatch)
    out = client.post(
        "/calibration/joint/resolve_grid",
        json={**body, "datum_camera": 2, "datum_view": 0},
    ).get_json()
    assert out["success"], out
    assert out["errors"] == []
    assert out["n_resolved"] == 0
    reason = {(v["camera"], v["view"]): v["reason"] for v in out["views"]}[(2, 0)]
    assert "pick the datum view on camera 1" in reason


def test_joint_detect_refuses_a_camera_with_no_usable_view_naming_each_views_reason(
    tmp_path, monkeypatch
):
    from pivtools_gui.calibration.detection.base import DetectionResult

    args = _joint_env(tmp_path, monkeypatch)
    refused = DetectionResult(
        success=False,
        board_type="dotboard",
        image_points=np.empty((0, 2)),
        board_local_points=np.empty((0, 3)),
        reason="no lattice of marks was found",
    )
    monkeypatch.setattr(
        V,
        "_detect_parallel",
        lambda board, p, imgs, spacing_mm=None, on_done=None: [refused for _ in imgs],
    )
    with pytest.raises(ValueError) as info:
        V._joint_detect(*args)
    msg = str(info.value)
    assert "no usable view of the calibration target" in msg
    assert "camera 1: view 1 refused: no lattice of marks was found" in msg


def _wait_joint(client, job_id: str) -> dict:
    deadline = time.time() + _JOINT_WAIT_S
    while time.time() < deadline:
        j = client.get(f"/calibration/joint/generate/status/{job_id}").get_json()
        if j.get("status") in ("completed", "failed", "cancelled"):
            return j
        time.sleep(0.05)
    raise AssertionError(f"joint job {job_id} did not finish within {_JOINT_WAIT_S}s")


def _joint_model(client) -> dict:
    return client.get(
        "/calibration/joint/model",
        query_string={
            "source_path_idx": 0,
            "method": "planar",
            "model_type": "pinhole",
        },
    ).get_json()


def test_joint_generate_reports_excluded_views(tmp_path, monkeypatch):
    """The failed view is reported 1-based in the completed job AND by joint_model after save."""
    client, body = _joint_route(tmp_path, monkeypatch)
    resp = client.post("/calibration/joint/generate", json=body).get_json()
    assert resp["success"] is True, resp

    status = _wait_joint(client, resp["job_id"])

    assert status["status"] == "completed", status
    cam, view = _JOINT_FAILED_VIEW
    assert status["excluded_views"] == [[cam, view + 1]]
    model = _joint_model(client)
    assert model["exists"] is True, model
    assert model["excluded_views"] == [[cam, view + 1]]


def _poly_model(client) -> dict:
    return client.get(
        "/calibration/joint/model",
        query_string={
            "source_path_idx": 0,
            "method": "planar",
            "model_type": "polynomial",
            "cameras": "1,2,3",
        },
    ).get_json()


def test_joint_model_polynomial_reports_missing_and_unreadable_cameras(
    tmp_path, monkeypatch
):
    """A polynomial joint model is one record per camera: a camera with no record is listed
    in ``missing_cameras`` (partial model, still shown); a record that exists but cannot be
    read is an error naming the camera — never silently dropped."""
    import shutil

    from pivtools_gui.calibration import record as REC

    client, body = _joint_route(tmp_path, monkeypatch)
    body["model_type"] = "polynomial"
    resp = client.post("/calibration/joint/generate", json=body).get_json()
    assert resp["success"] is True, resp
    status = _wait_joint(client, resp["job_id"])
    assert status["status"] == "completed", status

    model = _poly_model(client)
    assert model["exists"] is True, model
    assert model["cameras"] == [1, 2, 3]
    assert model["missing_cameras"] == []

    source = V._source_path(0)
    shutil.rmtree(REC.mono_model_dir_for_source(source, 3, "charuco"))
    model = _poly_model(client)
    assert model["exists"] is True, model
    assert model["cameras"] == [1, 2]
    assert model["missing_cameras"] == [3]

    path = REC.resolve_mono_path(
        REC.mono_model_dir_for_source(source, 2, "charuco"), "polynomial"
    )
    path.write_bytes(b"not a mat file")
    model = _poly_model(client)
    assert model["exists"] is False
    assert "camera 2" in model["error"]


def test_joint_model_without_excluded_views_is_stale(tmp_path, monkeypatch):
    """A joint record lacking board_meta.excluded_views is reported stale, naming the field."""
    client, body = _joint_route(tmp_path, monkeypatch)
    resp = client.post("/calibration/joint/generate", json=body).get_json()
    status = _wait_joint(client, resp["job_id"])
    assert status["status"] == "completed", status
    model_dir = rec.joint_model_dir_for_source(tmp_path, "charuco")
    record = rec.load_joint(rec.resolve_joint_path(model_dir, "pinhole"))
    record.board_meta.pop("excluded_views")
    rec.save_joint(record, model_dir)

    model = _joint_model(client)

    assert model["exists"] is False
    assert "excluded_views" in model["error"]


# ---------------------------------------------------------------------------
# The joint origin: typed once, stored in the joint sidecar, read by every solve
# ---------------------------------------------------------------------------

TYPED_ORIGIN = [12.5, -3.0]
# The joint wizard's coords with the datum's world-frame clicks (pixels + their origin_mm).
JOINT_DATUM_COORDS = {
    "cameras": [1],
    "datum_camera": 1,
    "datum_view": 0,
    "datum_clicks": {
        "origin": [100.0, 400.0],
        "x_axis": [140.0, 400.0],
        "y_axis": [100.0, 360.0],
        "origin_mm": [0.0, 0.0],
    },
    "anchors": [],
}


def _joint_save(client, **body):
    payload = {"method": "planar", "source_path_idx": 0, **body}
    return client.post("/calibration/joint/inputs/save", json=payload).get_json()


def _joint_inputs(client, source_path_idx: int = 0) -> dict:
    return client.get(
        "/calibration/joint/inputs",
        query_string={"source_path_idx": source_path_idx, "method": "planar"},
    ).get_json()


def _dot_board_joint(tmp_path, monkeypatch):
    """The joint inputs routes on a dot-board source (no detection is run)."""
    _joint_env(tmp_path, monkeypatch)
    cs.save_settings(
        tmp_path,
        {
            "image": {"image_format": FMT, "image_type": "standard"},
            "board": dot_board(pitch_mm=SPACING_MM),
        },
    )
    app = Flask(__name__)
    app.register_blueprint(V.calibration_bp)
    return app.test_client()


def test_a_joint_origin_saved_alone_is_stored_kept_by_a_coords_save_and_cleared_by_null(
    tmp_path, monkeypatch
):
    # A dot board: its wizard saves the coords block (a ChArUco board's is refused).
    client = _dot_board_joint(tmp_path, monkeypatch)

    assert _joint_save(client, origin_mm=TYPED_ORIGIN) == {
        "success": True,
        "origin_mm": TYPED_ORIGIN,
        "coords": None,
    }
    assert _joint_inputs(client) == {"coords": None, "origin_mm": TYPED_ORIGIN}

    coords = {"cameras": [1, 2, 3], "datum_camera": 1, "datum_view": 0}
    assert _joint_save(client, global_grid=coords)["origin_mm"] == TYPED_ORIGIN
    assert _joint_inputs(client) == {"coords": coords, "origin_mm": TYPED_ORIGIN}

    assert _joint_save(client, origin_mm=None) == {
        "success": True,
        "origin_mm": None,
        "coords": coords,
    }
    assert _joint_inputs(client) == {"coords": coords, "origin_mm": None}


def test_joint_inputs_of_a_source_with_nothing_saved_are_null(tmp_path, monkeypatch):
    client, _body = _joint_route(tmp_path, monkeypatch)
    assert _joint_inputs(client) == {"coords": None, "origin_mm": None}


@pytest.mark.parametrize(
    "body, message",
    [
        ({}, "the request names neither global_grid nor origin_mm to save"),
        ({"global_grid": None}, "global_grid must be an object"),
    ],
    ids=["nothing", "null-coords"],
)
def test_a_joint_inputs_save_naming_nothing_or_a_malformed_value_is_refused(
    tmp_path, monkeypatch, body, message
):
    client, _body = _joint_route(tmp_path, monkeypatch)
    out = _joint_save(client, **body)
    assert out["success"] is False and message in out["error"], out
    assert _joint_inputs(client) == {"coords": None, "origin_mm": None}


def test_a_joint_inputs_save_with_a_malformed_origin_is_refused_by_name(
    tmp_path, monkeypatch
):
    """A typed origin that is not two numbers is the request's to fix: 400 by name, and
    nothing is written."""
    client, _body = _joint_route(tmp_path, monkeypatch)
    r = _json_app_client().post(
        "/calibration/joint/inputs/save",
        json={"method": "planar", "source_path_idx": 0, "origin_mm": [1.0]},
    )
    out = r.get_json()
    assert r.status_code == 400, out
    assert "origin_mm must be two finite numbers" in out["error"], out
    assert _joint_inputs(client) == {"coords": None, "origin_mm": None}


def test_a_typed_joint_origin_beside_the_datum_clicks_is_refused_either_way(
    tmp_path, monkeypatch
):
    client = _dot_board_joint(tmp_path, monkeypatch)
    assert _joint_save(client, global_grid=JOINT_DATUM_COORDS)["success"]

    refused = _joint_save(client, origin_mm=TYPED_ORIGIN)

    assert refused == {"success": False, "error": CR.TYPED_ORIGIN_BESIDE_CLICKS}
    assert _joint_inputs(client)["origin_mm"] is None

    assert _joint_save(
        client, global_grid={"datum_clicks": None}, origin_mm=TYPED_ORIGIN
    )["success"]
    again = _joint_save(client, global_grid=JOINT_DATUM_COORDS)
    assert again == {"success": False, "error": CR.TYPED_ORIGIN_BESIDE_CLICKS}
    cleared = {k: v for k, v in JOINT_DATUM_COORDS.items() if k != "datum_clicks"}
    assert _joint_inputs(client) == {"coords": cleared, "origin_mm": TYPED_ORIGIN}


def test_joint_datum_clicks_are_saved_only_on_a_datum_its_detection_labelled(
    tmp_path, monkeypatch
):
    """The joint detection applies no click records: datum clicks on a view it left
    waiting for clicks are refused by name and not written; on a view its fiducials
    labelled they are saved."""
    client = _dot_board_joint(tmp_path, monkeypatch)
    waiting = DetectionResult(
        success=False,
        board_type="dotboard",
        image_points=np.empty((0, 2)),
        board_local_points=np.empty((0, 3)),
        status="needs_clicks",
        reason="fiducials not found",
    )
    INP.save_inputs(
        rec.joint_model_dir_for_source(tmp_path, "dotboard"),
        path_type="joint",
        board_type="dotboard",
        detections={1: [_detection(TILTS[0])[0], waiting]},
    )

    on_waiting = {**JOINT_DATUM_COORDS, "datum_view": 1}
    assert _joint_save(client, global_grid=on_waiting) == {
        "success": False,
        "error": INP.JOINT_DATUM_NOT_LABELLED.format(
            camera=1, frame=2, status="needs_clicks"
        ),
    }
    assert _joint_inputs(client)["coords"] is None

    assert _joint_save(client, global_grid=JOINT_DATUM_COORDS)["success"]
    assert _joint_inputs(client)["coords"] == JOINT_DATUM_COORDS


# ---------------------------------------------------------------------------
# The joint coords save is a partial: it changes only the keys it names
# ---------------------------------------------------------------------------

# Camera 2 tied to the datum view by two shared dots, and its confirmed extend direction
# (string camera keys, as JSON carries them).
JOINT_LINK_ANCHORS = [
    {
        "camera": 2,
        "view": 0,
        "correspondences": [
            {"pixel": [20.0, 30.0], "same_as": [1, 0], "ref_pixel": [300.0, 400.0]},
            {"pixel": [60.0, 30.0], "same_as": [1, 0], "ref_pixel": [340.0, 400.0]},
        ],
    }
]
JOINT_EXTENDS = {"2": [1.0, 0.0]}
JOINT_FULL_COORDS = {
    **JOINT_DATUM_COORDS,
    "anchors": JOINT_LINK_ANCHORS,
    "camera_extends": JOINT_EXTENDS,
}
MOVED_DATUM_CLICKS = {
    "origin": [120.0, 380.0],
    "x_axis": [160.0, 380.0],
    "y_axis": [120.0, 340.0],
    "origin_mm": [0.0, 0.0],
}


@pytest.mark.parametrize(
    "partial",
    [
        {"datum_camera": 1, "datum_view": 0, "datum_clicks": MOVED_DATUM_CLICKS},
        {"datum_clicks": MOVED_DATUM_CLICKS},
        {"anchors": []},
        {"camera_extends": {"2": [0.0, 1.0]}},
    ],
    ids=["datum", "datum-clicks-only", "links", "extend-hints"],
)
def test_a_joint_coords_save_keeps_every_stored_key_it_does_not_name(
    tmp_path, monkeypatch, partial
):
    """The wizard saves one part at a time (the datum, the links, the extend hints): the
    part it sends replaces those keys, and the stored anchors, extend hints and datum
    clicks it does not send are kept. The reply carries the stored block."""
    client = _dot_board_joint(tmp_path, monkeypatch)
    assert _joint_save(client, global_grid=JOINT_FULL_COORDS)["success"]

    out = _joint_save(client, global_grid=partial)

    merged = {**JOINT_FULL_COORDS, **partial}
    assert _joint_inputs(client) == {"coords": merged, "origin_mm": None}
    assert out == {"success": True, "origin_mm": None, "coords": merged}


def test_null_joint_datum_clicks_clear_only_the_datum_clicks(tmp_path, monkeypatch):
    client = _dot_board_joint(tmp_path, monkeypatch)
    assert _joint_save(client, global_grid=JOINT_FULL_COORDS)["success"]

    assert _joint_save(client, global_grid={"datum_clicks": None})["success"]

    kept = {k: v for k, v in JOINT_FULL_COORDS.items() if k != "datum_clicks"}
    assert _joint_inputs(client)["coords"] == kept


def _two_dot_board_sources(tmp_path, monkeypatch):
    """The joint inputs routes over two dot-board sources, ``source_path_idx`` 0 and 1."""
    client = _dot_board_joint(tmp_path, monkeypatch)
    sources = {idx: tmp_path / f"source{idx}" for idx in (0, 1)}
    for source in sources.values():
        source.mkdir()
        cs.save_settings(
            source,
            {
                "image": {"image_format": FMT, "image_type": "standard"},
                "board": dot_board(pitch_mm=SPACING_MM),
            },
        )
    monkeypatch.setattr(V, "_source_path", lambda idx: sources[int(idx)])
    return client


def test_joint_coords_saves_to_two_sources_never_cross(tmp_path, monkeypatch):
    client = _two_dot_board_sources(tmp_path, monkeypatch)
    other = {**JOINT_DATUM_COORDS, "datum_view": 1, "anchors": []}
    assert _joint_save(client, source_path_idx=0, global_grid=JOINT_FULL_COORDS)[
        "success"
    ]
    assert _joint_save(client, source_path_idx=1, global_grid=other)["success"]

    assert _joint_save(client, source_path_idx=0, global_grid={"anchors": []})[
        "success"
    ]
    assert _joint_save(client, source_path_idx=1, global_grid={"datum_clicks": None})[
        "success"
    ]

    assert _joint_inputs(client, 0)["coords"] == {**JOINT_FULL_COORDS, "anchors": []}
    assert _joint_inputs(client, 1)["coords"] == {
        k: v for k, v in other.items() if k != "datum_clicks"
    }


def test_a_joint_datum_view_change_is_checked_against_the_stored_datum_clicks(
    tmp_path, monkeypatch
):
    """A save naming only the datum view moves the stored datum clicks with it: on a view
    the joint detection did not label they would never be used, so the save is refused
    by name and nothing is written."""
    client = _dot_board_joint(tmp_path, monkeypatch)
    waiting = DetectionResult(
        success=False,
        board_type="dotboard",
        image_points=np.empty((0, 2)),
        board_local_points=np.empty((0, 3)),
        status="needs_clicks",
        reason="fiducials not found",
    )
    INP.save_inputs(
        rec.joint_model_dir_for_source(tmp_path, "dotboard"),
        path_type="joint",
        board_type="dotboard",
        detections={1: [_detection(TILTS[0])[0], waiting]},
    )
    assert _joint_save(client, global_grid=JOINT_FULL_COORDS)["success"]

    refused = _joint_save(client, global_grid={"datum_view": 1})

    assert refused == {
        "success": False,
        "error": INP.JOINT_DATUM_NOT_LABELLED.format(
            camera=1, frame=2, status="needs_clicks"
        ),
    }
    assert _joint_inputs(client)["coords"] == JOINT_FULL_COORDS


def test_a_typed_joint_origin_beside_the_stored_datum_clicks_is_refused_with_a_partial(
    tmp_path, monkeypatch
):
    """A coords save that does not name the datum clicks keeps them, so a typed origin
    sent beside it is still beside them: refused, and nothing is written."""
    client = _dot_board_joint(tmp_path, monkeypatch)
    assert _joint_save(client, global_grid=JOINT_FULL_COORDS)["success"]

    refused = _joint_save(client, global_grid={"anchors": []}, origin_mm=TYPED_ORIGIN)

    assert refused == {"success": False, "error": CR.TYPED_ORIGIN_BESIDE_CLICKS}
    assert _joint_inputs(client) == {"coords": JOINT_FULL_COORDS, "origin_mm": None}


def test_a_joint_coords_key_the_block_does_not_hold_is_refused_by_name(
    tmp_path, monkeypatch
):
    client = _dot_board_joint(tmp_path, monkeypatch)
    assert _joint_save(client, global_grid=JOINT_FULL_COORDS)["success"]

    refused = _joint_save(client, global_grid={"anchors": [], "anchor": []})

    assert refused["success"] is False, refused
    assert refused == {
        "success": False,
        "error": INP.JOINT_COORDS_KEY_UNKNOWN.format(
            keys="'anchor'", known=", ".join(sorted(INP.JOINT_COORDS_KEYS))
        ),
    }
    assert _joint_inputs(client)["coords"] == JOINT_FULL_COORDS


def test_the_board_release_is_not_saved_through_the_joint_coords(tmp_path, monkeypatch):
    """The joint wizard saves six keys; the board release is the ChArUco generate's to
    store, so a save naming it is refused by name and nothing is written."""
    client = _dot_board_joint(tmp_path, monkeypatch)
    assert _joint_save(client, global_grid=JOINT_FULL_COORDS)["success"]

    refused = _joint_save(client, global_grid={"board_release": "full3d"})

    assert refused["success"] is False, refused
    assert refused == {
        "success": False,
        "error": INP.JOINT_COORDS_KEY_UNKNOWN.format(
            keys="'board_release'", known=", ".join(sorted(INP.JOINT_COORDS_KEYS))
        ),
    }
    assert INP.JOINT_COORDS_KEYS == {
        "datum_camera",
        "datum_view",
        "datum_clicks",
        "anchors",
        "cameras",
        "camera_extends",
    }
    assert _joint_inputs(client)["coords"] == JOINT_FULL_COORDS


def test_the_joint_overlay_and_solve_read_the_stored_origin(tmp_path, monkeypatch):
    client, body = _joint_route(tmp_path, monkeypatch)
    assert _joint_save(client, origin_mm=TYPED_ORIGIN)["success"]
    seen: list = []
    partial = V.resolve_global_grid_partial

    def _resolve(detections, spec, params, origin_mm):
        seen.append(("overlay", origin_mm))
        return partial(detections, spec, params, origin_mm)

    def _solve(*args, **kwargs):
        seen.append(("solve", kwargs["origin_mm"]))
        raise RuntimeError("stop after the origin")

    monkeypatch.setattr(V, "resolve_global_grid_partial", _resolve)
    monkeypatch.setattr(V, "run_joint_from_spec", _solve)

    assert client.post("/calibration/joint/resolve_grid", json=body).get_json()[
        "success"
    ]
    job = client.post("/calibration/joint/generate", json=body).get_json()
    status = _wait_joint(client, job["job_id"])

    assert status["status"] == "failed" and "stop after the origin" in status["error"]
    assert seen == [("overlay", tuple(TYPED_ORIGIN)), ("solve", tuple(TYPED_ORIGIN))]


def _outdate(model_dir) -> None:
    """Rewrite the sidecar as an older PIVTOOLs wrote it (inputs schema 1)."""
    from scipy.io import loadmat, savemat

    path = INP.inputs_path(model_dir)
    mat = {k: v for k, v in loadmat(str(path)).items() if not k.startswith("__")}
    mat["schema_version"] = 1
    savemat(str(path), mat, oned_as="row")


def test_an_outdated_joint_sidecar_is_refused_until_a_detect_replaces_it(
    tmp_path, monkeypatch
):
    """The whole joint recovery: an old file refuses the overlay and the solve, saying
    to detect again; the Detect (a refreshed resolve) replaces it without its inputs,
    and the solve runs."""
    client, body = _joint_route(tmp_path, monkeypatch)
    assert _joint_save(client, origin_mm=TYPED_ORIGIN)["success"]
    joint_dir = rec.joint_model_dir_for_source(tmp_path, "charuco")
    _outdate(joint_dir)
    sentence = INP.OUTDATED_INPUTS.format(path=INP.inputs_path(joint_dir))

    overlay = client.post("/calibration/joint/resolve_grid", json=body).get_json()
    assert overlay == {"success": False, "error": sentence}
    assert client.post("/calibration/joint/generate", json=body).get_json() == {
        "success": False,
        "error": sentence,
    }

    detected = client.post(
        "/calibration/joint/resolve_grid", json={**body, "refresh": True}
    ).get_json()
    assert detected["success"], detected
    assert detected["clicks_ignored"] == INP.STORED_CLICKS_NOT_USED.format(
        why=f"{INP.inputs_path(joint_dir)} was made by an older PIVTOOLs"
    )
    side = INP.load_inputs(joint_dir)
    assert side.origin_mm is None and side.coords is None and side.detections

    job = client.post("/calibration/joint/generate", json=body).get_json()
    assert _wait_joint(client, job["job_id"])["status"] == "completed"


def test_a_joint_detect_on_a_current_sidecar_reports_no_ignored_clicks(
    tmp_path, monkeypatch
):
    client, body = _joint_route(tmp_path, monkeypatch)
    out = client.post(
        "/calibration/joint/resolve_grid", json={**body, "refresh": True}
    ).get_json()
    assert out["success"] and out["clicks_ignored"] is None, out


# ---------------------------------------------------------------------------
# DETECTOR_VERSION 8
# ---------------------------------------------------------------------------


def test_the_detection_cache_key_folds_in_the_dot_detectors_version():
    assert dots.DETECTOR_VERSION == 8
    assert INP.DETECTOR_VERSION is dots.DETECTOR_VERSION


def test_detections_from_detector_version_4_are_stale(env, monkeypatch):
    """The dot detector labels from the drawing: a v4 sidecar must not be reused."""
    client, _base, _params = env
    monkeypatch.setattr(INP, "DETECTOR_VERSION", 4)
    _post_views(client, camera=1)
    monkeypatch.setattr(INP, "DETECTOR_VERSION", dots.DETECTOR_VERSION)

    restored = client.post(
        "/calibration/restore_detections",
        json={
            "source_path_idx": 0,
            "image_format": FMT,
            "frame_total": N_VIEWS,
            "camera": 1,
        },
    ).get_json()

    assert restored["exists"] is True
    assert restored["fresh"] is False
    assert restored["by_camera"] is None


def test_a_generate_answers_the_stamp_of_the_detections_it_stored(env):
    client, base, _params = env
    assert _save_frame(client).get_json()["success"]
    body = _gen(client, camera=1).get_json()
    assert body["success"], body
    assert body["detection_stamp"] == INP.load_inputs(_mono_dir(base)).detection_stamp


# ---------------------------------------------------------------------------
# Named refusals keep their answer; anything else is a server error
# ---------------------------------------------------------------------------


class _BackendClient:
    """The calibration blueprint mounted as production mounts it, under ``/backend`` with
    the app's JSON error handlers, so an exception the route does not name arrives as a
    500 carrying its message. ``post`` takes the route path without the prefix."""

    def __init__(self):
        from pivtools_gui.errors import register_json_error_handlers

        app = Flask(__name__)
        register_json_error_handlers(app)
        app.register_blueprint(V.calibration_bp, url_prefix="/backend")
        self._client = app.test_client()

    def post(self, path: str, **kwargs):
        return self._client.post("/backend" + path, **kwargs)


def _json_app_client() -> _BackendClient:
    return _BackendClient()


def test_an_unexpected_generate_error_is_a_server_error_with_its_message(
    env, monkeypatch
):
    _client, _base, _params = env
    assert _save_frame(_client).get_json()["success"]

    def _fault(self, images, **kwargs):
        raise RuntimeError("a fault in the solver")

    monkeypatch.setattr(Calibrator, "run_mono", _fault)

    r = _gen(_json_app_client(), camera=1)

    assert r.status_code == 500
    assert r.get_json() == {
        "success": False,
        "error": "RuntimeError: a fault in the solver",
    }


def test_a_generate_the_solve_refuses_answers_its_sentence(env, monkeypatch):
    _client, _base, _params = env
    assert _save_frame(_client).get_json()["success"]

    def _refuse(self, images, **kwargs):
        raise ValueError("too few views")

    monkeypatch.setattr(Calibrator, "run_mono", _refuse)

    r = _gen(_json_app_client(), camera=1)

    assert r.status_code == 200
    assert r.get_json() == {"success": False, "error": "too few views"}


def test_a_settings_file_the_generate_cannot_read_is_the_apps_config_error(
    env, monkeypatch
):
    """A settings file not ready for the solve is answered as the app answers it
    everywhere (400 with its sentence), not folded into the solve's refusals."""
    sentence = "Calibration settings has image.image_format unset."

    def _unready(get, source):
        raise cs.CalibrationSettingsError(sentence)

    monkeypatch.setattr(V, "_generate_dt", _unready)

    r = _gen(_json_app_client(), camera=1)

    assert r.status_code == 400
    assert r.get_json() == {"success": False, "error": sentence}


def test_an_unexpected_scale_factor_error_is_a_server_error_with_its_message(
    env, monkeypatch
):
    def _fault(**kwargs):
        raise RuntimeError("a fault in the builder")

    monkeypatch.setattr(V, "build_scale_factor_record", _fault)

    r = _json_app_client().post(
        "/calibration/scale_factor/generate",
        json={
            "source_path_idx": 0,
            "camera": 1,
            "px_per_mm": 4.0,
            "origin_px": [30.0, 40.0],
            "x_dir": "right",
            "y_dir": "up",
            "dt": 0.5,
            "use_image": False,
        },
    )

    assert r.status_code == 500
    assert r.get_json()["error"] == "RuntimeError: a fault in the builder"


def test_a_scale_factor_request_without_px_per_mm_is_refused_by_name(env):
    r = _json_app_client().post(
        "/calibration/scale_factor/generate",
        json={
            "source_path_idx": 0,
            "camera": 1,
            "origin_px": [30.0, 40.0],
            "x_dir": "right",
            "y_dir": "up",
            "dt": 0.5,
            "use_image": False,
        },
    )

    assert r.status_code == 400
    assert r.get_json() == {"success": False, "error": V.PX_PER_MM_REQUIRED}


def test_detect_views_on_inputs_from_a_newer_pivtools_answers_its_sentence(env):
    """The same answer a click save gives that file: its sentence, success false."""
    _client, base, _params = env
    INP.save_inputs(_mono_dir(base), path_type="mono", board_type="dotboard")
    _rewrite_inputs_version(_mono_dir(base), INP.SCHEMA_VERSION + 1)

    r = _json_app_client().post(
        "/calibration/detect_views",
        json={
            "source_path_idx": 0,
            "image_format": FMT,
            "frame_total": N_VIEWS,
            "camera": 1,
        },
    )

    assert r.status_code == 200
    body = r.get_json()
    assert body["success"] is False
    assert body["error"].endswith("please update PIVTOOLs")


def _rewrite_inputs_version(model_dir, version: int) -> None:
    from scipy.io import loadmat, savemat

    path = INP.inputs_path(model_dir)
    mat = {k: v for k, v in loadmat(str(path)).items() if not k.startswith("__")}
    mat["schema_version"] = version
    savemat(str(path), mat, oned_as="row")


class _UnlistedSourceConfig:
    """A config that lists no calibration source at the index asked for."""

    def get_calibration_source(self, idx):
        raise CalibrationSourceError(
            CALIBRATION_SOURCE_OUT_OF_RANGE.format(index=idx, count=1)
        )


def test_the_joint_sidecar_of_a_source_the_config_does_not_list_is_refused(
    monkeypatch,
):
    """Locating the joint sidecar refuses a source the config does not list, as every
    source read does; it is never read as "no sidecar", which would let a detect skip
    its write or a ChArUco generate solve without storing its datum."""
    monkeypatch.setattr(V, "get_config", lambda: _UnlistedSourceConfig())
    with pytest.raises(CalibrationSourceError):
        V._joint_inputs_dir(3, "dotboard")


def test_a_fault_locating_the_joint_sidecar_is_raised_as_itself(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "get_config", lambda: _FakeConfig(tmp_path))

    def _fault(source, board):
        raise RuntimeError("a fault in the model folder")

    monkeypatch.setattr(V.rec, "joint_model_dir_for_source", _fault)
    with pytest.raises(RuntimeError, match="a fault in the model folder"):
        V._joint_inputs_dir(0, "dotboard")
