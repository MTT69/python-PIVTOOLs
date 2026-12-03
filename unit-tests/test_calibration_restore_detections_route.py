"""``/calibration/restore_detections`` — stored detections without detecting.

The route backs the overlay a calibration tab paints when it opens. Before it
existed, ``DotboardCalibration.tsx`` restored the world frame from ``inputs.mat``
and then re-detected the dots on the very next line, even though those dots were
sitting in the same sidecar. The public manual already promised otherwise
(``manual/global-coordinates``: "previously detected dots load into the viewer
automatically from the cache").

Two properties carry the whole design and each has a test that fails loudly if it
breaks:

- what the tab redraws on re-open is bit-identical to what Detect Dots drew, and
  it is obtained without opening a single image;
- when the stored ``det_key`` does not match, NO points come back. Drawing stale
  dots would misrepresent what Generate is about to solve, because
  ``generate_model`` gates its own cache on that same key.

Fixtures are reused from the ``detect_views`` suite so the writer and the reader
are exercised against one another rather than against a hand-built sidecar.
"""

from __future__ import annotations

from fixtures.frames import corner_clicks

# ruff: noqa: F811  (the imported ``env`` pytest fixture is re-bound by every test's parameter)
from test_calibration_detect_views_routes import (  # noqa: E402  (sibling-test reuse, as elsewhere)
    FMT,
    N_VIEWS,
    NO_BOARD,
    TILTS,
    _FakeDetector,
    _post_views,
    _RefusesFrameTwo,
    _uneven_counts,
    env,  # noqa: F401  (pytest fixture)
)
from test_calibration_sidecar_resolve import _detection  # noqa: E402

import pivtools_gui.calibration.app.views as V
from pivtools_gui.calibration import inputs_store as INP
from pivtools_gui.calibration import record as rec


def _restore(client, **extra):
    """Deliberately the SAME body ``_post_views`` sends: the det_key must be
    reproduced by construction, not by a parallel encoding that can drift."""
    body = {
        "source_path_idx": 0,
        "board": "dotboard",
        "image_format": FMT,
        "frame_total": N_VIEWS,
        **extra,
    }
    return client.post("/calibration/restore_detections", json=body).get_json()


# ---------------------------------------------------------------------------
# Nothing stored
# ---------------------------------------------------------------------------


def test_restore_with_no_sidecar_reports_absent_not_an_error(env):
    """First use of a source. Must be a 200 with exists false: this fires on every
    tab open, so a 404 would be noise rather than information."""
    client, _base, _params = env
    response = client.post(
        "/calibration/restore_detections",
        json={
            "source_path_idx": 0,
            "board": "dotboard",
            "image_format": FMT,
            "frame_total": N_VIEWS,
            "camera": 1,
        },
    )
    assert response.status_code == 200
    assert response.get_json() == {"exists": False}


def test_restore_missing_camera_reports_absent(env):
    """A half-restored stereo pair is worse than none: the pair is detected and
    persisted as ONE set under one det_key, and the solve expects both."""
    client, base, _params = env
    INP.save_inputs(
        rec.stereo_model_dir_for_source(base, 1, 2, "dotboard"),
        path_type="stereo",
        board_type="dotboard",
        detections={1: [_detection(t)[0] for t in TILTS]},
        det_key="whatever",
    )
    data = _restore(client, stereo=True, camera_pair=[1, 2])
    assert data == {"exists": False}


# ---------------------------------------------------------------------------
# The round trip
# ---------------------------------------------------------------------------


def test_restore_returns_exactly_what_detect_views_drew(env):
    """The headline regression: what the GUI redraws on re-open is bit-identical
    to what it drew when the user pressed Detect Dots."""
    client, _base, _params = env
    drawn = _post_views(client, camera=1)
    assert drawn["persisted"] is True

    restored = _restore(client, camera=1)

    assert restored["exists"] is True
    assert restored["fresh"] is True
    assert restored["by_camera"] == drawn["by_camera"]


def test_restore_opens_no_images_and_builds_no_detector(env, monkeypatch):
    """The core property. If this passes only because an image was quietly loaded,
    the route is not a restore at all -- so make loading and detecting explode."""
    client, _base, _params = env
    drawn = _post_views(client, camera=1)

    def _explode(*args, **kwargs):
        raise AssertionError("restore_detections must not read images or detect")

    monkeypatch.setattr(V, "_load_one", _explode)
    monkeypatch.setattr(V, "_detect_parallel", _explode)

    restored = _restore(client, camera=1)

    assert restored["fresh"] is True
    assert restored["by_camera"] == drawn["by_camera"]


def test_restore_stereo_returns_both_cameras_in_one_call(env):
    client, _base, _params = env
    drawn = _post_views(client, stereo=True, camera_pair=[1, 2])

    restored = _restore(client, stereo=True, camera_pair=[1, 2])

    assert restored["fresh"] is True
    assert sorted(restored["by_camera"]) == ["1", "2"]
    assert restored["by_camera"] == drawn["by_camera"]


def test_restore_reports_a_refused_view_with_its_reason_and_no_points(env, monkeypatch):
    """A view where the board was not found restores with its status and reason and
    no points, so the overlay can say why that frame is blank. Also pins the
    index -> frame mapping: the stored list is dense, so position i is frame i+1."""
    client, base, params = env
    miss = _RefusesFrameTwo()
    monkeypatch.setattr(V, "_resolve_board", lambda get: ({}, "dotboard", params, miss))
    # detect_views detects through the pool, so the fake detector goes in there.
    monkeypatch.setattr(
        V,
        "_detect_parallel",
        lambda board, p, imgs, spacing_mm=None, on_done=None: [
            miss.detect(i) for i in imgs
        ],
    )
    _post_views(client, camera=1)
    side = INP.load_inputs(rec.mono_model_dir_for_source(base, 1, "dotboard"))
    assert [d.success for d in side.detections[1]] == [True, False, True]

    restored = _restore(client, camera=1)

    frames = restored["by_camera"]["1"]["frames"]
    assert sorted(frames) == ["1", "2", "3"]
    assert [frames[f]["status"] for f in ("1", "2", "3")] == ["ok", "refused", "ok"]
    assert frames["2"]["reason"] == NO_BOARD and frames["2"]["image_points"] == []
    assert restored["by_camera"]["1"]["n_detected"] == N_VIEWS - 1
    assert restored["by_camera"]["1"]["n_fit_views"] == N_VIEWS - 1
    assert restored["n_views"] == N_VIEWS


def test_restore_carries_the_stored_image_size(env):
    """The overlay needs the frame size to scale, and a restore has no image to
    measure -- it must come from the sidecar."""
    client, _base, _params = env
    drawn = _post_views(client, camera=1)
    restored = _restore(client, camera=1)
    assert restored["by_camera"]["1"]["width"] == drawn["by_camera"]["1"]["width"]
    assert restored["by_camera"]["1"]["height"] == drawn["by_camera"]["1"]["height"]
    assert restored["by_camera"]["1"]["width"] > 0


# ---------------------------------------------------------------------------
# Staleness — no points, ever
# ---------------------------------------------------------------------------


def test_restore_under_a_different_view_count_returns_no_points(env):
    """The no-silent-stale-data assertion. generate_model would refuse to reuse
    these detections, so the overlay must not draw them either."""
    client, _base, _params = env
    _post_views(client, camera=1)

    restored = _restore(client, camera=1, frame_total=N_VIEWS + 1)

    assert restored["exists"] is True
    assert restored["fresh"] is False
    assert restored["by_camera"] is None
    assert restored["stale_reason"]
    # Enough detail for the GUI to say WHAT changed, not merely "stale".
    assert restored["stored"]["n_views"] == N_VIEWS


def test_restore_under_different_board_geometry_returns_no_points(env, monkeypatch):
    client, _base, _params = env
    _post_views(client, camera=1)

    from fixtures.calibration_boards import dot_board

    from pivtools_gui.calibration.detection.dot_board import (
        DotBoardParams,
        detector_board,
    )

    other = DotBoardParams(detector_board(dot_board(pitch_mm=999.0)))
    monkeypatch.setattr(
        V,
        "_resolve_board",
        lambda get: ({}, "dotboard", other, _FakeDetector()),
    )
    restored = _restore(client, camera=1)

    assert restored["fresh"] is False
    assert restored["by_camera"] is None


def test_restore_goes_stale_on_a_detector_version_bump(env, monkeypatch):
    """DETECTOR_VERSION is folded into the key precisely so an algorithm change
    cannot be papered over by a cached point set from the old detector."""
    client, _base, _params = env
    _post_views(client, camera=1)
    assert _restore(client, camera=1)["fresh"] is True

    monkeypatch.setattr(INP, "DETECTOR_VERSION", 999)
    restored = _restore(client, camera=1)

    assert restored["exists"] is True
    assert restored["fresh"] is False
    assert restored["by_camera"] is None


def test_restore_goes_stale_when_zero_based_indexing_flips(env):
    """The GUI's First Frame Number control flips image.zero_based_indexing; frame N
    then reads a different file, so points detected under the old numbering must not
    be drawn (or reused by Generate)."""
    from pivtools_core import calibration_settings as cs

    client, base, _params = env
    _post_views(client, camera=1)
    assert _restore(client, camera=1)["fresh"] is True

    cs.save_settings(
        base,
        {
            "image": {
                "image_format": FMT,
                "image_type": "standard",
                "zero_based_indexing": True,
            }
        },
    )
    restored = _restore(client, camera=1)

    assert restored["exists"] is True
    assert restored["fresh"] is False
    assert restored["by_camera"] is None


def test_restore_without_board_geometry_reports_absent(env, monkeypatch):
    """No dot spacing entered yet is the routine first-visit state. Without
    geometry there is no det_key to compare, so there is nothing to restore --
    and that is not an error."""
    client, _base, _params = env

    def _no_geometry(get):
        raise ValueError("dot_spacing_mm is required")

    monkeypatch.setattr(V, "_resolve_board", _no_geometry)
    response = client.post(
        "/calibration/restore_detections",
        json={"source_path_idx": 0, "board": "dotboard", "camera": 1},
    )
    assert response.status_code == 200
    assert response.get_json() == {"exists": False}


# ---------------------------------------------------------------------------
# The probe and the solve must read one cache under one key
# ---------------------------------------------------------------------------


def test_generate_after_restore_reuses_the_same_cached_detections(env):
    """The behavioural mirror of the stepped suite's
    ``test_generate_after_reload_from_sidecar``. A restored overlay is only
    truthful if Generate then solves from those same points: this is the test that
    catches a future drift between this route's det_key construction and
    ``generate_model``'s.
    """
    client, base, _params = env
    _post_views(client, camera=1)
    restored = _restore(client, camera=1)
    assert restored["fresh"] is True
    INP.save_inputs(
        rec.mono_model_dir_for_source(base, 1, "dotboard"),
        path_type="mono",
        board_type="dotboard",
        clicks={1: {1: corner_clicks(_detection(TILTS[0])[0], [2.5, 5.0])}},
    )

    generated = client.post(
        "/calibration/generate_model",
        json={
            "source_path_idx": 0,
            "board": "dotboard",
            "camera": 1,
            "image_format": FMT,
            "frame_total": N_VIEWS,
            "dt": 1.0,
        },
    ).get_json()

    assert generated.get("detections_cached") is True, generated
    # The count the tab shows before generate is the count the generate fitted.
    assert generated["num_images_used"] == restored["by_camera"]["1"]["n_fit_views"]


# ---------------------------------------------------------------------------
# View count resolution
# ---------------------------------------------------------------------------


def test_restore_null_frame_total_auto_detects_count(env, monkeypatch):
    """Blank n_views (``frame_total: null``) resolves exactly as detect_views does,
    so the det_key matches and the stored set is restored."""
    client, _base, _params = env
    monkeypatch.setattr(
        V,
        "_settings_idx",
        lambda idx: {"image": {"n_views": None, "zero_based_indexing": False}},
    )
    drawn = _post_views(client, camera=1, frame_total=None)
    assert drawn["persisted"] is True

    restored = _restore(client, camera=1, frame_total=None)

    assert restored["exists"] is True and restored["fresh"] is True
    assert restored["by_camera"] == drawn["by_camera"]
    assert restored["frame_total"] == N_VIEWS
    assert restored["frame_total_source"] == "files"


def test_restore_auto_detect_failure_reports_error(env, monkeypatch):
    """No det_key can be built without a view count: nothing is restored and the
    reason is returned, not swallowed."""
    client, _base, _params = env
    monkeypatch.setattr(
        V,
        "_settings_idx",
        lambda idx: {"image": {"n_views": None, "zero_based_indexing": False}},
    )

    def _boom(cam, cfg, src):
        raise OSError("disk unplugged")

    monkeypatch.setattr(V, "get_calibration_frame_count", _boom)

    data = _restore(client, camera=1, frame_total=None)

    assert data["exists"] is False
    assert "disk unplugged" in data["error"]


def test_restore_stereo_count_mismatch_reports_error(env, monkeypatch):
    """A stereo pair whose cameras auto-count differently has no det_key: nothing is
    restored, and the mismatch is returned rather than restoring under cam1's count."""
    client, _base, _params = env
    drawn = _post_views(client, stereo=True, camera_pair=[1, 2])
    assert drawn["persisted"] is True
    monkeypatch.setattr(
        V,
        "_settings_idx",
        lambda idx: {"image": {"n_views": None, "zero_based_indexing": False}},
    )
    monkeypatch.setattr(V, "get_calibration_frame_count", _uneven_counts)

    data = _restore(client, stereo=True, camera_pair=[1, 2], frame_total=None)

    assert data["exists"] is False
    assert f"camera 2 has {N_VIEWS - 1}" in data["error"]


# ---------------------------------------------------------------------------
# Corrupt sidecar: the error reaches the response, the file is never replaced
# ---------------------------------------------------------------------------

_CORRUPT_BYTES = b"not a MAT file" * 16


def _backend_client():
    """The calibration blueprint mounted as production mounts it: under ``/backend``
    with the app's JSON error handlers, so an uncaught exception arrives as the
    ``{"success": false, "error": ...}`` envelope the GUI reads."""
    from flask import Flask

    from pivtools_gui.errors import register_json_error_handlers

    app = Flask(__name__)
    register_json_error_handlers(app)
    app.register_blueprint(V.calibration_bp, url_prefix="/backend")
    return app.test_client()


def test_a_corrupt_sidecar_is_refused_by_restore_and_replaced_by_detect(env):
    """A truncated/garbage ``inputs.mat`` never reads as "no sidecar": restore says it
    is unreadable and that detecting again replaces it, leaving the bytes alone; Detect
    Dots, the remedy, replaces it and says its clicks were not used."""
    _client, base, _params = env
    path = INP.inputs_path(rec.mono_model_dir_for_source(base, 1, "dotboard"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_CORRUPT_BYTES)
    client = _backend_client()
    body = {
        "source_path_idx": 0,
        "board": "dotboard",
        "image_format": FMT,
        "frame_total": N_VIEWS,
        "camera": 1,
    }

    restored = client.post("/backend/calibration/restore_detections", json=body)
    data = restored.get_json()
    assert data["success"] is False
    assert "inputs.mat unreadable" in data["error"] and str(path) in data["error"]
    assert "Detect the views again, which replaces it" in data["error"]
    assert path.read_bytes() == _CORRUPT_BYTES

    detected = client.post("/backend/calibration/detect_views", json=body).get_json()
    assert detected["success"] and detected["persisted"], detected
    assert detected["clicks_ignored"].startswith(
        INP.STORED_CLICKS_NOT_USED.format(why=f"{path} could not be read (")
    )
    assert len(INP.load_inputs(path.parent).detections[1]) == N_VIEWS
