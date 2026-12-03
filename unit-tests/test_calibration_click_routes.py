"""The click routes: a view that needs clicks is clicked once, stored with its labels, and every detect uses it.

Drives the real Flask handlers and the real dot detector on renders of a custom flat dot board (no fiducials, so
every view needs clicks); only ``get_config`` and image loading are stubbed. Pinned:

- ``/calibration/clicks/save`` labels a view from the user's world-frame clicks, stores the record (each click with
  the label of its dot) in the model dir's ``inputs.mat``, and answers each view's status and record;
- a mirrored click set is answered refused with the reason, and nothing is stored for it;
- ``/calibration/detect_views`` labels each view that needs clicks from its stored record, and refuses a view whose
  stored click now lands on another dot, naming the click;
- a null request clears a view's record.
"""

from __future__ import annotations

import pytest
from dot_board_render import render_board
from fixtures.calibration_boards import dot_board
from flask import Flask

import pivtools_gui.calibration.app.views as V
from pivtools_core import calibration_settings as cs
from pivtools_core.image_handling.calibration_loader import FrameCount
from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration import inputs_store as INP
from pivtools_gui.calibration import record as rec
from pivtools_gui.calibration.detection.dot_board import detector_board

FMT = "cal_%03d.tif"
PITCH_MM = 10.0
SIZE = (1400, 1100)
EXTENT = {"A": (16, 12)}
TILTS = ((12.0, -15.0, 4.0), (-14.0, 10.0, -6.0), (6.0, 20.0, 9.0))
N_VIEWS = len(TILTS)


class _FakeConfig:
    camera_count = 1

    def __init__(self, base):
        self._base = base
        self.calibration = {"active": "planar"}

    def get_calibration_source(self, idx):
        return self._base


@pytest.fixture(scope="module")
def renders():
    board = detector_board(dot_board(pitch_mm=PITCH_MM, dot_diameter_mm=4.0))
    return [
        render_board(board, size=SIZE, extent=EXTENT, tilt_deg=t, seed=40 + n)
        for n, t in enumerate(TILTS)
    ]


@pytest.fixture
def env(tmp_path, monkeypatch, renders):
    cs.save_settings(
        tmp_path,
        {
            "image": {"image_format": FMT, "image_type": "standard"},
            "board": dot_board(pitch_mm=PITCH_MM, dot_diameter_mm=4.0),
            "methods": {"planar": {"model_type": "pinhole"}},
        },
    )
    monkeypatch.setattr(V, "get_config", lambda: _FakeConfig(tmp_path))
    monkeypatch.setattr(
        V,
        "_load_one",
        lambda cam, frame, src, fmt=None, typ=None, normalize_uint8=True: (
            renders[frame - 1].image
        ),
    )
    monkeypatch.setattr(
        V,
        "get_calibration_frame_count",
        lambda cam, cfg, src: FrameCount(N_VIEWS, "files"),
    )
    app = Flask(__name__)
    app.register_blueprint(V.calibration_bp)
    return app.test_client(), rec.mono_model_dir_for_source(tmp_path, 1, "dotboard")


def _px(r, index) -> list:
    n = next(k for k, i in enumerate(r.index.tolist()) if tuple(i) == index)
    return r.px[n].tolist()


def _world_clicks(r, origin=(3, 9), x=(8, 9), y=(3, 4)) -> dict:
    """World-frame clicks: +Y up the board (drawing j decreasing)."""
    return {
        "origin": {"px": _px(r, origin)},
        "x_axis": {"px": _px(r, x)},
        "y_axis": {"px": _px(r, y)},
        "origin_mm": [30.0, -90.0],
    }


def _save(client, clicks):
    body = {"source_path_idx": 0, "image_format": FMT, "camera": 1, "clicks": clicks}
    return client.post("/calibration/clicks/save", json=body)


def _detect_views(client):
    body = {"source_path_idx": 0, "image_format": FMT, "frame_total": N_VIEWS}
    return client.post("/calibration/detect_views", json=body).get_json()


def test_saved_clicks_label_the_view_and_are_stored_with_their_labels(env, renders):
    client, mdir = env
    r = _save(client, {"1": {"2": _world_clicks(renders[1])}})
    assert r.status_code == 200, r.get_json()
    view = r.get_json()["views"]["1"]["2"]
    assert view["status"] == "ok", view
    assert view["n_dots"] > 100
    record = view["record"]
    assert [record[k]["index"] for k in CR.CLICK_ROLES] == [[0, 0], [5, 0], [0, -5]]
    assert record["origin_mm"] == [30.0, -90.0]
    assert INP.load_inputs(mdir).clicks == {1: {2: record}}


def test_a_mirrored_click_set_is_answered_refused_and_not_stored(env, renders):
    client, mdir = env
    mirrored = _world_clicks(renders[0], origin=(3, 4), x=(8, 4), y=(3, 9))
    r = _save(client, {"1": {"1": mirrored}})
    assert r.status_code == 200
    view = r.get_json()["views"]["1"]["1"]
    assert (view["status"], view["reason"]) == ("refused", CR.MIRRORED_CLICKS)
    assert view["record"] is None
    side = INP.try_load_inputs(mdir)
    assert side is None or side.clicks == {}


def test_detect_views_labels_each_clicked_view_from_its_stored_record(env, renders):
    client, mdir = env
    _save(client, {"1": {"1": _world_clicks(renders[0])}})
    body = _detect_views(client)
    frames = body["by_camera"]["1"]["frames"]
    assert frames["1"]["status"] == "ok", frames["1"]
    assert frames["2"]["status"] == "needs_clicks"
    stored = INP.load_inputs(mdir).detections[1]
    assert [d.status for d in stored] == ["ok", "needs_clicks", "needs_clicks"]


def test_detect_views_refuses_a_view_whose_stored_click_lands_on_another_dot(
    env, renders
):
    client, mdir = env
    record = _save(client, {"1": {"1": _world_clicks(renders[0])}}).get_json()["views"][
        "1"
    ]["1"]["record"]
    record["x_axis"]["index"] = [4, 0]
    INP.save_inputs(
        mdir, path_type="mono", board_type="dotboard", clicks={1: {1: record}}
    )
    frame = _detect_views(client)["by_camera"]["1"]["frames"]["1"]
    assert (frame["status"], frame["reason"]) == (
        "refused",
        "the +X click now lands on a different dot; re-click",
    )


def test_a_null_request_clears_a_views_record(env, renders):
    client, mdir = env
    _save(
        client, {"1": {"1": _world_clicks(renders[0]), "2": _world_clicks(renders[1])}}
    )
    r = _save(client, {"1": {"1": None}})
    assert r.status_code == 200
    assert r.get_json()["views"]["1"]["1"] == {
        "status": "cleared",
        "reason": "",
        "record": None,
        "n_dots": 0,
    }
    assert set(INP.load_inputs(mdir).clicks[1]) == {2}


@pytest.mark.parametrize(
    "clicks, message",
    [
        ({"1": {"1": {"origin": {"px": [1.0, 2.0]}}}}, "clicks x_axis"),
        ({"1": {"9": None}}, "frame 9 is outside 1..3"),
        ({"3": {"1": None}}, "camera 3"),
        ([1], "clicks must be"),
    ],
)
def test_a_malformed_click_save_is_a_caller_error(env, clicks, message):
    client, _ = env
    r = _save(client, clicks)
    assert r.status_code == 400
    assert message in r.get_json()["error"]


def test_generate_detecting_afresh_labels_each_view_from_its_stored_record(
    env, renders
):
    """A generate that re-detects (force_redetect) uses the stored clicks, as Detect Dots does."""
    client, _ = env
    _save(client, {"1": {str(n + 1): _world_clicks(r) for n, r in enumerate(renders)}})
    datum = {
        k: v["px"] for k, v in _world_clicks(renders[0]).items() if k != "origin_mm"
    }
    body = {
        "source_path_idx": 0,
        "image_format": FMT,
        "frame_total": N_VIEWS,
        "camera": 1,
        "datum_frame": 1,
        "dt": 1.0,
        "no_figures": True,
        "force_redetect": True,
        "clicks": datum,
    }
    r = client.post("/calibration/generate_model", json=body).get_json()
    assert r["success"], r
    assert [v["status"] for v in r["views_by_camera"]["1"]] == ["ok", "ok", "ok"]


def _detect_datum(client):
    body = {"source_path_idx": 0, "camera": 1, "datum_frame": 1, "image_format": FMT}
    return client.post("/calibration/detect_datum", json=body).get_json()


def _snap(client, px):
    body = {"source_path_idx": 0, "camera": 1, "datum_frame": 1}
    body.update(click_x=px[0], click_y=px[1])
    return client.post("/calibration/snap_fiducial", json=body)


def test_snap_on_a_datum_that_needs_clicks_echoes_the_click(env):
    client, _ = env
    assert _detect_datum(client)["status"] == "needs_clicks"
    r = _snap(client, (101.5, 202.5))
    assert r.status_code == 200, r.get_json()
    s = r.get_json()
    assert s["snapped"] is False and s["status"] == "needs_clicks" and s["reason"]
    assert (s["snapped_x"], s["snapped_y"]) == (101.5, 202.5)


def test_a_clicked_datum_is_labelled_on_detect_and_snap_reports_the_dots_label(
    env, renders
):
    client, _ = env
    clicks = _world_clicks(renders[0])
    _save(client, {"1": {"1": clicks}})
    datum = _detect_datum(client)
    assert datum["success"] and datum["status"] == "ok", datum
    x, y = clicks["x_axis"]["px"]
    s = _snap(client, (x + 1.5, y - 1.5)).get_json()
    assert s["snapped"] is True and s["status"] == "ok"
    assert [s["grid_col"], s["grid_row"]] == [5, 0]
    assert (s["lattice"], s["level"]) == ("A", 0)


class _CliConfig:
    """The Config surface the calibration CLI's detect commands read."""

    camera_count = 2

    def __init__(self, source):
        self._source = source
        self.calibration = {"calibration_sources": [str(source)], "source_idx": 0}

    def get_calibration_source(self, idx):
        return self._source


class _Solved(Exception):
    """Raised by the stub solve, carrying the detections the CLI handed it."""


class _Mono:
    def __init__(self, **kwargs):
        pass

    def run_mono(self, images, **kwargs):
        raise _Solved([kwargs["detections"]])


class _Stereo:
    def __init__(self, **kwargs):
        pass

    def run_stereo(self, imgs1, imgs2, **kwargs):
        raise _Solved([kwargs["det1"], kwargs["det2"]])


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("stereo", [False, True])
def test_the_cli_detect_labels_each_clicked_view_from_its_stored_record(
    tmp_path, monkeypatch, renders, stereo, force
):
    """The CLI's mono and stereo detect use the clicks the GUI stored, with or without ``--force``."""
    from types import SimpleNamespace

    import pivtools_cli.calibration_cli as cli

    cs.save_settings(
        tmp_path,
        {
            "image": {
                "image_format": FMT,
                "image_type": "standard",
                "n_views": N_VIEWS,
            },
            "rig": {"camera": 1, "camera_pair": [1, 2], "dt": 1.0},
            "board": dot_board(pitch_mm=PITCH_MM, dot_diameter_mm=4.0),
            "methods": {"planar": {"model_type": "pinhole"}},
        },
    )
    board = cli._board_params(cs.load_settings(tmp_path), "dotboard").board

    def _record(view):
        request = CR.check_click_request(
            _world_clicks(renders[view - 1]), stepped=False
        )
        det = CR.detect_clicked(renders[view - 1].image, board, request)
        return CR.clicked_record(request, det)

    if stereo:
        mdir = rec.stereo_model_dir_for_source(tmp_path, 1, 2, "dotboard")
        clicks = {1: {2: _record(2)}, 2: {3: _record(3)}}
        want = [
            ["needs_clicks", "ok", "needs_clicks"],
            ["needs_clicks", "needs_clicks", "ok"],
        ]
        # The pair's world-frame picks are read by the old picks reader, not under test.
        monkeypatch.setattr(cli, "_stereo_picks", lambda *a: ({}, {}, None))
        monkeypatch.setattr(cli, "StereoCalibrator", _Stereo)
        command = cli.detect_stereo_command
    else:
        mdir = rec.mono_model_dir_for_source(tmp_path, 1, "dotboard")
        clicks = {1: {2: _record(2)}}
        want = [["needs_clicks", "ok", "needs_clicks"]]
        monkeypatch.setattr(cli, "Calibrator", _Mono)
        command = cli.detect_mono_command
    INP.save_inputs(mdir, path_type="mono", board_type="dotboard", clicks=clicks)
    monkeypatch.setattr(cli, "get_config", lambda: _CliConfig(tmp_path))
    monkeypatch.setattr(cli, "_load_views", lambda *a, **k: [r.image for r in renders])

    args = SimpleNamespace(
        source=None,
        camera=1,
        camera_pair=None,
        image_format=None,
        n_views=None,
        distortion=None,
        model_type=None,
        no_figures=True,
        force=force,
        dt=None,
    )
    with pytest.raises(_Solved) as solved:
        command(args)
    assert [[d.status for d in dets] for dets in solved.value.args[0]] == want
