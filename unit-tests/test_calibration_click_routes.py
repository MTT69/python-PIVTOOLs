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
from fixtures.backend_app import backend_client
from fixtures.calibration_boards import dot_board
from fixtures.detect_views_job import detect_views

import pivtools_gui.calibration.app.views as V
from pivtools_core import calibration_settings as cs
from pivtools_core.config import CALIBRATION_SOURCE_OUT_OF_RANGE, CalibrationSourceError
from pivtools_core.config_schema import ConfigRefused, Issue
from pivtools_core.image_handling.calibration_loader import FrameCount
from pivtools_gui.calibration import board_setup, click_save
from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration import inputs_store as INP
from pivtools_gui.calibration import record as rec
from pivtools_gui.calibration.detection import set_detection as SD
from pivtools_gui.calibration.detection.dot_board import detector_board
from pivtools_gui.errors import REFUSED_FILE_STATUS

FMT = "cal_%03d.tif"
PITCH_MM = 10.0
SIZE = (1400, 1100)
EXTENT = {"A": (16, 12)}
TILTS = ((12.0, -15.0, 4.0), (-14.0, 10.0, -6.0), (6.0, 20.0, 9.0))
N_VIEWS = len(TILTS)


class _FakeConfig:
    camera_count = 1
    camera_numbers = [1]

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
    # The detection pool's worker count is the machine's config knob: fixed here.
    monkeypatch.setattr(SD, "get_max_workers", lambda n_items: min(n_items, 2))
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
    return backend_client(V.calibration_bp), rec.mono_model_dir_for_source(
        tmp_path, 1, "dotboard"
    )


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


def _save(client, clicks, **extra):
    body = {
        "source_path_idx": 0,
        "image_format": FMT,
        "camera": 1,
        "clicks": clicks,
        **extra,
    }
    return client.post("/calibration/clicks/save", json=body)


def _detect_views(client):
    body = {
        "source_path_idx": 0,
        "camera": 1,
        "image_format": FMT,
        "frame_total": N_VIEWS,
    }
    return detect_views(client, body).get_json()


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


@pytest.mark.parametrize(
    "clicks, field, key",
    [
        ({"x": {"1": None}}, V.CLICKS_CAMERA_KEY, "x"),
        ({"1.5": {"1": None}}, V.CLICKS_CAMERA_KEY, "1.5"),
        ({"1": {"x": None}}, V.CLICKS_FRAME_KEY.format(camera=1), "x"),
        ({"1": {"": None}}, V.CLICKS_FRAME_KEY.format(camera=1), ""),
    ],
)
def test_a_click_key_that_is_not_a_number_is_refused_naming_the_clicks(
    env, clicks, field, key
):
    """A camera or frame key of ``clicks`` that is not a whole number is refused in a
    sentence naming the clicks and the key, never Python's bare int() message."""
    client, _ = env
    r = _save(client, clicks)
    assert r.status_code == 400, r.get_json()
    assert r.get_json()["error"] == V.WHOLE_NUMBER_REFUSED.format(
        field=field, minimum=1, value=key
    )


def test_generate_detecting_afresh_labels_each_view_from_its_stored_record(
    env, renders
):
    """A generate that re-detects (force_redetect) uses the stored clicks, as Detect Dots does;
    the datum view's record is the world frame."""
    client, _ = env
    _save(client, {"1": {str(n + 1): _world_clicks(r) for n, r in enumerate(renders)}})
    body = {
        "source_path_idx": 0,
        "image_format": FMT,
        "frame_total": N_VIEWS,
        "camera": 1,
        "datum_frame": 1,
        "dt": 1.0,
        "no_figures": True,
        "force_redetect": True,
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


class _RigConfig(_FakeConfig):
    """A multi-camera rig: two cameras in the config, so the Planar tab calibrates them
    together through the joint routes."""

    camera_count = 2
    camera_numbers = [1, 2]


def _clicked_record(client, renders) -> dict:
    """Camera 1's world-frame click record on view 1, as the click save labels it."""
    saved = _save(client, {"1": {"1": _world_clicks(renders[0])}}).get_json()
    return saved["views"]["1"]["1"]["record"]


def _joint_dir(base):
    return rec.joint_model_dir_for_source(base, "dotboard")


def _save_joint_datum(base, record, camera=1, frame=1):
    INP.save_inputs(
        _joint_dir(base),
        path_type="joint",
        board_type="dotboard",
        datum_clicks={**record, "camera": camera, "frame": frame},
    )


def test_a_rigs_datum_is_labelled_from_the_joint_datum_clicks(
    env, renders, tmp_path, monkeypatch
):
    """On a multi-camera rig the datum clicks live in the joint inputs, so the datum
    detect labels the view from them, as a single camera's detect does from its own."""
    client, mdir = env
    record = _clicked_record(client, renders)
    INP.inputs_path(mdir).unlink()
    _save_joint_datum(tmp_path, record)
    monkeypatch.setattr(V, "get_config", lambda: _RigConfig(tmp_path))

    datum = _detect_datum(client)

    assert (datum["status"], datum["clicks_ignored"]) == ("ok", None), datum


@pytest.mark.parametrize("leftover", ["clicked", "damaged"])
def test_a_rigs_datum_never_reads_the_cameras_single_camera_inputs(
    env, renders, tmp_path, monkeypatch, leftover
):
    """A single-camera inputs.mat left in the camera's folder is not the rig's: it
    neither labels the rig's datum nor is reported as clicks not used."""
    client, mdir = env
    _clicked_record(client, renders)
    if leftover == "damaged":
        INP.inputs_path(mdir).write_bytes(b"not a MAT-file")
    monkeypatch.setattr(V, "get_config", lambda: _RigConfig(tmp_path))

    datum = _detect_datum(client)

    assert (datum["status"], datum["clicks_ignored"]) == ("needs_clicks", None), datum


@pytest.mark.parametrize("camera, frame", [(2, 1), (1, 2)])
def test_a_rigs_datum_clicks_label_only_the_image_they_were_clicked_on(
    env, renders, tmp_path, monkeypatch, camera, frame
):
    """Datum clicks saved on another camera or another image of the rig label nothing
    here: the rig's resolve says where they were clicked."""
    client, mdir = env
    record = _clicked_record(client, renders)
    INP.inputs_path(mdir).unlink()
    _save_joint_datum(tmp_path, record, camera=camera, frame=frame)
    monkeypatch.setattr(V, "get_config", lambda: _RigConfig(tmp_path))

    datum = _detect_datum(client)

    assert (datum["status"], datum["clicks_ignored"]) == ("needs_clicks", None), datum


def test_a_rigs_damaged_joint_inputs_are_reported_as_clicks_not_used(
    env, tmp_path, monkeypatch
):
    client, _ = env
    path = INP.inputs_path(_joint_dir(tmp_path))
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not a MAT-file")
    monkeypatch.setattr(V, "get_config", lambda: _RigConfig(tmp_path))

    datum = _detect_datum(client)

    assert datum["status"] == "needs_clicks", datum
    assert datum["clicks_ignored"].startswith(INP.STORED_CLICKS_NOT_USED.format(why=""))
    assert str(path) in datum["clicks_ignored"]


class _SolveSeen(ValueError):
    """Raised by the stub mono solve once it has recorded the detections handed to it:
    a refusal, which the generate answers with its sentence."""


def _spy_solve(monkeypatch) -> list:
    """Record the detections each mono generate hands its solve, then stop it."""
    seen: list = []

    class _Spy:
        def __init__(self, **kwargs):
            pass

        def run_mono(self, images, **kwargs):
            seen.append([d.status for d in kwargs["detections"]])
            raise _SolveSeen("stopped after the detections")

    monkeypatch.setattr(V, "Calibrator", _Spy)
    return seen


def test_clearing_a_views_clicks_replaces_its_stored_detection_with_one_without_clicks(
    env, renders, monkeypatch
):
    """After Detect Dots stored each view labelled from its clicks, clearing one view's
    clicks leaves that view needing clicks again, in the sidecar and in what a generate
    reusing the stored detections solves from."""
    client, mdir = env
    _save(client, {"1": {str(n + 1): _world_clicks(r) for n, r in enumerate(renders)}})
    stamp = _detect_views(client)["detection_stamp"]
    assert [d.status for d in INP.load_inputs(mdir).detections[1]] == ["ok"] * N_VIEWS

    cleared = _save(client, {"1": {"3": None}}, detection_stamp=stamp)
    assert cleared.get_json()["views"]["1"]["3"]["status"] == "cleared"
    stored = INP.load_inputs(mdir)
    assert [d.status for d in stored.detections[1]] == ["ok", "ok", "needs_clicks"]
    assert set(stored.clicks[1]) == {1, 2}

    seen = _spy_solve(monkeypatch)
    out = _generate(client)
    assert "stopped after the detections" in out["error"], out
    assert seen == [["ok", "ok", "needs_clicks"]]


def test_clearing_a_view_whose_image_cannot_be_read_is_refused_and_keeps_its_clicks(
    env, renders, monkeypatch
):
    client, mdir = env
    _save(client, {"1": {"1": _world_clicks(renders[0])}})
    stamp = _detect_views(client)["detection_stamp"]

    def _unreadable(cam, frame, src, fmt=None, typ=None, normalize_uint8=True):
        raise FileNotFoundError(f"cal_{frame:03d}.tif")

    monkeypatch.setattr(V, "_load_one", _unreadable)
    view = _save(client, {"1": {"1": None}}, detection_stamp=stamp).get_json()["views"][
        "1"
    ]["1"]
    assert view["status"] == "refused"
    assert view["reason"] == "the image could not be read: cal_001.tif"
    assert set(INP.load_inputs(mdir).clicks[1]) == {1}


def test_a_click_save_whose_image_the_disk_refuses_answers_that_view_and_saves_the_rest(
    env, renders, monkeypatch
):
    """An image the disk will not give up (a PermissionError) is that view's refusal."""
    client, mdir = env

    def _one_locked(cam, frame, src, fmt=None, typ=None, normalize_uint8=True):
        if frame == 1:
            raise PermissionError(f"cal_{frame:03d}.tif is locked")
        return renders[frame - 1].image

    monkeypatch.setattr(V, "_load_one", _one_locked)
    r = _save(
        client, {"1": {"1": _world_clicks(renders[0]), "2": _world_clicks(renders[1])}}
    )
    assert r.status_code == 200, r.get_json()
    views = r.get_json()["views"]["1"]
    assert views["1"]["status"] == "refused"
    assert views["1"]["reason"] == "the image could not be read: cal_001.tif is locked"
    assert views["2"]["status"] == "ok"
    assert set(INP.load_inputs(mdir).clicks[1]) == {2}


def test_an_indexing_fault_in_the_image_read_is_not_answered_as_an_unread_image(
    env, renders, monkeypatch
):
    client, _ = env

    def _bug(cam, frame, src, fmt=None, typ=None, normalize_uint8=True):
        raise IndexError("list index out of range")

    monkeypatch.setattr(V, "_load_one", _bug)
    r = _save(client, {"1": {"1": _world_clicks(renders[0])}})
    assert r.status_code == 500


def _outdate(mdir) -> bytes:
    """Rewrite the sidecar as an older PIVTOOLs wrote it (inputs schema 1); its bytes."""
    from scipy.io import loadmat, savemat

    path = INP.inputs_path(mdir)
    mat = {k: v for k, v in loadmat(str(path)).items() if not k.startswith("__")}
    mat["schema_version"] = 1
    savemat(str(path), mat, oned_as="row")
    return path.read_bytes()


def _clicks_not_used(mdir) -> str:
    return INP.STORED_CLICKS_NOT_USED.format(
        why=f"{INP.inputs_path(mdir)} was made by an older PIVTOOLs"
    )


def _generate(client):
    body = {
        "source_path_idx": 0,
        "image_format": FMT,
        "frame_total": N_VIEWS,
        "camera": 1,
        "datum_frame": 1,
        "dt": 1.0,
        "no_figures": True,
    }
    return client.post("/calibration/generate_model", json=body).get_json()


def test_an_outdated_sidecar_does_not_block_the_datum_detect(env, renders):
    """Without stored clicks it detects, says why the clicks were not used, and leaves the
    file for a detection of every view to replace."""
    client, mdir = env
    _save(client, {"1": {"1": _world_clicks(renders[0])}})
    old = _outdate(mdir)
    datum = _detect_datum(client)
    assert datum["status"] == "needs_clicks", datum
    assert datum["clicks_ignored"] == _clicks_not_used(mdir)
    assert INP.inputs_path(mdir).read_bytes() == old


def test_a_current_sidecar_reports_no_ignored_clicks(env, renders):
    client, _ = env
    _save(client, {"1": {"1": _world_clicks(renders[0])}})
    datum = _detect_datum(client)
    assert datum["status"] == "ok" and datum["clicks_ignored"] is None


def test_a_generate_on_an_outdated_sidecar_is_refused_saying_detect_again(env, renders):
    client, mdir = env
    _save(client, {"1": {"1": _world_clicks(renders[0])}})
    _outdate(mdir)
    r = _generate(client)
    assert r["success"] is False
    assert r["error"] == INP.OUTDATED_INPUTS.format(path=INP.inputs_path(mdir))


def test_an_outdated_sidecar_is_replaced_by_detect_and_the_source_calibrates_again(
    env, renders
):
    """The whole recovery: old file, Detect Dots replaces it (its clicks unused), the views
    are clicked again, and generate solves."""
    client, mdir = env
    _save(client, {"1": {"1": _world_clicks(renders[0])}})
    _outdate(mdir)

    detected = _detect_views(client)
    assert detected["persisted"] is True, detected
    assert detected["clicks_ignored"] == _clicks_not_used(mdir)
    side = INP.load_inputs(mdir)
    assert side.clicks == {} and len(side.detections[1]) == N_VIEWS

    _save(
        client,
        {"1": {str(n + 1): _world_clicks(r) for n, r in enumerate(renders)}},
        detection_stamp=detected["detection_stamp"],
    )
    solved = _generate(client)
    assert solved["success"], solved
    assert [v["status"] for v in solved["views_by_camera"]["1"]] == ["ok"] * N_VIEWS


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
    board = board_setup.board_params(cs.load_settings(tmp_path), "dotboard").board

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


class _SolvedMono:
    """A mono solve that hands back a record the CLI can save and report."""

    def __init__(self, **kwargs):
        pass

    def run_mono(self, images, **kwargs):
        from types import SimpleNamespace

        import numpy as np

        model = SimpleNamespace(image_size=SIZE, rms=0.1, K=np.eye(3))
        return SimpleNamespace(
            board_meta={"geometry": {"board_type": "dotboard"}}, camera_model=model
        )


class _SolvedStereo:
    def __init__(self, **kwargs):
        pass

    def run_stereo(self, imgs1, imgs2, **kwargs):
        from types import SimpleNamespace

        import numpy as np

        model = SimpleNamespace(image_size=SIZE, rms=0.1)
        return SimpleNamespace(
            board_meta={"geometry": {"board_type": "dotboard"}},
            model1=model,
            model2=model,
            R_stereo=np.eye(3),
            T_stereo=np.zeros(3),
        )


@pytest.mark.parametrize("stereo", [False, True])
def test_the_cli_detect_force_replaces_an_outdated_sidecar(
    tmp_path, monkeypatch, renders, capsys, stereo
):
    """``--force`` is a fresh detection: it detects without the old file's clicks, says
    why, and writes a new file. Without it the run is refused, saying to detect again."""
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
    if stereo:
        mdir = rec.stereo_model_dir_for_source(tmp_path, 1, 2, "dotboard")
        monkeypatch.setattr(cli, "StereoCalibrator", _SolvedStereo)
        monkeypatch.setattr(rec, "save_stereo", lambda record, d: d / "stereo.mat")
        command, cameras = cli.detect_stereo_command, [1, 2]
    else:
        mdir = rec.mono_model_dir_for_source(tmp_path, 1, "dotboard")
        monkeypatch.setattr(cli, "Calibrator", _SolvedMono)
        monkeypatch.setattr(rec, "save_mono", lambda record, d: d / "mono.mat")
        command, cameras = cli.detect_mono_command, [1]
    INP.save_inputs(
        mdir, path_type="mono", board_type="dotboard", det_key="old", origin_mm=[1, 2]
    )
    _outdate(mdir)
    monkeypatch.setattr(cli, "get_config", lambda: _CliConfig(tmp_path))
    monkeypatch.setattr(cli, "_load_views", lambda *a, **k: [r.image for r in renders])

    def _args(force):
        return SimpleNamespace(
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

    with pytest.raises(SystemExit) as refused:
        command(_args(False))
    sentence = INP.OUTDATED_INPUTS.format(path=INP.inputs_path(mdir))
    assert str(refused.value).endswith(f"{sentence} (--force detects them again)")

    command(_args(True))
    assert _clicks_not_used(mdir) in capsys.readouterr().out
    side = INP.load_inputs(mdir)
    assert side.origin_mm is None and side.clicks == {} and side.det_key != "old"
    assert sorted(side.detections) == cameras


# ---------------------------------------------------------------------------
# An image read answers an image it cannot read; an indexing fault is not one
# ---------------------------------------------------------------------------


class _OneSourceConfig(_FakeConfig):
    """One calibration source: any other index is out of range, as the real config says."""

    def get_calibration_source(self, idx):
        if int(idx) != 0:
            raise CalibrationSourceError(
                CALIBRATION_SOURCE_OUT_OF_RANGE.format(index=idx, count=1)
            )
        return self._base


def test_the_frame_route_on_a_source_index_out_of_range_names_the_source(
    env, monkeypatch, tmp_path
):
    client, _ = env
    monkeypatch.setattr(V, "get_config", lambda: _OneSourceConfig(tmp_path))
    r = client.get(
        "/calibration/frame", query_string={"source_path_idx": 3, "camera": 1, "idx": 1}
    )
    assert r.status_code == 400
    assert r.get_json()["error"] == CALIBRATION_SOURCE_OUT_OF_RANGE.format(
        index=3, count=1
    )


def test_an_indexing_fault_in_the_frame_route_is_not_answered_as_a_missing_image(
    env, monkeypatch
):
    client, _ = env

    def _bug(cam, frame, src, fmt=None, typ=None, normalize_uint8=True):
        raise IndexError("list index out of range")

    monkeypatch.setattr(V, "_load_one", _bug)
    r = client.get(
        "/calibration/frame", query_string={"source_path_idx": 0, "camera": 1, "idx": 1}
    )
    assert r.status_code == 500


def test_detect_views_lists_an_image_the_disk_refuses_and_fails_on_an_indexing_fault(
    env, renders, monkeypatch
):
    """An image the disk refuses is listed and the set is not saved; a fault in reading
    (a bug, not the disk) fails the detection job with its type and message."""
    client, _ = env

    def _one_locked(cam, frame, src, fmt=None, typ=None, normalize_uint8=True):
        if frame == 2:
            raise PermissionError("cal_002.tif is locked")
        return renders[frame - 1].image

    monkeypatch.setattr(V, "_load_one", _one_locked)
    body = _detect_views(client)
    assert "cam1 frame 2: cal_002.tif is locked" in body["persist_skipped"]
    # the unread view is counted as met, so the job still ends at N of N
    assert (body["processed"], body["total"]) == (N_VIEWS, N_VIEWS)

    def _bug(cam, frame, src, fmt=None, typ=None, normalize_uint8=True):
        raise IndexError("list index out of range")

    monkeypatch.setattr(V, "_load_one", _bug)
    body = {
        "source_path_idx": 0,
        "camera": 1,
        "image_format": FMT,
        "frame_total": N_VIEWS,
    }
    job = detect_views(client, body).get_json()
    assert (job["status"], job["error"]) == (
        "failed",
        "IndexError: list index out of range",
    )


def test_detect_datum_answers_an_image_the_disk_refuses_and_raises_an_indexing_fault(
    env, monkeypatch
):
    client, _ = env

    def _locked(cam, frame, src, fmt=None, typ=None, normalize_uint8=True):
        raise PermissionError("cal_001.tif is locked")

    monkeypatch.setattr(V, "_load_one", _locked)
    body = {"source_path_idx": 0, "camera": 1, "datum_frame": 1, "image_format": FMT}
    r = client.post("/calibration/detect_datum", json=body)
    assert r.status_code == 400
    assert r.get_json()["error"] == "cal_001.tif is locked"

    def _bug(cam, frame, src, fmt=None, typ=None, normalize_uint8=True):
        raise IndexError("list index out of range")

    monkeypatch.setattr(V, "_load_one", _bug)
    assert client.post("/calibration/detect_datum", json=body).status_code == 500


# Each route reading a calibration image: a request reaching the read, and the read it
# answers through.
_IMAGE_READ_ROUTES = [
    (
        "POST",
        "/calibration/detect_datum",
        {"source_path_idx": 0, "camera": 1, "datum_frame": 1, "image_format": FMT},
    ),
    ("GET", "/calibration/frame", {"source_path_idx": 0, "camera": 1, "idx": 1}),
    (
        "POST",
        "/calibration/clicks/save",
        {
            "source_path_idx": 0,
            "image_format": FMT,
            "camera": 1,
            "clicks": {"1": {"1": None}},
        },
    ),
]
# A source the config does not list, and a config.yaml the schema refuses, with the
# status the app answers each with.
_CONFIG_FAULTS = [
    (CalibrationSourceError("no calibration source 0"), 400),
    (
        ConfigRefused([Issue("calibration.calibration_sources", "must be a list")]),
        REFUSED_FILE_STATUS,
    ),
]


@pytest.mark.parametrize("fault, status", _CONFIG_FAULTS, ids=["source", "config"])
@pytest.mark.parametrize(
    "method, route, body", _IMAGE_READ_ROUTES, ids=[r for _, r, _ in _IMAGE_READ_ROUTES]
)
def test_a_config_fault_in_an_image_read_is_the_apps_answer_not_an_unread_image(
    env, monkeypatch, method, route, body, fault, status
):
    """A source the config does not list or a config.yaml the schema refuses is the
    config's to fix: answered by the app as that, never as the frame not read (a pose
    refused, a frame skipped), which sends the user to the image or the clicks."""
    client, _ = env

    def _faulted(cam, frame, src, fmt=None, typ=None, normalize_uint8=True):
        raise fault

    monkeypatch.setattr(V, "_load_one", _faulted)
    if method == "GET":
        r = client.get(route, query_string=body)
    else:
        r = client.post(route, json=body)
    answer = r.get_json()
    assert r.status_code == status, answer
    assert answer["error"] == str(fault), answer


@pytest.mark.parametrize(
    "fault", [f for f, _ in _CONFIG_FAULTS], ids=["source", "config"]
)
def test_a_config_fault_in_an_image_read_fails_the_detect_job_by_name(
    env, monkeypatch, fault
):
    """The Detect job reads its images after it starts, so a config fault met there
    (the file refused or the source gone since the request was answered) fails the job
    with the fault's type and message: never a frame not read, which sends the user to
    the image."""
    client, _ = env

    def _faulted(cam, frame, src, fmt=None, typ=None, normalize_uint8=True):
        raise fault

    monkeypatch.setattr(V, "_load_one", _faulted)
    body = {
        "source_path_idx": 0,
        "camera": 1,
        "image_format": FMT,
        "frame_total": N_VIEWS,
    }
    job = detect_views(client, body).get_json()
    assert (job["status"], job["error"]) == (
        "failed",
        f"{type(fault).__name__}: {fault}",
    )
    assert "persist_skipped" not in job


# ---------------------------------------------------------------------------
# The method decides whether a request acts on the stereo pair
# ---------------------------------------------------------------------------

_PAIR_BODY = {
    "source_path_idx": 0,
    "image_format": FMT,
    "camera": 1,
    "frame_total": N_VIEWS,
    "camera_pair": [1, 2],
    "clicks": {},
}
_POST_ROUTES = [
    "/calibration/detect_datum",
    "/calibration/detect_views",
    "/calibration/restore_detections",
    "/calibration/clicks/save",
    "/calibration/generate_model",
    "/calibration/apply",
]
_GET_ROUTES = ["/calibration/model", "/calibration/figures", "/calibration/figure"]


def _disagrees(flag) -> str:
    return V.STEREO_FLAG_DISAGREES.format(flag=flag, method="planar")


@pytest.mark.parametrize("route", _POST_ROUTES)
@pytest.mark.parametrize("flag", [True, 1, "true"])
def test_a_body_whose_stereo_flag_disagrees_with_its_method_is_refused(
    env, route, flag
):
    client, _ = env
    body = {**_PAIR_BODY, "stereo": flag}
    if route == "/calibration/generate_model":
        del body["clicks"]  # a generate takes no clicks of its own
    r = client.post(route, json=body)
    assert r.get_json()["error"] == _disagrees(flag), r.get_json()


@pytest.mark.parametrize("route", _GET_ROUTES)
def test_a_query_whose_stereo_flag_disagrees_with_its_method_is_refused(env, route):
    client, _ = env
    query = {"source_path_idx": 0, "camera_pair": "1,2", "stereo": "1", "name": "a.png"}
    r = client.get(route, query_string=query)
    assert r.get_json()["error"] == _disagrees("1"), r.get_json()


@pytest.mark.parametrize("flag", ["yes", 2, [True]])
def test_a_stereo_flag_that_is_not_a_flag_is_refused(env, flag):
    client, _ = env
    r = detect_views(client, {**_PAIR_BODY, "stereo": flag})
    assert r.status_code == 400
    assert r.get_json()["error"] == V.STEREO_FLAG_MALFORMED.format(flag=flag)


@pytest.mark.parametrize("flag", [None, True])
def test_a_stereo_method_detects_the_pair_with_or_without_the_flag(env, flag):
    client, _ = env
    body = {**_PAIR_BODY, "method": "stereo"}
    if flag is not None:
        body["stereo"] = flag
    r = detect_views(client, body).get_json()
    assert sorted(r["by_camera"]) == ["1", "2"], r


def test_a_stereo_method_with_a_mono_flag_is_refused(env):
    client, _ = env
    body = {**_PAIR_BODY, "method": "stereo", "stereo": False}
    r = detect_views(client, body).get_json()
    assert r["error"] == V.STEREO_FLAG_DISAGREES.format(flag=False, method="stereo")


def test_a_planar_method_detects_one_camera_without_the_flag(env):
    client, _ = env
    r = detect_views(client, _PAIR_BODY).get_json()
    assert sorted(r["by_camera"]) == ["1"], r


# ---------------------------------------------------------------------------
# Clicks are saved only over the detections they were made on
# ---------------------------------------------------------------------------


def _restore(client):
    body = {
        "source_path_idx": 0,
        "camera": 1,
        "image_format": FMT,
        "frame_total": N_VIEWS,
    }
    return client.post("/calibration/restore_detections", json=body).get_json()


def test_detect_and_restore_answer_the_stamp_of_the_stored_detections(env):
    client, mdir = env
    detected = _detect_views(client)
    stamp = INP.load_inputs(mdir).detection_stamp
    assert stamp and detected["detection_stamp"] == stamp
    assert _restore(client)["detection_stamp"] == stamp


def test_a_click_save_that_does_not_echo_the_stamp_is_refused_and_stores_nothing(
    env, renders
):
    client, mdir = env
    stamp = _detect_views(client)["detection_stamp"]
    r = _save(client, {"1": {"2": _world_clicks(renders[1])}}).get_json()
    assert (r["success"], r["error"], r["stale"]) == (
        False,
        click_save.DETECTIONS_CHANGED,
        True,
    )
    side = INP.load_inputs(mdir)
    assert side.clicks == {} and side.detection_stamp == stamp


def test_a_click_save_on_detections_replaced_since_is_refused(env, renders):
    client, mdir = env
    stamp = _detect_views(client)["detection_stamp"]
    _detect_views(client)
    r = _save(
        client, {"1": {"2": _world_clicks(renders[1])}}, detection_stamp=stamp
    ).get_json()
    assert (r["success"], r["error"]) == (False, click_save.DETECTIONS_CHANGED)
    assert INP.load_inputs(mdir).clicks == {}


def test_a_click_save_echoing_the_stamp_is_stored_and_answers_the_new_one(env, renders):
    client, mdir = env
    stamp = _detect_views(client)["detection_stamp"]
    first = _save(
        client, {"1": {"2": _world_clicks(renders[1])}}, detection_stamp=stamp
    ).get_json()
    assert first["success"], first
    side = INP.load_inputs(mdir)
    assert set(side.clicks[1]) == {2}
    # The view's labelled detection replaced its stored one: a new detection set.
    assert first["detection_stamp"] == side.detection_stamp != stamp

    second = _save(
        client,
        {"1": {"3": _world_clicks(renders[2])}},
        detection_stamp=first["detection_stamp"],
    ).get_json()
    assert second["success"], second
    assert set(INP.load_inputs(mdir).clicks[1]) == {2, 3}


def test_a_click_save_before_any_detection_needs_no_stamp(env, renders):
    client, mdir = env
    r = _save(client, {"1": {"2": _world_clicks(renders[1])}}).get_json()
    assert r["success"] and r["detection_stamp"] is None, r
    # No detections are stored: a generate detects, so no fitted-view count is known.
    assert r["by_camera"] == {}


def test_a_click_save_over_an_outdated_sidecar_is_refused_as_stale(
    env, renders, monkeypatch
):
    client, mdir = env
    outdated = "inputs.mat was made by an older PIVTOOLs -- detect again"

    def _outdated(model_dir):
        raise rec.OutdatedRecordError(outdated)

    monkeypatch.setattr(click_save, "try_load_inputs", _outdated)
    r = _save(client, {"1": {"2": _world_clicks(renders[1])}}).get_json()
    assert (r["success"], r["error"], r["stale"]) == (False, outdated, True)


def test_a_click_save_answers_the_views_a_generate_would_fit(env, renders):
    """The count the few-view k2 rule reads, as detect_views answers it, after a save and
    after a clear."""
    client, _mdir = env
    detected = _detect_views(client)
    assert detected["by_camera"]["1"]["n_fit_views"] == 0
    saved = _save(
        client,
        {"1": {"2": _world_clicks(renders[1])}},
        detection_stamp=detected["detection_stamp"],
    ).get_json()
    assert saved["by_camera"] == {"1": {"n_fit_views": 1}}, saved
    cleared = _save(
        client, {"1": {"2": None}}, detection_stamp=saved["detection_stamp"]
    ).get_json()
    assert cleared["by_camera"] == {"1": {"n_fit_views": 0}}, cleared


# ---------------------------------------------------------------------------
# A mono request names its camera: none is refused, never read as camera 1
# ---------------------------------------------------------------------------

_MONO_BODY = {"source_path_idx": 0, "image_format": FMT, "frame_total": N_VIEWS}
# Each mono route without a camera: its method, its answer's status, and the rest of its
# answer beside the error (the shape each route answers its other refusals with).
_CAMERA_ROUTES = [
    ("POST", "/calibration/validate", 400, {"valid": False}),
    ("POST", "/calibration/detect_datum", 400, {"success": False}),
    ("POST", "/calibration/snap_fiducial", 400, {}),
    ("POST", "/calibration/clicks/save", 400, {"success": False}),
    ("POST", "/calibration/restore_detections", 400, {}),
    ("GET", "/calibration/frame", 400, {}),
    ("GET", "/calibration/figures", 400, {"exists": False, "figures": []}),
    ("GET", "/calibration/figure", 400, {}),
    ("GET", "/calibration/model", 400, {}),
]


@pytest.mark.parametrize("camera", [None, "", "cam1", 0])
@pytest.mark.parametrize(
    "verb, route, status, rest", _CAMERA_ROUTES, ids=[r[1] for r in _CAMERA_ROUTES]
)
def test_a_mono_request_without_a_camera_number_is_refused_by_name(
    env, verb, route, status, rest, camera
):
    """The tab sends the camera it shows; a planar request naming none, or naming what is
    not a camera number, is refused by name, never read as the rig's camera or camera 1."""
    client, _ = env
    body = {**_MONO_BODY, "clicks": {}, "click_x": 1.0, "click_y": 1.0, "name": "a.png"}
    if camera is not None:
        body["camera"] = camera
    error = (
        V.CAMERA_REQUIRED.format(field="camera")
        if camera in (None, "")
        else V.CAMERA_NOT_A_CAMERA.format(
            field="camera", camera=str(camera) if verb == "GET" else camera
        )
    )
    if verb == "POST":
        r = client.post(route, json=body)
    else:
        r = client.get(route, query_string=body)
    answer = r.get_json()
    assert r.status_code == status, answer
    assert answer["error"] == error
    assert {k: answer[k] for k in rest} == rest


@pytest.mark.parametrize("route", ["/calibration/figures", "/calibration/figure"])
def test_a_stereo_figure_request_naming_no_camera_pair_is_refused_by_name(env, route):
    """A pair that is not two cameras is refused, never answered as a model with no
    figures (or a figure not found)."""
    client, _ = env
    query = {
        "source_path_idx": 0,
        "method": "stereo",
        "camera_pair": "1,2,3",
        "name": "a.png",
    }
    r = client.get(route, query_string=query)
    assert r.status_code == 400
    assert r.get_json()["error"] == V.CAMERA_PAIR_NOT_TWO.format(pair=["1", "2", "3"])
