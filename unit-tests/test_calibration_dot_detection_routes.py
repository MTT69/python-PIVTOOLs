"""The calibration routes carry each dot-board view's detection status out to the GUI.

Drives the REAL Flask handlers and the REAL dot detector on rendered views of the QR7
preset, with only the config and the image reader stood in:

- frame 1 is a clean view (``ok``: drawing labels, lattice, level, anchored);
- frame 2 draws the open-circle fiducials as plain dots, so the view cannot be anchored
  (``needs_clicks``: not an error, the reason says what to click);
- frame 3 holds no board (``refused`` with the detector's reason).

``detect_datum``, ``detect_views``, ``restore_detections`` and
``generate_model`` report every view's status and reason; a view that is not ``ok``
never reaches a solve silently. Board geometry comes from the source's settings.yaml
only: a request carrying ``board_params`` is refused.
"""

from __future__ import annotations

import numpy as np
import pytest
from dot_board_render import render_board
from fixtures.detect_views_job import detect_views, wait_for_job
from flask import Flask

import pivtools_gui.calibration.app.views as V
from pivtools_core import calibration_settings as cs
from pivtools_core.image_handling.calibration_loader import FrameCount
from pivtools_gui.calibration import boards
from pivtools_gui.calibration import record as rec
from pivtools_gui.calibration.detection import set_detection as SD
from pivtools_gui.calibration.detection.dots import detect_dots
from pivtools_gui.calibration.pipeline import view_outcomes

PRESET = "lavision-qr7-560-21.2"
FMT = "cal_%03d.tif"
SIZE = (1600, 1200)
N_VIEWS = 3
NOISE_SEED = 7


@pytest.fixture(scope="module")
def views():
    """{frame: image}: frame 1 ok, frame 2 needs clicks, frame 3 no board."""
    board = boards.load_preset(PRESET)
    ok = render_board(board, size=SIZE, bright=False, seed=1).image
    unanchored = render_board(
        board, size=SIZE, bright=False, rings_as_dots=True, seed=1
    ).image
    noise = (
        np.random.default_rng(NOISE_SEED)
        .integers(400, 600, size=SIZE[::-1])
        .astype(np.uint16)
    )
    return {1: ok, 2: unanchored, 3: noise}


class _FakeConfig:
    camera_count = 1
    camera_numbers = [1]

    def __init__(self, base):
        self._base = base
        self.calibration = {"active": "planar"}

    def get_calibration_source(self, idx):
        return self._base


@pytest.fixture
def client(tmp_path, monkeypatch, views):
    cs.save_settings(
        tmp_path,
        {
            "image": {"image_format": FMT, "image_type": "standard"},
            "board": boards.preset_board(PRESET),
            "rig": {"dt": 1e-3},
        },
    )
    monkeypatch.setattr(V, "get_config", lambda: _FakeConfig(tmp_path))
    # The detection pool's worker count is the machine's config knob: fixed here.
    monkeypatch.setattr(SD, "get_max_workers", lambda n_items: min(n_items, 2))
    monkeypatch.setattr(
        V,
        "_load_one",
        lambda cam, frame, src, fmt=None, typ=None, normalize_uint8=True: views[frame],
    )
    monkeypatch.setattr(
        V,
        "get_calibration_frame_count",
        lambda cam, cfg, src: FrameCount(N_VIEWS, "files"),
    )
    app = Flask(__name__)
    app.register_blueprint(V.calibration_bp)
    return app.test_client()


def _body(**extra):
    return {
        "source_path_idx": 0,
        "camera": 1,
        "image_format": FMT,
        "frame_total": N_VIEWS,
        **extra,
    }


def test_detect_datum_returns_the_drawing_labels_of_an_ok_view(client, views):
    out = client.post("/calibration/detect_datum", json=_body()).get_json()
    raw = detect_dots(views[1], boards.load_preset(PRESET))
    assert (out["success"], out["status"], out["reason"]) == (True, "ok", "")
    assert out["anchored"] is True
    assert out["grid_indices"] == raw.index.tolist()
    assert out["lattice"] == raw.lattice.tolist()
    assert out["level"] == raw.level.tolist()
    np.testing.assert_array_equal(out["image_points"], raw.points_px)
    assert out["n_points"] == len(raw.points_px)


def test_detect_datum_reports_a_view_that_needs_clicks_without_calling_it_an_error(
    client,
):
    out = client.post("/calibration/detect_datum", json=_body(datum_frame=2)).get_json()
    assert (out["success"], out["status"]) == (False, "needs_clicks")
    assert "click the origin, a dot along +x and a dot along +y" in out["reason"]
    assert "error" not in out
    assert out["image_points"] == [] and out["n_points"] == 0


def test_detect_datum_reports_a_refused_view_with_its_reason(client):
    out = client.post("/calibration/detect_datum", json=_body(datum_frame=3)).get_json()
    assert (out["success"], out["status"]) == (False, "refused")
    assert out["reason"] == "no lattice of marks was found"
    assert out["error"] == "board not detected — no lattice of marks was found"


def test_detect_views_and_restore_report_every_view_with_its_status(client):
    detected = detect_views(client, _body()).get_json()
    assert detected["success"] and detected["persisted"], detected
    cam = detected["by_camera"]["1"]
    assert sorted(cam["frames"]) == ["1", "2", "3"]
    statuses = {f: v["status"] for f, v in cam["frames"].items()}
    assert statuses == {"1": "ok", "2": "needs_clicks", "3": "refused"}
    assert cam["n_detected"] == 1
    assert cam["frames"]["2"]["image_points"] == []
    assert cam["frames"]["3"]["reason"] == "no lattice of marks was found"

    restored = client.post("/calibration/restore_detections", json=_body()).get_json()
    assert restored["fresh"] is True
    assert restored["by_camera"] == detected["by_camera"]


# Free memory reported to the detection pool in the job tests: room for every worker, so
# the views go to worker processes whatever else the machine is running.
PLENTY_OF_MEMORY = 64 * 2**30


def test_detect_views_is_a_job_that_counts_each_view_up_to_n_of_n(client, monkeypatch):
    """The Detect button starts a job; its status counts the views detected so the page
    can show "n of N", and the finished job carries the detection answer."""
    monkeypatch.setattr(SD, "available_memory_bytes", lambda: PLENTY_OF_MEMORY)
    started = client.post("/calibration/detect_views", json=_body()).get_json()
    assert started["success"] is True and started["total"] == N_VIEWS
    assert set(started) == {"success", "job_id", "total"}

    answer = wait_for_job(client, started["job_id"])

    job = answer.get_json()
    assert job["status"] == "completed", job
    assert (job["processed"], job["total"]) == (N_VIEWS, N_VIEWS)
    counts = [p["processed"] for p in answer.polls]
    assert counts == sorted(counts) and set(counts) <= set(range(N_VIEWS + 1))
    assert {p["total"] for p in answer.polls} == {N_VIEWS}
    assert job["success"] and job["persisted"], job
    statuses = {f: v["status"] for f, v in job["by_camera"]["1"]["frames"].items()}
    assert statuses == {"1": "ok", "2": "needs_clicks", "3": "refused"}


def test_a_view_whose_detection_raises_fails_the_detect_job_by_name(
    client, views, monkeypatch
):
    """A view the detector raises on (here an image of text) fails the job naming the
    view with the real error; it is never dropped or left hanging."""
    monkeypatch.setattr(SD, "available_memory_bytes", lambda: PLENTY_OF_MEMORY)
    broken = {**views, 2: np.full((300, 300), "a")}
    monkeypatch.setattr(
        V,
        "_load_one",
        lambda cam, frame, src, fmt=None, typ=None, normalize_uint8=True: broken[frame],
    )

    job = detect_views(client, _body()).get_json()

    assert job["status"] == "failed"
    assert job["error"].startswith(
        "ViewDetectionFailed: camera 1 frame 2: ValueError: could not convert string "
        "to float"
    ), job["error"]


def test_the_detect_job_status_of_an_unknown_job_is_404(client):
    r = client.get("/calibration/detect_views/status/no_such_job")
    assert r.status_code == 404


def test_generate_model_lists_each_views_status_and_solves_from_the_ok_view(client):
    out = client.post(
        "/calibration/generate_model",
        json=_body(no_figures=True),
    ).get_json()
    assert out["success"], out
    views = out["views_by_camera"]["1"]
    assert [(v["frame"], v["status"]) for v in views] == [
        (1, "ok"),
        (2, "needs_clicks"),
        (3, "refused"),
    ]
    assert views[2]["reason"] == "no lattice of marks was found"
    # the record says which views the solve left out, and why
    diag = rec.load_mono(out["model_path"]).board_meta["view_diagnostics"]
    outcomes = view_outcomes(diag)
    assert [status for status, _ in outcomes] == ["ok", "needs_clicks", "refused"]
    assert outcomes[0][1] == "" and "click the origin" in outcomes[1][1]
    assert outcomes[2][1] == "no lattice of marks was found"


def test_generate_model_refuses_a_datum_view_that_needs_clicks_naming_why(client):
    out = client.post(
        "/calibration/generate_model",
        json=_body(no_figures=True, datum_frame=2),
    ).get_json()
    assert out["success"] is False
    assert "datum view" in out["error"] and "needs_clicks" in out["error"]
    assert "click the origin" in out["error"]


@pytest.mark.parametrize("route", ["detect_datum", "detect_views", "generate_model"])
def test_a_request_carrying_board_geometry_is_refused(client, route):
    out = client.post(
        f"/calibration/{route}", json=_body(board_params={"dot_spacing_mm": 10.0})
    ).get_json()
    assert out["success"] is False
    assert "board_params" in out["error"] and "settings.yaml" in out["error"]
