"""Calibration acceptance: the dot detector on the real acceptance sets, through the routes.

The acceptance sets are the real DaVis calibration runs in the data volume's ``andre``
(309-15-3 stepped board, 3 projects x 2 cameras), ``zefanya`` (309-15-3, 2 cameras) and
``bailey_calibration`` (QR7, 2 cameras) folders: 20 views. The detector is checked against production's dot detection by these test files:

1. Zero wrong labels on the 70 sealed synthetic views, against their render truth:
   ``test_dot_detector_sealed_synthetic.py``.
2. Labels identical to DaVis on every acceptance view, and every view that needs clicks
   labelled from its stored click record: here.
3. Hold-out error no worse than production's, with the planar model and with the cubic
   term, against the baseline frozen in ``fixtures/calibration_acceptance_baseline.json``
   and scored by ``holdout_scorer.py``: here.
4. At most 5 s per 25 MP view on one thread: ``test_dot_detector.py`` (``timing`` marker).

Every view here goes through the production route path, with only the app config, the
image reader and the frame count stubbed. The source folder is a temporary one whose
``settings.yaml`` holds the set's preset as its board block, so the detector is built
from the board block exactly as the app builds it. Images are read from the read-only
volume at native bit depth through the production calibration reader.

* Flat boards (``bailey_calibration``): ``/calibration/detect_views``. Each view that needs clicks
  is clicked once through ``/calibration/clicks/save``, which labels it and stores the
  record in ``inputs.mat``; the next ``/calibration/detect_views`` labels it from that
  stored record, as Detect Dots does in the app.
* Stepped boards (``andre``, ``zefanya``): ``/calibration/stepped/detect_sequence``, one view at a
  time as the datum. Every stepped acceptance view reads its fiducials, so none needs
  clicks.

The clicks are DaVis's own marks in DaVis's world frame (+Y up the board): the mark
nearest the world origin with marked neighbours one pitch along +X and +Y, and its world
X, Y as ``origin_mm``.

The ``merle`` QR7 run (3 cameras) is not an acceptance set: every camera has overexposed views,
with pixels clipped at the 12-bit maximum over 34-83 % of the frame on camera 3's views
and on view 1 of cameras 1 and 2. The production baseline still records it.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import holdout_scorer as HS
import numpy as np
import pytest
from davis_compare import (
    DAVIS_MATCH_PITCH,
    IM7_FORMAT,
    IM7_TYPE,
    MARK_TABLE,
    compare_with_davis,
    davis_clicks,
    davis_marks,
    davis_world,
    read_im7_native,
    spacing_px,
)
from fixtures.detect_views_job import detect_views
from flask import Flask
from scipy.spatial import cKDTree

import pivtools_gui.calibration.app.stepped_views as SV
import pivtools_gui.calibration.app.views as V
from pivtools_core import calibration_settings as cs
from pivtools_core.image_handling.calibration_loader import FrameCount
from pivtools_gui.calibration import boards
from pivtools_gui.calibration.detection.dot_board import board_frame_points

pytestmark = [pytest.mark.slow, pytest.mark.real_data]

QR7 = "lavision-qr7-560-21.2"
BOARD_309 = "lavision-309-15-3"
ANDRE = "andre/Project_FlowMaster_260129_{}/Properties/Calibration"
# A clicked dot's world position equals DaVis's WorldPos up to float rounding of the mm
# sums (measured: at most 6e-14 mm).
WORLD_TOL_MM = 1e-9
# A stepped detection job on one 25 MP view takes 3-10 s; this bounds a hung job.
JOB_TIMEOUT_S = 300.0
JOB_POLL_S = 0.05
BASELINE = json.loads(
    (
        Path(__file__).resolve().parent
        / "fixtures"
        / "calibration_acceptance_baseline.json"
    ).read_text(encoding="utf-8")
)
# The baseline's sets that are not acceptance sets: the ``merle`` run, frozen before it was
# taken out for its overexposed views, so the hold-out check skips them.
BASELINE_SETS_NOT_ACCEPTED = {"merle_c1", "merle_c2", "merle_c3"}
# The hold-out folds compared: the random K-fold, whose RMS the baseline's set medians are.
HOLDOUT_FOLDS = "random"
# A set's median hold-out RMS may exceed production's by at most this (px): a tenth of the
# 0.1 px noise level of a PIV vector, below anything a calibration could resolve. The
# closest set measured is bailey_c1 with the planar model, 0.3094 px against 0.3082 px.
HOLDOUT_TOL_PX = 0.01


@dataclass(frozen=True)
class AcceptanceSet:
    """One camera of one DaVis calibration run."""

    name: str  # as the production baseline names it
    folder: str  # the run's calibration folder under the volume
    num_cameras: int  # the rig's camera count
    camera: int
    preset: str

    @property
    def stepped(self) -> bool:
        return self.preset == BOARD_309


def _sets() -> List[AcceptanceSet]:
    out = []
    for tag, project in (
        ("x-50", "141523_x-50"),
        ("x0_2", "103855_x0_2"),
        ("x25", "152105_x25"),
    ):
        for cam in (1, 2):
            out.append(
                AcceptanceSet(
                    f"andre_{tag}_c{cam}", ANDRE.format(project), 2, cam, BOARD_309
                )
            )
    out += [
        AcceptanceSet(f"zefanya_c{c}", "zefanya/Calibration", 2, c, BOARD_309)
        for c in (1, 2)
    ]
    out += [
        AcceptanceSet(f"bailey_c{c}", "bailey_calibration/Calibration", 2, c, QR7)
        for c in (1, 2)
    ]
    return out


ACCEPTANCE_SETS = _sets()


@dataclass(frozen=True)
class RouteView:
    """One view as the routes answered it: the detection the app shows and solves from."""

    frame: int
    status: str
    reason: str
    image_points: np.ndarray
    grid_indices: np.ndarray
    lattice: np.ndarray
    level: np.ndarray
    image_shape: Tuple[int, int]
    record: dict | None  # the stored click record, for a view labelled by its clicks


class _SourceConfig:
    """The app config as the calibration routes read it: one calibration source."""

    def __init__(self, source: Path, num_cameras: int):
        self._source = source
        self.camera_count = num_cameras
        self.calibration = {"source_idx": 0, "active": "planar"}

    def get_calibration_source(self, idx):
        return self._source


def _camera_folder(root: Path, s: AcceptanceSet) -> Path:
    return root / s.folder / f"camera{s.camera}"


def _frames(folder: Path) -> List[int]:
    """The view numbers of a DaVis camera folder, ``B00001.im7`` onwards with no gap."""
    names = sorted(p.name for p in folder.glob("B?????.im7"))
    frames = [int(n[1:6]) for n in names]
    assert frames == list(range(1, len(frames) + 1)), f"{folder}: {names}"
    return frames


def _image_reader(root: Path, s: AcceptanceSet) -> Tuple[Callable, list]:
    """``(read(camera, frame, normalize_uint8), depths)``: one view's pixels, cached, and
    the ``normalize_uint8`` of every call, so a test can check the routes read native
    depth."""
    cache: Dict[int, np.ndarray] = {}
    depths: list = []

    def read(camera: int, frame: int, normalize_uint8: bool) -> np.ndarray:
        assert int(camera) == s.camera, f"{s.name}: read of camera {camera}"
        depths.append(normalize_uint8)
        if int(frame) not in cache:
            cache[int(frame)] = read_im7_native(
                _camera_folder(root, s), s.camera, int(frame), s.num_cameras
            )
        return cache[int(frame)]

    return read, depths


def _settings(s: AcceptanceSet) -> dict:
    return {
        "image": {"image_format": IM7_FORMAT, "image_type": IM7_TYPE},
        "rig": {"camera": s.camera, "camera_pair": [1, 2], "dt": 1.0},
        "board": boards.preset_board(s.preset),
        "methods": {"planar": {"model_type": "pinhole"}},
    }


def _payload_view(frame: int, p: dict, shape, record=None) -> RouteView:
    ok = p["status"] == "ok"
    return RouteView(
        frame=frame,
        status=p["status"],
        reason=p["reason"],
        image_points=np.asarray(p["image_points"] if ok else [], dtype=np.float64),
        grid_indices=np.asarray(p["grid_indices"] if ok else [], dtype=int),
        lattice=np.asarray(p["lattice"] if ok else [], dtype=str),
        level=np.asarray(p["level"] if ok else [], dtype=int),
        image_shape=tuple(shape),
        record=record,
    )


def _flat_through_routes(root: Path, s: AcceptanceSet, source: Path) -> List[RouteView]:
    """Detect Dots, click every view that needs clicks, Detect Dots again."""
    folder = _camera_folder(root, s)
    frames = _frames(folder)
    read, depths = _image_reader(root, s)
    body = {
        "source_path_idx": 0,
        "image_format": IM7_FORMAT,
        "image_type": IM7_TYPE,
        "camera": s.camera,
    }
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(V, "get_config", lambda: _SourceConfig(source, s.num_cameras))
        mp.setattr(
            V,
            "_load_one",
            lambda cam, frame, src, fmt=None, typ=None, normalize_uint8=True: read(
                cam, frame, normalize_uint8
            ),
        )
        mp.setattr(
            V,
            "get_calibration_frame_count",
            lambda cam, cfg, src: FrameCount(len(frames), "files"),
        )
        app = Flask(__name__)
        app.register_blueprint(V.calibration_bp)
        client = app.test_client()

        first = detect_views(client, body).get_json()
        assert first["success"], first
        statuses = {
            int(f): p["status"]
            for f, p in first["by_camera"][str(s.camera)]["frames"].items()
        }
        pitch = boards.load_preset(s.preset)["pitch_mm"]
        clicks = {
            str(f): davis_clicks(davis_world(folder / MARK_TABLE, s.camera, f), pitch)
            for f, status in sorted(statuses.items())
            if status == "needs_clicks"
        }
        records: Dict[int, dict] = {}
        if clicks:
            # The clicks name the detections they were made on, as the GUI's do.
            saved = client.post(
                "/calibration/clicks/save",
                json={
                    **body,
                    "clicks": {str(s.camera): clicks},
                    "detection_stamp": first["detection_stamp"],
                },
            ).get_json()
            assert saved["success"], saved
            for f, view in saved["views"][str(s.camera)].items():
                assert view["status"] == "ok", (s.name, f, view)
                records[int(f)] = view["record"]

        final = detect_views(client, body).get_json()
        assert final["success"], final
        assert final["persisted"], final["persist_skipped"]
    assert depths and not any(depths), f"{s.name}: a route read a normalised frame"
    shape = read(s.camera, 1, False).shape
    payloads = final["by_camera"][str(s.camera)]["frames"]
    return [_payload_view(f, payloads[str(f)], shape, records.get(f)) for f in frames]


def _wait(client, url: str) -> dict:
    deadline = time.monotonic() + JOB_TIMEOUT_S
    while time.monotonic() < deadline:
        job = client.get(url).get_json()
        if job.get("status") in ("completed", "failed"):
            return job
        time.sleep(JOB_POLL_S)
    raise AssertionError(f"job at {url} did not finish within {JOB_TIMEOUT_S} s")


def _stepped_through_routes(
    root: Path, s: AcceptanceSet, source: Path
) -> List[RouteView]:
    """Detect each view as the datum of a one-view stepped sequence."""
    frames = _frames(_camera_folder(root, s))
    read, depths = _image_reader(root, s)
    out = []
    with pytest.MonkeyPatch.context() as mp:
        config = _SourceConfig(source, s.num_cameras)
        mp.setattr(SV, "get_config", lambda: config)
        # The stepped routes read the request's source and its settings as the flat
        # routes do, through views.
        mp.setattr(V, "get_config", lambda: config)
        mp.setattr(
            SV,
            "read_calibration_image",
            lambda frame, camera, config, source_idx, image_format=None, image_type=None, normalize_uint8=True: (
                read(camera, frame, normalize_uint8)
            ),
        )
        mp.setattr(
            SV,
            "get_calibration_frame_count",
            lambda camera, config, source_idx: FrameCount(len(frames), "files"),
        )
        app = Flask(__name__)
        app.register_blueprint(SV.calibration_stepped_bp)
        client = app.test_client()
        for f in frames:
            started = client.post(
                "/calibration/stepped/detect_sequence",
                json={
                    "source_path_idx": 0,
                    "method": "planar",
                    "camera": s.camera,
                    "num_frames": 1,
                    "start_frame_idx": f,
                    "datum_frame_idx": f,
                    "image_format": IM7_FORMAT,
                    "image_type": IM7_TYPE,
                },
            )
            assert started.status_code == 200, started.get_json()
            job = _wait(
                client,
                "/calibration/stepped/detect_sequence/status/"
                + started.get_json()["job_id"],
            )
            assert job["status"] == "completed", job
            payload = job["datum_detection"][str(s.camera)]
            out.append(_payload_view(f, payload, payload["image_size"][::-1]))
    assert depths and not any(depths), f"{s.name}: a route read a normalised frame"
    return out


@pytest.fixture(scope="module")
def route_views(real_calibration_data, tmp_path_factory):
    """``get(acceptance set)``: its views as the routes answered them, detected once."""
    cache: Dict[str, List[RouteView]] = {}

    def get(s: AcceptanceSet) -> List[RouteView]:
        if s.name not in cache:
            source = tmp_path_factory.mktemp(s.name)
            cs.save_settings(source, _settings(s))
            run = _stepped_through_routes if s.stepped else _flat_through_routes
            cache[s.name] = run(real_calibration_data, s, source)
        return cache[s.name]

    return get


def _clicked_world_xy(view: RouteView, board: dict) -> np.ndarray:
    """World X, Y mm of every dot of a view labelled from its stored click record: its
    board-frame point less the clicked origin's, plus the record's ``origin_mm``."""
    o = view.record["origin"]
    origin = board_frame_points(
        board, "front", [o["index"]], [o["lattice"]], [o["level"]]
    )
    pts = board_frame_points(
        board,
        "front",
        view.grid_indices.tolist(),
        view.lattice.tolist(),
        view.level.tolist(),
    )
    return pts[:, :2] - origin[0, :2] + np.asarray(view.record["origin_mm"])


@pytest.mark.parametrize("s", ACCEPTANCE_SETS, ids=[s.name for s in ACCEPTANCE_SETS])
def test_labels_through_the_routes_are_identical_to_davis(
    route_views, real_calibration_data, s
):
    """Every view is labelled, and its labels are identical to DaVis's (no label
    conflict, no far match, every lattice voted). A view labelled from its stored clicks
    also puts every dot DaVis marks at DaVis's world X, Y."""
    folder = _camera_folder(real_calibration_data, s)
    board = boards.load_preset(s.preset)
    for view in route_views(s):
        assert view.status == "ok", (s.name, view.frame, view.status, view.reason)
        cmp = compare_with_davis(
            view, davis_marks(folder / MARK_TABLE, s.camera, view.frame)
        )
        summary = cmp.summary()
        clicked = view.record is not None
        print(
            f"\n[{s.name} view {view.frame}{' clicked' if clicked else ''}] {summary}"
        )
        assert cmp.labels_identical, summary
        if clicked:
            world = davis_world(folder / MARK_TABLE, s.camera, view.frame)
            dist, idx = cKDTree(view.image_points).query(world[:, :2])
            near = dist <= DAVIS_MATCH_PITCH * spacing_px(view.image_points)
            assert near.sum() > 0
            np.testing.assert_allclose(
                _clicked_world_xy(view, board)[idx[near]],
                world[near, 2:4],
                rtol=0,
                atol=WORLD_TOL_MM,
            )


def test_every_view_that_needs_clicks_was_labelled_from_its_stored_record(route_views):
    """The seven ``bailey_calibration`` views whose fiducial rings are not in view are the ones clicked,
    and each came back labelled."""
    clicked = {
        (s.name, v.frame)
        for s in ACCEPTANCE_SETS
        if not s.stepped
        for v in route_views(s)
        if v.record is not None
    }
    assert clicked == {
        *[("bailey_c1", f) for f in (3, 4, 5, 6)],
        *[("bailey_c2", f) for f in (1, 2, 4)],
    }


def test_the_frozen_baseline_holds_every_acceptance_set_and_the_merle_sets_beside_them():
    """The frozen production baseline scores every acceptance set; its ``merle`` entries
    are the only others, and the hold-out check skips them by name."""
    accepted = {s.name for s in ACCEPTANCE_SETS}
    assert set(BASELINE["sets"]) == accepted | BASELINE_SETS_NOT_ACCEPTED
    assert {v["set"] for v in BASELINE["views"].values()} == (
        accepted | BASELINE_SETS_NOT_ACCEPTED
    )


@pytest.mark.parametrize("model", HS.MODELS)
@pytest.mark.parametrize("s", ACCEPTANCE_SETS, ids=[s.name for s in ACCEPTANCE_SETS])
def test_holdout_error_through_the_routes_is_no_worse_than_production(
    route_views, s, model
):
    """Per set, the median over its views of the random-fold hold-out RMS is at most
    production's plus HOLDOUT_TOL_PX, with the planar model and with the cubic term.
    Both medians are over the views both detectors scored: a view production refused
    has no hold-out to compare, and one whose lattices production returned too few dots
    on has no cubic score. Every view production scored is scored here too."""
    ours, base, views = [], [], []
    for view in route_views(s):
        frozen = BASELINE["views"][f"{s.name}_v{view.frame}"]
        if frozen["holdout"] is None:
            assert frozen["status"] == "refused", (s.name, view.frame, frozen)
            continue
        frozen_rms = frozen["holdout"][HOLDOUT_FOLDS][model]
        if frozen_rms is None:
            continue
        scored = HS.holdout_errors(
            view.image_points, view.grid_indices, view.lattice, view.image_shape
        )[HOLDOUT_FOLDS][model]
        assert scored is not None, (s.name, view.frame, model)
        ours.append(scored["rms_px"])
        base.append(frozen_rms["rms_px"])
        views.append(view.frame)
    assert views, f"{s.name}: no view scored by both detectors"
    ours_med, base_med = float(np.median(ours)), float(np.median(base))
    print(
        f"\n[{s.name} {model}] views {views}: median {HOLDOUT_FOLDS}-fold RMS "
        f"{ours_med:.4f} px, production {base_med:.4f} px"
    )
    assert ours_med <= base_med + HOLDOUT_TOL_PX, (s.name, model, ours, base)
