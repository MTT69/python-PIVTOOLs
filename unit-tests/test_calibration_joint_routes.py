"""The multi-camera routes: the live labelling, the saved inputs and the solve, as the GUI drives them.

Drives the REAL Flask handlers, the REAL inputs sidecar and the REAL joint solve on a synthetic rig
(``fixtures.joint_views``: exact projections of the QR7 preset). Only the image reader and the detector are stood
in: each "image" the reader hands over is a blank frame carrying its truth, the detector answers the rig's planned
detection of it, and detection from clicks is the truth stand-in ``joint_views.detect_clicked``.

The rig: two cameras at four board positions. Every image is labelled by the board's fiducials, but camera 2 at
position 2 needs clicks. The settings' Datum view is position 2, so camera 1's datum image is (1, 2).
"""

from __future__ import annotations

import dataclasses
from typing import Dict, Tuple

import numpy as np
import pytest
from fixtures import joint_views as J
from fixtures import joint_views_stepped as S
from fixtures.backend_app import backend_client
from fixtures.calibration_boards import charuco_board, stepped_board

import pivtools_gui.calibration.app.views as V
from pivtools_core import calibration_settings as cs
from pivtools_core.image_handling.calibration_loader import FrameCount
from pivtools_gui.calibration import boards
from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration import global_grid as GG
from pivtools_gui.calibration import inputs_store as INP
from pivtools_gui.calibration import record as rec
from pivtools_gui.calibration.board_setup import board_params
from pivtools_gui.calibration.detection.dot_board import board_frame_points
from pivtools_gui.calibration.detection.dots import Fiducial
from pivtools_gui.calibration.joint_driver import (
    DATUM_CLICKS_ON_ANOTHER_CAMERA,
    DATUM_CLICKS_ON_ANOTHER_IMAGE,
)

PRESET = "lavision-qr7-560-21.2"
FMT = "cal_%03d.tif"
CAMERAS = (1, 2)
N_FRAMES = 4
DATUM_FRAME = 2
# The dots the datum clicks and each pairing click, in every image that shows them.
DATUM_DOTS = ((8, 11), (10, 11), (8, 9))
PAIR_DOTS = ((10, 11), (12, 11), (10, 8))
# A rig solved on exact projections reprojects to well under this (px).
EXACT_RMS_PX = 0.05


class _Shot(np.ndarray):
    """A blank calibration image that carries the truth it stands for."""

    truth: J.Image


def _shot(image: J.Image) -> _Shot:
    shot = np.zeros(J.IMAGE_SIZE[::-1], dtype=np.uint16).view(_Shot)
    shot.truth = image
    return shot


class _FakeConfig:
    camera_count = len(CAMERAS)
    camera_numbers = list(CAMERAS)

    def __init__(self, base):
        self._base = base
        self.calibration = {"active": "planar"}

    def get_calibration_source(self, idx):
        return self._base


class _Inline:
    """``threading.Thread`` stand-in: the job runs to its end inside the request."""

    def __init__(self, target, daemon=None):
        self._target = target

    def start(self):
        self._target()


class Rig:
    """The rig the routes see: its truth images and the detection planned for each."""

    def __init__(self):
        self.images = J.rig(N_FRAMES, CAMERAS)
        self.detections: Dict[Tuple[int, int], object] = {
            k: J.labelled(img) for k, img in self.images.items()
        }
        self.detections[(2, 2)] = J.needs_clicks()

    def detect(self, board, params, imgs, names, on_view=None):
        out = []
        for k, shot in enumerate(imgs):
            out.append(self.detections[(shot.truth.camera, shot.truth.frame)])
            if on_view is not None:
                on_view(k, k + 1, len(imgs))
        return out


def _settings(source, board=None, datum_frame=DATUM_FRAME, model_type="pinhole"):
    cs.save_settings(
        source,
        {
            "image": {"image_format": FMT, "image_type": "standard"},
            "board": board or boards.preset_board(PRESET),
            "rig": {"dt": 1e-3, "datum_frame": datum_frame},
            "methods": {"planar": {"model_type": model_type}},
        },
    )


@pytest.fixture
def rig():
    return Rig()


class SteppedRig(Rig):
    """The rig on a stepped board (``fixtures.joint_views_stepped``), every image labelled
    by its fiducials."""

    def __init__(self):
        self.images = S.rig(N_FRAMES, CAMERAS)[0]
        self.detections = {k: S.labelled(img) for k, img in self.images.items()}


@pytest.fixture
def client(tmp_path, monkeypatch, rig):
    return _serve(tmp_path, monkeypatch, rig, J.detect_clicked)


def _serve(tmp_path, monkeypatch, rig, detect_clicked, board=None):
    _settings(tmp_path, board=board)
    monkeypatch.setattr(V, "get_config", lambda: _FakeConfig(tmp_path))
    monkeypatch.setattr(
        V,
        "_load_one",
        lambda cam, frame, src, fmt=None, typ=None, normalize_uint8=True: _shot(
            rig.images[(cam, frame)]
        ),
    )
    monkeypatch.setattr(V, "detect_set", rig.detect)
    monkeypatch.setattr(
        V,
        "get_calibration_frame_count",
        lambda cam, cfg, src: FrameCount(N_FRAMES, "files"),
    )
    monkeypatch.setattr(
        CR,
        "detect_clicked",
        lambda shot, board, request: detect_clicked(shot.truth, board, request),
    )
    monkeypatch.setattr(V.threading, "Thread", _Inline)
    return backend_client(V.calibration_bp)


def _post(client, route, **body):
    reply = client.post(
        f"/calibration/joint/{route}",
        json={"method": "planar", "source_path_idx": 0, **body},
    )
    return reply.status_code, reply.get_json()


def _detect(client):
    status, body = _post(client, "resolve_grid", refresh=True)
    assert status == 200 and body["success"], body
    return body


def _resolve(client):
    status, body = _post(client, "resolve_grid")
    assert status == 200 and body["success"], body
    return body


def _model(client):
    reply = client.get(
        "/calibration/joint/model",
        query_string={"method": "planar", "source_path_idx": 0, "cameras": "1,2"},
    )
    assert reply.status_code == 200, reply.get_json()
    return reply.get_json()


def _by_image(body):
    return {(r["camera"], r["frame"]): r for r in body["images"]}


def _datum_request(rig, image=(1, DATUM_FRAME)):
    return {**J.request(rig.images[image], *DATUM_DOTS), "origin_mm": None}


def _pairing_side(rig, image, dots=PAIR_DOTS):
    return {
        "camera": image[0],
        "frame": image[1],
        "clicks": J.request(rig.images[image], *dots),
    }


def _job(job_id):
    job = V.job_manager.get_job(job_id)
    assert job["status"] == "completed", job
    return job


INPUT_KEYS = ("datum_clicks", "origin_mm", "pairings", "skipped", "placements")


def _index(ij):
    """The world index of drawing dot ``ij`` under the drawing's frame: its column and row
    from the drawing's origin dot along +X (the drawing's i) and +Y (the drawing's -j)."""
    return [int(ij[0]), -int(ij[1])]


def _placement_request(rig, image, dots=PAIR_DOTS, index=None):
    """The placement/save body fields of ``image`` clicked on ``dots`` at their true index,
    or at ``index``."""
    return {
        "camera": image[0],
        "frame": image[1],
        "clicks": J.request(rig.images[image], *dots),
        "index": _index(dots[0]) if index is None else index,
    }


# ---------------------------------------------------------------------------
# The whole labelling, end to end
# ---------------------------------------------------------------------------


def test_the_rig_is_labelled_paired_skipped_and_solved_through_the_routes(client, rig):
    # Zero clicks: every image the fiducials label is placed; the one that needs clicks waits for its pairing.
    body = _detect(client)
    assert sorted(body) == sorted(
        ["success", "images", "errors", "clicks_ignored", "persist_skipped"]
    )
    assert body["errors"] == [] and body["clicks_ignored"] is None
    images = _by_image(body)
    assert sorted(images) == [(c, f) for c in CAMERAS for f in range(1, N_FRAMES + 1)]
    for key, row in images.items():
        assert sorted(row) == sorted(
            [
                "camera",
                "frame",
                "status",
                "labelled_by",
                "partner",
                "moved_board",
                "n",
                "points",
                "global_index",
                "levels",
                "lattices",
                "fiducials",
                "anchored_by",
                "reason",
                "needs_tie",
                "candidates",
            ]
        )
        # A flat board's dots are on one level: no level or lattice per dot.
        assert (row["levels"], row["lattices"]) == (None, None)
        if key != (2, 2):
            assert row["labelled_by"] == GG.LABELLED_BY_FIDUCIALS
            assert len(row["global_index"]) == len(row["points"]) == row["n"]
            assert (row["needs_tie"], row["candidates"]) == (False, [])
    assert images[(2, 2)]["labelled_by"] == GG.LABELLED_BY_NONE
    assert images[(2, 2)]["global_index"] is None
    # It may be tied to any labelled image, any camera, any position.
    assert images[(2, 2)]["needs_tie"] is True
    assert images[(2, 2)]["candidates"] == sorted(
        [list(k) for k in images if k != (2, 2)]
    )

    # The datum's clicks are read on camera 1's image at the Datum view and stored with that frame.
    status, saved = _post(
        client, "datum/save", clicks=_datum_request(rig), origin_mm=None
    )
    assert (status, saved) == (200, {"success": True})
    model = _model(client)
    assert model["datum_clicks"]["frame"] == DATUM_FRAME
    assert model["exists"] is False

    # The pairing ties camera 2 at position 2 to camera 1 there: it is labelled with camera 1's labels.
    status, saved = _post(
        client,
        "pairing/save",
        a=_pairing_side(rig, (1, 2)),
        b=_pairing_side(rig, (2, 2)),
    )
    assert (status, saved) == (200, {"success": True})
    tied = _by_image(_resolve(client))[(2, 2)]
    assert (tied["needs_tie"], tied["candidates"]) == (False, [])
    assert (tied["labelled_by"], tied["partner"], tied["moved_board"]) == (
        GG.LABELLED_BY_PAIRING,
        [1, 2],
        False,
    )
    origin = rig.images[(2, 2)].px_of(DATUM_DOTS[0])
    k = tied["points"].index(origin)
    assert tied["global_index"][k] == [0, 0]

    # A skip leaves the image out.
    status, saved = _post(client, "skip", camera=2, frame=3, skipped=True)
    assert (status, saved) == (200, {"success": True})
    skipped = _by_image(_resolve(client))
    assert skipped[(2, 3)]["labelled_by"] == GG.LABELLED_BY_SKIPPED
    assert (skipped[(2, 3)]["needs_tie"], skipped[(2, 3)]["candidates"]) == (False, [])

    # The solve reads everything from the settings and the saved inputs.
    status, started = _post(client, "generate")
    assert status == 200 and started["success"], started
    job = _job(started["job_id"])
    rows = {(r["camera"], r["frame"]): r for r in job["images"]}
    assert rows[(2, 3)]["labelled_by"] == GG.LABELLED_BY_SKIPPED
    assert rows[(2, 2)]["labelled_by"] == GG.LABELLED_BY_PAIRING
    placed = [r for k, r in rows.items() if k != (2, 3)]
    assert all(r["rms_px"] < EXACT_RMS_PX for r in placed), placed

    model = _model(client)
    assert model["exists"] is True
    assert model["images"] == job["images"]
    assert model["k2_fixed_cameras"] == []
    assert model["skipped"] == [[2, 3]]
    assert [(p["a"]["camera"], p["a"]["frame"]) for p in model["pairings"]] == [(1, 2)]
    assert model["datum_clicks"]["frame"] == DATUM_FRAME


def test_an_image_detected_from_its_clicks_is_not_detected_again_until_they_or_the_images_change(
    client, rig, monkeypatch
):
    """Camera 2 at position 2 needs clicks. Saving its pairing detects it from them; every resolve after that serves
    that detection, until its clicks change or a Detect reads the images again."""
    detected = []
    stand_in = CR.detect_clicked

    def counting(shot, board, request):
        detected.append((shot.truth.camera, shot.truth.frame))
        return stand_in(shot, board, request)

    monkeypatch.setattr(CR, "detect_clicked", counting)
    _detect(client)
    _post(
        client,
        "pairing/save",
        a=_pairing_side(rig, (1, 2)),
        b=_pairing_side(rig, (2, 2)),
    )
    saved = len(detected)
    assert saved > 0 and set(detected) == {(2, 2)}

    _resolve(client)
    _resolve(client)
    assert len(detected) == saved

    other = ((10, 10), (12, 10), (10, 7))
    _post(
        client,
        "pairing/save",
        a=_pairing_side(rig, (1, 2), other),
        b=_pairing_side(rig, (2, 2), other),
    )
    resaved = len(detected)
    assert resaved > saved
    assert _by_image(_resolve(client))[(2, 2)]["labelled_by"] == GG.LABELLED_BY_PAIRING
    assert len(detected) == resaved

    _detect(client)
    assert len(detected) == resaved + 1 and set(detected) == {(2, 2)}


def test_datum_clicks_on_another_image_are_named_and_not_applied(client, rig, tmp_path):
    _detect(client)
    _post(client, "datum/save", clicks=_datum_request(rig), origin_mm=None)
    _settings(tmp_path, datum_frame=1)
    sentence = DATUM_CLICKS_ON_ANOTHER_IMAGE.format(clicked=DATUM_FRAME, now=1)

    body = _resolve(client)
    assert body["errors"][0] == sentence
    datum = _by_image(body)[(1, 1)]
    assert datum["labelled_by"] == GG.LABELLED_BY_FIDUCIALS

    status, refused = _post(client, "generate")
    assert (status, refused) == (200, {"success": False, "error": sentence})

    # Clearing them is accepted whatever the Datum view is now.
    status, cleared = _post(client, "datum/save", clicks=None, origin_mm=None)
    assert (status, cleared) == (200, {"success": True})
    assert _resolve(client)["errors"] == []
    assert _model(client)["datum_clicks"] is None


def test_each_image_carries_the_fiducials_that_labelled_it_and_what_did(client, rig):
    """The overlay draws each image's fiducials where they were found, through the
    detection and the sidecar it is saved to and read back from; the image that needs
    clicks has none, and nothing labelled it."""
    for key, det in rig.detections.items():
        if det.success:
            x, y = (float(v) for v in det.image_points[0])
            rig.detections[key] = dataclasses.replace(
                det, fiducials=(Fiducial("opencircle", x, y, 0),)
            )

    detected = _by_image(_detect(client))
    status, cached = _post(client, "resolve_grid", cached_only=True)
    assert status == 200 and cached["success"], cached
    restored = _by_image(cached)

    for images in (detected, restored):
        for key, row in images.items():
            det = rig.detections[key]
            assert row["anchored_by"] == det.anchored_by
            assert row["fiducials"] == [
                {"kind": f.kind, "x": f.x, "y": f.y, "level": f.level}
                for f in det.fiducials
            ]
        assert images[(2, 2)]["fiducials"] == []
        assert images[(2, 2)]["anchored_by"] is None
        assert images[(1, 1)]["anchored_by"] == J.FIDUCIALS
        assert len(images[(1, 1)]["fiducials"]) == 1


def test_datum_clicks_are_stored_with_their_camera_and_never_read_on_another(
    client, rig
):
    """The clicks are read on the rig's lowest camera; a run whose lowest camera is
    another names them and does not apply them."""
    _detect(client)
    _post(client, "datum/save", clicks=_datum_request(rig), origin_mm=None)
    stored = _model(client)["datum_clicks"]
    assert (stored["camera"], stored["frame"]) == (1, DATUM_FRAME)

    status, body = _post(client, "resolve_grid", cameras=[2], refresh=True)

    assert status == 200 and body["success"], body
    assert body["errors"][0] == DATUM_CLICKS_ON_ANOTHER_CAMERA.format(clicked=1, now=2)
    assert _by_image(body)[(2, DATUM_FRAME)]["labelled_by"] == GG.LABELLED_BY_NONE


def test_a_stepped_rig_is_labelled_and_solved_through_the_routes(tmp_path, monkeypatch):
    """The viewer meshes each image by (i, j) pairs with each dot's level and lattice beside
    them (the two lattices share (i, j)); the job runs on the stepped board's own record."""
    rig = SteppedRig()
    stepped = _serve(
        tmp_path, monkeypatch, rig, S.detect_clicked, boards.preset_board(S.PRESET)
    )

    body = _detect(stepped)

    assert body["errors"] == []
    for (camera, frame), row in _by_image(body).items():
        truth = rig.images[(camera, frame)]
        assert row["global_index"] == truth.ij.tolist()
        assert row["levels"] == truth.level.tolist()
        assert row["lattices"] == truth.lattice.tolist()

    status, started = _post(stepped, "generate")
    assert status == 200 and started["success"], started
    job = _job(started["job_id"])
    assert all(r["rms_px"] < EXACT_RMS_PX for r in job["images"]), job["images"]
    record = rec.load_joint(rec.joint_model_dir_for_source(tmp_path, "stepped"))
    assert record.board_type == "stepped"
    assert {len(k) for k in record.board} == {4}


@pytest.mark.parametrize(("fix_k2", "held"), [(True, [2]), (False, [])])
def test_the_routes_solve_holds_k2_as_the_stored_fit_setting_says(
    tmp_path, monkeypatch, fix_k2, held
):
    """Camera 2 is labelled on one image only (the others need clicks and are not tied):
    the job holds its k2 at 0 when the source's fit.fix_k2 is set, and fits it when not."""
    rig = SteppedRig()
    for frame in range(2, N_FRAMES + 1):
        rig.detections[(2, frame)] = S.needs_clicks()
    stepped = _serve(
        tmp_path, monkeypatch, rig, S.detect_clicked, boards.preset_board(S.PRESET)
    )
    cs.save_settings(tmp_path, {"fit": {"fix_k2": fix_k2}})
    _detect(stepped)

    status, started = _post(stepped, "generate")
    assert status == 200 and started["success"], started
    _job(started["job_id"])
    record = rec.load_joint(rec.joint_model_dir_for_source(tmp_path, "stepped"))
    assert record.k2_fixed_cameras == held
    assert (float(record.models[2].dist.reshape(-1)[1]) == 0.0) is fix_k2
    assert _model(stepped)["k2_fixed_cameras"] == held


# Custom stepped board clicks: the datum's on the near level (lattice A), camera 2's ties
# on the far level (lattice B); dots every image of the stepped rig shows.
NEAR_DOTS = (("A", (10, 10)), ("A", (11, 10)), ("A", (10, 9)))
FAR_DOTS = (("B", (9, 9)), ("B", (10, 9)), ("B", (9, 8)))
# Camera-to-camera distance of a rig solved on exact projections, against the truth (mm).
BASELINE_TOL_MM = 0.1
# Its released board's step against the drawing on exact projections (mm).
STEP_TOL_MM = 1e-3


def _custom_stepped_clicked(drawing):
    """Clicked detection on a custom stepped board: the stepped rig's clicked labels, each
    dot placed on the custom drawing (its origin index is (0, 0), so its positions are
    the preset's moved by a whole number of pitches)."""

    def detect(image, board, request):
        det = S.detect_clicked(image, board, request)
        return dataclasses.replace(
            det,
            board_local_points=board_frame_points(
                drawing, S.SIDE, det.grid_indices, det.lattice, det.level
            ),
        )

    return detect


def test_a_custom_stepped_board_is_labelled_by_clicks_and_ties_and_solved(
    tmp_path, monkeypatch
):
    rig = SteppedRig()
    rig.detections = {k: S.needs_clicks() for k in rig.images}
    board = stepped_board()
    drawing = board_params({"board": board}, "stepped").board
    stepped = _serve(
        tmp_path, monkeypatch, rig, _custom_stepped_clicked(drawing), board
    )
    _detect(stepped)
    datum = (1, DATUM_FRAME)

    status, saved = _post(
        stepped,
        "datum/save",
        clicks=S.request(rig.images[datum], *NEAR_DOTS),
        origin_mm=None,
    )
    assert (status, saved) == (200, {"success": True})
    ties = [
        ((1, f), datum, NEAR_DOTS) for f in range(1, N_FRAMES + 1) if f != DATUM_FRAME
    ]
    ties += [((2, f), (1, f), FAR_DOTS) for f in range(1, N_FRAMES + 1)]
    for image, partner, dots in ties:
        status, saved = _post(
            stepped,
            "pairing/save",
            a={
                "camera": partner[0],
                "frame": partner[1],
                "clicks": S.request(rig.images[partner], *dots),
            },
            b={
                "camera": image[0],
                "frame": image[1],
                "clicks": S.request(rig.images[image], *dots),
            },
        )
        assert (status, saved) == (200, {"success": True})

    body = _resolve(stepped)
    assert body["errors"] == []
    assert all(r["global_index"] is not None for r in body["images"])
    status, started = _post(stepped, "generate")
    assert status == 200 and started["success"], started
    job = _job(started["job_id"])

    assert all(r["rms_px"] < EXACT_RMS_PX for r in job["images"]), job["images"]
    record = rec.load_joint(rec.joint_model_dir_for_source(tmp_path, "stepped"))
    centre = {c: -m.R.T @ np.asarray(m.t).reshape(3) for c, m in record.models.items()}
    truth = S.rig(N_FRAMES, CAMERAS)[1]
    assert (
        abs(
            np.linalg.norm(centre[1] - centre[2])
            - np.linalg.norm(truth.centre(1) - truth.centre(2))
        )
        < BASELINE_TOL_MM
    )
    assert {len(k) for k in record.board} == {4}
    assert abs(S.refined_step_mm(record.board) - S.STEP_MM) < STEP_TOL_MM


# The sentence the GUI shows beside the model choice on a stepped rig, word for word.
STEPPED_RIG_PINHOLE_ONLY = (
    "A stepped board on two or more cameras is calibrated with the pinhole model only: "
    "the multi-camera polynomial maps one plane per camera, and a stepped board's dots "
    "lie on two levels."
)


def _stepped_polynomial(tmp_path, monkeypatch):
    """The stepped rig served with the settings' planar model left at the polynomial."""
    stepped = _serve(
        tmp_path,
        monkeypatch,
        SteppedRig(),
        S.detect_clicked,
        boards.preset_board(S.PRESET),
    )
    cs.save_settings(tmp_path, {"methods": {"planar": {"model_type": "polynomial"}}})
    return stepped


def test_a_stepped_rig_set_to_the_polynomial_answers_no_model_and_no_error(
    tmp_path, monkeypatch
):
    """Nothing is saved: the reply says no model, with the saved inputs, and no refusal
    (the polynomial a stepped board's single camera fits is not a multi-camera model)."""
    stepped = _stepped_polynomial(tmp_path, monkeypatch)

    body = _model(stepped)

    assert body == {
        "exists": False,
        "datum_clicks": None,
        "origin_mm": None,
        "pairings": [],
        "skipped": [],
        "placements": [],
        "inputs_error": None,
    }


def test_a_stepped_rig_set_to_the_polynomial_is_refused_by_the_rule_the_gui_shows(
    tmp_path, monkeypatch
):
    stepped = _stepped_polynomial(tmp_path, monkeypatch)
    _detect(stepped)

    status, started = _post(stepped, "generate")

    assert status == 200
    assert started == {"success": False, "error": STEPPED_RIG_PINHOLE_ONLY}


# ---------------------------------------------------------------------------
# resolve_grid
# ---------------------------------------------------------------------------


def test_resolve_grid_cached_only_answers_no_cached_detections(client):
    status, body = _post(client, "resolve_grid", cached_only=True)
    assert (status, body) == (200, {"success": False, "reason": "no_cached_detections"})


@pytest.mark.parametrize(
    "field", ["datum_camera", "datum_view", "datum_frame", "global_grid"]
)
def test_resolve_grid_refuses_the_datum_and_links_by_name(client, field):
    status, body = _post(client, "resolve_grid", **{field: 1})
    assert status == 400
    assert field in body["error"]


# ---------------------------------------------------------------------------
# datum/save
# ---------------------------------------------------------------------------


def test_resolve_grid_cached_only_names_detections_made_with_other_settings(client):
    _detect(client)

    status, body = _post(client, "resolve_grid", cached_only=True, n_views=3)

    assert (status, body) == (
        200,
        {
            "success": False,
            "reason": "stale_detections",
            "stale_reason": V.JOINT_DETECTIONS_STALE.format(
                what=f"{N_FRAMES} views, now 3"
            ),
        },
    )


def _now_three_views(monkeypatch):
    """The rig's images now count three views, so the saved detections of four are
    stale."""
    monkeypatch.setattr(
        V,
        "get_calibration_frame_count",
        lambda cam, cfg, src: FrameCount(3, "files"),
    )


@pytest.mark.parametrize(
    "route", ["datum/save", "skip", "pairing/save", "placement/save"]
)
def test_a_save_on_detections_made_with_other_settings_is_refused_by_name(
    client, rig, monkeypatch, route
):
    _detect(client)
    _now_three_views(monkeypatch)
    bodies = {
        "datum/save": {"clicks": _datum_request(rig), "origin_mm": None},
        "skip": {"camera": 2, "frame": 3, "skipped": True},
        "pairing/save": {
            "a": _pairing_side(rig, (1, 2)),
            "b": _pairing_side(rig, (2, 2)),
        },
        "placement/save": _placement_request(rig, (2, 2)),
    }

    status, reply = _post(client, route, **bodies[route])

    assert (status, reply) == (
        200,
        {
            "success": False,
            "error": V.JOINT_DETECTIONS_STALE.format(what=f"{N_FRAMES} views, now 3"),
        },
    )
    model = _model(client)
    assert (model["datum_clicks"], model["skipped"], model["pairings"]) == (
        None,
        [],
        [],
    )
    assert model["placements"] == []


@pytest.mark.parametrize("missing", ["clicks", "origin_mm"])
def test_a_datum_save_must_name_both_clicks_and_origin(client, missing):
    body = {"clicks": None, "origin_mm": None}
    del body[missing]
    status, reply = _post(client, "datum/save", **body)
    assert status == 400
    assert reply["error"] == V.JOINT_DATUM_SAVE_NAMES_BOTH


def test_datum_clicks_beside_a_typed_origin_are_refused(client, rig):
    _detect(client)
    status, reply = _post(
        client, "datum/save", clicks=_datum_request(rig), origin_mm=[5.0, 5.0]
    )
    assert (status, reply) == (
        200,
        {"success": False, "error": CR.TYPED_ORIGIN_BESIDE_CLICKS},
    )


def test_datum_clicks_before_a_detection_are_refused(client, rig):
    status, reply = _post(
        client, "datum/save", clicks=_datum_request(rig), origin_mm=None
    )
    assert (status, reply) == (200, {"success": False, "error": V.JOINT_NOT_DETECTED})


def test_a_typed_origin_is_saved_and_answered(client):
    _detect(client)
    status, reply = _post(client, "datum/save", clicks=None, origin_mm=[12.5, -3.0])
    assert (status, reply) == (200, {"success": True})
    model = _model(client)
    assert (model["datum_clicks"], model["origin_mm"]) == (None, [12.5, -3.0])


def test_clearing_the_datum_replaces_an_inputs_file_made_by_an_older_pivtools(
    client, tmp_path
):
    _detect(client)
    model_dir = rec.joint_model_dir_for_source(tmp_path, "dotboard")
    _rewrite_version(model_dir, INP.SCHEMA_VERSION - 1)
    refused = _model(client)
    assert "older PIVTOOLs" in refused["inputs_error"]
    assert all(refused[k] in (None, []) for k in INPUT_KEYS)

    status, reply = _post(client, "datum/save", clicks=None, origin_mm=None)
    assert (status, reply) == (200, {"success": True})
    assert _model(client)["inputs_error"] is None


# ---------------------------------------------------------------------------
# skip
# ---------------------------------------------------------------------------


def test_the_datum_image_cannot_be_skipped(client):
    _detect(client)
    status, reply = _post(client, "skip", camera=1, frame=DATUM_FRAME, skipped=True)
    assert (status, reply) == (
        200,
        {
            "success": False,
            "error": GG.DATUM_SKIPPED.format(camera=1, frame=DATUM_FRAME),
        },
    )


def test_a_skip_must_say_skip_or_put_back(client):
    status, reply = _post(client, "skip", camera=2, frame=3)
    assert status == 400
    assert reply["error"] == V.SKIPPED_REQUIRED


def test_an_image_the_rig_does_not_have_is_refused(client):
    _detect(client)
    status, reply = _post(client, "skip", camera=2, frame=N_FRAMES + 1, skipped=True)
    assert status == 200 and not reply["success"]
    assert f"camera 2 image {N_FRAMES + 1}" in reply["error"]


def test_a_skip_leaves_out_that_image_alone_and_back_puts_it_back(client, rig):
    """At position 3 no image is labelled by itself. Skipping camera 1 there leaves camera 2 there to be tied, with
    every labelled image but the skipped one as its candidates."""
    rig.detections[(1, 3)] = J.needs_clicks()
    rig.detections[(2, 3)] = J.needs_clicks()
    _detect(client)

    _post(client, "skip", camera=1, frame=3, skipped=True)
    assert _model(client)["skipped"] == [[1, 3]]
    images = _by_image(_resolve(client))
    assert (images[(1, 3)]["needs_tie"], images[(1, 3)]["candidates"]) == (False, [])
    assert images[(2, 3)]["needs_tie"] is True
    labelled = [[c, f] for c in CAMERAS for f in (1, 4)] + [[1, 2]]
    assert images[(2, 3)]["candidates"] == sorted(labelled)

    _post(client, "skip", camera=1, frame=3, skipped=False)
    assert _model(client)["skipped"] == []
    assert _by_image(_resolve(client))[(1, 3)]["needs_tie"] is True


# ---------------------------------------------------------------------------
# pairing/save and pairing/remove
# ---------------------------------------------------------------------------


def test_a_pairing_of_an_image_with_itself_is_refused(client, rig):
    side = _pairing_side(rig, (2, 2))
    status, reply = _post(client, "pairing/save", a=side, b=side)
    assert (status, reply) == (
        200,
        {
            "success": False,
            "error": V.JOINT_PAIRS_ITSELF.format(image="camera 2 image 2"),
        },
    )


def test_a_pairing_of_three_dots_of_another_shape_is_refused_and_not_saved(client, rig):
    """The +X click one dot from the origin in one image and two in the other: not the same three dots."""
    _detect(client)
    other_shape = ((10, 11), (11, 11), (10, 8))
    status, reply = _post(
        client,
        "pairing/save",
        a=_pairing_side(rig, (1, 2)),
        b=_pairing_side(rig, (2, 2), other_shape),
    )
    assert status == 200 and not reply["success"]
    assert "camera 2 image 2" in reply["error"], reply["error"]
    assert _model(client)["pairings"] == []


def test_a_charuco_rig_is_not_paired(client, rig, tmp_path):
    _settings(tmp_path, board=charuco_board())
    status, reply = _post(
        client,
        "pairing/save",
        a=_pairing_side(rig, (1, 2)),
        b=_pairing_side(rig, (2, 2)),
    )
    assert (status, reply) == (200, {"success": False, "error": CR.CHARUCO_NOT_PAIRED})


def test_a_pairing_saved_again_replaces_the_saved_one(client, rig):
    _detect(client)
    for _ in range(2):
        _post(
            client,
            "pairing/save",
            a=_pairing_side(rig, (2, 2)),
            b=_pairing_side(rig, (1, 2)),
        )
    assert len(_model(client)["pairings"]) == 1


def test_removing_a_pairing_removes_every_pairing_that_tied_through_it(client, rig):
    """Camera 2 at position 3 is tied to camera 2 at position 2, which only the first pairing ties."""
    rig.detections[(2, 3)] = J.needs_clicks()
    _detect(client)
    first = (_pairing_side(rig, (1, 2)), _pairing_side(rig, (2, 2)))
    second = (_pairing_side(rig, (2, 2)), _pairing_side(rig, (2, 3)))
    for a, b in (first, second):
        status, reply = _post(client, "pairing/save", a=a, b=b)
        assert (status, reply) == (200, {"success": True})
    assert len(_model(client)["pairings"]) == 2

    status, reply = _post(client, "pairing/remove", a=[2, 2], b=[1, 2])
    assert (status, reply) == (200, {"success": True})
    assert _model(client)["pairings"] == []


def test_removing_a_pairing_that_is_not_saved_is_refused(client):
    _detect(client)
    status, reply = _post(client, "pairing/remove", a=[1, 2], b=[2, 2])
    assert (status, reply) == (
        200,
        {
            "success": False,
            "error": V.JOINT_NO_SUCH_PAIRING.format(
                first="camera 1 image 2", second="camera 2 image 2"
            ),
        },
    )


@pytest.mark.parametrize("value", [[1], [0, 2], [1, 2.5], "1,2", None])
def test_a_pairing_removal_names_a_malformed_image(client, value):
    status, reply = _post(client, "pairing/remove", a=value, b=[2, 2])
    assert status == 400
    assert reply["error"] == V.IMAGE_REFUSED.format(field="a", value=value)


# ---------------------------------------------------------------------------
# Placements
# ---------------------------------------------------------------------------


def test_a_placed_image_is_labelled_by_its_index_saved_answered_and_removed(
    client, rig
):
    """Camera 2 at position 2 is placed by the clicked origin dot's index under the
    drawing's frame: its clicked dots carry their world index, it needs no tie, the rig
    solves to the exact floor, and a removal puts it back to needing a tie."""
    _detect(client)
    body = _placement_request(rig, (2, 2))
    status, saved = _post(client, "placement/save", **body)
    assert (status, saved) == (200, {"success": True})

    (stored,) = _model(client)["placements"]
    assert (stored["camera"], stored["frame"], stored["index"]) == (
        2,
        2,
        _index(PAIR_DOTS[0]),
    )
    assert [stored["clicks"][r]["px"] for r in CR.CLICK_ROLES] == [
        body["clicks"][r]["px"] for r in CR.CLICK_ROLES
    ]
    assert stored["clicks"]["origin_mm"] is None

    placed = _by_image(_resolve(client))[(2, 2)]
    assert (placed["labelled_by"], placed["partner"], placed["reason"]) == (
        GG.LABELLED_BY_PLACED,
        None,
        None,
    )
    assert (placed["needs_tie"], placed["candidates"]) == (False, [])
    for dot in PAIR_DOTS:
        k = placed["points"].index(rig.images[(2, 2)].px_of(dot))
        assert placed["global_index"][k] == _index(dot), dot

    status, started = _post(client, "generate")
    assert status == 200 and started["success"], started
    rows = {(r["camera"], r["frame"]): r for r in _job(started["job_id"])["images"]}
    assert rows[(2, 2)]["labelled_by"] == GG.LABELLED_BY_PLACED
    assert all(r["rms_px"] < EXACT_RMS_PX for r in rows.values()), rows

    status, removed = _post(client, "placement/remove", camera=2, frame=2)
    assert (status, removed) == (200, {"success": True})
    assert _model(client)["placements"] == []
    assert _by_image(_resolve(client))[(2, 2)]["needs_tie"] is True


def test_a_placed_image_is_a_tie_candidate_and_its_removal_takes_the_ties_through_it(
    client, rig
):
    """Camera 2 at position 3 needs clicks too and is tied to the placed image; removing
    the placement removes that pairing, which tied only through it."""
    rig.detections[(2, 3)] = J.needs_clicks()
    _detect(client)
    status, saved = _post(client, "placement/save", **_placement_request(rig, (2, 2)))
    assert (status, saved) == (200, {"success": True})
    assert [2, 2] in _by_image(_resolve(client))[(2, 3)]["candidates"]

    status, saved = _post(
        client,
        "pairing/save",
        a=_pairing_side(rig, (2, 2)),
        b=_pairing_side(rig, (2, 3)),
    )
    assert (status, saved) == (200, {"success": True})
    tied = _by_image(_resolve(client))[(2, 3)]
    assert (tied["labelled_by"], tied["partner"]) == (GG.LABELLED_BY_PAIRING, [2, 2])

    status, removed = _post(client, "placement/remove", camera=2, frame=2)
    assert (status, removed) == (200, {"success": True})
    model = _model(client)
    assert (model["placements"], model["pairings"]) == ([], [])


def _store(tmp_path, **fields):
    """Write joint inputs straight into the sidecar, as a save made when they still held
    would have left them."""
    INP.update_inputs(
        rec.joint_model_dir_for_source(tmp_path, "dotboard"),
        lambda prev: {"path_type": "joint", "board_type": "dotboard", **fields},
    )


def test_a_refused_pairing_saved_again_unchanged_is_refused(client, rig, tmp_path):
    """The saved pairing already holds the refusal: saving the same pairing again must
    still be judged on its own, not against itself."""
    rig.detections[(1, 2)] = J.needs_clicks()
    _settings(tmp_path, datum_frame=1)
    _detect(client)
    a = CR.clicked_record(
        J.request(rig.images[(1, 2)], *PAIR_DOTS),
        J.clicked(rig.images[(1, 2)], *PAIR_DOTS)[0],
    )
    b = CR.clicked_record(
        J.request(rig.images[(2, 2)], *PAIR_DOTS),
        J.clicked(rig.images[(2, 2)], *PAIR_DOTS)[0],
    )
    _store(tmp_path, pairings=[J.pairing((1, 2), a, (2, 2), b)])

    status, reply = _post(
        client,
        "pairing/save",
        a=_pairing_side(rig, (1, 2)),
        b=_pairing_side(rig, (2, 2)),
    )

    assert (status, reply) == (
        200,
        {
            "success": False,
            "error": GG.NEITHER_LABELLED.format(
                first="camera 1 image 2", second="camera 2 image 2"
            ),
        },
    )


def test_a_refused_placement_saved_again_unchanged_is_refused(client, rig, tmp_path):
    _detect(client)
    clicks = J.labelled_record(rig.detections[(1, 3)], rig.images[(1, 3)], *PAIR_DOTS)
    _store(tmp_path, placements=[J.placement((1, 3), clicks, _index(PAIR_DOTS[0]))])

    status, reply = _post(client, "placement/save", **_placement_request(rig, (1, 3)))

    assert (status, reply) == (
        200,
        {
            "success": False,
            "error": GG.PLACED_LABELLED.format(image="camera 1 image 3"),
        },
    )


def test_a_placement_saved_again_replaces_the_saved_one(client, rig):
    _detect(client)
    for index in ([1, 1], _index(PAIR_DOTS[0])):
        _post(client, "placement/save", **_placement_request(rig, (2, 2), index=index))
    assert [p["index"] for p in _model(client)["placements"]] == [_index(PAIR_DOTS[0])]


def test_an_image_the_fiducials_label_is_not_placed(client, rig):
    _detect(client)
    status, reply = _post(client, "placement/save", **_placement_request(rig, (1, 3)))
    assert (status, reply) == (
        200,
        {
            "success": False,
            "error": GG.PLACED_LABELLED.format(image="camera 1 image 3"),
        },
    )
    assert _model(client)["placements"] == []


def test_an_image_tied_by_a_pairing_to_a_labelled_image_is_not_placed(client, rig):
    _detect(client)
    _post(
        client,
        "pairing/save",
        a=_pairing_side(rig, (1, 2)),
        b=_pairing_side(rig, (2, 2)),
    )
    status, reply = _post(client, "placement/save", **_placement_request(rig, (2, 2)))
    assert (status, reply) == (
        200,
        {
            "success": False,
            "error": GG.PLACED_AND_TIED.format(
                image="camera 2 image 2", partner="camera 1 image 2"
            ),
        },
    )
    assert _model(client)["placements"] == []


def test_a_charuco_rig_is_not_placed(client, rig, tmp_path):
    _settings(tmp_path, board=charuco_board())
    status, reply = _post(client, "placement/save", **_placement_request(rig, (2, 2)))
    assert (status, reply) == (200, {"success": False, "error": CR.CHARUCO_NOT_PLACED})


def test_a_placement_of_an_image_the_rig_does_not_have_is_refused(client, rig):
    _detect(client)
    body = {**_placement_request(rig, (2, 2)), "frame": N_FRAMES + 1}
    status, reply = _post(client, "placement/save", **body)
    assert (status, reply) == (
        200,
        {
            "success": False,
            "error": GG.NO_SUCH_IMAGE.format(
                what="the placement", image=f"camera 2 image {N_FRAMES + 1}"
            ),
        },
    )


@pytest.mark.parametrize("value", [[1.5, 0], [True, 0], [1], "1,2", None])
def test_a_placement_index_that_is_not_two_whole_numbers_is_refused(client, rig, value):
    body = {**_placement_request(rig, (2, 2)), "index": value}
    status, reply = _post(client, "placement/save", **body)
    assert status == 400
    assert reply["error"] == CR.PLACEMENT_INDEX_REFUSED.format(value=value)


def test_a_placement_that_types_a_world_origin_is_refused(client, rig):
    body = _placement_request(rig, (2, 2))
    body["clicks"] = {**body["clicks"], "origin_mm": [1.0, 2.0]}
    status, reply = _post(client, "placement/save", **body)
    assert status == 400
    assert reply["error"] == V.PLACEMENT_NAMES_NO_ORIGIN


def test_removing_a_placement_that_is_not_saved_is_refused(client):
    _detect(client)
    status, reply = _post(client, "placement/remove", camera=2, frame=2)
    assert (status, reply) == (
        200,
        {
            "success": False,
            "error": V.JOINT_NO_SUCH_PLACEMENT.format(image="camera 2 image 2"),
        },
    )


# ---------------------------------------------------------------------------
# generate and model
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", V.JOINT_GENERATE_FIELDS_NOT_READ)
def test_generate_refuses_what_the_settings_say_by_name(client, field):
    status, reply = _post(client, "generate", **{field: 1})
    assert status == 400
    assert field in reply["error"]


def test_a_labelling_the_saved_inputs_refuse_fails_the_job_by_name(
    client, rig, tmp_path
):
    """A pairing whose images are both unlabelled ties nothing: the job fails, solving nothing."""
    rig.detections[(1, 2)] = J.needs_clicks()
    _settings(tmp_path, datum_frame=1)
    _detect(client)
    model_dir = rec.joint_model_dir_for_source(tmp_path, "dotboard")
    a = CR.clicked_record(
        J.request(rig.images[(1, 2)], *PAIR_DOTS),
        J.clicked(rig.images[(1, 2)], *PAIR_DOTS)[0],
    )
    b = CR.clicked_record(
        J.request(rig.images[(2, 2)], *PAIR_DOTS),
        J.clicked(rig.images[(2, 2)], *PAIR_DOTS)[0],
    )
    INP.update_inputs(
        model_dir,
        lambda prev: {
            "path_type": "joint",
            "board_type": "dotboard",
            "pairings": [J.pairing((1, 2), a, (2, 2), b)],
        },
    )

    status, started = _post(client, "generate")
    assert status == 200 and started["success"], started
    job = V.job_manager.get_job(started["job_id"])
    assert job["status"] == "failed"
    assert "the multi-camera labels are refused" in job["error"]
    assert _model(client)["exists"] is False


def test_a_polynomial_model_answers_every_cameras_rows(client, rig, tmp_path):
    """The polynomial fits each camera on its datum image: the model's rows are each camera's record's in turn."""
    _settings(tmp_path, model_type="polynomial")
    _detect(client)
    _post(
        client,
        "pairing/save",
        a=_pairing_side(rig, (1, 2)),
        b=_pairing_side(rig, (2, 2)),
    )

    status, started = _post(client, "generate")
    assert status == 200 and started["success"], started
    job = _job(started["job_id"])

    model = _model(client)
    assert model["exists"] is True and model["model_type"] == "polynomial"
    # A polynomial has no k2.
    assert "k2_fixed_cameras" not in model
    assert [(r["camera"], r["frame"]) for r in model["images"]] == [
        (c, f) for c in CAMERAS for f in range(1, N_FRAMES + 1)
    ]
    assert model["images"] == job["images"]
    on_datum = [r for r in model["images"] if r["frame"] == DATUM_FRAME]
    assert all(r["rms_mm"] is not None for r in on_datum)


def test_every_model_reply_carries_the_saved_inputs(client):
    model = _model(client)
    assert model["exists"] is False
    assert {k: model[k] for k in INPUT_KEYS} == {
        "datum_clicks": None,
        "origin_mm": None,
        "pairings": [],
        "skipped": [],
        "placements": [],
    }


def _rewrite_version(model_dir, version) -> None:
    """Rewrite a saved sidecar's ``schema_version``."""
    from scipy.io import loadmat, savemat

    path = INP.inputs_path(model_dir)
    mat = {k: v for k, v in loadmat(str(path)).items() if not k.startswith("__")}
    mat["schema_version"] = version
    savemat(str(path), mat, oned_as="row")
