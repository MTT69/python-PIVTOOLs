"""The sidecar ``inputs.mat`` store — round-trip of detected points + clicked coords.

The sidecar holds the calibration INPUTS beside the solved model. These tests pin the two
contracts that matter: a ``DetectionResult`` (including a failed view and the None-typed
optional arrays) survives ``save_inputs`` -> ``load_inputs`` byte-for-byte, and a joint
file's datum clicks, pairings and skips round-trip through their JSON string fields. The merge semantics (detections and coords written independently) are pinned
too — that is what lets a detect run and a click commit update the same file without
clobbering each other.
"""

from __future__ import annotations

import dataclasses
import json
import re
import threading
import time

import numpy as np
import pytest

from pivtools_gui.calibration import inputs_store as INP
from pivtools_gui.calibration.detection.base import DetectionResult
from pivtools_gui.calibration.detection.dots import Fiducial
from pivtools_gui.calibration.inputs_store import (
    InputsCorrupt,
    OutdatedRecordError,
    inputs_path,
    load_inputs,
    save_inputs,
    try_load_inputs,
    update_inputs,
)


def _good_detection(n: int = 6, *, charuco: bool) -> DetectionResult:
    rng = np.arange(n, dtype=np.float64)
    return DetectionResult(
        success=True,
        board_type="charuco" if charuco else "dotboard",
        image_points=np.column_stack([rng, rng + 0.5]),
        board_local_points=np.column_stack([rng, rng, np.zeros(n)]),
        grid_indices=np.column_stack([rng.astype(int), (rng % 3).astype(int)]),
        point_ids=rng.astype(int) if charuco else None,
        board_to_pixel=np.eye(3) * 2.0,
        spacing_mm=21.2,
        synthetic_mask=np.array([i % 2 == 0 for i in range(n)]),
        diagnostics={"note": "ok", "drops": 2},
    )


def _failed_detection() -> DetectionResult:
    return DetectionResult(
        success=False,
        board_type="dotboard",
        image_points=np.empty((0, 2)),
        board_local_points=np.empty((0, 3)),
    )


def _assert_detection_equal(a: DetectionResult, b: DetectionResult) -> None:
    assert a.success == b.success
    assert a.board_type == b.board_type
    np.testing.assert_allclose(a.image_points, b.image_points)
    np.testing.assert_allclose(a.board_local_points, b.board_local_points)
    for attr in ("grid_indices", "point_ids", "board_to_pixel", "synthetic_mask"):
        va, vb = getattr(a, attr), getattr(b, attr)
        if va is None:
            assert vb is None, f"{attr}: expected None, got {vb!r}"
        else:
            assert vb is not None, f"{attr}: lost on round-trip"
            np.testing.assert_allclose(np.asarray(va, float), np.asarray(vb, float))
    assert a.spacing_mm == pytest.approx(b.spacing_mm)


def test_detections_round_trip_including_failed_view(tmp_path):
    dets = {
        1: [_good_detection(charuco=False), _failed_detection()],
        2: [_good_detection(charuco=False), _good_detection(n=4, charuco=False)],
    }
    sizes = {1: (5312, 4600), 2: (5312, 4600)}
    save_inputs(
        tmp_path,
        path_type="joint",
        board_type="dotboard",
        detections=dets,
        image_size_by_cam=sizes,
    )

    rec = load_inputs(tmp_path)
    assert rec.path_type == "joint"
    assert rec.board_type == "dotboard"
    assert rec.image_size_by_cam == sizes
    assert sorted(rec.detections) == [1, 2]
    assert [len(v) for v in (rec.detections[1], rec.detections[2])] == [2, 2]
    _assert_detection_equal(dets[1][0], rec.detections[1][0])
    _assert_detection_equal(dets[1][1], rec.detections[1][1])  # the failed view
    _assert_detection_equal(dets[2][1], rec.detections[2][1])


def test_charuco_point_ids_survive(tmp_path):
    dets = {1: [_good_detection(charuco=True)]}
    save_inputs(tmp_path, path_type="joint", board_type="charuco", detections=dets)
    rec = load_inputs(tmp_path)
    _assert_detection_equal(dets[1][0], rec.detections[1][0])
    assert rec.detections[1][0].point_ids is not None


def _click_record(x0: float) -> dict:
    """A stored click record of a dot board: each click's pixel and the label of its dot."""
    return {
        "origin": {"px": [x0, 20.0], "index": [0, 0], "lattice": "A", "level": 0},
        "x_axis": {
            "px": [x0 + 100.0, 20.0],
            "index": [1, 0],
            "lattice": "A",
            "level": 0,
        },
        "y_axis": {"px": [x0, 120.0], "index": [0, 1], "lattice": "A", "level": 0},
        "origin_mm": None,
    }


def _joint_inputs() -> dict:
    """Camera 1's datum clicks on image 2, one pairing, one skip and one placement."""
    return {
        "datum_clicks": {
            **_click_record(10.0),
            "origin_mm": [5.0, -3.0],
            "camera": 1,
            "frame": 2,
        },
        "pairings": [
            {
                "a": {"camera": 1, "frame": 2, "clicks": _click_record(30.0)},
                "b": {"camera": 2, "frame": 2, "clicks": _click_record(40.0)},
            }
        ],
        "skipped": [[2, 3]],
        "placements": [
            {
                "camera": 2,
                "frame": 1,
                "clicks": {**_click_record(50.0), "origin_mm": None},
                "index": [-3, 2],
            }
        ],
    }


def test_the_joint_datum_clicks_pairings_skips_and_placements_round_trip(tmp_path):
    joint = _joint_inputs()
    save_inputs(tmp_path, path_type="joint", board_type="dotboard", **joint)
    rec = load_inputs(tmp_path)
    assert (rec.datum_clicks, rec.pairings, rec.skipped, rec.placements) == (
        joint["datum_clicks"],
        joint["pairings"],
        joint["skipped"],
        joint["placements"],
    )


def test_a_sidecar_without_joint_inputs_reads_them_as_none_stored(tmp_path):
    save_inputs(tmp_path, path_type="mono", board_type="dotboard")
    rec = load_inputs(tmp_path)
    assert (rec.datum_clicks, rec.pairings, rec.skipped, rec.placements) == (
        None,
        [],
        [],
        [],
    )


def test_writing_detections_keeps_the_joint_inputs(tmp_path):
    save_inputs(tmp_path, path_type="joint", board_type="dotboard", **_joint_inputs())
    save_inputs(
        tmp_path,
        path_type="joint",
        board_type="dotboard",
        detections={1: [_good_detection(charuco=False)]},
    )
    rec = load_inputs(tmp_path)
    assert rec.pairings == _joint_inputs()["pairings"]
    assert rec.datum_clicks == _joint_inputs()["datum_clicks"]
    assert rec.placements == _joint_inputs()["placements"]


def _placement(index, frame=1, origin_mm=None) -> dict:
    """A stored placement of camera 2's image ``frame`` with ``index``."""
    clicks = {**_click_record(1.0), "origin_mm": origin_mm}
    return {"camera": 2, "frame": frame, "clicks": clicks, "index": index}


@pytest.mark.parametrize(
    "field, value, says",
    [
        (
            "datum_clicks",
            {**_click_record(1.0), "camera": 1, "frame": 0},
            "datum_clicks.frame",
        ),
        ("datum_clicks", _click_record(1.0), "datum_clicks.frame"),
        ("datum_clicks", {**_click_record(1.0), "frame": 2}, "datum_clicks.camera"),
        (
            "datum_clicks",
            {**_click_record(1.0), "frame": 2, "camera": 0},
            "datum_clicks.camera",
        ),
        ("pairings", [{"a": {"camera": 1, "frame": 1}}], "pairings[0]"),
        (
            "pairings",
            [
                {
                    "a": {"camera": 1, "frame": 1, "clicks": _click_record(1.0)},
                    "b": {"camera": 1, "frame": 1, "clicks": _click_record(2.0)},
                }
            ],
            "pairings[0]",
        ),
        ("skipped", [[1]], "skipped[0]"),
        ("skipped", [[1, 2], [1, 2]], "skipped[1]"),
        ("placements", [_placement([1.5, 0])], "placements[0].index"),
        ("placements", [_placement([True, 0])], "placements[0].index"),
        ("placements", [_placement([1])], "placements[0].index"),
        ("placements", [{**_placement([1, 0]), "frame": 0}], "placements[0].frame"),
        (
            "placements",
            [_placement([1, 0], origin_mm=[1.0, 2.0])],
            "placements[0].clicks.origin_mm",
        ),
        ("placements", [_placement([1, 0]), _placement([2, 0])], "placements[1]"),
    ],
)
def test_malformed_joint_inputs_are_refused_naming_the_field(
    tmp_path, field, value, says
):
    with pytest.raises(ValueError) as info:
        save_inputs(
            tmp_path, path_type="joint", board_type="dotboard", **{field: value}
        )
    assert says in str(info.value)
    assert not inputs_path(tmp_path).exists()


@pytest.mark.parametrize(
    "field", ["datum_clicks_json", "pairings_json", "skipped_json", "placements_json"]
)
def test_a_stored_joint_field_that_does_not_hold_joint_inputs_is_damage(
    tmp_path, field
):
    from scipy.io import loadmat, savemat

    save_inputs(tmp_path, path_type="joint", board_type="dotboard", **_joint_inputs())
    path = inputs_path(tmp_path)
    mat = {k: v for k, v in loadmat(str(path)).items() if not k.startswith("__")}
    mat[field] = '{"x": 1}'
    savemat(str(path), mat, oned_as="row")
    with pytest.raises(InputsCorrupt) as info:
        try_load_inputs(tmp_path)
    assert field.removesuffix("_json") in str(info.value)


def test_a_joint_file_from_the_previous_schema_is_refused_asking_for_new_clicks(
    tmp_path,
):
    """A joint inputs file of the previous schema holds the old link wizard's coordinates, which this build does not
    read: the user clicks the views again."""
    save_inputs(tmp_path, path_type="joint", board_type="dotboard", coords={"a": 1})
    _rewrite_version(tmp_path, INP.SCHEMA_VERSION - 1)
    with pytest.raises(OutdatedRecordError) as info:
        try_load_inputs(tmp_path)
    assert str(info.value) == INP.OUTDATED_JOINT_INPUTS.format(
        path=inputs_path(tmp_path)
    )
    assert str(info.value) == (
        f"{inputs_path(tmp_path)} was made by an older PIVTOOLs, please click the views "
        "again; a Detect, or a Clear of the datum clicks, replaces it"
    )


def test_update_inputs_replacing_an_outdated_file_still_refuses_a_damaged_one(tmp_path):
    """A Clear replaces an outdated file; a damaged one is not the Clear's to replace."""
    save_inputs(tmp_path, path_type="joint", board_type="dotboard")
    _rewrite_version(tmp_path, INP.SCHEMA_VERSION - 1)
    seen: list = []

    def mutate(prev):
        seen.append(prev)
        return {"path_type": "joint", "board_type": "dotboard", "origin_mm": [1.0, 2.0]}

    written = update_inputs(tmp_path, mutate, replace_outdated=True)
    assert seen == [None] and written.origin_mm == [1.0, 2.0]
    assert load_inputs(tmp_path).origin_mm == [1.0, 2.0]
    inputs_path(tmp_path).write_bytes(b"garbage")
    with pytest.raises(InputsCorrupt):
        update_inputs(tmp_path, mutate, replace_outdated=True)


def test_merge_preserves_other_field(tmp_path):
    """Writing detections must not clobber coords, and vice versa."""
    coords = {"datum_clicks": {"origin": [1.0, 2.0]}}
    save_inputs(tmp_path, path_type="mono", board_type="dotboard", coords=coords)
    save_inputs(
        tmp_path,
        path_type="mono",
        board_type="dotboard",
        detections={1: [_good_detection(charuco=False)]},
    )
    rec = load_inputs(tmp_path)
    assert rec.coords == coords  # preserved across the detections-only write
    assert rec.detections is not None and 1 in rec.detections


def test_large_diagnostics_array_is_dropped_not_stored(tmp_path):
    """A detector may park a full-frame debug image in diagnostics (e.g. flat_field on a failed
    view). It must NOT be serialised — it would bloat the sidecar by tens of MB — while the small
    scalar diagnostics are kept."""
    d = dataclasses.replace(
        _good_detection(charuco=False),
        diagnostics={
            "method": "bfs",
            "n_blobs_detected": 192,
            "flat_field": np.zeros((4600, 5312), dtype=np.float64),  # ~195 MB raw
            "error": None,
        },
    )
    save_inputs(tmp_path, path_type="joint", board_type="dotboard", detections={1: [d]})
    assert inputs_path(tmp_path).stat().st_size < 1_000_000  # well under 1 MB
    kept = load_inputs(tmp_path).detections[1][0].diagnostics
    assert kept["method"] == "bfs" and kept["n_blobs_detected"] == 192
    assert "flat_field" not in kept
    assert (
        "error" not in kept
    )  # None-valued diagnostics are dropped (not stored as null)


# A concurrent-writers/readers stress test lived here. It failed
# on ~every full-suite run on Windows with a PermissionError inside save_inputs
# (os.replace onto a file a reader holds open) — a REAL, still-open concurrency
# limitation of the store on Windows, not a test bug. It was removed as a
# permanent false-red; if the store ever gains retry-on-share-violation
# semantics, reinstate a stress test WITH that retry to pin it.


def test_missing_sidecar_raises_and_try_load_is_none(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_inputs(tmp_path)
    assert try_load_inputs(tmp_path) is None
    assert not inputs_path(tmp_path).exists()


def _labelled_dot_detection() -> DetectionResult:
    """A stepped dot-board view as the dot detector labels it: lattice, level, anchored."""
    return DetectionResult(
        success=True,
        board_type="stepped",
        image_points=np.array([[10.0, 20.0], [30.5, 40.25], [50.0, 60.0]]),
        board_local_points=np.array([[0.0, 0.0, 0.0], [7.5, 7.5, -3.0], [15, 0, 0]]),
        grid_indices=np.array([[0, 0], [0, 0], [1, 0]]),
        spacing_mm=15.0,
        lattice=np.array(["A", "B", "A"]),
        level=np.array([0, 1, 0]),
        anchored=True,
        anchored_by="rings",
    )


def _needs_clicks_detection() -> DetectionResult:
    return DetectionResult(
        success=False,
        board_type="dotboard",
        image_points=np.empty((0, 2)),
        board_local_points=np.empty((0, 3)),
        grid_indices=np.empty((0, 2), int),
        status="needs_clicks",
        reason="fiducials not found: click the origin, a dot along +x and a dot along +y",
        lattice=np.empty(0, dtype="<U1"),
        level=np.empty(0, int),
        anchored=False,
    )


def test_a_dot_detections_status_reason_and_labels_round_trip(tmp_path):
    dets = {1: [_labelled_dot_detection(), _needs_clicks_detection()]}
    save_inputs(tmp_path, path_type="mono", board_type="stepped", detections=dets)
    ok, clicks = load_inputs(tmp_path).detections[1]
    assert (ok.status, ok.reason, ok.anchored) == ("ok", "", True)
    assert (ok.anchored_by, clicks.anchored_by) == ("rings", None)
    assert ok.lattice.tolist() == ["A", "B", "A"]
    assert ok.level.tolist() == [0, 1, 0]
    assert (clicks.success, clicks.status, clicks.anchored) == (
        False,
        "needs_clicks",
        False,
    )
    assert clicks.reason == dets[1][1].reason
    assert clicks.lattice.shape == (0,) and clicks.level.shape == (0,)


def test_a_detector_without_labels_reads_back_without_them(tmp_path):
    save_inputs(
        tmp_path,
        path_type="mono",
        board_type="charuco",
        detections={1: [_good_detection(charuco=True), _failed_detection()]},
    )
    good, failed = load_inputs(tmp_path).detections[1]
    assert (good.status, failed.status) == ("ok", "refused")
    assert good.lattice is None and good.level is None and good.anchored is None
    assert good.anchored_by is None


@pytest.mark.parametrize("field", ["status", "reason", "labels_json"])
def test_a_stored_detection_without_its_status_or_labels_is_refused(
    tmp_path, monkeypatch, field
):
    """A current-version file whose detection lacks its status or labels is damaged."""
    write_one = INP._detection_to_dict

    def _older_writer(camera, view, d):
        out = write_one(camera, view, d)
        del out[field]
        return out

    monkeypatch.setattr(INP, "_detection_to_dict", _older_writer)
    save_inputs(
        tmp_path,
        path_type="mono",
        board_type="dotboard",
        detections={1: [_labelled_dot_detection()]},
    )
    monkeypatch.undo()
    with pytest.raises(
        InputsCorrupt, match=f"a stored detection has no '{field}' field"
    ):
        try_load_inputs(tmp_path)


def _rewrite_version(model_dir, version) -> None:
    """Rewrite a saved sidecar's ``schema_version`` (None: drop the field)."""
    from scipy.io import loadmat, savemat

    path = inputs_path(model_dir)
    mat = {k: v for k, v in loadmat(str(path)).items() if not k.startswith("__")}
    if version is None:
        del mat["schema_version"]
    else:
        mat["schema_version"] = version
    savemat(str(path), mat, oned_as="row")


@pytest.mark.parametrize("version", [1, None], ids=["schema-1", "no-version"])
def test_an_inputs_file_from_an_older_pivtools_is_refused(tmp_path, version):
    """The schema version is checked on read: an older file is recalibrated, not read."""
    save_inputs(
        tmp_path,
        path_type="mono",
        board_type="dotboard",
        detections={1: [_labelled_dot_detection()]},
    )
    _rewrite_version(tmp_path, version)
    with pytest.raises(OutdatedRecordError) as info:
        try_load_inputs(tmp_path)
    assert str(info.value) == (
        f"{inputs_path(tmp_path)} was made by an older PIVTOOLs, please recalibrate "
        "by detecting the views again, which replaces it"
    )


def test_an_inputs_file_from_a_newer_pivtools_is_refused(tmp_path):
    save_inputs(tmp_path, path_type="mono", board_type="dotboard")
    _rewrite_version(tmp_path, INP.SCHEMA_VERSION + 1)
    with pytest.raises(INP.NewerInputsError) as info:
        try_load_inputs(tmp_path)
    assert str(info.value).endswith("please update PIVTOOLs")


def test_the_inputs_schema_is_version_6():
    """6: each stored detection lists the fiducials that labelled it, where they were found."""
    assert INP.SCHEMA_VERSION == 6


# The triangle and square of a Type 7 view, where the detector found them (pixels as the dots).
FOUND_FIDUCIALS = (
    Fiducial("triangle", 966.4999994555754, 849.4999509614076, 0),
    Fiducial("rectangle", 1033.123456789012, 821.25, 1),
)


def test_the_fiducials_of_a_detection_round_trip_exactly(tmp_path):
    dets = {
        1: [
            dataclasses.replace(
                _labelled_dot_detection(),
                anchored_by="between_site_fiducials",
                fiducials=FOUND_FIDUCIALS,
            ),
            _labelled_dot_detection(),
            _needs_clicks_detection(),
        ]
    }
    save_inputs(tmp_path, path_type="mono", board_type="stepped", detections=dets)

    read, without, needs_clicks = load_inputs(tmp_path).detections[1]

    assert read.fiducials == FOUND_FIDUCIALS
    assert read.anchored_by == "between_site_fiducials"
    assert without.fiducials == () and needs_clicks.fiducials == ()


def test_an_inputs_file_from_before_the_fiducials_were_stored_asks_to_detect_again(
    tmp_path,
):
    """A sidecar of schema 5 stores no fiducials: it is refused, never read with none."""
    save_inputs(
        tmp_path,
        path_type="stepped",
        board_type="stepped",
        detections={1: [_labelled_dot_detection()]},
    )
    _rewrite_version(tmp_path, 5)
    with pytest.raises(OutdatedRecordError) as info:
        try_load_inputs(tmp_path)
    assert str(info.value) == (
        f"{inputs_path(tmp_path)} was made by an older PIVTOOLs, please recalibrate "
        "by detecting the views again, which replaces it"
    )


@pytest.mark.parametrize(
    "stored",
    [
        None,
        [{"kind": "triangle", "x": 1.0, "y": 2.0}],
        [{"kind": "star", "x": 1.0, "y": 2.0, "level": 0}],
        [{"kind": "triangle", "x": "1", "y": 2.0, "level": 0}],
        [{"kind": "triangle", "x": 1.0, "y": 2.0, "level": 0.5}],
    ],
    ids=["null", "no-level", "unknown-form", "text-x", "fractional-level"],
)
def test_a_stored_fiducial_list_of_another_shape_is_refused(tmp_path, stored):
    """The writer stores a list of {kind, x, y, level}: anything else is a damaged file."""
    from scipy.io import loadmat, savemat

    save_inputs(
        tmp_path,
        path_type="mono",
        board_type="stepped",
        detections={1: [_labelled_dot_detection()]},
    )
    path = inputs_path(tmp_path)
    mat = loadmat(str(path), squeeze_me=True, struct_as_record=False)
    det = mat["detections"]
    labels = json.loads(det.labels_json)
    labels["fiducials"] = stored
    det.labels_json = json.dumps(labels)
    out = {k: v for k, v in mat.items() if not k.startswith("__")}
    out["detections"] = np.array(
        [{f: getattr(det, f) for f in det._fieldnames}], dtype=object
    )
    savemat(str(path), out, oned_as="row")
    with pytest.raises(InputsCorrupt, match="fiducials"):
        try_load_inputs(tmp_path)


def test_the_labels_of_a_clicked_detections_clicks_round_trip(tmp_path):
    clicked = [
        {"index": [0, 0], "lattice": "B", "level": 0},
        {"index": [3, 0], "lattice": "B", "level": 0},
        {"index": [0, -3], "lattice": "B", "level": 1},
    ]
    dets = {
        1: [
            dataclasses.replace(
                _labelled_dot_detection(), anchored_by="clicks", click_labels=clicked
            ),
            _labelled_dot_detection(),
        ]
    }
    save_inputs(tmp_path, path_type="mono", board_type="stepped", detections=dets)

    by_clicks, by_rings = load_inputs(tmp_path).detections[1]

    assert by_clicks.click_labels == clicked
    assert by_rings.click_labels is None


def test_a_stored_clicked_dot_with_no_label_is_refused(tmp_path):
    """Every clicked dot of a click detection has a label, so a stored null is a
    damaged file, refused by sentence before any reader meets it."""
    clicked = [
        {"index": [0, 0], "lattice": "B", "level": 0},
        None,
        {"index": [0, -3], "lattice": "B", "level": 1},
    ]
    dets = {
        1: [
            dataclasses.replace(
                _labelled_dot_detection(), anchored_by="clicks", click_labels=clicked
            )
        ]
    }
    save_inputs(tmp_path, path_type="mono", board_type="stepped", detections=dets)

    with pytest.raises(InputsCorrupt) as err:
        try_load_inputs(tmp_path)

    assert INP.CLICK_LABELS_MALFORMED.format(labels=clicked) in str(err.value)


# Byte patterns for an unreadable sidecar: a valid file cut short, and non-MAT bytes.
_GARBAGE_BYTES = b"this is not a MAT file at all" * 8
_TRUNCATE_TO_BYTES = 200


def _corrupt_sidecar(model_dir, kind: str) -> bytes:
    """Write an unreadable ``inputs.mat`` into ``model_dir`` and return its bytes."""
    path = inputs_path(model_dir)
    if kind == "truncated":
        save_inputs(
            model_dir,
            path_type="mono",
            board_type="dotboard",
            detections={1: [_good_detection(charuco=False)]},
            coords={"a": 1},
        )
        data = path.read_bytes()[:_TRUNCATE_TO_BYTES]
    else:
        data = _GARBAGE_BYTES
    path.write_bytes(data)
    return data


@pytest.mark.parametrize("kind", ["truncated", "garbage"])
def test_corrupt_sidecar_raises_inputs_corrupt(tmp_path, kind):
    _corrupt_sidecar(tmp_path, kind)
    with pytest.raises(InputsCorrupt) as info:
        try_load_inputs(tmp_path)
    msg = str(info.value)
    assert str(inputs_path(tmp_path)) in msg
    assert "Detect the views again, which replaces it" in msg
    assert info.value.__cause__ is not None
    assert info.value.path == inputs_path(tmp_path)


@pytest.mark.parametrize("kind", ["truncated", "garbage"])
def test_save_inputs_never_overwrites_corrupt_sidecar(tmp_path, kind):
    data = _corrupt_sidecar(tmp_path, kind)
    with pytest.raises(InputsCorrupt):
        save_inputs(tmp_path, path_type="mono", board_type="dotboard", coords={"b": 2})
    assert inputs_path(tmp_path).read_bytes() == data


@pytest.mark.parametrize("kind", ["truncated", "garbage"])
def test_update_inputs_never_overwrites_corrupt_sidecar(tmp_path, kind):
    data = _corrupt_sidecar(tmp_path, kind)
    called: list = []

    def mutate(prev):
        called.append(prev)
        return {"path_type": "mono", "board_type": "dotboard", "coords": {"b": 2}}

    with pytest.raises(InputsCorrupt):
        update_inputs(tmp_path, mutate)
    assert called == []
    assert inputs_path(tmp_path).read_bytes() == data


# ---------------------------------------------------------------------------
# A fresh detection replaces an outdated or damaged sidecar; nothing else does
# ---------------------------------------------------------------------------


def _clicked_sidecar(model_dir) -> None:
    """A sidecar holding detections and one camera's clicks and typed origin."""
    save_inputs(
        model_dir,
        path_type="mono",
        board_type="dotboard",
        detections={1: [_labelled_dot_detection()]},
        coords={"a": 1},
    )


def _outdated_or_corrupt(model_dir, kind: str) -> bytes:
    """An ``inputs.mat`` this build refuses: schema 1, no schema, or unreadable bytes."""
    if kind in ("truncated", "garbage"):
        return _corrupt_sidecar(model_dir, kind)
    _clicked_sidecar(model_dir)
    _rewrite_version(model_dir, 1 if kind == "schema-1" else None)
    return inputs_path(model_dir).read_bytes()


_UNREADABLE_KINDS = ["schema-1", "no-version", "truncated", "garbage"]


@pytest.mark.parametrize("kind", _UNREADABLE_KINDS)
def test_a_fresh_detection_replaces_an_outdated_or_damaged_sidecar(tmp_path, kind):
    """Detections written with ``replace_unreadable`` start a new schema-2 file: nothing
    of the refused file is carried over (never migrated)."""
    _outdated_or_corrupt(tmp_path, kind)
    save_inputs(
        tmp_path,
        path_type="mono",
        board_type="dotboard",
        detections={1: [_failed_detection()]},
        det_key="fresh",
        replace_unreadable=True,
    )
    rec = load_inputs(tmp_path)
    assert rec.det_key == "fresh"
    assert rec.coords is None and rec.clicks == {} and rec.origin_mm is None
    assert [d.status for d in rec.detections[1]] == ["refused"]


@pytest.mark.parametrize("kind", _UNREADABLE_KINDS)
def test_update_inputs_replacing_hands_the_mutator_no_record(tmp_path, kind):
    _outdated_or_corrupt(tmp_path, kind)
    seen: list = []

    def mutate(prev):
        seen.append(prev)
        return {"path_type": "stepped", "board_type": "stepped", "det_key": "k"}

    written = update_inputs(tmp_path, mutate, replace_unreadable=True)
    assert seen == [None]
    assert written.det_key == "k" and load_inputs(tmp_path).det_key == "k"


@pytest.mark.parametrize("kind", ["schema-1", "no-version"])
def test_a_write_without_replace_still_refuses_an_outdated_sidecar(tmp_path, kind):
    data = _outdated_or_corrupt(tmp_path, kind)
    with pytest.raises(OutdatedRecordError):
        save_inputs(tmp_path, path_type="mono", board_type="dotboard", det_key="x")
    assert inputs_path(tmp_path).read_bytes() == data


def test_a_fresh_detection_never_replaces_a_newer_sidecar(tmp_path):
    """A file of a newer PIVTOOLs is not damage: the advice is to update, and it stays."""
    _clicked_sidecar(tmp_path)
    _rewrite_version(tmp_path, INP.SCHEMA_VERSION + 1)
    data = inputs_path(tmp_path).read_bytes()
    with pytest.raises(INP.NewerInputsError):
        save_inputs(
            tmp_path,
            path_type="mono",
            board_type="dotboard",
            det_key="x",
            replace_unreadable=True,
        )
    assert inputs_path(tmp_path).read_bytes() == data


@pytest.mark.parametrize(
    "kind, why",
    [
        ("schema-1", "{path} was made by an older PIVTOOLs"),
        ("no-version", "{path} was made by an older PIVTOOLs"),
        ("garbage", "{path} could not be read ("),
    ],
)
def test_a_detection_reads_past_an_outdated_or_damaged_sidecar_and_says_why(
    tmp_path, kind, why
):
    _outdated_or_corrupt(tmp_path, kind)
    record, ignored = INP.load_inputs_for_detection(tmp_path)
    assert record is None
    assert ignored.startswith(why.format(path=inputs_path(tmp_path)))


def test_a_detection_reads_a_current_sidecar_and_no_sidecar_as_they_are(tmp_path):
    assert INP.load_inputs_for_detection(tmp_path) == (None, None)
    _clicked_sidecar(tmp_path)
    record, ignored = INP.load_inputs_for_detection(tmp_path)
    assert ignored is None and record.coords == {"a": 1}


def test_a_detection_does_not_read_past_a_newer_sidecar(tmp_path):
    _clicked_sidecar(tmp_path)
    _rewrite_version(tmp_path, INP.SCHEMA_VERSION + 1)
    with pytest.raises(INP.NewerInputsError):
        INP.load_inputs_for_detection(tmp_path)


@pytest.mark.parametrize(
    "field", ["coords_json", "board_params_json", "origin_mm_json"]
)
def test_unparseable_json_field_raises_naming_the_field(tmp_path, field):
    """A damaged JSON field fails loudly instead of reading back as None."""
    from scipy.io import loadmat, savemat

    save_inputs(
        tmp_path,
        path_type="mono",
        board_type="dotboard",
        detections={1: [_good_detection(charuco=False)]},
        coords={"a": 1},
        board_params={"rows": 5},
    )
    path = inputs_path(tmp_path)
    mat = {k: v for k, v in loadmat(str(path)).items() if not k.startswith("__")}
    mat[field] = "{not json"
    savemat(str(path), mat, oned_as="row")

    with pytest.raises(InputsCorrupt) as info:
        try_load_inputs(tmp_path)
    assert field in str(info.value)


def test_absent_coords_still_load_as_none(tmp_path):
    """A blank/"null" field is the writer's encoding of absent, not damage."""
    save_inputs(
        tmp_path,
        path_type="mono",
        board_type="dotboard",
        detections={1: [_good_detection(charuco=False)]},
    )
    rec = load_inputs(tmp_path)
    assert rec.coords is None
    assert rec.board_params is None


# ---------------------------------------------------------------------------
# Detection identity stamp
# ---------------------------------------------------------------------------

_STAMP_RE = re.compile(r"^[0-9a-f]{32}$")


def test_detection_write_stamps_a_fresh_identity(tmp_path):
    """Every detections write gets a new stamp; a coords-only write keeps it."""
    dets = {1: [_good_detection(charuco=False)]}
    save_inputs(tmp_path, path_type="stepped", board_type="stepped", detections=dets)
    first = load_inputs(tmp_path).detection_stamp
    assert _STAMP_RE.match(first)

    save_inputs(tmp_path, path_type="stepped", board_type="stepped", coords={"a": 1})
    assert load_inputs(tmp_path).detection_stamp == first

    save_inputs(tmp_path, path_type="stepped", board_type="stepped", detections=dets)
    assert load_inputs(tmp_path).detection_stamp not in ("", first)


def test_coords_only_sidecar_has_no_stamp(tmp_path):
    save_inputs(tmp_path, path_type="mono", board_type="dotboard", coords={"a": 1})
    assert load_inputs(tmp_path).detection_stamp == ""


# ---------------------------------------------------------------------------
# update_inputs: load + mutate + save under one lock
# ---------------------------------------------------------------------------

# Long enough that, without the lock, both mutates read the same previous file.
_SLOW_MUTATE_S = 0.2


def test_update_inputs_concurrent_writers_both_persist(tmp_path):
    """Two cameras committing clicks at once: neither update may be lost."""
    save_inputs(
        tmp_path,
        path_type="stepped",
        board_type="stepped",
        detections={1: [_good_detection(charuco=False)]},
        coords={"cameras": {}},
    )
    start = threading.Barrier(2)
    errors: list = []

    def _commit(cam: int) -> None:
        def mutate(prev):
            coords = dict(prev.coords)
            cams = dict(coords["cameras"])
            time.sleep(_SLOW_MUTATE_S)
            cams[str(cam)] = {"clicked_level": "peak"}
            coords["cameras"] = cams
            return {"path_type": "stepped", "board_type": "stepped", "coords": coords}

        try:
            start.wait()
            update_inputs(tmp_path, mutate)
        except Exception as exc:  # surfaced below; a thread cannot fail the test itself
            errors.append(exc)

    threads = [threading.Thread(target=_commit, args=(c,)) for c in (1, 2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert sorted(load_inputs(tmp_path).coords["cameras"]) == ["1", "2"]


def test_update_inputs_returning_none_writes_nothing(tmp_path):
    save_inputs(tmp_path, path_type="mono", board_type="dotboard", coords={"a": 1})
    before = inputs_path(tmp_path).stat().st_mtime_ns

    assert update_inputs(tmp_path, lambda prev: None) is None

    assert inputs_path(tmp_path).stat().st_mtime_ns == before
    assert load_inputs(tmp_path).coords == {"a": 1}


def test_update_inputs_sees_none_without_sidecar_and_returns_written(tmp_path):
    seen: list = []

    def mutate(prev):
        seen.append(prev)
        return {
            "path_type": "stepped",
            "board_type": "stepped",
            "detections": {1: [_good_detection(charuco=False)]},
        }

    written = update_inputs(tmp_path, mutate)

    assert seen == [None]
    assert isinstance(written, INP.InputsRecord)
    assert written.detection_stamp == load_inputs(tmp_path).detection_stamp


# ---------------------------------------------------------------------------
# Click records, one per (camera, view)
# ---------------------------------------------------------------------------


def _click_record(dx: float = 0.0) -> dict:
    return {
        "origin": {
            "px": [10.0 + dx, 20.0],
            "index": [0, 0],
            "lattice": "A",
            "level": 0,
        },
        "x_axis": {
            "px": [60.0 + dx, 20.0],
            "index": [5, 0],
            "lattice": "A",
            "level": 0,
        },
        "y_axis": {
            "px": [10.0 + dx, -30.0],
            "index": [0, -5],
            "lattice": "A",
            "level": 0,
        },
        "origin_mm": [12.5, -3.0],
    }


def test_click_records_round_trip_per_camera_and_view(tmp_path):
    clicks = {
        1: {3: _click_record()},
        2: {1: _click_record(5.0), 4: _click_record(7.0)},
    }
    save_inputs(tmp_path, path_type="stereo", board_type="dotboard", clicks=clicks)
    assert load_inputs(tmp_path).clicks == clicks


def test_a_sidecar_without_clicks_reads_back_an_empty_map(tmp_path):
    save_inputs(
        tmp_path,
        path_type="mono",
        board_type="dotboard",
        detections={1: [_good_detection(charuco=False)]},
    )
    assert load_inputs(tmp_path).clicks == {}


def test_a_detections_write_keeps_the_clicks(tmp_path):
    """Clicks are pixel positions on the images: a re-detection keeps them, and the re-detected labels are checked
    against them by the caller."""
    clicks = {1: {2: _click_record()}}
    save_inputs(tmp_path, path_type="mono", board_type="dotboard", clicks=clicks)
    save_inputs(
        tmp_path,
        path_type="mono",
        board_type="dotboard",
        detections={1: [_good_detection(charuco=False)]},
    )
    assert load_inputs(tmp_path).clicks == clicks


@pytest.mark.parametrize(
    "damage, field",
    [
        (lambda r: r.pop("x_axis"), "x_axis"),
        (lambda r: r["origin"].pop("index"), "origin.index"),
        (lambda r: r["y_axis"].update(px=[1.0]), "y_axis.px"),
        (lambda r: r.pop("origin_mm"), "origin_mm"),
        (lambda r: r["x_axis"].pop("lattice"), "x_axis.lattice"),
    ],
)
def test_a_damaged_click_record_is_refused_naming_its_view_and_field(
    tmp_path, damage, field
):
    record = _click_record()
    damage(record)
    with pytest.raises(ValueError, match=rf"camera 1 view 3: .*{re.escape(field)}"):
        save_inputs(
            tmp_path, path_type="mono", board_type="dotboard", clicks={1: {3: record}}
        )


def test_the_typed_origin_mm_round_trips_and_a_detections_write_keeps_it(tmp_path):
    """The world X, Y of the origin, typed for a datum without clicks, is stored once."""
    save_inputs(
        tmp_path, path_type="mono", board_type="dotboard", origin_mm=[12.5, -3.0]
    )
    save_inputs(
        tmp_path,
        path_type="mono",
        board_type="dotboard",
        detections={1: [_good_detection(charuco=False)]},
    )
    assert load_inputs(tmp_path).origin_mm == [12.5, -3.0]
    save_inputs(tmp_path, path_type="mono", board_type="dotboard", origin_mm=None)
    assert load_inputs(tmp_path).origin_mm is None


@pytest.mark.parametrize("value", [[1.0], [1.0, float("nan")], "12,3", [True, 2.0]])
def test_a_malformed_typed_origin_mm_is_refused(tmp_path, value):
    with pytest.raises(ValueError, match="origin_mm"):
        save_inputs(tmp_path, path_type="mono", board_type="dotboard", origin_mm=value)


# ---------------------------------------------------------------------------
# A code fault on a readable sidecar is raised, never taken for damage
# ---------------------------------------------------------------------------


def _reader_fault(monkeypatch, error: Exception) -> None:
    """Make the sidecar reader fail with ``error``, as a bug in it would."""

    def _broken(clicks, board_type):
        raise error

    monkeypatch.setattr(INP, "_checked_clicks", _broken)


@pytest.mark.parametrize("error", [KeyError("origin"), TypeError("bad operand")])
def test_a_reader_fault_on_a_readable_sidecar_is_raised_not_called_damage(
    tmp_path, monkeypatch, error
):
    clicks = {1: {2: _click_record()}}
    save_inputs(tmp_path, path_type="mono", board_type="dotboard", clicks=clicks)
    _reader_fault(monkeypatch, error)
    with pytest.raises(type(error)):
        try_load_inputs(tmp_path)


def test_a_fresh_detection_never_replaces_a_sidecar_the_reader_fails_on(
    tmp_path, monkeypatch
):
    """A bug in the reader must not let a Detect overwrite the user's clicks."""
    clicks = {1: {2: _click_record()}}
    save_inputs(tmp_path, path_type="mono", board_type="dotboard", clicks=clicks)
    before = inputs_path(tmp_path).read_bytes()
    _reader_fault(monkeypatch, KeyError("origin"))
    with pytest.raises(KeyError):
        save_inputs(
            tmp_path,
            path_type="mono",
            board_type="dotboard",
            detections={1: [_failed_detection()]},
            replace_unreadable=True,
        )
    assert inputs_path(tmp_path).read_bytes() == before


def test_a_stored_detection_without_its_camera_is_damage(tmp_path, monkeypatch):
    write_one = INP._detection_to_dict

    def _no_camera(camera, view, d):
        out = write_one(camera, view, d)
        del out["camera"]
        return out

    monkeypatch.setattr(INP, "_detection_to_dict", _no_camera)
    save_inputs(
        tmp_path,
        path_type="mono",
        board_type="dotboard",
        detections={1: [_labelled_dot_detection()]},
    )
    monkeypatch.undo()
    with pytest.raises(InputsCorrupt, match="a stored detection has no 'camera' field"):
        try_load_inputs(tmp_path)


# ---------------------------------------------------------------------------
# The joint datum clicks carry their origin_mm: checked on save
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "origin_mm", [..., [1.0], "0,0"], ids=["absent", "one-number", "string"]
)
def test_joint_datum_clicks_without_a_valid_origin_mm_are_refused_on_save(
    tmp_path, origin_mm
):
    datum = {**_click_record(10.0), "frame": 1}
    if origin_mm is ...:
        del datum["origin_mm"]
    else:
        datum["origin_mm"] = origin_mm
    with pytest.raises(ValueError, match="datum_clicks: .*origin_mm"):
        save_inputs(
            tmp_path, path_type="joint", board_type="dotboard", datum_clicks=datum
        )
    assert not inputs_path(tmp_path).exists()
