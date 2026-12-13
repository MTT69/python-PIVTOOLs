"""Detecting a set of calibration views on several processes (``set_detection.detect_set``).

A dot board's detection holds the GIL for about four fifths of its time, so a set is detected in a spawn process
pool (figures/debug/2026-12-12-dot-detection-threads). These tests pin what the pool must not change: every view's
whole result equals the serial loop's, results come back in view order whatever order the workers finish in, each
finished view is reported as it lands, a view whose detection raises fails the set naming that view with its real
message, and a worker that dies fails the set visibly. The worker count is capped by memory as well as by the
worker knob.

Pools here are two workers, so the suite stays quick. Wall time is never asserted: other jobs share the machine.
"""

from __future__ import annotations

import dataclasses
import multiprocessing
import os
import threading

import cv2
import numpy as np
import pytest
from dot_board_render import render_board
from fixtures.set_detection_gate import HOLD_LIMIT_S, GatedView, started

from pivtools_cli.generate_synthetic_charuco import generate_charuco_dataset
from pivtools_gui.calibration.board_setup import build_detector
from pivtools_gui.calibration.boards import load_preset
from pivtools_gui.calibration.detection import set_detection as SD
from pivtools_gui.calibration.detection.charuco import CharucoParams
from pivtools_gui.calibration.detection.dot_board import DotBoardParams

# Wall times of the detector's stages, which differ from run to run; every other diagnostic must be identical.
RUN_TIMES_KEY = "timings_s"
TEST_WORKERS = 2
PLENTY_OF_MEMORY = 64 * 2**30  # bytes: never the cap in these tests

# board preset, render size (W, H), dot polarity, and per view (tilt in degrees, noise seed)
SETS = {
    "type7": (
        "lavision-type-7",
        (1400, 1300),
        None,
        [((0.0, 0.0, 0.0), 3), ((12.0, -15.0, 4.0), 4)],
    ),
    "type11": (
        "lavision-type-11",
        (1400, 1300),
        None,
        [((0.0, 0.0, 0.0), 3), ((-4.0, 3.0, 178.0), 5)],
    ),
    "rings_flat": (
        "lavision-qr7-560-21.2",
        (1600, 1200),
        False,
        [((12.0, -15.0, 4.0), 1), ((-8.0, 10.0, -3.0), 2)],
    ),
    "rings_stepped": (
        "lavision-309-15-3",
        (1800, 1600),
        None,
        [((12.0, -15.0, 4.0), 2), ((-8.0, 10.0, -3.0), 3)],
    ),
}


def _set(key: str):
    """``(board, params, images)`` of one rendered set."""
    name, size, bright, views = SETS[key]
    drawing = load_preset(name)
    params = DotBoardParams(board=drawing)
    board = "stepped" if params.stepped else "dotboard"
    images = [
        render_board(drawing, size=size, tilt_deg=tilt, bright=bright, seed=seed).image
        for tilt, seed in views
    ]
    return board, params, images


def _names(n: int) -> list[str]:
    return [f"camera 1 frame {k + 1}" for k in range(n)]


def _same(a, b, where: str) -> None:
    """``a`` and ``b`` hold the same values: arrays element for element (NaN equal to NaN), containers item by item."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        assert a.dtype == b.dtype and a.shape == b.shape, where
        assert np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"), where
    elif isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), where
        for k in a:
            _same(a[k], b[k], f"{where}[{k!r}]")
    elif isinstance(a, (list, tuple)) and not dataclasses.is_dataclass(a):
        assert type(a) is type(b) and len(a) == len(b), where
        for k, (x, y) in enumerate(zip(a, b, strict=True)):
            _same(x, y, f"{where}[{k}]")
    elif isinstance(a, float) and np.isnan(a):
        assert isinstance(b, float) and np.isnan(b), where
    else:
        assert a == b, f"{where}: {a!r} != {b!r}"


def _assert_same_detection(pooled, serial, where: str) -> None:
    """Every field of two detections is the same; of the diagnostics, all but the stage wall times."""
    for f in dataclasses.fields(serial):
        a, b = getattr(pooled, f.name), getattr(serial, f.name)
        if f.name == "diagnostics":
            a = {k: v for k, v in a.items() if k != RUN_TIMES_KEY}
            b = {k: v for k, v in b.items() if k != RUN_TIMES_KEY}
        _same(a, b, f"{where}.{f.name}")


@pytest.fixture
def two_workers(monkeypatch):
    """Two pool workers, with memory never the cap (the machine's free memory varies with other jobs)."""
    monkeypatch.setattr(
        SD, "get_max_workers", lambda n_items: min(n_items, TEST_WORKERS)
    )
    monkeypatch.setattr(SD, "available_memory_bytes", lambda: PLENTY_OF_MEMORY)


@pytest.mark.parametrize("key", list(SETS))
def test_a_set_detected_on_the_pool_equals_the_serial_loop(key, two_workers):
    board, params, images = _set(key)
    serial = [build_detector(board, params).detect(img) for img in images]
    pool_children: list[int] = []

    def on_view(k, done, total):
        pool_children.append(len(multiprocessing.active_children()))

    pooled = SD.detect_set(board, params, images, _names(len(images)), on_view=on_view)

    # the views were detected in worker processes, not in this one
    assert pool_children and min(pool_children) >= 1
    assert len(pooled) == len(serial)
    for k, (p, s) in enumerate(zip(pooled, serial, strict=True)):
        _assert_same_detection(p, s, f"{key} view {k + 1}")
    # the comparison covered the fiducials each view was labelled by
    assert all(s.fiducials for s in serial), [s.anchored_by for s in serial]


def _blank(n: int = 64) -> np.ndarray:
    """A view the detector refuses at once: no pixel noise to measure."""
    return np.zeros((n, n), np.uint16)


def test_results_come_back_in_view_order_whatever_order_the_views_finish(
    two_workers,
):
    board, params, (slow, *_) = _set("type11")
    images = [slow, _blank(), _blank(), _blank()]
    finished: list[int] = []

    pooled = SD.detect_set(
        board,
        params,
        images,
        _names(len(images)),
        on_view=lambda k, done, total: finished.append(k),
    )

    # the slow first view finished after the blank ones
    assert finished[0] != 0, finished
    serial = [build_detector(board, params).detect(img) for img in images]
    for k, (p, s) in enumerate(zip(pooled, serial, strict=True)):
        _assert_same_detection(p, s, f"view {k + 1}")


@pytest.mark.parametrize("workers", [1, TEST_WORKERS], ids=["in_process", "pool"])
def test_each_finished_view_is_reported_up_to_n_of_n(workers, monkeypatch):
    monkeypatch.setattr(SD, "get_max_workers", lambda n_items: min(n_items, workers))
    monkeypatch.setattr(SD, "available_memory_bytes", lambda: PLENTY_OF_MEMORY)
    board, params, _ = _set("rings_flat")
    images = [_blank() for _ in range(5)]
    reports: list[tuple[int, int, int]] = []

    SD.detect_set(
        board,
        params,
        images,
        _names(len(images)),
        on_view=lambda k, done, total: reports.append((k, done, total)),
    )

    assert [done for _, done, _ in reports] == [1, 2, 3, 4, 5]
    assert {total for _, _, total in reports} == {5}
    assert sorted(k for k, _, _ in reports) == [0, 1, 2, 3, 4]


def _raises_in_the_detector() -> np.ndarray:
    """An image the detector cannot convert to numbers: its detection raises ValueError."""
    return np.full((300, 300), "a")


@pytest.mark.parametrize("workers", [1, TEST_WORKERS], ids=["in_process", "pool"])
def test_a_view_whose_detection_raises_fails_the_set_by_name(workers, monkeypatch):
    monkeypatch.setattr(SD, "get_max_workers", lambda n_items: min(n_items, workers))
    monkeypatch.setattr(SD, "available_memory_bytes", lambda: PLENTY_OF_MEMORY)
    board, params, _ = _set("rings_flat")
    images = [_blank(), _raises_in_the_detector(), _blank()]
    names = ["camera 2 frame 7", "camera 2 frame 8", "camera 2 frame 9"]

    with pytest.raises(SD.ViewDetectionFailed) as caught:
        SD.detect_set(board, params, images, names)

    assert caught.value.view == "camera 2 frame 8"
    assert str(caught.value).startswith(
        "camera 2 frame 8: ValueError: could not convert string to float"
    ), str(caught.value)
    assert isinstance(caught.value.__cause__, ValueError)


class _KillsTheWorker:
    """Stands in for an image; unpickling it in a worker ends that process at once, as a crash would."""

    def __reduce__(self):
        return (os._exit, (3,))


def test_a_worker_that_dies_fails_the_set_visibly(two_workers):
    board, params, _ = _set("rings_flat")
    images = [_blank(), _KillsTheWorker(), _blank(), _blank()]

    with pytest.raises(SD.DetectionPoolBroken, match="stopped without an answer"):
        SD.detect_set(board, params, images, _names(len(images)))


# Views in a set whose progress report fails on its first view. With two workers, at most view 1, the two views
# the workers hold and the pool's queue of workers + 1 are started before the stop: 6 of 16.
STOPPED_SET_VIEWS = 16


class _ReportFailed(RuntimeError):
    """The progress report raised (a job store that could not be written, say)."""


@pytest.mark.parametrize(
    "stop",
    [_ReportFailed("the job could not be updated"), KeyboardInterrupt()],
    ids=["report_raises", "ctrl_c"],
)
def test_a_report_that_raises_stops_the_pool_detecting_the_rest(
    stop, two_workers, tmp_path
):
    """Anything leaving the collection, Ctrl-C included, cancels the views not started and surfaces as itself."""
    marks = tmp_path / "started"
    marks.mkdir()
    release = tmp_path / "release"
    board, params = "dotboard", DotBoardParams(board=load_preset("lavision-type-7"))
    # View 1 detects at once; every other view is held until the report has fired.
    images = [GatedView(marks, 0, None)] + [
        GatedView(marks, k, release) for k in range(1, STOPPED_SET_VIEWS)
    ]

    def on_view(k, done, total):
        release.touch()
        raise stop

    with pytest.raises(type(stop)) as caught:
        SD.detect_set(board, params, images, _names(len(images)), on_view=on_view)

    assert caught.value is stop
    assert started(marks) < STOPPED_SET_VIEWS // 2, started(marks)


def test_a_report_that_raises_stops_the_threads_detecting_the_rest(
    two_workers, monkeypatch
):
    """The ChArUco thread pool: the same stop, the views not started are never detected."""
    detected: list[int] = []
    release = threading.Event()

    def _held(board, params, image):
        detected.append(image)
        if image and not release.wait(HOLD_LIMIT_S):
            raise TimeoutError(f"view {image} was never released")
        return image

    monkeypatch.setattr(SD, "_detect_view", _held)

    def on_view(k, done, total):
        release.set()
        raise _ReportFailed("the job could not be updated")

    with pytest.raises(_ReportFailed):
        SD.detect_set(
            "charuco",
            CharucoParams(),
            list(range(STOPPED_SET_VIEWS)),
            _names(STOPPED_SET_VIEWS),
            on_view=on_view,
        )

    assert len(detected) < STOPPED_SET_VIEWS // 2, detected


def test_no_views_detect_nothing_and_start_no_pool(monkeypatch):
    monkeypatch.setattr(
        SD,
        "available_memory_bytes",
        lambda: pytest.fail("an empty set must not size a pool"),
    )
    board, params, _ = _set("rings_flat")
    assert SD.detect_set(board, params, [], []) == []


def test_the_names_must_match_the_images(two_workers):
    board, params, _ = _set("rings_flat")
    with pytest.raises(ValueError, match="2 images and 1 names"):
        SD.detect_set(board, params, [_blank(), _blank()], ["camera 1 frame 1"])


@pytest.mark.parametrize(
    ("knob", "n_views", "available", "expected"),
    [
        (8, 14, 100 * SD.DETECTION_WORKER_BYTES, 8),  # the knob caps
        (8, 3, 100 * SD.DETECTION_WORKER_BYTES, 3),  # the views cap
        (
            8,
            14,
            3.5 * SD.DETECTION_WORKER_BYTES,
            3,
        ),  # memory caps: whole detections only
        (8, 14, 0.4 * SD.DETECTION_WORKER_BYTES, 1),  # never fewer than one
    ],
    ids=["knob", "views", "memory", "at_least_one"],
)
def test_workers_are_capped_by_memory_as_well_as_the_knob(
    knob, n_views, available, expected, monkeypatch
):
    monkeypatch.setattr(SD, "get_max_workers", lambda n_items: min(n_items, knob))
    assert SD.detection_workers(n_views, available_bytes=int(available)) == expected


CHARUCO_VIEWS = 3
CHARUCO_MEGAPIXELS = 1.0


def test_a_charuco_set_is_detected_on_threads_and_equals_the_serial_loop(
    two_workers, tmp_path
):
    """ChArUco detection releases the GIL and takes milliseconds, so its set goes on threads: no worker process."""
    out = tmp_path / "calib"
    generate_charuco_dataset(
        output_dir=out, n_views=CHARUCO_VIEWS, megapixels=CHARUCO_MEGAPIXELS
    )
    images = [
        cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in sorted(out.glob("calib*.png"))
    ]
    assert len(images) == CHARUCO_VIEWS
    params = CharucoParams()
    serial = [build_detector("charuco", params).detect(img) for img in images]
    children: list[int] = []

    pooled = SD.detect_set(
        "charuco",
        params,
        images,
        _names(len(images)),
        on_view=lambda k, done, total: children.append(
            len(multiprocessing.active_children())
        ),
    )

    assert children == [0] * CHARUCO_VIEWS
    assert all(s.success for s in serial)
    for k, (p, s) in enumerate(zip(pooled, serial, strict=True)):
        _assert_same_detection(p, s, f"charuco view {k + 1}")
