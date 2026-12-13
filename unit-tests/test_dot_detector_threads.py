"""The dot detector on several threads (`detect_dots(..., threads=n)`) gives the same answer as on one.

The acquisition app's alignment aid detects one Live frame at a time, so one detection is spread over threads: the
find stage over pyramid levels and row bands, the two lattice polarities on two threads. The contract is identity:
for every thread count the whole answer (status, reason, every array, anchoring, fiducials and every diagnostic
except the timings) is the same, value for value and in the same order, as with one thread. A view is compared
through `_canon`, which turns the answer into nested tuples of exact values (floats by their hex form, arrays by
dtype, shape and bytes).
"""

from __future__ import annotations

import dataclasses
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import tifffile
import yaml
from dot_board_render import render_board

from pivtools_core.image_handling.readers.im7_reader import read_im7
from pivtools_gui.calibration import boards
from pivtools_gui.calibration.boards import load_preset
from pivtools_gui.calibration.detection.dots import OK, api, detect_dots, find

THREAD_COUNTS = (2, 4, 8)

# Rendered views: (preset, side, tilt in degrees, (W, H) px, seed, polarity). Each is a view an existing test shows
# the detector labels: Type 7 and Type 11 by their triangle and square (test_dot_detector_between_site_search), the
# flat and stepped ring boards by their rings (test_dot_detector). The last is at the CX-25's full 5312 x 4600, the
# size the alignment aid reads, so the find stage runs on many row bands per level and on four pyramid octaves.
RENDERS = {
    "type7_front_square_on_1800x1700": (
        "lavision-type-7",
        "front",
        (0.0, 0.0, 0.0),
        (1800, 1700),
        3,
        None,
    ),
    "type11_back_tilted_1800x1700": (
        "lavision-type-11",
        "back",
        (12.0, -15.0, 4.0),
        (1800, 1700),
        3,
        None,
    ),
    "flat_ring_board_1600x1200": (
        "lavision-qr7-560-21.2",
        "front",
        (12.0, -15.0, 4.0),
        (1600, 1200),
        1,
        False,
    ),
    "stepped_ring_board_1800x1600": (
        "lavision-309-15-3",
        "front",
        (12.0, -15.0, 4.0),
        (1800, 1600),
        2,
        None,
    ),
    "type11_front_tilted_5312x4600": (
        "lavision-type-11",
        "front",
        (8.0, -10.0, 3.0),
        (5312, 4600),
        5,
        None,
    ),
}

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _canon(x):
    """x as nested tuples of exact values: equal results are equal value for value, type for type, in order.

    A type this does not know raises, so a new kind of diagnostic cannot pass unexamined."""
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return (
            type(x).__name__,
            tuple(
                (fld.name, _canon(getattr(x, fld.name)))
                for fld in dataclasses.fields(x)
            ),
        )
    if isinstance(x, dict):
        return ("dict", tuple((_canon(k), _canon(v)) for k, v in x.items()))
    if isinstance(x, (list, tuple)):
        return (type(x).__name__, tuple(_canon(v) for v in x))
    if isinstance(x, np.ndarray):
        a = np.ascontiguousarray(x)
        return ("ndarray", str(a.dtype), a.shape, a.tobytes())
    if isinstance(x, (bool, np.bool_)):
        return (type(x).__name__, bool(x))
    if isinstance(x, (int, np.integer)):
        return (type(x).__name__, int(x))
    if isinstance(x, (float, np.floating)):
        return (type(x).__name__, float(x).hex())
    if isinstance(x, str) or x is None:
        return x
    raise TypeError(f"no exact form for {type(x).__name__}: {x!r}")


def _answer(det) -> tuple:
    """The whole detector answer except the timings, in exact form."""
    info = {k: v for k, v in det.info.items() if k != "timings_s"}
    return _canon(dataclasses.replace(det, info=info))


def _render(name: str) -> tuple[np.ndarray, dict]:
    preset, side, tilt, size, seed, bright = RENDERS[name]
    board = load_preset(preset)
    image = render_board(
        board, size=size, tilt_deg=tilt, side=side, seed=seed, bright=bright
    ).image
    return image, board


@pytest.fixture(scope="module")
def rendered() -> dict:
    """{view: (image, board, answer on one thread)}, each view rendered and detected serially once."""
    out = {}
    for name in RENDERS:
        image, board = _render(name)
        out[name] = (image, board, detect_dots(image, board))
    return out


@pytest.mark.parametrize("name", list(RENDERS))
def test_a_rendered_view_is_detected_alike_on_every_thread_count(name, rendered):
    image, board, serial = rendered[name]
    assert serial.status == OK, serial.reason
    want = _answer(serial)
    for n in THREAD_COUNTS:
        assert _answer(detect_dots(image, board, threads=n)) == want, (
            f"{name}: threads={n} differs from threads=1"
        )


def test_the_find_stage_alone_is_alike_on_many_row_bands(rendered):
    """Candidates of the large render, with far more bands than threads: the row-band split decides nothing."""
    image, _, _ = rendered["type11_front_tilted_5312x4600"]
    f = image.astype(np.float32)
    noise = find.pixel_noise(f)
    want = find.find_candidates(f, noise)
    with ThreadPoolExecutor(3) as pool:
        got = find.find_candidates(f, noise, pool=pool, bands=7)
    assert _canon(got) == _canon(want)


def test_detections_running_at_once_in_three_python_threads_each_match_serial(
    rendered,
):
    """Three callers start together (a barrier), so the compiled functions, which release the GIL, run at the same
    time on one shared image and on two others, with and without their own thread pools."""
    jobs = [
        ("type7_front_square_on_1800x1700", 2),
        ("type11_back_tilted_1800x1700", 4),
        ("type7_front_square_on_1800x1700", 1),
    ]
    barrier = threading.Barrier(len(jobs))

    def run(job):
        name, n = job
        image, board, _ = rendered[name]
        barrier.wait()
        return detect_dots(image, board, threads=n)

    with ThreadPoolExecutor(len(jobs)) as callers:
        got = list(callers.map(run, jobs))
    for (name, n), det in zip(jobs, got, strict=True):
        assert _answer(det) == _answer(rendered[name][2]), f"{name}, threads={n}"


def test_one_thread_starts_no_thread_pool(rendered, monkeypatch):
    """threads=1 is the serial path: a process-pool worker that calls the detector with the default stays on its
    one thread."""

    def refuse(*args, **kwargs):
        raise AssertionError("a thread pool was started with threads=1")

    monkeypatch.setattr(api, "ThreadPoolExecutor", refuse)
    image, board, serial = rendered["type7_front_square_on_1800x1700"]
    assert _answer(detect_dots(image, board)) == _answer(serial)
    assert _answer(detect_dots(image, board, threads=1)) == _answer(serial)


@pytest.mark.parametrize("threads", [0, -2, 1.0, 2.5, True, "4", None])
def test_a_thread_count_that_is_not_a_positive_integer_is_refused(threads):
    with pytest.raises(ValueError, match="threads"):
        detect_dots(
            np.zeros((64, 64), np.uint16),
            load_preset("lavision-type-7"),
            threads=threads,
        )


# Real views: every development view of the calibration volume, as in test_dot_detector_oracle (its manifest).
ORACLE_MANIFEST = json.loads(
    str(np.load(FIXTURES / "dot_detector_oracle.npz")["manifest"])
)["views"]


def _real_board(name: str) -> dict:
    if name in boards.SHIPPED_PRESETS:
        return boards.load_preset(name)
    return yaml.safe_load(
        (FIXTURES / "dot_boards" / f"{name}.yaml").read_text(encoding="utf-8")
    )


def _real_image(root: Path, row: dict) -> np.ndarray:
    path = root / row["path"]
    if path.suffix.lower() == ".im7":
        pixels = np.asarray(read_im7(path)[1])
        return pixels if row["frame"] is None else pixels[row["frame"]]
    return np.asarray(tifffile.imread(path))


@pytest.mark.real_data
@pytest.mark.slow
@pytest.mark.parametrize("row", ORACLE_MANIFEST, ids=[r["id"] for r in ORACLE_MANIFEST])
def test_a_real_view_is_detected_alike_on_every_thread_count(
    real_calibration_data, row
):
    image = _real_image(real_calibration_data, row)
    board = _real_board(row["board"])
    want = _answer(detect_dots(image, board))
    for n in THREAD_COUNTS:
        assert _answer(detect_dots(image, board, threads=n)) == want, (
            f"{row['id']}: threads={n} differs from threads=1"
        )
