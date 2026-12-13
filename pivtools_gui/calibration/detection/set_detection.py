"""Detect a set of calibration views on several cores, one result per view in view order.

Every route and CLI command that detects a whole set of views (the flat-board and stepped Detect, generate, the
multi-camera detect) calls :func:`detect_set`. It sends each view to a spawn process pool and hands each result
back in view order.

Why processes, not threads: about four fifths of a dot-board detection holds the GIL (Python and small NumPy calls
64 %, numba code compiled without ``nogil`` 15 %; only the whole-image OpenCV calls, 21 %, release it), so a thread
pool is slower than the serial loop (0.76x on 4 threads), while a spawn process pool detected 14 views of a
5312 x 4600 Type 7 board 2.8x faster on 4 workers with bit-identical output
(``figures/debug/2026-12-12-dot-detection-threads/README.md``).

How the pool is run, as ``calibration/runio.py`` runs the apply pool:

- The board travels once per worker, pre-pickled, through ``worker_pool.payload_worker_initializer``, which pins
  every library thread pool (BLAS, OpenMP, OpenCV) to one thread before anything else loads, so N workers use N
  cores. The detector itself runs single-threaded in a worker.
- Each image travels to its worker with its task. Having the worker read the file itself measured no faster, and
  sending 14 such images cost about 0.3 s.
- The pool always spawns, on every OS: forking the threaded Flask app is unsafe, and Windows can only spawn.
- One worker (a one-view set, the worker knob at 1, or memory for one detection only) detects in this process
  with no pool, as the serial loop did.
- A view whose detection raises stops the set: views not started are cancelled, the running ones finish, and
  :class:`ViewDetectionFailed` names the view with the real exception chained. A worker process that dies
  (killed, out of memory, a crash in compiled code) stops the set with :class:`DetectionPoolBroken`.
- Anything else that stops the set the same way (the progress callback raising, Ctrl-C) cancels the views not
  started and lets the running ones finish before it propagates as itself.

A ChArUco set is detected on a thread pool instead. Its detection is OpenCV calls that release the GIL and takes
tens of milliseconds a view, so starting spawn workers costs more than it saves: on 12 rendered views (rough, on a
shared Mac) serial / threads / processes took 0.55 / 0.37 / 1.69 s at 24 MP and 0.15 / 0.09 / 1.10 s at 4 MP
(``figures/debug/2026-12-13-charuco-set-detection-pool/README.md``). Each thread task builds its own detector:
OpenCV's detector objects are not documented thread-safe.
"""

from __future__ import annotations

import multiprocessing
import pickle
from concurrent.futures import (
    Executor,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
)
from concurrent.futures.process import BrokenProcessPool
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import psutil

from pivtools_gui.utils.worker_pool import (
    get_max_workers,
    get_worker_payload,
    payload_worker_initializer,
)

from ..board_setup import BoardParams, build_detector
from .base import DetectionResult
from .charuco import CharucoParams

# Memory one running detection takes, bytes. Measured on 14 views of a 5312 x 4600 uint16 Type 7 board (Apple M4,
# figures/debug/2026-12-12-dot-detection-threads/bench_set.jsonl): the peak resident memory of the process tree
# less the parent's (775 MB, which holds the images) was 1.45 GB on 1 worker, 1.37 GB per worker on 2 and 1.10 GB
# per worker on 4, each including the worker's own interpreter and imports (about 0.14 GB idle). A smaller image
# needs less, so on a smaller camera this reserves more than a detection uses; it only caps the workers when free
# memory is short.
DETECTION_WORKER_BYTES = int(1.2 * 2**30)

# Spawn on every OS (see the module docstring).
_SPAWN = multiprocessing.get_context("spawn")

# Callback fired in the calling process as each view's result lands: (view index, views done, views in the set).
OnView = Callable[[int, int, int], None]


class ViewDetectionFailed(RuntimeError):
    """A view's detection raised: ``view`` names it, the message carries the real exception's type and message,
    and the exception itself is chained (``__cause__``)."""

    def __init__(self, view: str, exc: BaseException) -> None:
        super().__init__(f"{view}: {type(exc).__name__}: {exc}")
        self.view = view


class DetectionPoolBroken(RuntimeError):
    """A detection worker process stopped without answering (killed, out of memory, a crash in compiled code)."""


# Every fault :func:`detect_set` raises for a view or a worker. Each route and CLI command that calls it answers
# these in its own error shape (a route's ``{success: false, error}``, a command's ``SystemExit``), the message
# naming the view; being RuntimeErrors, an ``OSError``/``ValueError`` clause does not catch them.
DETECTION_FAULTS = (ViewDetectionFailed, DetectionPoolBroken)


def available_memory_bytes() -> int:
    """Memory the system can give processes now without swapping (``psutil.virtual_memory().available``)."""
    return int(psutil.virtual_memory().available)


def detection_workers(n_views: int, available_bytes: int) -> int:
    """Workers for a set of ``n_views``: the worker knob (``processing.post_processing_workers``, capped at the view
    count, :func:`~pivtools_gui.utils.worker_pool.get_max_workers`), and no more whole detections than
    ``available_bytes`` holds at :data:`DETECTION_WORKER_BYTES` each; at least one."""
    by_memory = max(1, int(available_bytes) // DETECTION_WORKER_BYTES)
    return min(get_max_workers(n_views), by_memory)


def _detect_view(board: str, params: BoardParams, image: np.ndarray) -> DetectionResult:
    """One view's detection by a detector built for it."""
    return build_detector(board, params).detect(image)


def _pooled_view(image: np.ndarray) -> DetectionResult:
    """Process-pool task: detect one view against the board the worker was given."""
    board, params = get_worker_payload()
    return _detect_view(board, params, image)


def detect_set(
    board: str,
    params: BoardParams,
    images: Sequence[Any],
    names: Sequence[str],
    *,
    on_view: Optional[OnView] = None,
) -> List[DetectionResult]:
    """Detect every view of a set, one :class:`DetectionResult` per image in image order.

    ``board`` and ``params`` are the board backend and params (``board_setup``); ``names`` names each view in a
    failure (``"camera 1 frame 3"``). ``on_view(index, done, total)`` fires in this process as each view's result
    lands, in completion order. A dot board goes on a spawn process pool, a ChArUco board on a thread pool (see the
    module docstring). Raises :class:`ViewDetectionFailed` naming the first view whose detection raised, and
    :class:`DetectionPoolBroken` when a worker process dies.
    """
    if len(images) != len(names):
        raise ValueError(
            f"detect_set: {len(images)} images and {len(names)} names; each view needs its name"
        )
    total = len(images)
    if total == 0:
        return []
    charuco = isinstance(params, CharucoParams)
    workers = (
        get_max_workers(total)
        if charuco
        else detection_workers(total, available_memory_bytes())
    )
    if workers == 1:
        results = []
        for k, image in enumerate(images):
            try:
                results.append(_detect_view(board, params, image))
            except Exception as exc:
                raise ViewDetectionFailed(names[k], exc) from exc
            if on_view is not None:
                on_view(k, k + 1, total)
        return results
    if charuco:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_detect_view, board, params, image): k
                for k, image in enumerate(images)
            }
            return _collect(executor, futures, names, on_view)
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=_SPAWN,
        initializer=payload_worker_initializer,
        initargs=(pickle.dumps((board, params)),),
    ) as executor:
        futures = {
            executor.submit(_pooled_view, image): k for k, image in enumerate(images)
        }
        return _collect(executor, futures, names, on_view)


def _collect(
    executor: Executor,
    futures: Dict[Future, int],
    names: Sequence[str],
    on_view: Optional[OnView],
) -> List[DetectionResult]:
    """Each future's detection in view order (``futures`` maps each to its view index), reporting each as it lands.

    Anything that leaves the collection (a view's failure, ``on_view`` raising, Ctrl-C) cancels the views not started
    and waits for the running ones before it propagates, so no worker is left detecting for a set that has stopped.
    The executor's own exit shuts down without cancelling, which would detect every queued view first.
    """
    total = len(futures)
    results: List[Optional[DetectionResult]] = [None] * total
    done = 0
    try:
        for future in as_completed(futures):
            k = futures[future]
            try:
                results[k] = future.result()
            except BrokenProcessPool as exc:
                lost = [
                    names[i] for i in sorted(futures.values()) if results[i] is None
                ]
                raise DetectionPoolBroken(
                    f"a detection worker process stopped without an answer ({exc}); {done} of {total} views "
                    f"were detected and the set is stopped (views without a result: {', '.join(lost)})"
                ) from exc
            except Exception as exc:
                raise ViewDetectionFailed(names[k], exc) from exc
            done += 1
            if on_view is not None:
                on_view(k, done, total)
    except BaseException:
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    return results  # type: ignore[return-value]
