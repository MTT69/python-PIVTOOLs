"""Views that record when a detection worker starts them and hold until the test releases them.

A process-pool worker cannot see the test's monkeypatches or memory, so a view says it was started by leaving a
marker file, and waits for a release file the test writes. Unpickling the stand-in in the worker is the moment the
worker takes the view, so the marker count is the number of views a worker started.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np

# How often a held view looks for the release file, seconds. Long beside the few microseconds between the test
# writing the release and the pool cancelling, so a released view cannot finish and let a worker take another view
# inside that gap.
POLL_S = 0.05
# A held view gives up after this long, seconds, and its detection raises, so a test whose release never comes fails
# instead of hanging. Never reached when the test runs as designed.
HOLD_LIMIT_S = 60.0
# The detector refuses this blank view at once: no pixel noise to measure.
BLANK_SIDE_PX = 64


def started_view(marks: str, k: int, release: str) -> np.ndarray:
    """Mark view ``k`` started in ``marks``, wait for the ``release`` file (none when empty), return a blank view."""
    Path(marks, f"view-{k}").touch()
    held_since = time.monotonic()
    while release and not Path(release).exists():
        if time.monotonic() - held_since > HOLD_LIMIT_S:
            raise TimeoutError(f"view {k} was never released ({release} not written)")
        time.sleep(POLL_S)
    return np.zeros((BLANK_SIDE_PX, BLANK_SIDE_PX), np.uint16)


class GatedView:
    """Stands in for an image sent to a detection worker: the worker's unpickling runs :func:`started_view`."""

    def __init__(self, marks: Path, k: int, release: Optional[Path]) -> None:
        self.marks, self.k, self.release = str(marks), k, str(release or "")

    def __reduce__(self):
        return (started_view, (self.marks, self.k, self.release))


def started(marks: Path) -> int:
    """Views a worker started, by their marker files."""
    return len(list(Path(marks).glob("view-*")))
