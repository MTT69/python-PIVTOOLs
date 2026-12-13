"""Compare a dot detection with a frozen one label by label, within bounds measured between two machines.

The detector returns its marks in the order of its own internal grid key, and that order differs between machines
on the same code with the same labels: the Mac (numpy 2.2.6, OpenCV 4.14.0) returns every one of the 14 labelled
real views of ``dot_detector_oracle.npz`` in an order other than the Windows machine that froze it, at commit
1c73a6dc (green on Windows on 11 Dec) as at later commits. So marks are matched by their label (two drawing
indices, lattice, level), never by row. Whether the detector should return a fixed order is an open decision, not
the tests'.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Bounds for the same code on another machine, measured label-matched between dot_detector_oracle.npz (frozen on
# Windows) and the Mac on its 14 labelled real views, at commits 1c73a6dc and 0b7cff1b alike.
# Centres: worst 2.09e-8 px (bailey_c2_v5); the bound is about 2.4 times it.
CENTRE_TOL_PX = 5e-8
# Sigma: worst 8.75e-5 px, a relative 3.4e-3, on the two saturated Merle views (merle_c2_v2, merle_c2_v4); every
# other view is within 3.6e-10 px. The outline fit's residual variance divides by its band pixel count, and in a
# saturated plateau some pixels' float32 blurred gradient is exactly 0 on one machine and a rounding residue on
# another: such a pixel weighs nothing in the centre but counts in the divisor. The bound is about 1.5 times it.
SIGMA_RTOL = 5e-3

Label = tuple[int, int, str, int]


def labels(index: Any, lattice: Any, level: Any) -> list[Label]:
    """Each mark's label (its two drawing indices, lattice, level), in row order; a label held twice fails."""
    found = [
        (int(i[0]), int(i[1]), str(a), int(b))
        for i, a, b in zip(np.asarray(index), lattice, level, strict=True)
    ]
    assert len(set(found)) == len(found), "a label is held by two marks"
    return found


def frozen_order(
    det: Any, index: Any, lattice: Any, level: Any, name: str
) -> list[int]:
    """The rows of ``det`` in the frozen marks' order, once the two label sets are shown identical."""
    found = labels(det.index, det.lattice, det.level)
    frozen = labels(index, lattice, level)
    missing = sorted(set(frozen) - set(found))
    extra = sorted(set(found) - set(frozen))
    assert not missing and not extra, (
        f"{name}: labels differ; frozen but not found {missing}, found but not frozen {extra}"
    )
    row_of = {label: i for i, label in enumerate(found)}
    return [row_of[label] for label in frozen]
