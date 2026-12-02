"""The CLAHE tile grid runs as written, read [rows, columns] like every other size.

``tile_grid_size`` used to pass through the kernel code's bump to odd, so [8, 8]
ran as 9 x 9 tiles without a word. A tile is a block with its own histogram, not
a kernel with a centre pixel, so any whole count is legal and none is changed.

Every size in config.yaml is [height, width]; OpenCV's ``createCLAHE`` takes its
``tileGridSize`` as (columns, rows). The filter swaps the pair before handing it
over, so the user writes rows first here as everywhere else.
"""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np
import pytest

from pivtools_cli.processing import dask_pipeline
from pivtools_cli.processing.dask_pipeline import _apply_spatial_filters_numpy

# Above any histogram bin count here, so contrast limiting never clips and each
# tile is equalised in full (the test reads where the tiles split, not the limit).
_NO_CLIPPING = 100.0


def _clahe(grid) -> List[dict]:
    return [{"type": "clahe", "clip_limit": _NO_CLIPPING, "tile_grid_size": grid}]


@pytest.mark.parametrize(
    "grid, handed_to_opencv",
    [([8, 8], (8, 8)), ([3, 8], (8, 3)), ([8, 3], (3, 8)), (6, (6, 6))],
)
def test_the_tile_grid_reaches_opencv_unchanged_as_columns_then_rows(
    monkeypatch: pytest.MonkeyPatch, grid, handed_to_opencv: Tuple[int, int]
):
    seen = []
    real = cv2.createCLAHE

    def recording(*, clipLimit, tileGridSize):
        seen.append(tuple(tileGridSize))
        return real(clipLimit=clipLimit, tileGridSize=tileGridSize)

    monkeypatch.setattr(dask_pipeline.cv2, "createCLAHE", recording)
    block = np.random.default_rng(0).random((1, 2, 64, 64), dtype=np.float32)
    _apply_spatial_filters_numpy(block, _clahe(grid))
    assert seen == [handed_to_opencv]


def _half_dark_block() -> np.ndarray:
    """One frame pair, the top half dim and the bottom half bright."""
    rng = np.random.default_rng(1)
    frame = np.empty((256, 256), np.float32)
    frame[:128] = rng.uniform(0, 100, (128, 256))
    frame[128:] = rng.uniform(100, 200, (128, 256))
    return np.stack([frame, frame.copy()])[None]


def _half_gap(grid) -> float:
    """Bottom-half mean minus top-half mean after CLAHE with ``grid``."""
    out = _apply_spatial_filters_numpy(_half_dark_block(), _clahe(grid))[0, 0]
    return float(out[128:].mean() - out[:128].mean())


def test_the_first_tile_count_splits_the_image_rows():
    """Two tiles down the rows equalise the dim and bright halves on their own,
    closing most of their gap; two tiles across the columns leave it open."""
    rows_split = _half_gap([2, 1])
    columns_split = _half_gap([1, 2])
    assert rows_split < 0.5 * columns_split
