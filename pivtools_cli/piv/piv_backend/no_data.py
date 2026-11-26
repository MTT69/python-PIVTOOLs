"""Pixels with no data, from the pixel mask to the correlators.

A pixel has no data when it lies under the pixel mask, or when the image warp
samples it from outside the frame. Both correlators carry no-data pixels as NaN
in their float32 image copies: NaN is written under the mask just before the
warp (and before the first pass, which has no warp), the warp itself returns
NaN for a sample point outside the frame and wherever its stencil covers a NaN,
and the C window preparation leaves every NaN pixel out of both windows of a
pair. No NaN reaches the FFT or returns to Python.

The pipeline's pixel mask still zeroes the masked pixels before the
preprocessing filters run; the validity map only marks them as no data for the
correlation.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

MAX_MISSING_FRACTION = 0.25
"""Largest fraction of a window's pixels that may have no data in either frame.

A window with more missing pixels is not correlated: its vector is dropped with
its own reason code. Below the limit the vector is reported at the window
centre, although its valid pixels' centroid sits off the centre; in a velocity
gradient that leaves a position bias of the gradient times the centroid shift,
and fewer particles add noise. A quarter of the window bounds both. Fixed, not
a setting.
"""


def pixel_validity_map(pixel_mask: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """The (H, W) bool map of pixels with data, True = data, from the pixel mask.

    Parameters
    ----------
    pixel_mask : ndarray of bool, shape (H, W), or None
        True under the mask; None when masking is off.

    Returns
    -------
    ndarray of bool or None
        ``~pixel_mask`` as a C-contiguous array, or None when there is no mask
        (every pixel inside the frame has data).
    """
    if pixel_mask is None:
        return None
    mask = np.asarray(pixel_mask)
    if mask.dtype != np.bool_ or mask.ndim != 2:
        raise ValueError(
            f"the pixel mask must be a 2-D bool array, got {mask.ndim}-D {mask.dtype}"
        )
    return np.ascontiguousarray(~mask)


def write_no_data(images: np.ndarray, valid: Optional[np.ndarray]) -> None:
    """Write NaN into every pixel without data, in place, in every frame.

    Parameters
    ----------
    images : ndarray of float32, shape (N, H, W)
        Frames to mark; modified in place.
    valid : ndarray of bool, shape (H, W), or None
        Pixels with data (``pixel_validity_map``); None leaves ``images`` as is.
    """
    if valid is None:
        return
    if images.dtype != np.float32 or images.ndim != 3:
        raise ValueError(
            f"no-data pixels are written into (N, H, W) float32 frames, got "
            f"{images.ndim}-D {images.dtype}"
        )
    if valid.shape != images.shape[1:]:
        raise ValueError(
            f"the validity map is {valid.shape} but the frames are {images.shape[1:]}"
        )
    images[:, ~valid] = np.nan


def mean_over_frames_with_data(total: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Per-pixel mean image: ``total / count``, NaN where no frame has data.

    Parameters
    ----------
    total : ndarray, shape (H, W)
        Sum of the frames over those with data at each pixel.
    count : ndarray of int, shape (H, W)
        Number of frames with data at each pixel.

    Returns
    -------
    ndarray of float32, shape (H, W)
    """
    if total.shape != count.shape:
        raise ValueError(
            f"warp sum {total.shape} and its count {count.shape} differ in shape"
        )
    out = np.full(total.shape, np.nan, dtype=np.float32)
    np.divide(total, count, out=out, where=count > 0, casting="unsafe")
    return out


def require_finite_frames(*stacks: np.ndarray) -> None:
    """Refuse frames handed to a correlator that hold a non-finite pixel.

    Pixels without data come only from the mask (written by ``write_no_data``)
    and from the warp; a NaN or Inf in the preprocessed frames is a fault of a
    preprocessing step, never a pixel to leave out silently.

    Raises
    ------
    ValueError
        Naming how many pixels are not finite.
    """
    bad = sum(int(np.count_nonzero(~np.isfinite(s))) for s in stacks)
    if bad:
        raise ValueError(
            f"{bad} pixel(s) of the preprocessed frames are not finite (NaN or Inf). "
            "A preprocessing step produced them; check the filters. Pixels without "
            "data come only from the mask and the warp."
        )
