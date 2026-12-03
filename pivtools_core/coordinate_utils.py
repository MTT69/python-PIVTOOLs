"""
Coordinate extraction utilities for PIV data.

Provides centralized coordinate handling used across calibration and plotting modules.
"""

import warnings
from typing import Tuple

import numpy as np


def extract_coordinates(coords: np.ndarray, run: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract x, y coordinates for a given run from a coordinates structure.

    Handles both multi-run (object array) and single-run coordinate structs,
    as typically found in MATLAB .mat files from PIV processing.

    Args:
        coords: Coordinates array from scipy.io.loadmat.
            May be a numpy object array (for multi-run data) or a single struct.
        run: 1-based run number to extract coordinates for.

    Returns:
        Tuple of (x, y) coordinate arrays as numpy arrays.

    Raises:
        ValueError: If run is out of range for multi-run data,
            or if run != 1 for single-run data.

    Example:
        >>> mat = loadmat("coordinates.mat", struct_as_record=False, squeeze_me=True)
        >>> coords = mat["coordinates"]
        >>> x, y = extract_coordinates(coords, run=1)
    """
    if isinstance(coords, np.ndarray) and coords.dtype == object:
        # Multi-run case: coords is an object array
        max_coords_runs = coords.size
        if run < 1 or run > max_coords_runs:
            raise ValueError(f"run out of range for coordinates (1..{max_coords_runs})")
        c_el = coords[run - 1]
        cx, cy = np.asarray(c_el.x), np.asarray(c_el.y)
    else:
        # Single-run case: coords is a single struct
        if run != 1:
            raise ValueError("coordinates contains a single run; use run=1")
        c_el = coords
        cx, cy = np.asarray(c_el.x), np.asarray(c_el.y)
    return cx, cy


def extract_coordinate_bounds(
    coords: np.ndarray, run: int
) -> Tuple[float, float, float, float]:
    """
    Extract coordinate bounds (xmin, xmax, ymin, ymax) for a run.

    Useful for determining plot limits and validating data ranges.

    Args:
        coords: Coordinates array from scipy.io.loadmat.
        run: 1-based run number.

    Returns:
        Tuple of (xmin, xmax, ymin, ymax) as floats.

    Example:
        >>> xmin, xmax, ymin, ymax = extract_coordinate_bounds(coords, run=1)
        >>> ax.set_xlim(xmin, xmax)
    """
    x, y = extract_coordinates(coords, run)
    return (
        float(np.nanmin(x)),
        float(np.nanmax(x)),
        float(np.nanmin(y)),
        float(np.nanmax(y)),
    )


def get_num_coordinate_runs(coords: np.ndarray) -> int:
    """
    Get the number of runs in a coordinates structure.

    Args:
        coords: Coordinates array from scipy.io.loadmat.

    Returns:
        Number of runs (1 for single-run data, >1 for multi-run).
    """
    if isinstance(coords, np.ndarray) and coords.dtype == object:
        return coords.size
    return 1


def image_axis_directions(x: np.ndarray, y: np.ndarray) -> Tuple[bool, bool]:
    """Which way world +X and +Y run across camera 1's image, read from its own grid.

    ``x`` and ``y`` are world coordinates laid out like camera 1's image (row 0 at the
    top, column 0 at the left): a mono run's calibrated PIV grid, or any grid already
    in that layout. The world frame is the user's (clicks, a preset's fiducials or the
    image-anchored default), so +Y can point image-up or image-down; this reads which.
    The median step along each axis decides, so a few non-finite points (rays that miss
    the sheet) do not.

    A world frame turned near a quarter turn in camera 1's image has +X running down
    the image, so no row and column order reads like camera 1's view, and the sign of
    a near-zero step would be noise that could flip the layout between calibrations.
    Such a frame is refused by name: world +X closer to the image's vertical than its
    horizontal, or +Y closer to its horizontal than its vertical.

    Args:
        x: 2-D world x, shape ``(H, W)``, laid out like camera 1's image.
        y: 2-D world y, the same shape.

    Returns:
        ``(x_increases_right, y_increases_down)``.

    Raises:
        ValueError: the frame is turned a quarter turn in camera 1's image (the message
            names the axis and gives both axes' median steps), or ``x`` and ``y`` do not
            change across the grid, so it gives no direction.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or x.shape != y.shape or min(x.shape) < 2:
        raise ValueError(
            "camera 1's world grid must be two equal 2-D arrays of at least 2x2 "
            f"points, got x {x.shape} and y {y.shape}"
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices -> NaN below
        dx_cols = float(np.nanmedian(np.diff(x, axis=1)))
        dx_rows = float(np.nanmedian(np.diff(x, axis=0)))
        dy_rows = float(np.nanmedian(np.diff(y, axis=0)))
        dy_cols = float(np.nanmedian(np.diff(y, axis=1)))
    steps = (
        f"(median steps: x {dx_cols:+.4g} along columns, {dx_rows:+.4g} down rows; "
        f"y {dy_cols:+.4g} along columns, {dy_rows:+.4g} down rows)"
    )
    turned = None
    if abs(dx_rows) > abs(dx_cols):
        turned = "world +X runs along camera 1's vertical"
    elif abs(dy_cols) > abs(dy_rows):
        turned = "world +Y runs along camera 1's horizontal"
    if turned is not None:
        raise ValueError(
            f"{turned}; click the frame with +X along the image's horizontal {steps}"
        )
    for name, step in (("x along its columns", dx_cols), ("y down its rows", dy_rows)):
        if not np.isfinite(step) or step == 0.0:
            raise ValueError(
                f"camera 1's calibrated grid gives world {name} no direction {steps}; "
                "the output grid cannot be laid out like camera 1's image"
            )
    return dx_cols > 0.0, dy_rows > 0.0


def image_order_meshgrid(
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    x_increases_right: bool,
    y_increases_down: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """World (X, Y) meshgrids laid out like camera 1's image: row 0 at the top.

    Every calibrated vector grid built on a regular world lattice (stereo
    reconstruction, multi-camera merge) uses this layout: x along the columns and y
    down the rows, each ordered the way that axis runs across camera 1's image
    (:func:`image_axis_directions`). Row 0 is the top of camera 1's view and column 0
    its left edge, whichever way the world frame's +Y points, so the results viewer
    plots the array without flipping.

    Args:
        xs: 1-D world x positions, any order.
        ys: 1-D world y positions, any order.
        x_increases_right: World +X runs toward camera 1's image right.
        y_increases_down: World +Y runs toward camera 1's image bottom.

    Returns:
        ``(X, Y)``, each of shape ``(len(ys), len(xs))``.
    """
    x = np.sort(np.asarray(xs, dtype=np.float64).ravel())
    y = np.sort(np.asarray(ys, dtype=np.float64).ravel())
    if not x_increases_right:
        x = x[::-1]
    if not y_increases_down:
        y = y[::-1]
    return np.meshgrid(x, y, indexing="xy")
