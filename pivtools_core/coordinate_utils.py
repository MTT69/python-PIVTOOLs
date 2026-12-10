"""
Coordinate extraction utilities for PIV data.

Provides centralized coordinate handling used across calibration and plotting modules.
"""

import warnings
from dataclasses import dataclass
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


# ---------------------------------------------------------------------------
# The layout of calibrated vector grids
# ---------------------------------------------------------------------------
#
# Every calibrated output is saved in one of two layouts, chosen from camera 1's own
# calibrated grid (its world x, y laid out like its image):
#
# - camera 1's image, when world +X runs within 45 degrees of camera 1's horizontal:
#   row 0 is the top of camera 1's image and column 0 its left edge, whichever way the
#   world axes point in it;
# - the world axes, when +X runs nearer camera 1's vertical (the frame is turned about a
#   quarter turn): x ascends along the columns and row 0 holds the largest y, so the
#   field plots as camera 1's picture turned a quarter turn.
#
# The switch is at 45 degrees, compared on the median steps of world x along camera 1's
# columns and down its rows. At exactly 45 degrees (equal steps) the image layout holds.


@dataclass(frozen=True)
class GridLayout:
    """How a calibrated vector grid is laid out in its saved arrays.

    Attributes:
        turned: The world-axes layout: world +X runs nearer camera 1's vertical than
            its horizontal, so the arrays are camera 1's picture turned a quarter turn.
            False is camera 1's image layout.
        x_ascending: World x increases along the columns.
        y_ascending: World y increases down the rows.
    """

    turned: bool
    x_ascending: bool
    y_ascending: bool


# The world-axes layout has one fixed orientation: x ascending along the columns and
# row 0 at the largest y, so the plot has +X to the right and +Y up.
WORLD_AXES_LAYOUT = GridLayout(turned=True, x_ascending=True, y_ascending=False)


def _grid_pair(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``x`` and ``y`` as two equal float 2-D grids of at least 2x2, or ValueError."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or x.shape != y.shape or min(x.shape) < 2:
        raise ValueError(
            "camera 1's world grid must be two equal 2-D arrays of at least 2x2 "
            f"points, got x {x.shape} and y {y.shape}"
        )
    return x, y


def _median_steps(v: np.ndarray) -> Tuple[float, float]:
    """Median step of ``v`` along its columns and down its rows over finite neighbours
    (NaN when an axis has none)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices -> NaN
        return (
            float(np.nanmedian(np.diff(v, axis=1))),
            float(np.nanmedian(np.diff(v, axis=0))),
        )


def _direction(step: float, name: str, steps: str) -> bool:
    """Whether ``step`` is positive; ValueError when it gives no direction."""
    if not np.isfinite(step) or step == 0.0:
        raise ValueError(
            f"camera 1's calibrated grid gives world {name} no direction {steps}; "
            "the output grid cannot be laid out"
        )
    return step > 0.0


def _steps_text(x: np.ndarray, y: np.ndarray) -> str:
    dx_cols, dx_rows = _median_steps(x)
    dy_cols, dy_rows = _median_steps(y)
    return (
        f"(median steps: x {dx_cols:+.4g} along columns, {dx_rows:+.4g} down rows; "
        f"y {dy_cols:+.4g} along columns, {dy_rows:+.4g} down rows)"
    )


def grid_layout(x: np.ndarray, y: np.ndarray) -> GridLayout:
    """The saved layout of every calibrated grid, read from camera 1's own grid.

    ``x`` and ``y`` are world coordinates laid out like camera 1's image (row 0 at the
    top, column 0 at the left): camera 1's calibrated PIV grid, or a saved grid already
    in the layout (a merger reads camera 1's saved output, which gives the same
    layout back). A mono run of another camera has only its own image, so it reads its
    own camera's grid the same way. The median steps over finite neighbours decide, so
    a few non-finite points (rays that miss the sheet) do not.

    World +X running nearer camera 1's vertical (its median step down the rows larger
    in size than along the columns) gives the world-axes layout
    (``WORLD_AXES_LAYOUT``); otherwise, including the exact 45 degree tie, camera 1's
    image layout, each axis ordered the way it runs across the image.

    Args:
        x: 2-D world x, shape ``(H, W)``, laid out like camera 1's image.
        y: 2-D world y, the same shape.

    Raises:
        ValueError: the arrays are not two equal 2-D grids of at least 2x2, or in the
            image layout world x along the columns or y down the rows does not change,
            so the grid gives no direction (the message gives the median steps).
    """
    x, y = _grid_pair(x, y)
    dx_cols, dx_rows = _median_steps(x)
    if abs(dx_rows) > abs(dx_cols):
        return WORLD_AXES_LAYOUT
    steps = _steps_text(x, y)
    _, dy_rows = _median_steps(y)
    return GridLayout(
        turned=False,
        x_ascending=_direction(dx_cols, "x along its columns", steps),
        y_ascending=_direction(dy_rows, "y down its rows", steps),
    )


def layout_meshgrid(
    xs: np.ndarray, ys: np.ndarray, layout: GridLayout
) -> Tuple[np.ndarray, np.ndarray]:
    """World (X, Y) meshgrids of a regular world lattice in ``layout``.

    Every calibrated vector grid built on a regular world lattice (stereo
    reconstruction, multi-camera merge) uses this: x along the columns and y down the
    rows, each ordered as ``layout`` says (:func:`grid_layout`).

    Args:
        xs: 1-D world x positions, any order.
        ys: 1-D world y positions, any order.
        layout: The saved layout.

    Returns:
        ``(X, Y)``, each of shape ``(len(ys), len(xs))``.
    """
    x = np.sort(np.asarray(xs, dtype=np.float64).ravel())
    y = np.sort(np.asarray(ys, dtype=np.float64).ravel())
    if not layout.x_ascending:
        x = x[::-1]
    if not layout.y_ascending:
        y = y[::-1]
    return np.meshgrid(x, y, indexing="xy")


@dataclass(frozen=True)
class GridPermutation:
    """The reordering that takes an array laid out like camera 1's image to its saved
    layout: an optional transpose, then optional flips of the rows and the columns."""

    transpose: bool
    flip_rows: bool
    flip_cols: bool

    def apply(self, a: np.ndarray) -> np.ndarray:
        """``a`` (2-D, camera 1's image layout) in the saved layout."""
        a = np.asarray(a)
        if a.ndim != 2:
            raise ValueError(f"a grid field must be 2-D, got shape {a.shape}")
        if self.transpose:
            a = a.T
        if self.flip_rows:
            a = a[::-1, :]
        if self.flip_cols:
            a = a[:, ::-1]
        return np.ascontiguousarray(a)


IDENTITY_PERMUTATION = GridPermutation(
    transpose=False, flip_rows=False, flip_cols=False
)


def camera_grid_permutation(
    x: np.ndarray, y: np.ndarray, turned: bool
) -> GridPermutation:
    """The permutation that lays a grid kept in its camera's pixel order out as saved.

    A mono run keeps its camera's PIV pixel grid, which is already in the image layout,
    so that layout needs no change. In the world-axes layout (``turned``, from
    :func:`grid_layout` of the run's grid) the arrays are transposed, so x runs along
    the columns, then flipped so x ascends along the columns and y descends down the
    rows (``WORLD_AXES_LAYOUT``). ``turned`` is passed in so every pass of a run takes
    the one decision.

    Raises:
        ValueError: the arrays are not two equal 2-D grids of at least 2x2, or, turned,
            x along the new columns or y down the new rows gives no direction.
    """
    x, y = _grid_pair(x, y)
    if not turned:
        return IDENTITY_PERMUTATION
    steps = _steps_text(x, y)
    _, dx_rows = _median_steps(x)
    dy_cols, _ = _median_steps(y)
    return GridPermutation(
        transpose=True,
        flip_rows=_direction(dy_cols, "y along its columns", steps),
        flip_cols=not _direction(dx_rows, "x down its rows", steps),
    )
