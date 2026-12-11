"""
Coordinate extraction utilities for PIV data.

Provides centralized coordinate handling used across calibration and plotting modules.
"""

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Tuple

import numpy as np
import scipy.io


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

    def then(self, other: "GridPermutation") -> "GridPermutation":
        """This reordering followed by ``other``, as one reordering.

        ``self.then(other).apply(a)`` equals ``other.apply(self.apply(a))``. Flipping
        the rows and then transposing equals transposing and then flipping the
        columns (and the columns likewise the rows), so ``other``'s transpose moves to
        the front by swapping the two flips already made; the flips commute.
        """
        transpose, flip_rows, flip_cols = (
            self.transpose,
            self.flip_rows,
            self.flip_cols,
        )
        if other.transpose:
            transpose, flip_rows, flip_cols = not transpose, flip_cols, flip_rows
        return GridPermutation(
            transpose=transpose,
            flip_rows=flip_rows != other.flip_rows,
            flip_cols=flip_cols != other.flip_cols,
        )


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


# A calibrated mono run records, beside its coordinates, the permutation each pass was
# laid out with: anything still in the camera's pixel order (the correlation-quality
# channels, which only the uncalibrated files carry) is placed on the saved grid by
# applying it. The variable sits next to ``coordinates`` in coordinates.mat, a struct
# array with one element per pass, each field a 0/1 flag; a pass with no vectors has
# empty fields.
GRID_PERMUTATION_VARIABLE = "grid_permutation"
_PERMUTATION_FLAGS = ("transpose", "flip_rows", "flip_cols")
GRID_PERMUTATION_MISSING = (
    "{path} was made by an older PIVTOOLs: it has no record ({variable}) of how the "
    "calibration laid out the vector grid. Re-apply the calibration."
)
GRID_PERMUTATION_PASS_MISSING = (
    "{path} records no grid layout for pass {pass_idx}, which holds vectors. "
    "Re-apply the calibration."
)


def grid_permutation_record(
    perms: Mapping[int, GridPermutation], n_passes: int
) -> np.ndarray:
    """The ``grid_permutation`` variable to save beside ``coordinates``.

    Args:
        perms: The permutation of each pass that holds vectors, by 0-based pass index.
        n_passes: The number of passes ``coordinates`` holds; the others are empty.

    Raises:
        ValueError: a pass index is outside ``0 .. n_passes - 1``.
    """
    outside = sorted(i for i in perms if not 0 <= i < n_passes)
    if outside:
        raise ValueError(
            f"grid permutations given for passes {outside}, outside the "
            f"{n_passes} passes of the run"
        )
    rec = np.empty((n_passes,), dtype=[(f, object) for f in _PERMUTATION_FLAGS])
    for i in range(n_passes):
        for f in _PERMUTATION_FLAGS:
            rec[f][i] = (
                np.uint8(getattr(perms[i], f))
                if i in perms
                else np.empty((0, 0), dtype=np.uint8)
            )
    return rec


def _flag(
    value: np.ndarray, path: Path, variable: str, pass_idx: int, name: str
) -> bool:
    """One recorded 0/1 flag, or ValueError naming it."""
    v = np.asarray(value).ravel()
    if v.size != 1 or v[0] not in (0, 1):
        raise ValueError(
            f"{path}: {variable} pass {pass_idx} {name} must be 0 or "
            f"1, got {np.asarray(value).tolist()}. Re-apply the calibration."
        )
    return bool(v[0])


def read_grid_permutation(
    coords_path: Path, variable: str = GRID_PERMUTATION_VARIABLE
) -> Dict[int, GridPermutation]:
    """The recorded permutation of each pass of a calibrated mono run.

    Returns ``{pass_idx: GridPermutation}`` (0-based) for every pass the record fills;
    a pass with empty fields (no vectors) is absent. ``variable`` names another copy
    in the same format (the vector transforms keep one from before a transform).

    Raises:
        ValueError: the file has no ``variable`` (made before the record existed,
            :data:`GRID_PERMUTATION_MISSING`), or a recorded flag is not 0 or 1.
    """
    coords_path = Path(coords_path)
    mat = scipy.io.loadmat(str(coords_path), variable_names=[variable])
    if variable not in mat:
        raise ValueError(
            GRID_PERMUTATION_MISSING.format(path=coords_path, variable=variable)
        )
    rec = mat[variable].reshape(-1)
    missing = [f for f in _PERMUTATION_FLAGS if f not in (rec.dtype.names or ())]
    if missing:
        raise ValueError(
            f"{coords_path}: {variable} has no field(s) "
            f"{', '.join(missing)}. Re-apply the calibration."
        )
    out: Dict[int, GridPermutation] = {}
    for i in range(rec.shape[0]):
        if all(np.asarray(rec[f][i]).size == 0 for f in _PERMUTATION_FLAGS):
            continue
        out[i] = GridPermutation(
            **{
                f: _flag(rec[f][i], coords_path, variable, i, f)
                for f in _PERMUTATION_FLAGS
            }
        )
    return out


def require_pass_permutation(
    perms: Mapping[int, GridPermutation], pass_idx: int, coords_path: Path
) -> GridPermutation:
    """The recorded permutation of ``pass_idx``, or ValueError naming the pass."""
    if pass_idx not in perms:
        raise ValueError(
            GRID_PERMUTATION_PASS_MISSING.format(path=coords_path, pass_idx=pass_idx)
        )
    return perms[pass_idx]
