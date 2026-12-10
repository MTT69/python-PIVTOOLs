"""
Pure transformation functions for PIV vector fields.

This module contains the low-level transformation operations that can be
applied to piv_result and coordinate data. Functions are designed to be
picklable for use with multiprocessing.

Supported transformations:
- flip_ud: Flip data vertically (upside down)
- flip_lr: Flip data horizontally (left-right)
- rotate_90_cw: Rotate 90 degrees clockwise
- rotate_90_ccw: Rotate 90 degrees counter-clockwise
- rotate_180: Rotate 180 degrees
- swap_ux_uy: Swap ux and uy velocity components
- invert_ux_uy: Negate ux and uy velocity components

Parametric transformations (require :factor suffix, e.g., "scale_velocity:1000"):
- scale_velocity: Multiply ux, uy, uz by factor (for unit conversions like m/s to mm/s)
- scale_coords: Multiply x, y coordinates by factor (for unit conversions like m to mm)
"""

import copy
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, TypedDict

import numpy as np
from loguru import logger
from scipy.io import loadmat, savemat

from pivtools_core.atomic_write import write_atomically
from pivtools_core.coordinate_utils import (
    GRID_PERMUTATION_VARIABLE,
    IDENTITY_PERMUTATION,
    GridPermutation,
    extract_coordinates,
    grid_permutation_record,
    read_grid_permutation,
)
from pivtools_core.vector_loading import is_run_valid

# =============================================================================
# Constants
# =============================================================================

COORDINATES_FILENAME = "coordinates.mat"

# The frame .mat key holding the transformations applied to it since its backup.
PENDING_KEY = "pending_transformations"
LOADMAT_OPTIONS = {"struct_as_record": False, "squeeze_me": True}

# A calibrated mono run's coordinates.mat records how its grid is ordered relative to
# the camera's pixels (coordinate_utils.GRID_PERMUTATION_VARIABLE), so fields kept in
# pixel order (the correlation-quality maps) are placed on the right vectors. A flip
# or rotation reorders the grid again and is composed into that record; the copy from
# before a frame's first transform is kept beside ``coordinates_original`` so clearing
# the transform restores it.
GRID_PERMUTATION_BACKUP = f"{GRID_PERMUTATION_VARIABLE}_original"
_GRID_RECORD_KEYS = (GRID_PERMUTATION_VARIABLE, GRID_PERMUTATION_BACKUP)

# The reordering each flip and rotation applies to every grid field in
# apply_transformation_to_piv_result. np.flipud flips the rows and np.fliplr the
# columns. A clockwise np.rot90 transposes then flips the columns, an anticlockwise
# one transposes then flips the rows, and a half turn flips both. The other
# transformations move no vector between nodes.
GRID_TRANSFORMS: Dict[str, GridPermutation] = {
    "flip_ud": GridPermutation(transpose=False, flip_rows=True, flip_cols=False),
    "flip_lr": GridPermutation(transpose=False, flip_rows=False, flip_cols=True),
    "rotate_90_cw": GridPermutation(transpose=True, flip_rows=False, flip_cols=True),
    "rotate_90_ccw": GridPermutation(transpose=True, flip_rows=True, flip_cols=False),
    "rotate_180": GridPermutation(transpose=False, flip_rows=True, flip_cols=True),
}
GRID_RECORD_PASS_MISSING = (
    "{path}: the grid layout record has no pass {pass_idx}, whose coordinates were "
    "transformed. Re-apply the calibration."
)


# =============================================================================
# TypedDict Return Types
# =============================================================================


class TransformResult(TypedDict, total=False):
    """Return type for single-frame transform operations."""

    success: bool
    has_original: bool
    pending_transformations: List[str]
    error: str


class TransformAllResult(TypedDict, total=False):
    """Return type for batch transform operations."""

    success: bool
    total_frames: int
    total_cameras: int
    elapsed_time: float
    error: str


# =============================================================================
# Mat File Helpers
# =============================================================================


def load_mat_for_transform(mat_file: Path) -> dict:
    """
    Load mat file with standardized options for transform operations.

    Args:
        mat_file: Path to the .mat file

    Returns:
        Dictionary containing mat file contents
    """
    return loadmat(str(mat_file), **LOADMAT_OPTIONS)


def pending_transformations_to_saveable(names: List[str]) -> np.ndarray:
    """``names`` as an object array, which savemat writes as a MATLAB cell array.

    A plain list of strings is written as a char matrix, padding each name with
    spaces to the longest one, so 'flip_ud' would read back as 'flip_ud   '. A
    cell array keeps every name exactly as written.
    """
    cell = np.empty(len(names), dtype=object)
    cell[:] = list(names)
    return cell


def _pending_names(value: Any, source: Any) -> List[str]:
    """The names in a pending list as :data:`LOADMAT_OPTIONS` reads it back.

    A cell array reads as an object array of str, or as the str itself when it
    holds one name (``squeeze_me``); an empty one as an empty array. A list of
    str is a list built in memory before it is saved.

    Raises:
        ValueError: ``value`` is a text array (the padded char matrix a plain
            list of strings is saved as, which earlier PIVTOOLs versions wrote),
            or anything else that is not a list of names. The message names
            ``source`` and, for a text array, the fix.
    """
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(n, str) for n in value):
        return list(value)
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return []
        if value.dtype == object and all(isinstance(n, str) for n in value.flat):
            return [str(n) for n in value.flat]
        if value.dtype.kind == "U":
            raise ValueError(
                f"{source}: {PENDING_KEY} is saved as a text array, which pads "
                "the shorter names with spaces, so the transformations applied "
                "to this frame cannot be read exactly. Press Clear Transforms "
                "on this frame in the vector viewer, then apply the "
                "transformations again."
            )
    raise ValueError(
        f"{source}: {PENDING_KEY} must be a list of transformation names, got {value!r}"
    )


def read_pending_transformations(mat: Dict, mat_file: Path) -> List[str]:
    """The transformations applied to a frame since its backup, exactly as saved.

    Args:
        mat: The frame's .mat as :func:`load_mat_for_transform` reads it.
        mat_file: The file, for the messages.

    Returns:
        The names in order; empty when the frame holds none.

    Raises:
        ValueError: the list cannot be read exactly (:func:`_pending_names`), or
            holds a name that is no transformation; the message names the file.
    """
    if PENDING_KEY not in mat:
        return []
    names = _pending_names(mat[PENDING_KEY], mat_file)
    is_valid, error = validate_transformations(names, allow_empty=True)
    if not is_valid:
        raise ValueError(f"{mat_file}: {PENDING_KEY} holds {error}")
    return names


def save_mat_from_transform(mat_file: Path, mat_dict: dict) -> None:
    """
    Save mat file with compression using atomic write to prevent corruption.

    Uses a write-to-temp-then-rename pattern to ensure the original file
    is not corrupted if the process is interrupted during save.

    Args:
        mat_file: Path to save the .mat file
        mat_dict: Dictionary to save
    """

    def dump(path: Path) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            savemat(path, mat_dict, oned_as="row", do_compression=True)

    write_atomically(Path(mat_file), dump)


def coords_to_structured_array(coords: np.ndarray) -> np.ndarray:
    """
    Convert coordinates loaded with struct_as_record=False back to structured array.

    scipy.io.loadmat with struct_as_record=False creates Python objects with
    .x and .y attributes. savemat() interprets these as cell arrays.
    This function converts them back to proper MATLAB struct arrays.

    Args:
        coords: Coordinates array (object array of structs or single struct)

    Returns:
        Structured numpy array with dtype=[('x', object), ('y', object)]
    """
    dtype = [("x", object), ("y", object)]

    if isinstance(coords, np.ndarray) and coords.dtype == object:
        # Multi-run case: iterate through object array
        num_runs = coords.size
        coords_struct = np.empty((num_runs,), dtype=dtype)
        for i in range(num_runs):
            coords_struct["x"][i] = np.asarray(coords[i].x)
            coords_struct["y"][i] = np.asarray(coords[i].y)
        return coords_struct
    else:
        # Single-run case
        coords_struct = np.empty((1,), dtype=dtype)
        coords_struct["x"][0] = np.asarray(coords.x)
        coords_struct["y"][0] = np.asarray(coords.y)
        return coords_struct


# Standard PIV result fields that may exist in a piv_result struct
PIV_RESULT_FIELDS = [
    "ux",
    "uy",
    "b_mask",
    "nan_mask",
    "win_ctrs_x",
    "win_ctrs_y",
    "peak_mag",
    "peak_choice",
    "n_windows",
    "predictor_field",
    "window_size",
]


def piv_result_to_structured_array(piv_result: np.ndarray) -> np.ndarray:
    """
    Convert piv_result loaded with struct_as_record=False back to structured array.

    scipy.io.loadmat with struct_as_record=False creates Python objects with
    attributes like .ux, .uy, etc. savemat() interprets these as cell arrays.
    This function converts them back to proper MATLAB struct arrays.

    Args:
        piv_result: PIV result array (object array of structs or single struct)

    Returns:
        Structured numpy array compatible with MATLAB struct format
    """
    # Determine which fields exist by checking the first element
    if isinstance(piv_result, np.ndarray) and piv_result.dtype == object:
        sample = piv_result.flat[0] if piv_result.size > 0 else None
        num_runs = piv_result.size
    else:
        sample = piv_result
        num_runs = 1

    if sample is None:
        # Return empty struct with standard fields
        dtype = [(f, object) for f in PIV_RESULT_FIELDS]
        return np.empty((0,), dtype=dtype)

    # Build dtype from fields that actually exist on the object
    existing_fields = []
    for field in PIV_RESULT_FIELDS:
        if hasattr(sample, field):
            existing_fields.append(field)

    # Also check for any additional fields not in standard list
    if hasattr(sample, "_fieldnames"):
        for field in sample._fieldnames:
            if field not in existing_fields:
                existing_fields.append(field)

    dtype = [(f, object) for f in existing_fields]
    piv_struct = np.empty((num_runs,), dtype=dtype)

    # Copy data from each run
    if isinstance(piv_result, np.ndarray) and piv_result.dtype == object:
        for i in range(num_runs):
            run = piv_result.flat[i]
            for field in existing_fields:
                if hasattr(run, field):
                    val = getattr(run, field)
                    piv_struct[field][i] = (
                        np.asarray(val) if val is not None else np.array([])
                    )
                else:
                    piv_struct[field][i] = np.array([])
    else:
        # Single run case
        for field in existing_fields:
            if hasattr(piv_result, field):
                val = getattr(piv_result, field)
                piv_struct[field][0] = (
                    np.asarray(val) if val is not None else np.array([])
                )
            else:
                piv_struct[field][0] = np.array([])

    return piv_struct


def mat_dict_to_saveable(mat: dict) -> dict:
    """
    Convert a loaded mat dictionary to a format suitable for saving.

    When mat files are loaded with struct_as_record=False, structs become
    Python objects that savemat interprets as cell arrays. This function
    converts all struct arrays back to proper structured numpy arrays.

    Args:
        mat: Dictionary loaded from a .mat file

    Returns:
        Dictionary with all structs converted to structured arrays
    """
    result = {}

    for key, value in mat.items():
        # Skip MATLAB metadata keys
        if key.startswith("__"):
            continue

        if key in (
            "piv_result",
            "piv_result_original",
            "ensemble_result",
            "ensemble_result_original",
        ):
            # Convert PIV/ensemble result structs
            result[key] = piv_result_to_structured_array(value)
        elif key in ("coordinates", "coordinates_original"):
            # Convert coordinate structs
            result[key] = coords_to_structured_array(value)
        elif key == PENDING_KEY:
            result[key] = pending_transformations_to_saveable(
                _pending_names(value, PENDING_KEY)
            )
        else:
            # Keep other values as-is
            result[key] = value

    return result


def coords_mat_to_saveable(coords_mat: dict) -> dict:
    """
    Convert a loaded coordinates mat dictionary to a format suitable for saving.

    Args:
        coords_mat: Dictionary loaded from coordinates.mat

    Returns:
        Dictionary with all structs converted to structured arrays
    """
    result = {}

    for key, value in coords_mat.items():
        # Skip MATLAB metadata keys
        if key.startswith("__"):
            continue

        if key in ("coordinates", "coordinates_original"):
            result[key] = coords_to_structured_array(value)
        elif key in _GRID_RECORD_KEYS:
            result[key] = _grid_record_to_saveable(coords_mat, key)
        else:
            result[key] = value

    return result


def _grid_record_to_saveable(coords_mat: dict, key: str) -> np.ndarray:
    """The record held under ``key`` (``{pass: GridPermutation}``, as
    :func:`load_coords_for_transform` reads it) as saved, one element per pass."""
    n_passes = coords_to_structured_array(coords_mat["coordinates"]).shape[0]
    return grid_permutation_record(coords_mat[key], n_passes)


def transformed_coords_to_saveable(coords_mat: dict) -> dict:
    """The transformed coordinates and the grid layout record, ready to save.

    Any backup copies are left out: this writes a tree transformed as a whole, which
    keeps no pre-transform state.
    """
    result = {"coordinates": coords_to_structured_array(coords_mat["coordinates"])}
    if GRID_PERMUTATION_VARIABLE in coords_mat:
        result[GRID_PERMUTATION_VARIABLE] = _grid_record_to_saveable(
            coords_mat, GRID_PERMUTATION_VARIABLE
        )
    return result


def load_coords_for_transform(coords_file: Path) -> dict:
    """coordinates.mat as :func:`load_mat_for_transform` reads it, with the grid
    layout record and its pre-transform copy (when present) read as
    ``{pass: GridPermutation}`` (``coordinate_utils.read_grid_permutation``)."""
    coords_mat = load_mat_for_transform(coords_file)
    for key in _GRID_RECORD_KEYS:
        if key in coords_mat:
            coords_mat[key] = read_grid_permutation(coords_file, variable=key)
    return coords_mat


def load_required_coords_for_transform(data_dir: Path) -> Tuple[Path, dict]:
    """The run folder's coordinates.mat (:func:`load_coords_for_transform`), which a
    transform must rewrite with the vectors.

    Every run folder gets coordinates.mat before correlation, and the calibration
    apply and the merger write theirs, so a folder without one is damaged or
    incomplete; transforming its vectors alone would leave them out of step with
    their coordinates.

    Returns:
        The file and its contents.

    Raises:
        FileNotFoundError: there is no coordinates.mat in ``data_dir``.
        ValueError: the file holds no ``coordinates`` variable.
        Both name the file.
    """
    coords_file = Path(data_dir) / COORDINATES_FILENAME
    if not coords_file.is_file():
        raise FileNotFoundError(
            f"{coords_file} does not exist, so the run is damaged or incomplete and "
            "its vectors cannot be transformed with their coordinates. Re-run the "
            "step that made it."
        )
    coords_mat = load_coords_for_transform(coords_file)
    if "coordinates" not in coords_mat:
        raise ValueError(
            f"{coords_file} holds no 'coordinates', so the run is damaged or "
            "incomplete and its vectors cannot be transformed with their "
            "coordinates. Re-run the step that made it."
        )
    return coords_file, coords_mat


def coordinate_runs_with_data(coords: Any) -> List[int]:
    """0-based indices of the runs whose coordinates hold a grid (the ones a
    transformation of the coordinates changes)."""
    n = coords.size if isinstance(coords, np.ndarray) and coords.dtype == object else 1
    return [i for i in range(n) if extract_coordinates(coords, i + 1)[0].size > 0]


def transformed_grid_permutations(
    perms: Mapping[int, GridPermutation],
    runs: Iterable[int],
    transformations: List[str],
    source: Path = Path(COORDINATES_FILENAME),
) -> Dict[int, GridPermutation]:
    """``perms`` with ``transformations`` composed into the passes in ``runs``.

    Each flip and rotation (:data:`GRID_TRANSFORMS`) follows the pass's recorded
    reordering; the other transformations move no vector between nodes and leave it.

    Raises:
        ValueError: a pass in ``runs`` has no recorded reordering
            (:data:`GRID_RECORD_PASS_MISSING`, naming ``source``).
    """
    out = dict(perms)
    for i in runs:
        if i not in out:
            raise ValueError(GRID_RECORD_PASS_MISSING.format(path=source, pass_idx=i))
        for transformation in transformations:
            base_name, _ = parse_parametric_transform(transformation)
            if base_name in GRID_TRANSFORMS:
                out[i] = out[i].then(GRID_TRANSFORMS[base_name])
    return out


def compose_into_grid_record(
    coords_mat: dict,
    coords_file: Path,
    runs: Iterable[int],
    transformations: List[str],
) -> None:
    """Compose ``transformations`` into the grid layout record of ``coords_mat``
    (read by :func:`load_coords_for_transform`) for the passes in ``runs``, the ones
    whose coordinates were transformed. A file with no record is left without one."""
    if GRID_PERMUTATION_VARIABLE in coords_mat:
        coords_mat[GRID_PERMUTATION_VARIABLE] = transformed_grid_permutations(
            coords_mat[GRID_PERMUTATION_VARIABLE], runs, transformations, coords_file
        )


# Valid transformation names
# Note: scale_velocity and scale_coords are parametric transforms
# that require a :factor suffix (e.g., "scale_velocity:1000")
VALID_TRANSFORMATIONS = [
    "flip_ud",
    "flip_lr",
    "rotate_90_cw",
    "rotate_90_ccw",
    "rotate_180",
    "swap_ux_uy",
    "invert_ux_uy",
    "invert_ux",
    "invert_uy",
    "scale_velocity",  # Parametric: requires :factor suffix
    "scale_coords",  # Parametric: requires :factor suffix
]

# Parametric transforms that require a numeric factor
PARAMETRIC_TRANSFORMS = ["scale_velocity", "scale_coords"]


def parse_parametric_transform(transformation: str) -> Tuple[str, Optional[float]]:
    """
    Parse a transformation string that may contain parameters.

    Format: "transform_name:parameter"
    Examples:
        "flip_ud" -> ("flip_ud", None)
        "scale_velocity:1000" -> ("scale_velocity", 1000.0)
        "scale_coords:0.001" -> ("scale_coords", 0.001)

    Args:
        transformation: Transform string, optionally with :parameter suffix

    Returns:
        Tuple of (base_transform_name, parameter_value)

    Raises:
        ValueError: If parametric transform is missing parameter or has invalid format
    """
    if ":" not in transformation:
        return (transformation, None)

    parts = transformation.split(":", 1)
    base_name = parts[0]

    if base_name not in PARAMETRIC_TRANSFORMS:
        raise ValueError(f"Unknown parametric transform: {base_name}")

    try:
        factor = float(parts[1])
    except (ValueError, IndexError) as err:
        raise ValueError(
            f"Invalid parameter for {base_name}: expected numeric factor"
        ) from err

    if factor == 0:
        raise ValueError(f"Scale factor cannot be zero for {base_name}")

    return (base_name, factor)


def apply_transformation_to_piv_result(pr: Any, transformation: str) -> None:
    """
    Apply a geometric transformation to a single piv_result element.

    Modifies the piv_result element in-place.

    Args:
        pr: A piv_result struct with vector field attributes (ux, uy, etc.)
        transformation: One of VALID_TRANSFORMATIONS, optionally with :parameter suffix
            for parametric transforms (e.g., "scale_velocity:1000")

    Note:
        For rotate operations, both the spatial data and velocity components
        are transformed to maintain physical consistency.

    Parametric transforms:
        - scale_velocity:factor - multiply ux, uy, uz by factor; stresses by factor²
        - scale_coords:factor - multiply x, y by factor

    Ensemble-aware: Reynolds stresses (UU_stress, VV_stress, UV_stress) are
    handled correctly for all transforms:
        - Geometric (flip/rotate): spatial transform applied to stress fields
        - scale_velocity:k: stresses scaled by k² (velocity² units)
        - swap_ux_uy: UU_stress <-> VV_stress (UV_stress unchanged: u'v' = v'u')
        - invert_ux_uy: stresses unchanged (variance is sign-invariant)
    """
    logger.debug(f"Applying transformation {transformation} to piv_result")

    # Parse transformation to extract base name and optional parameter
    base_name, param = parse_parametric_transform(transformation)

    vector_attrs = ["ux", "uy", "uz", "b_mask", "x", "y"]
    # Ensemble stress fields (present in calibrated ensemble data)
    stress_attrs = ["UU_stress", "VV_stress", "UV_stress"]
    # All spatial fields: vectors + stresses (for geometric transforms)
    all_spatial_attrs = vector_attrs + stress_attrs

    # Handle parametric transforms first
    if base_name == "scale_velocity":
        if param is None:
            logger.error("scale_velocity requires a factor parameter")
            return
        # Scale velocity components only (not coordinates or mask)
        for attr in ["ux", "uy", "uz"]:
            if hasattr(pr, attr):
                arr = np.asarray(getattr(pr, attr))
                if arr.ndim >= 2 and arr.size > 0:
                    setattr(pr, attr, arr * param)
        # Scale Reynolds stresses by factor² (stresses have units of velocity²)
        for attr in stress_attrs:
            if hasattr(pr, attr):
                arr = np.asarray(getattr(pr, attr))
                if arr.ndim >= 2 and arr.size > 0:
                    setattr(pr, attr, arr * (param**2))
        return

    elif base_name == "scale_coords":
        if param is None:
            logger.error("scale_coords requires a factor parameter")
            return
        # Scale coordinate grids only (not velocities or mask)
        for attr in ["x", "y"]:
            if hasattr(pr, attr):
                arr = np.asarray(getattr(pr, attr))
                if arr.ndim >= 2 and arr.size > 0:
                    setattr(pr, attr, arr * param)
        return

    # Handle non-parametric transforms (use base_name for comparison)
    # Geometric transforms apply to all spatial fields (velocities + stresses)
    if base_name == "flip_ud":
        # Flip upside down
        for attr in all_spatial_attrs:
            if hasattr(pr, attr):
                arr = np.asarray(getattr(pr, attr))
                if arr.ndim >= 2 and arr.size > 0:
                    setattr(pr, attr, np.flipud(arr))

    elif base_name == "rotate_90_cw":
        # Rotate 90 degrees clockwise
        for attr in all_spatial_attrs:
            if hasattr(pr, attr):
                arr = np.asarray(getattr(pr, attr))
                if arr.ndim >= 2 and arr.size > 0:
                    setattr(pr, attr, np.rot90(arr, k=-1))

    elif base_name == "rotate_90_ccw":
        # Rotate 90 degrees counter-clockwise
        for attr in all_spatial_attrs:
            if hasattr(pr, attr):
                arr = np.asarray(getattr(pr, attr))
                if arr.ndim >= 2 and arr.size > 0:
                    setattr(pr, attr, np.rot90(arr, k=1))

    elif base_name == "rotate_180":
        # Rotate 180 degrees (equivalent to two 90-degree rotations)
        for attr in all_spatial_attrs:
            if hasattr(pr, attr):
                arr = np.asarray(getattr(pr, attr))
                if arr.ndim >= 2 and arr.size > 0:
                    setattr(pr, attr, np.rot90(arr, k=2))

    elif base_name == "swap_ux_uy":
        # Swap ux and uy velocity components
        if hasattr(pr, "ux") and hasattr(pr, "uy"):
            ux = pr.ux
            uy = pr.uy
            pr.ux = uy
            pr.uy = ux
        # Swap UU_stress (u'u') <-> VV_stress (v'v'); UV_stress (u'v') is symmetric
        if hasattr(pr, "UU_stress") and hasattr(pr, "VV_stress"):
            uu = pr.UU_stress
            vv = pr.VV_stress
            pr.UU_stress = vv
            pr.VV_stress = uu

    elif base_name == "invert_ux_uy":
        # Invert (negate) ux and uy velocity components
        if hasattr(pr, "ux"):
            ux = np.asarray(pr.ux)
            pr.ux = -ux
        if hasattr(pr, "uy"):
            uy = np.asarray(pr.uy)
            pr.uy = -uy
        # Stresses unchanged: variance(-u) = variance(u), and (-u')(-v') = u'v'

    elif base_name == "invert_ux":
        # Invert (negate) only ux velocity component
        if hasattr(pr, "ux"):
            ux = np.asarray(pr.ux)
            pr.ux = -ux
        # UV_stress changes sign: (-u')v' = -(u'v')
        if hasattr(pr, "UV_stress"):
            uv = np.asarray(pr.UV_stress)
            if uv.ndim >= 2 and uv.size > 0:
                pr.UV_stress = -uv
        # UU_stress, VV_stress unchanged (variance is sign-invariant)

    elif base_name == "invert_uy":
        # Invert (negate) only uy velocity component
        if hasattr(pr, "uy"):
            uy = np.asarray(pr.uy)
            pr.uy = -uy
        # UV_stress changes sign: u'(-v') = -(u'v')
        if hasattr(pr, "UV_stress"):
            uv = np.asarray(pr.UV_stress)
            if uv.ndim >= 2 and uv.size > 0:
                pr.UV_stress = -uv
        # UU_stress, VV_stress unchanged (variance is sign-invariant)

    elif base_name == "flip_lr":
        # Flip left-right
        for attr in all_spatial_attrs:
            if hasattr(pr, attr):
                arr = np.asarray(getattr(pr, attr))
                if arr.ndim >= 2 and arr.size > 0:
                    setattr(pr, attr, np.fliplr(arr))

    else:
        logger.warning(f"Unknown transformation: {transformation}")


def apply_transformation_to_coordinates(
    coords: np.ndarray, run: int, transformation: str
) -> None:
    """
    Apply a geometric transformation to coordinates for a specific run.

    Modifies the coordinates in-place.

    Args:
        coords: Coordinates array (may be object array for multi-run)
        run: 1-based run number
        transformation: One of VALID_TRANSFORMATIONS, optionally with :parameter suffix

    Note:
        Some transformations (flip_ud, flip_lr) don't affect coordinates.
        Rotation transformations update both x and y coordinate arrays.
        scale_coords scales x and y by a factor.
        scale_velocity doesn't affect coordinates.
    """
    # Parse transformation to extract base name and optional parameter
    base_name, param = parse_parametric_transform(transformation)

    # Handle parametric transforms
    if base_name == "scale_coords":
        if param is None:
            return
        # Scale x and y coordinates
        cx, cy = extract_coordinates(coords, run)
        if cx.size > 0 and cy.size > 0:
            cx_scaled = cx * param
            cy_scaled = cy * param

            if isinstance(coords, np.ndarray) and coords.dtype == object:
                coords[run - 1].x = cx_scaled
                coords[run - 1].y = cy_scaled
            else:
                coords.x = cx_scaled
                coords.y = cy_scaled
        return

    # scale_velocity doesn't affect coordinates
    if base_name == "scale_velocity":
        return

    # Handle non-parametric transforms
    if base_name == "flip_ud":
        # Coordinates stay the same for flip_ud
        pass

    elif base_name == "rotate_90_cw":
        # Rotate coordinates 90 degrees clockwise: new_x = old_y, new_y = -old_x
        cx, cy = extract_coordinates(coords, run)
        if cx.size > 0 and cy.size > 0:
            cx_rot = np.rot90(cy, k=-1)
            cy_rot = np.rot90(-cx, k=-1)

            if isinstance(coords, np.ndarray) and coords.dtype == object:
                coords[run - 1].x = cx_rot
                coords[run - 1].y = cy_rot
            else:
                coords.x = cx_rot
                coords.y = cy_rot

    elif base_name == "rotate_90_ccw":
        # Rotate coordinates 90 degrees counter-clockwise: new_x = -old_y, new_y = old_x
        cx, cy = extract_coordinates(coords, run)
        if cx.size > 0 and cy.size > 0:
            cx_rot = np.rot90(-cy, k=1)
            cy_rot = np.rot90(cx, k=1)

            if isinstance(coords, np.ndarray) and coords.dtype == object:
                coords[run - 1].x = cx_rot
                coords[run - 1].y = cy_rot
            else:
                coords.x = cx_rot
                coords.y = cy_rot

    elif base_name == "rotate_180":
        # Rotate coordinates 180 degrees: new_x = -old_x, new_y = -old_y
        cx, cy = extract_coordinates(coords, run)
        if cx.size > 0 and cy.size > 0:
            cx_rot = np.rot90(-cx, k=2)
            cy_rot = np.rot90(-cy, k=2)

            if isinstance(coords, np.ndarray) and coords.dtype == object:
                coords[run - 1].x = cx_rot
                coords[run - 1].y = cy_rot
            else:
                coords.x = cx_rot
                coords.y = cy_rot

    elif base_name == "flip_lr":
        # Coordinates stay the same for flip_lr
        pass

    # swap_ux_uy and invert_ux_uy don't affect coordinates


def _get_result_key(mat: Dict) -> str:
    """
    Determine the result key name based on what's in the mat file.

    Returns 'ensemble_result' if present, otherwise 'piv_result'.
    """
    if "ensemble_result" in mat:
        return "ensemble_result"
    return "piv_result"


def backup_original_data(
    mat: Dict, coords_mat: Optional[Dict] = None
) -> Tuple[Dict, Optional[Dict]]:
    """
    Create backup copies of piv_result/ensemble_result and coordinates as _original.

    Only creates backups if they don't already exist.

    Args:
        mat: Dictionary containing piv_result or ensemble_result from loadmat
        coords_mat: Optional dictionary containing coordinates from loadmat

    Returns:
        Tuple of (updated_mat, updated_coords_mat) with _original fields added
    """
    # Determine which result key is present
    result_key = _get_result_key(mat)
    backup_key = f"{result_key}_original"

    # Backup result if not already backed up
    if backup_key not in mat:
        logger.debug(f"Creating backup: {result_key} -> {backup_key}")
        mat[backup_key] = copy.deepcopy(mat[result_key])

    # Backup coordinates if provided and not already backed up, with the grid layout
    # record they are ordered by (``coords_mat`` read by load_coords_for_transform).
    if coords_mat is not None and "coordinates_original" not in coords_mat:
        logger.debug("Creating backup: coordinates -> coordinates_original")
        coords_mat["coordinates_original"] = copy.deepcopy(coords_mat["coordinates"])
        if GRID_PERMUTATION_VARIABLE in coords_mat:
            coords_mat[GRID_PERMUTATION_BACKUP] = dict(
                coords_mat[GRID_PERMUTATION_VARIABLE]
            )

    return mat, coords_mat


def restore_original_data(
    mat: Dict, coords_mat: Optional[Dict] = None
) -> Tuple[Dict, Optional[Dict]]:
    """
    Restore piv_result/ensemble_result and coordinates from _original backups and remove backups.

    Args:
        mat: Dictionary containing piv_result/ensemble_result and _original backup
        coords_mat: Optional dictionary containing coordinates

    Returns:
        Tuple of (updated_mat, updated_coords_mat) with original data restored

    Raises:
        ValueError: the coordinates carry a grid layout record but no copy of it from
            before the transform, so the restored coordinates would keep a record
            turned with them; nothing is changed.
    """
    # Determine which result key is present
    result_key = _get_result_key(mat)
    backup_key = f"{result_key}_original"

    if (
        coords_mat is not None
        and "coordinates_original" in coords_mat
        and GRID_PERMUTATION_VARIABLE in coords_mat
        and GRID_PERMUTATION_BACKUP not in coords_mat
    ):
        raise ValueError(
            f"the coordinates have a copy from before the transform but their grid "
            f"layout record ({GRID_PERMUTATION_VARIABLE}) has none, so the transform "
            "cannot be cleared. Re-apply the calibration."
        )

    # Restore result from backup
    if backup_key in mat:
        logger.debug(f"Restoring: {backup_key} -> {result_key}")
        mat[result_key] = mat[backup_key]
        del mat[backup_key]
        # Clear transformation list
        mat["pending_transformations"] = []

    # Restore coordinates from backup
    if coords_mat is not None and "coordinates_original" in coords_mat:
        logger.debug("Restoring: coordinates_original -> coordinates")
        coords_mat["coordinates"] = coords_mat["coordinates_original"]
        del coords_mat["coordinates_original"]
        if GRID_PERMUTATION_BACKUP in coords_mat:
            coords_mat[GRID_PERMUTATION_VARIABLE] = coords_mat.pop(
                GRID_PERMUTATION_BACKUP
            )

    return mat, coords_mat


def has_original_backup(mat: Dict) -> bool:
    """
    Check if original backup exists for this frame.

    Args:
        mat: Dictionary containing piv_result or ensemble_result data

    Returns:
        True if _original backup exists in mat
    """
    return "piv_result_original" in mat or "ensemble_result_original" in mat


def process_frame_worker(
    frame: int,
    mat_file: Path,
    transformations: List[str],
) -> bool:
    """
    Worker function for processing a single frame in parallel.

    This function must be at module level for pickle serialization
    when using ProcessPoolExecutor. It rewrites the vectors only: the run's
    coordinates.mat is shared by every frame, so the caller transforms it once.

    Args:
        frame: Frame number (for logging)
        mat_file: Path to the .mat file containing piv_result or ensemble_result
        transformations: List of transformations to apply in order

    Returns:
        True if successful, False if an error occurred
    """
    try:
        mat = load_mat_for_transform(mat_file)
        result_key = _get_result_key(mat)
        piv_result = mat[result_key]

        # Apply transformations to all non-empty runs
        if isinstance(piv_result, np.ndarray) and piv_result.dtype == object:
            num_runs = piv_result.size
            for run_idx in range(num_runs):
                pr = piv_result[run_idx]
                # Only apply to non-empty runs - use centralized validation
                try:
                    if is_run_valid(
                        pr, fields=("ux",), require_2d=False, reject_all_nan=True
                    ):
                        for trans in transformations:
                            apply_transformation_to_piv_result(pr, trans)
                except Exception as e:
                    logger.warning(
                        f"Error checking run {run_idx + 1} in frame {frame}: {e}, skipping"
                    )
        else:
            # Single run
            for trans in transformations:
                apply_transformation_to_piv_result(piv_result, trans)

        # Save back the mat file (convert structs to proper format)
        save_mat_from_transform(mat_file, mat_dict_to_saveable(mat))

        return True

    except Exception as e:
        logger.error(f"Error processing frame {frame}: {e}")
        return False


# =============================================================================
# Canonical State for Transform Simplification
# =============================================================================


# The clockwise quarter turns each rotation makes, and the rotation that makes a
# given count. coordinates.mat follows the turns alone (a flip leaves it as it is,
# apply_transformation_to_coordinates), so two chains that reorder the grid alike
# but turn by different counts, such as rotate_90_ccw and
# [flip_ud, rotate_90_cw, flip_ud], leave different coordinates.
QUARTER_TURNS = {"rotate_90_cw": 1, "rotate_180": 2, "rotate_90_ccw": 3}
QUARTER_TURN_ROTATION = {turns: name for name, turns in QUARTER_TURNS.items()}
# The flips that can follow the rotation in a simplified list: none, either, or both.
# Both are kept as two flips, not as rotate_180, which would turn the coordinates.
FLIP_SEQUENCES = ((), ("flip_ud",), ("flip_lr",), ("flip_ud", "flip_lr"))


@dataclass
class TransformCanonicalState:
    """What a chain of transformations does, independent of how it was clicked.

    Flips and quarter turns do not commute, so the chain's reordering of the grid is
    tracked as one composed reordering (``grid``, composed with
    :meth:`GridPermutation.then` from :data:`GRID_TRANSFORMS`), beside the net
    clockwise quarter turns the coordinates follow. Swapping the velocity components
    and negating one of them do not commute either, so the velocity is tracked as
    where each saved component comes from and its sign. These move no vector between
    nodes, and the flips and rotations leave the components as they are, so the two
    groups commute with each other and with the scales.
    """

    grid: GridPermutation = IDENTITY_PERMUTATION
    quarter_turns: int = 0
    # The saved ux holds the input uy (and the saved uy the input ux).
    swapped: bool = False
    # The saved ux, uy are negated (after any swap).
    negate_ux: bool = False
    negate_uy: bool = False
    velocity_scale: float = 1.0
    coord_scale: float = 1.0

    def apply_transform(self, transformation: str) -> None:
        """Apply a transformation to update canonical state."""
        base_name, param = parse_parametric_transform(transformation)

        if base_name in GRID_TRANSFORMS:
            self.grid = self.grid.then(GRID_TRANSFORMS[base_name])
            self.quarter_turns = (
                self.quarter_turns + QUARTER_TURNS.get(base_name, 0)
            ) % 4
        elif base_name == "swap_ux_uy":
            self.swapped = not self.swapped
            self.negate_ux, self.negate_uy = self.negate_uy, self.negate_ux
        elif base_name == "invert_ux_uy":
            self.negate_ux = not self.negate_ux
            self.negate_uy = not self.negate_uy
        elif base_name == "invert_ux":
            self.negate_ux = not self.negate_ux
        elif base_name == "invert_uy":
            self.negate_uy = not self.negate_uy
        elif base_name == "scale_velocity" and param is not None:
            self.velocity_scale *= param
        elif base_name == "scale_coords" and param is not None:
            self.coord_scale *= param
        else:
            raise ValueError(
                f"{transformation!r} is not a transformation "
                f"(one of: {', '.join(VALID_TRANSFORMATIONS)}; "
                f"{', '.join(PARAMETRIC_TRANSFORMS)} take ':factor')"
            )

    def _geometric_operations(self) -> List[str]:
        """The rotation making the net quarter turns, then the flips that complete
        the grid's reordering."""
        rotation = QUARTER_TURN_ROTATION.get(self.quarter_turns)
        turned = GRID_TRANSFORMS[rotation] if rotation else IDENTITY_PERMUTATION
        for flips in FLIP_SEQUENCES:
            placed = turned
            for flip in flips:
                placed = placed.then(GRID_TRANSFORMS[flip])
            if placed == self.grid:
                return ([rotation] if rotation else []) + list(flips)
        # Every rotation and flip transposes the grid exactly when it turns it an odd
        # number of quarter turns, so a flip sequence always completes the rotation.
        raise RuntimeError(
            f"no rotation and flips reproduce the grid reordering {self.grid} with "
            f"{self.quarter_turns} quarter turns"
        )

    def to_minimal_operations(self) -> List[str]:
        """The shortest list that does what the tracked chain does.

        The flips and rotations come first, then the velocity operations, then the
        scales; the groups commute, so this order changes nothing.
        """
        result = self._geometric_operations()

        if self.swapped:
            result.append("swap_ux_uy")
        if self.negate_ux and self.negate_uy:
            result.append("invert_ux_uy")
        elif self.negate_ux:
            result.append("invert_ux")
        elif self.negate_uy:
            result.append("invert_uy")

        # Emit scale operations (only if not identity)
        if abs(self.velocity_scale - 1.0) > 1e-10:
            result.append(f"scale_velocity:{self.velocity_scale}")
        if abs(self.coord_scale - 1.0) > 1e-10:
            result.append(f"scale_coords:{self.coord_scale}")

        return result


def validate_transformations(
    transformations: List[str], allow_empty: bool = False
) -> Tuple[bool, Optional[str]]:
    """
    Validate a list of transformation names.

    Handles both simple transforms and parametric transforms (e.g., "scale_velocity:1000").

    Args:
        transformations: List of transformation names to validate
        allow_empty: If True, empty list is valid (for status/clear operations)

    Returns:
        Tuple of (is_valid, error_message)
        - is_valid: True if all transformations are valid
        - error_message: Error description if invalid, None if valid
    """
    if not transformations:
        if allow_empty:
            return True, None
        return False, "No transformations provided"

    invalid = []
    for t in transformations:
        try:
            base_name, param = parse_parametric_transform(t)
            # Check if base name is valid
            if base_name not in VALID_TRANSFORMATIONS:
                invalid.append(t)
            # If parametric, ensure parameter was provided
            elif base_name in PARAMETRIC_TRANSFORMS and param is None:
                invalid.append(f"{t} (missing factor parameter)")
        except ValueError as e:
            invalid.append(f"{t} ({str(e)})")

    if invalid:
        return (
            False,
            f"Invalid transformations: {invalid}. Valid: {VALID_TRANSFORMATIONS}",
        )

    return True, None


def simplify_transformations(ops: List[str]) -> List[str]:
    """
    Simplify a list of transformations to the shortest list doing the same.

    The simplified list gives the same vector fields, grid reordering and
    coordinates as applying ``ops`` in order (:class:`TransformCanonicalState`),
    so non-adjacent operations cancel but order still counts: a flip then a quarter
    turn is not the quarter turn then the flip.

    Examples:
        >>> simplify_transformations(["rotate_90_cw", "rotate_90_ccw"])
        []
        >>> simplify_transformations(["rotate_90_cw", "flip_ud", "rotate_90_ccw"])
        ["flip_lr"]
        >>> simplify_transformations(["flip_ud", "rotate_90_cw"])
        ["rotate_90_cw", "flip_lr"]
        >>> simplify_transformations(["rotate_90_cw"] * 4)
        []
        >>> simplify_transformations(["flip_ud", "flip_ud"])
        []
        >>> simplify_transformations(["scale_velocity:2", "scale_velocity:0.5"])
        []

    Args:
        ops: List of transformation operation names

    Returns:
        Minimal equivalent list of transformations

    Raises:
        ValueError: a name that is no transformation, named in the message
            (it would otherwise drop out of the list unapplied).
    """
    if not ops:
        return []

    # Build canonical state by applying all transforms
    state = TransformCanonicalState()
    for op in ops:
        state.apply_transform(op)

    return state.to_minimal_operations()
