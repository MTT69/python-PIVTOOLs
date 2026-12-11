"""
Pure transformation functions for PIV vector fields.

This module contains the low-level transformation operations that can be
applied to piv_result, ensemble_result and coordinate data. Functions are designed
to be picklable for use with multiprocessing.

Each flip and rotation is one map ``M`` of the plane about the coordinate origin,
applied to every stored field: positions ``p' = M p``, velocities ``u' = M u``,
Reynolds-stress tensors ``T' = M T M^T``, scalars carried to their new node. The grid
is re-laid out (``GRID_TRANSFORMS``) so the saved layout stays the calibrated one, x
along the columns and the largest y in row 0. A rotation keeps the vorticity; a flip
reverses its sign. ``rotate_180`` is exactly ``flip_ud`` then ``flip_lr``.
The ensemble fields kept in the camera's pixel axes (the fitted peak widths
``sig_A_*`` and ``sig_AB_*``, the predictor ``pred_x``/``pred_y``, y down the image)
are re-laid out with the grid and keep their values: after any transform they are
still in the camera's pixel axes, not the transformed frame.

- flip_ud: mirror up-down, (x, y) -> (x, -y), (ux, uy) -> (ux, -uy), UV -> -UV
- flip_lr: mirror left-right, (x, y) -> (-x, y), (ux, uy) -> (-ux, uy), UV -> -UV
- rotate_90_cw: turn 90 degrees clockwise, (x, y) -> (y, -x), (ux, uy) -> (uy, -ux),
  UU <-> VV, UV -> -UV
- rotate_90_ccw: turn 90 degrees anticlockwise, (x, y) -> (-y, x),
  (ux, uy) -> (-uy, ux), UU <-> VV, UV -> -UV
- rotate_180: turn 180 degrees, (x, y) -> (-x, -y), (ux, uy) -> (-ux, -uy),
  stresses unchanged

Velocity operations act on velocities and stresses only, never on positions:

- swap_ux_uy: swap ux and uy (UU <-> VV)
- invert_ux_uy, invert_ux, invert_uy: negate the named components (UV follows)

Parametric transformations (require :factor suffix, e.g., "scale_velocity:1000"):
- scale_velocity: Multiply ux, uy, uz by factor, the stresses by its square
- scale_coords: Multiply x, y coordinates by factor (for unit conversions like m to mm)

A file a transform writes records the rules it was written by
(``TRANSFORM_RULES_KEY``) and the list applied to its data against the data the run
was made with (``APPLIED_KEY``); a file left mid-transform by other rules is refused
(:func:`require_current_transform_rules`) until its transforms are cleared. The
command line applies a list to the data the run was made with, so a file already
transformed with that list is left as it is and one transformed with another is
refused (:func:`configured_list_to_apply`).
"""

import copy
import functools
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np
from loguru import logger
from scipy.io import loadmat, savemat, whosmat
from scipy.io.matlab import MatReadError

from pivtools_core.atomic_write import write_atomically
from pivtools_core.coordinate_utils import (
    GRID_PERMUTATION_VARIABLE,
    IDENTITY_PERMUTATION,
    GridPermutation,
    extract_coordinates,
    grid_permutation_record,
    read_grid_permutation,
)
from pivtools_core.transform_rules import TRANSFORM_RULES_VERSION
from pivtools_core.vector_loading import is_run_valid
from pivtools_gui.utils.worker_pool import get_max_workers, worker_initializer

# =============================================================================
# Constants
# =============================================================================

COORDINATES_FILENAME = "coordinates.mat"

# The frame .mat key holding the transformations applied to it since its backup.
PENDING_KEY = "pending_transformations"
# The key recording, on every file a transform writes, the list applied to the data
# the PIV run (or the calibration apply, or the merger) wrote, simplified. On a frame
# holding a viewer preview it describes the backup; the preview is the pending list.
APPLIED_KEY = "applied_transformations"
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
# Every file a transform writes (a frame's .mat, coordinates.mat) records the rules it
# was transformed by (TRANSFORM_RULES_VERSION). Files an earlier PIVTOOLs transformed
# carry no record. What is checked: a file recording other rules is refused, and so
# is one with no record still holding a transform's pending list or backups (left
# mid-transform). A run an earlier PIVTOOLs transformed whole, with no record, no
# pending list and no backup, cannot be told from an untransformed one and is
# accepted. Its usual source, a camera list in config.yaml saved by an earlier
# PIVTOOLs, is refused where it is read (Config.transforms_cameras).
TRANSFORM_RULES_KEY = "transform_rules"
OLDER_TRANSFORM_RULES = (
    "{path}: transformed by an older PIVTOOLs: clear the transforms and apply them "
    "again."
)
NEWER_TRANSFORM_RULES = (
    "{path}: transformed by a newer PIVTOOLs (transform rules {recorded}, this one "
    "follows {current}): update PIVTOOLs to transform it further."
)
DAMAGED_TRANSFORM_RULES = (
    "{path}: its record of the transform rules ({recorded!r}) is not a whole number, "
    "so the rules it was transformed by are unknown: re-run the step that made it."
)
# A file holding the current rules was written with the list applied to it
# (APPLIED_KEY); one without that list cannot be told transformed from not.
APPLIED_LIST_MISSING = (
    "{path}: it records the current transform rules but not the transformations "
    f"applied to it ({APPLIED_KEY}), so whether they were applied cannot be told: "
    "re-run the step that made the run."
)
# The command line applies a list to the data the run was made with; a file already
# transformed with another list is not that data.
TRANSFORMED_WITH_ANOTHER_LIST = (
    "{path}: transformed with {applied}, but the transform asks for {wanted}. A list "
    "is applied to the data the run was made with, which this file no longer holds: "
    "transform it further in the vector viewer, or re-run the step that made the run."
)
GRID_RECORD_PASS_MISSING = (
    "{path}: the grid layout record has no pass {pass_idx}, whose coordinates were "
    "transformed. Re-apply the calibration."
)


# =============================================================================
# Mat File Helpers
# =============================================================================


# scipy raises no single error for a file that is not a readable .mat file: MatReadError,
# IndexError and ValueError are seen on garbage contents (scipy 1.16), TypeError on
# some damaged headers and NotImplementedError on a MATLAB v7.3 (HDF5) file.
UNREADABLE_MAT_ERRORS = (
    MatReadError,
    IndexError,
    ValueError,
    TypeError,
    NotImplementedError,
)


def load_mat_for_transform(mat_file: Path) -> dict:
    """
    Load mat file with standardized options for transform operations.

    Args:
        mat_file: Path to the .mat file

    Returns:
        Dictionary containing mat file contents

    Raises:
        ValueError: scipy cannot read the file (:data:`UNREADABLE_MAT_ERRORS`); the
            message names it and scipy's error.
        OSError: the file cannot be opened (missing, no permission).
    """
    try:
        return loadmat(str(mat_file), **LOADMAT_OPTIONS)
    except UNREADABLE_MAT_ERRORS as err:
        raise ValueError(
            f"{mat_file}: cannot be read as a .mat file ({type(err).__name__}: {err})"
        ) from err


def pending_transformations_to_saveable(names: List[str]) -> np.ndarray:
    """``names`` as an object array, which savemat writes as a MATLAB cell array.

    A plain list of strings is written as a char matrix, padding each name with
    spaces to the longest one, so 'flip_ud' would read back as 'flip_ud   '. A
    cell array keeps every name exactly as written.
    """
    cell = np.empty(len(names), dtype=object)
    cell[:] = list(names)
    return cell


def _cell_names(value: Any) -> Optional[List[str]]:
    """The names in a list of names as :data:`LOADMAT_OPTIONS` reads a cell array
    back, or None when ``value`` is no such list.

    A cell array reads as an object array of str, or as the str itself when it holds
    one name (``squeeze_me``); an empty one as an empty array. A list of str is a
    list built in memory before it is saved.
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
    return None


def read_applied_transformations(mat: Mapping, path: Path) -> List[str]:
    """The list recorded as applied to a file's data (:data:`APPLIED_KEY`), against
    the data the run was made with; empty when the file records none.

    Raises:
        ValueError: the record is not a list of transformation names; the message
            names ``path``.
    """
    if APPLIED_KEY not in mat:
        return []
    names = _cell_names(mat[APPLIED_KEY])
    if names is None:
        raise ValueError(
            f"{path}: {APPLIED_KEY} must be a list of transformation names, got "
            f"{mat[APPLIED_KEY]!r}"
        )
    is_valid, error = validate_transformations(names, allow_empty=True)
    if not is_valid:
        raise ValueError(f"{path}: {APPLIED_KEY} holds {error}")
    return names


def configured_list_to_apply(
    applied: List[str], transformations: List[str], path: Path
) -> bool:
    """Whether a file whose data was transformed with ``applied`` (its backup put
    back first, :func:`read_applied_transformations`) takes ``transformations``, a
    list for the data the run was made with.

    Returns:
        True when the file holds that data (``applied`` empty); False when it is
        already transformed with the same list, so it is left as it is.

    Raises:
        ValueError: it is transformed with another list
            (:data:`TRANSFORMED_WITH_ANOTHER_LIST`, naming ``path`` and both lists).
    """
    if not applied:
        return True
    if simplify_transformations(applied) == simplify_transformations(transformations):
        return False
    raise ValueError(
        TRANSFORMED_WITH_ANOTHER_LIST.format(
            path=path, applied=", ".join(applied), wanted=", ".join(transformations)
        )
    )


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
    names = _cell_names(value)
    if names is not None:
        return names
    if isinstance(value, np.ndarray):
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


# The keys a transform leaves in a file until it is cleared or applied to every frame:
# the backups clearing restores from (the pending list is read apart).
# A viewer preview turns the coordinates every frame of a tree shares, so only one frame
# of a tree may hold one: a second would turn them again, to match neither frame.
# ``frames`` is "frame 3 holds" or "frames 3, 5 hold".
PREVIEW_HELD = (
    "{frames} a preview, and the coordinates every frame shares are turned with it: "
    "apply it to all frames or clear it first"
)
# The coordinates hold a preview's backup that no frame holds (a batch stopped between its
# frames and its coordinates): a preview would be laid over coordinates already turned.
PREVIEW_HELD_BY_NO_FRAME = (
    "{coords} holds a preview no frame of this camera holds, so a preview would be laid "
    "over coordinates already turned: re-run the step that made the run"
)
_TRANSFORM_BACKUP_KEYS = (
    "piv_result_original",
    "ensemble_result_original",
    "coordinates_original",
)


def stamp_transform_rules(mat: Dict, applied: List[str]) -> None:
    """Record on ``mat`` (a frame's or coordinates.mat's contents about to be saved
    by a transform) that it is transformed by the current rules, and the list
    ``applied`` to its data against the data the run was made with
    (:data:`APPLIED_KEY`; on a frame holding a viewer preview, the list its backup
    holds)."""
    mat[TRANSFORM_RULES_KEY] = np.int32(TRANSFORM_RULES_VERSION)
    mat[APPLIED_KEY] = pending_transformations_to_saveable(
        simplify_transformations(list(applied))
    )


def require_current_transform_rules(mat: Mapping, path: Path) -> None:
    """Refuse a file holding a transform made by other rules than the current ones.

    A file records the rules of the transform that wrote it (:data:`TRANSFORM_RULES_KEY`).
    The record is read as a whole number, so the current version re-saved as a double
    (as MATLAB saves a number) is accepted. One without the record but holding a
    transform's pending list or backups was left mid-transform by an earlier PIVTOOLs,
    whose flips and rotations moved the arrays and not the vectors; composing the
    current rules on it would mix the two. A file with neither is untransformed, or was
    transformed whole by an earlier PIVTOOLs, which left nothing to tell it by.

    Args:
        mat: The file's contents (:func:`load_mat_for_transform`).
        path: The file, for the message.

    Raises:
        ValueError: naming the file and the cause: :data:`OLDER_TRANSFORM_RULES` (for
            coordinates.mat, also naming the frames in its folder holding that
            transform), :data:`NEWER_TRANSFORM_RULES`,
            :data:`DAMAGED_TRANSFORM_RULES`, or :data:`APPLIED_LIST_MISSING` (the
            current rules without the list applied, written before the list was
            recorded).
    """
    if TRANSFORM_RULES_KEY in mat:
        recorded = np.asarray(mat[TRANSFORM_RULES_KEY])
        value = recorded.item() if recorded.size == 1 else recorded
        if (
            recorded.size != 1
            or recorded.dtype.kind not in "iuf"
            or not np.isfinite(value)
            or value != int(value)
        ):
            raise ValueError(DAMAGED_TRANSFORM_RULES.format(path=path, recorded=value))
        version = int(value)
        if version == TRANSFORM_RULES_VERSION:
            if APPLIED_KEY not in mat:
                raise ValueError(APPLIED_LIST_MISSING.format(path=path))
            return
        if version > TRANSFORM_RULES_VERSION:
            raise ValueError(
                NEWER_TRANSFORM_RULES.format(
                    path=path, recorded=version, current=TRANSFORM_RULES_VERSION
                )
            )
        raise ValueError(OLDER_TRANSFORM_RULES.format(path=path))
    holds_transform = any(key in mat for key in _TRANSFORM_BACKUP_KEYS) or (
        PENDING_KEY in mat and bool(_pending_names(mat[PENDING_KEY], path))
    )
    if holds_transform:
        message = OLDER_TRANSFORM_RULES.format(path=path)
        if Path(path).name == COORDINATES_FILENAME:
            message += " " + _frames_holding_transform_text(Path(path).parent)
        raise ValueError(message)


def frame_holds_transform(frame_file: Path) -> bool:
    """Whether a frame's file holds a viewer transform: a backup, or a non-empty pending
    list. Read with ``scipy.io.whosmat``, which lists a file's variables without loading
    them."""
    return any(
        name in _TRANSFORM_BACKUP_KEYS
        or (name == PENDING_KEY and int(np.prod(shape)) > 0)
        for name, shape, _ in whosmat(str(frame_file))
    )


def preview_held_refusal(held: Sequence[int], coords_file: Path) -> str:
    """Why a preview is refused while the coordinates ``coords_file`` hold another
    frame's: :data:`PREVIEW_HELD` naming the 1-based frames ``held`` that hold one, or
    :data:`PREVIEW_HELD_BY_NO_FRAME` when none does."""
    if not held:
        return PREVIEW_HELD_BY_NO_FRAME.format(coords=coords_file)
    if len(held) == 1:
        return PREVIEW_HELD.format(frames=f"frame {held[0]} holds")
    return PREVIEW_HELD.format(frames=f"frames {', '.join(map(str, held))} hold")


def _frames_holding_transform_text(data_dir: Path) -> str:
    """Which frames of ``data_dir`` hold a transform (:func:`frame_holds_transform`),
    for the refusal of its coordinates.mat: the frames to clear."""
    holding = [
        frame_file.name
        for frame_file in sorted(data_dir.glob("*.mat"))
        if frame_file.name != COORDINATES_FILENAME and frame_holds_transform(frame_file)
    ]
    if not holding:
        return (
            "No frame in its folder holds that transform, so it cannot be cleared: "
            "re-run the step that made the run."
        )
    return f"The transform is held by {', '.join(holding)}: clear it there."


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


def mat_dict_to_saveable(mat: dict, mat_file: Path) -> dict:
    """
    Convert a loaded mat dictionary to a format suitable for saving.

    When mat files are loaded with struct_as_record=False, structs become
    Python objects that savemat interprets as cell arrays. This function
    converts all struct arrays back to proper structured numpy arrays.

    Args:
        mat: Dictionary loaded from a .mat file
        mat_file: That file, for the messages

    Returns:
        Dictionary with all structs converted to structured arrays

    Raises:
        ValueError: the pending list or the record of the applied list is not a
            list of transformation names; the message names ``mat_file``.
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
                _pending_names(value, mat_file)
            )
        elif key == APPLIED_KEY:
            result[key] = pending_transformations_to_saveable(
                read_applied_transformations(mat, mat_file)
            )
        else:
            # Keep other values as-is
            result[key] = value

    return result


def coords_mat_to_saveable(coords_mat: dict, coords_file: Path) -> dict:
    """
    Convert a loaded coordinates mat dictionary to a format suitable for saving.

    Args:
        coords_mat: Dictionary loaded from coordinates.mat
        coords_file: That file, for the messages

    Returns:
        Dictionary with all structs converted to structured arrays

    Raises:
        ValueError: the record of the applied list is not a list of transformation
            names; the message names ``coords_file``.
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
        elif key == APPLIED_KEY:
            result[key] = pending_transformations_to_saveable(
                read_applied_transformations(coords_mat, coords_file)
            )
        else:
            result[key] = value

    return result


def _grid_record_to_saveable(coords_mat: dict, key: str) -> np.ndarray:
    """The record held under ``key`` (``{pass: GridPermutation}``, as
    :func:`load_coords_for_transform` reads it) as saved, one element per pass."""
    n_passes = coords_to_structured_array(coords_mat["coordinates"]).shape[0]
    return grid_permutation_record(coords_mat[key], n_passes)


def transformed_coords_to_saveable(coords_mat: dict, applied: List[str]) -> dict:
    """The transformed coordinates, the grid layout record and the record of the
    transform rules with the list ``applied`` to them against the coordinates the run
    was made with (:func:`stamp_transform_rules`), ready to save.

    Any backup copies are left out: this writes a tree transformed as a whole, which
    keeps no pre-transform state.
    """
    result = {"coordinates": coords_to_structured_array(coords_mat["coordinates"])}
    stamp_transform_rules(result, applied)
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


def run_has_vectors(pr: Any) -> bool:
    """Whether a result pass holds a vector grid, the passes a transformation lays
    out again. A pass whose every vector failed (ux all NaN) holds one: it is laid
    out with its coordinates, which every transform lays out (its NaNs stay NaN and
    its mask and other grid fields move with the grid)."""
    return is_run_valid(pr, fields=("ux",), require_2d=False, reject_all_nan=False)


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


# =============================================================================
# The maps of the plane, and how each stored field follows them
# =============================================================================

# A 2x2 signed permutation matrix, as its rows: every flip, rotation and velocity
# operation is one.
PlaneMap = Tuple[Tuple[int, int], Tuple[int, int]]
IDENTITY_MAP: PlaneMap = ((1, 0), (0, 1))

# Each flip and rotation is one orthogonal map M of the plane about the coordinate
# origin. It moves every position (p' = M p), every vector (u' = M u) and every
# symmetric 2-tensor (T' = M T M^T) together, while GRID_TRANSFORMS lays the arrays out
# again. On a grid laid out like camera 1's picture (x ascending along the columns,
# row 0 holding the largest y, the calibrated layout) the two agree: the grid keeps
# that layout, and the picture turns or mirrors as named. So rotate_180 is flip_ud then
# flip_lr on every field.
GEOMETRIC_MAPS: Dict[str, PlaneMap] = {
    "flip_ud": ((1, 0), (0, -1)),
    "flip_lr": ((-1, 0), (0, 1)),
    "rotate_90_cw": ((0, 1), (-1, 0)),
    "rotate_90_ccw": ((0, -1), (1, 0)),
    "rotate_180": ((-1, 0), (0, -1)),
}
# The velocity operations relabel or negate the saved velocity components (and the
# stresses with them) and move nothing else.
VELOCITY_MAPS: Dict[str, PlaneMap] = {
    "swap_ux_uy": ((0, 1), (1, 0)),
    "invert_ux_uy": ((-1, 0), (0, -1)),
    "invert_ux": ((-1, 0), (0, 1)),
    "invert_uy": ((1, 0), (0, -1)),
}

# The fields a transformed result holds, by how they follow a transform. A calibrated
# mono run saves ux, uy and b_mask; a calibrated ensemble run every field of the
# ensemble writer; a merged run ux, uy, uz, b_mask and one stress triple.
#
# A velocity pair: u' = M u under a flip or rotation, and the velocity operations
# relabel or negate it; scale_velocity multiplies it by k.
VELOCITY_PAIR = ("ux", "uy")
# A position pair (p' = M p; scale_coords multiplies it by k). No PIVTOOLs writer stores
# positions in a result (coordinates.mat holds them), so a result holding x and y has
# them kept consistent with coordinates.mat.
POSITION_PAIR = ("x", "y")
# The symmetric 2-tensors: each UU/VV/UV triple with one of these suffixes holds the
# components (0,0), (1,1) and (0,1) of a tensor in velocity squared, which the
# calibration converts with the velocity (runio._stress_suffixes):
# T' = M T M^T under a flip or rotation, the velocity operations act on it as on the
# velocity, and scale_velocity multiplies it by k squared.
TENSOR_SUFFIXES = (
    "_stress",
    "_stress_uncorrected",
    "_correction",
    "_window_correction",
    "_particle_correction",
)
TENSOR_TRIPLES = tuple((f"UU{s}", f"VV{s}", f"UV{s}") for s in TENSOR_SUFFIXES)
# The out-of-plane velocity of a merged result (zero for 2D PIV): the maps act in the
# plane, so it is laid out again and keeps its value; scale_velocity multiplies it by k.
OUT_OF_PLANE_VELOCITY = "uz"
# Scalars on the grid: laid out again with it, values unchanged (the mask, the NaN
# reason code, the correlation peak height and the fitted background levels).
SCALAR_FIELDS = ("b_mask", "nan_reason", "peakheight", "c_A", "c_B", "c_AB")
# Ensemble fields the calibration passes through in the camera's pixel units (fitted
# peak widths in px^2, the predictor in px per frame with y down the image). They sit
# on the grid, which the calibration and a transform lay out alike, but their
# components refer to the camera's pixel axes, which a transform of the calibrated
# frame does not move: laid out again, values unchanged, so after any transform they
# are still in the camera's pixel axes (pred_y down the image).
CAMERA_FRAME_FIELDS = (
    "sig_AB_x",
    "sig_AB_y",
    "sig_AB_xy",
    "sig_A_x",
    "sig_A_y",
    "sig_A_xy",
    "pred_x",
    "pred_y",
)
# Fields not on the grid, which no transform changes: the window centres in pixels, the
# window size, and the predictor on the previous pass's padded pixel grid.
OFF_GRID_FIELDS = (
    "win_ctrs_x",
    "win_ctrs_y",
    "window_size",
    "padded_pred_x",
    "padded_pred_y",
)
_GRID_FIELDS = (
    VELOCITY_PAIR
    + POSITION_PAIR
    + tuple(f for triple in TENSOR_TRIPLES for f in triple)
    + (OUT_OF_PLANE_VELOCITY,)
    + SCALAR_FIELDS
    + CAMERA_FRAME_FIELDS
)
KNOWN_RESULT_FIELDS = frozenset(_GRID_FIELDS + OFF_GRID_FIELDS)


def compose_maps(after: PlaneMap, before: PlaneMap) -> PlaneMap:
    """The map ``before`` then ``after``: the matrix product after @ before."""
    return tuple(
        tuple(sum(after[i][k] * before[k][j] for k in range(2)) for j in range(2))
        for i in range(2)
    )


def _signed_sources(m: PlaneMap) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """For each output component, the input component it takes and its sign."""
    out = []
    for row in m:
        (j,) = [k for k in range(2) if row[k] != 0]
        out.append((j, row[j]))
    return out[0], out[1]


def _signed(arr: Any, sign: int) -> np.ndarray:
    arr = np.asarray(arr)
    return arr if sign > 0 else -arr


def _map_pair(pr: Any, names: Tuple[str, str], m: PlaneMap) -> None:
    """The pair of components ``names`` of ``pr`` mapped by ``m``, by relabelling and
    negating (exact, and a NaN in one component stays out of the other)."""
    if not all(hasattr(pr, n) for n in names):
        return
    values = (getattr(pr, names[0]), getattr(pr, names[1]))
    (j0, s0), (j1, s1) = _signed_sources(m)
    setattr(pr, names[0], _signed(values[j0], s0))
    setattr(pr, names[1], _signed(values[j1], s1))


def _map_tensor(pr: Any, triple: Tuple[str, str, str], m: PlaneMap) -> None:
    """The symmetric tensor (UU, VV, UV) of ``pr`` as M T M^T: with M a signed
    permutation, T'_ij = s_i s_j T_p(i)p(j)."""
    uu_name, vv_name, uv_name = triple
    if not all(hasattr(pr, n) for n in triple):
        return
    diagonal = (getattr(pr, uu_name), getattr(pr, vv_name))
    (j0, s0), (j1, s1) = _signed_sources(m)
    setattr(pr, uu_name, diagonal[j0])
    setattr(pr, vv_name, diagonal[j1])
    setattr(pr, uv_name, _signed(getattr(pr, uv_name), s0 * s1))


def _result_field_names(pr: Any) -> List[str]:
    """The field names of a result element: a loaded MATLAB struct's, or the
    attributes of one built in memory."""
    if hasattr(pr, "_fieldnames"):
        return list(pr._fieldnames)
    return [k for k in vars(pr) if not k.startswith("_")]


def _require_known_fields(pr: Any) -> None:
    """Refuse a result holding a field no rule says how to transform.

    Raises:
        ValueError: naming the fields; moving them by guess could leave them on the
            wrong vectors or with the wrong sign.
    """
    unknown = sorted(set(_result_field_names(pr)) - KNOWN_RESULT_FIELDS)
    if unknown:
        raise ValueError(
            f"the result holds field(s) {', '.join(unknown)} with no rule for how a "
            "transform moves them, so it cannot be transformed. Transforms act on "
            "calibrated and merged results as PIVTOOLs writes them."
        )


def _relayout_grid_fields(pr: Any, base_name: str) -> None:
    """Lay every field on the grid out again by the flip or rotation ``base_name``.

    Every field's shape is checked before any is laid out, so a refusal leaves the
    pass as it was.

    Raises:
        ValueError: a filled grid field is not the shape of the result's ux, naming it.
    """
    permutation = GRID_TRANSFORMS[base_name]
    grid_shape = np.asarray(pr.ux).shape
    fields = {}
    for name in _GRID_FIELDS:
        if not hasattr(pr, name):
            continue
        arr = np.asarray(getattr(pr, name))
        if arr.size == 0:
            continue
        if arr.shape != grid_shape:
            raise ValueError(
                f"the result's {name} is {arr.shape} but its ux is {grid_shape}, so "
                "it does not sit on the vector grid and cannot be transformed with it"
            )
        fields[name] = arr
    laid_out = {name: permutation.apply(arr) for name, arr in fields.items()}
    for name, arr in laid_out.items():
        setattr(pr, name, arr)


def _scale(pr: Any, names: Iterable[str], factor: float) -> None:
    for name in names:
        if hasattr(pr, name):
            setattr(pr, name, np.asarray(getattr(pr, name)) * factor)


def apply_transformation_to_piv_result(pr: Any, transformation: str) -> None:
    """Apply one transformation to a result element (one pass), in place.

    A flip or rotation (:data:`GEOMETRIC_MAPS`) lays every grid field out again
    (:data:`GRID_TRANSFORMS`) and maps the directional fields by the same M: the
    velocity pair and any position pair as vectors, every stress-like triple as
    M T M^T; scalars keep their values, and so do the camera-pixel ensemble fields
    (:data:`CAMERA_FRAME_FIELDS`), which stay in the camera's pixel axes (``pred_y``
    down the image) after any transform. A velocity
    operation (:data:`VELOCITY_MAPS`) maps the velocity pair and every stress-like
    triple alike and moves nothing else. ``scale_velocity:k`` multiplies the velocities
    by k and the stress-like triples by k squared; ``scale_coords:k`` multiplies any
    position pair by k. The coordinates.mat of the run is transformed apart, by
    :func:`apply_transformation_to_coordinates`.

    Args:
        pr: One pass of a piv_result or ensemble_result struct.
        transformation: One of :data:`VALID_TRANSFORMATIONS`, the parametric ones with
            their ``:factor``.

    Raises:
        ValueError: the transformation is not one, a scale has no factor, the result
            holds a field no rule covers, or a grid field is not on the vector grid;
            each named, with nothing changed.
    """
    logger.debug(f"Applying transformation {transformation} to piv_result")
    base_name, param = parse_parametric_transform(transformation)
    _require_known_fields(pr)

    if base_name in GEOMETRIC_MAPS:
        m = GEOMETRIC_MAPS[base_name]
        _relayout_grid_fields(pr, base_name)
        _map_pair(pr, VELOCITY_PAIR, m)
        _map_pair(pr, POSITION_PAIR, m)
        for triple in TENSOR_TRIPLES:
            _map_tensor(pr, triple, m)
    elif base_name in VELOCITY_MAPS:
        m = VELOCITY_MAPS[base_name]
        _map_pair(pr, VELOCITY_PAIR, m)
        for triple in TENSOR_TRIPLES:
            _map_tensor(pr, triple, m)
    elif base_name in PARAMETRIC_TRANSFORMS:
        if param is None:
            raise ValueError(f"{base_name} needs a factor, as '{base_name}:k'")
        if base_name == "scale_velocity":
            _scale(pr, VELOCITY_PAIR + (OUT_OF_PLANE_VELOCITY,), param)
            _scale(pr, (f for triple in TENSOR_TRIPLES for f in triple), param**2)
        else:
            _scale(pr, POSITION_PAIR, param)
    else:
        raise ValueError(
            f"{transformation!r} is not a transformation "
            f"(one of: {', '.join(VALID_TRANSFORMATIONS)})"
        )


def apply_transformation_to_coordinates(
    coords: np.ndarray, run: int, transformation: str
) -> None:
    """Apply one transformation to the coordinates of run ``run``, in place.

    A flip or rotation lays the x and y grids out again (:data:`GRID_TRANSFORMS`) and
    maps each position by its M (:data:`GEOMETRIC_MAPS`), as
    :func:`apply_transformation_to_piv_result` does the vectors, so every vector keeps
    its position. ``scale_coords:k`` multiplies x and y by k. The velocity operations
    and ``scale_velocity`` leave the coordinates as they are. A run without a grid is
    left as it is.

    Args:
        coords: Coordinates array (an object array of runs, or one run's struct).
        run: 1-based run number.
        transformation: One of :data:`VALID_TRANSFORMATIONS`.

    Raises:
        ValueError: a scale has no factor, or the name is no transformation.
    """
    base_name, param = parse_parametric_transform(transformation)
    if base_name in PARAMETRIC_TRANSFORMS and param is None:
        raise ValueError(f"{base_name} needs a factor, as '{base_name}:k'")
    if base_name not in VALID_TRANSFORMATIONS:
        raise ValueError(f"{transformation!r} is not a transformation")
    if base_name not in GEOMETRIC_MAPS and base_name != "scale_coords":
        return

    cx, cy = extract_coordinates(coords, run)
    if cx.size == 0 or cy.size == 0:
        return
    if base_name == "scale_coords":
        new_x, new_y = cx * param, cy * param
    else:
        permutation = GRID_TRANSFORMS[base_name]
        laid_out = (permutation.apply(cx), permutation.apply(cy))
        (j0, s0), (j1, s1) = _signed_sources(GEOMETRIC_MAPS[base_name])
        new_x, new_y = _signed(laid_out[j0], s0), _signed(laid_out[j1], s1)

    if isinstance(coords, np.ndarray) and coords.dtype == object:
        coords[run - 1].x = new_x
        coords[run - 1].y = new_y
    else:
        coords.x = new_x
        coords.y = new_y


def result_key_of(mat: Dict) -> str:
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
    result_key = result_key_of(mat)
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
    mat: Dict, coords_mat: Dict, coords_file: Path
) -> Tuple[Dict, Dict]:
    """
    Restore piv_result/ensemble_result and coordinates from _original backups and remove backups.

    Args:
        mat: Dictionary containing piv_result/ensemble_result and _original backup
        coords_mat: The run's coordinates.mat (:func:`load_coords_for_transform`)
        coords_file: That file, for the message

    Returns:
        Tuple of (updated_mat, updated_coords_mat) with original data restored

    Raises:
        ValueError: the coordinates carry a grid layout record but no copy of it from
            before the transform, so the restored coordinates would keep a record
            turned with them; the message names ``coords_file``. Nothing is changed.
    """
    _require_grid_record_backup(coords_mat, coords_file)
    if restore_original_frame(mat):
        mat[PENDING_KEY] = []
    restore_original_coordinates(coords_mat, coords_file)
    return mat, coords_mat


def _require_grid_record_backup(coords_mat: Dict, coords_file: Path) -> None:
    """Refuse coordinates whose backup cannot restore their grid layout record.

    Raises:
        ValueError: the coordinates carry a grid layout record and a copy from before
            the transform, but no copy of the record, so the restored coordinates
            would keep a record turned with them; the message names ``coords_file``.
    """
    if (
        "coordinates_original" in coords_mat
        and GRID_PERMUTATION_VARIABLE in coords_mat
        and GRID_PERMUTATION_BACKUP not in coords_mat
    ):
        raise ValueError(
            f"{coords_file}: the coordinates have a copy from before the transform "
            f"but their grid layout record ({GRID_PERMUTATION_VARIABLE}) has none, so "
            "the transform cannot be cleared. Re-apply the calibration."
        )


def restore_original_frame(mat: Dict) -> bool:
    """Put a frame's result back from the backup its first viewer transform made
    (``piv_result_original`` or ``ensemble_result_original``), dropping the backup.

    Returns:
        Whether the frame held a backup.
    """
    result_key = result_key_of(mat)
    backup_key = f"{result_key}_original"
    if backup_key not in mat:
        return False
    logger.debug(f"Restoring: {backup_key} -> {result_key}")
    mat[result_key] = mat.pop(backup_key)
    return True


def restore_original_coordinates(coords_mat: Dict, coords_file: Path) -> None:
    """Put coordinates.mat (``coords_file``) back from the backup the first viewer
    transform made (``coordinates_original`` and the grid layout record's copy),
    dropping it. Left as it is when it holds no backup.

    Raises:
        ValueError: the record has no copy to restore (:func:`_require_grid_record_backup`,
            naming ``coords_file``); nothing is changed.
    """
    _require_grid_record_backup(coords_mat, coords_file)
    if "coordinates_original" not in coords_mat:
        return
    logger.debug("Restoring: coordinates_original -> coordinates")
    coords_mat["coordinates"] = coords_mat.pop("coordinates_original")
    if GRID_PERMUTATION_BACKUP in coords_mat:
        coords_mat[GRID_PERMUTATION_VARIABLE] = coords_mat.pop(GRID_PERMUTATION_BACKUP)


def has_original_backup(mat: Dict) -> bool:
    """
    Check if original backup exists for this frame.

    Args:
        mat: Dictionary containing piv_result or ensemble_result data

    Returns:
        True if _original backup exists in mat
    """
    return "piv_result_original" in mat or "ensemble_result_original" in mat


def transform_result_runs(piv_result: Any, transformations: List[str]) -> None:
    """Apply ``transformations`` in order to every pass of a frame's result that
    holds a vector grid (:func:`run_has_vectors`), in place.

    Raises:
        ValueError: as :func:`apply_transformation_to_piv_result`.
    """
    runs = (
        piv_result
        if isinstance(piv_result, np.ndarray) and piv_result.dtype == object
        else [piv_result]
    )
    for pr in runs:
        if run_has_vectors(pr):
            for trans in transformations:
                apply_transformation_to_piv_result(pr, trans)


class FrameOutcome(NamedTuple):
    """What :func:`process_frame_worker` did with one file."""

    # Why the file was not (or, checking only, would not be) written, as
    # "ExceptionType: message"; None when it was.
    refused: Optional[str]
    # The file already held the list asked for, so it was left as it was.
    already_transformed: bool


def process_frame_worker(
    mat_file: Path,
    transformations: List[str],
    from_original: bool,
    write: bool = True,
) -> FrameOutcome:
    """Transform one vector file in place, in a worker process.

    A frame the viewer previewed a transform on is first put back from its backup
    (:func:`restore_original_frame`) and its pending list dropped, so whatever was
    clicked on it, the file then holds the data its record of applied
    transformations describes (:func:`read_applied_transformations`). Every run with
    vectors then gets ``transformations`` and the record is updated. It rewrites the
    vectors only: the run's coordinates.mat is shared by every frame, so the caller
    transforms it once. At module level so a ProcessPoolExecutor can pickle it.

    Args:
        mat_file: The file holding piv_result or ensemble_result.
        transformations: The transformations, in order.
        from_original: True for a list against the data the run was made with (the
            command line, config.yaml's lists): a file already transformed with the
            same list is left as it is, one transformed with another is refused
            (:func:`configured_list_to_apply`). False for a list continuing from
            what the file holds (the viewer applying a clicked list to every frame).
        write: False to check the file only: everything is done in memory and
            nothing is saved (:func:`refused_frames`).

    Returns:
        The outcome. A refused file (by :func:`require_current_transform_rules`,
        :func:`configured_list_to_apply`, for a field no rule covers, or not readable
        or writable) is left as it was.

    Raises:
        Any fault other than those refusals (``OSError``, or ``ValueError``, which a
        file scipy cannot read is raised as by :func:`load_mat_for_transform`): it
        reaches the caller through ``future.result()``, never reported as a refused
        frame.
    """
    mat_file = Path(mat_file)
    try:
        mat = load_mat_for_transform(mat_file)
        require_current_transform_rules(mat, mat_file)
        if not any(k in mat for k in ("ensemble_result", "piv_result")):
            raise ValueError(f"{mat_file} holds no piv_result or ensemble_result")
        restored = restore_original_frame(mat)
        mat.pop(PENDING_KEY, None)
        applied = read_applied_transformations(mat, mat_file)
        if from_original and not configured_list_to_apply(
            applied, transformations, mat_file
        ):
            # Already transformed with the list; a preview put back is written.
            if write and restored:
                stamp_transform_rules(mat, applied)
                save_mat_from_transform(mat_file, mat_dict_to_saveable(mat, mat_file))
            return FrameOutcome(refused=None, already_transformed=True)
        transform_result_runs(mat[result_key_of(mat)], transformations)
        if write:
            stamp_transform_rules(mat, [*applied, *transformations])
            save_mat_from_transform(mat_file, mat_dict_to_saveable(mat, mat_file))
        return FrameOutcome(refused=None, already_transformed=False)

    except (OSError, ValueError) as e:
        # Not readable or writable, or refused by name: the reason goes back to the
        # caller, which names the frame.
        return FrameOutcome(
            refused=f"{type(e).__name__}: {e}", already_transformed=False
        )


def refused_frames(
    worker: Callable[..., FrameOutcome], calls: Sequence[Tuple[Path, tuple]]
) -> List[str]:
    """Every frame a transform would refuse, found before any file is written.

    Each ``(path, args)`` in ``calls`` runs ``worker(*args, write=False)`` in a
    worker process: the frame is read, checked and transformed in memory, and nothing
    is saved. A transform calls this on every frame first, so a frame refused on its
    own (older rules, a field no rule covers, a field off the vector grid) stops it
    before the vectors or the coordinates are written.

    Returns:
        "path (reason)" for each refused frame, sorted; empty when none is.
    """
    refused: List[str] = []
    if not calls:
        return refused
    with ProcessPoolExecutor(
        max_workers=get_max_workers(len(calls)), initializer=worker_initializer
    ) as executor:
        futures = {
            executor.submit(worker, *args, write=False): path for path, args in calls
        }
        for future in as_completed(futures):
            reason = future.result().refused
            if reason is not None:
                refused.append(f"{futures[future]} ({reason})")
    return sorted(refused)


# =============================================================================
# Canonical State for Transform Simplification
# =============================================================================


# The operations a simplified list is written with, in the order the search tries
# them, so of two equally short lists the one with the earlier operations is kept.
SIMPLIFY_ORDER = (
    "rotate_90_cw",
    "rotate_180",
    "rotate_90_ccw",
    "flip_ud",
    "flip_lr",
    "swap_ux_uy",
    "invert_ux_uy",
    "invert_ux",
    "invert_uy",
)
# The flips and rotations make the eight maps of the square on the grid and, with
# them, on the velocity; the velocity operations make the eight on the velocity alone.
N_SIMPLIFY_STATES = 8 * 8

CanonicalKey = Tuple[GridPermutation, PlaneMap]


@functools.lru_cache(maxsize=1)
def _shortest_lists() -> Dict[CanonicalKey, Tuple[str, ...]]:
    """The shortest list of flips, rotations and velocity operations reaching each
    (grid reordering, velocity map), found breadth first over :data:`SIMPLIFY_ORDER`.

    Breadth first, so no list is longer than any chain reaching the same state: a
    simplified list is never longer than the clicked one. Emitting the flips and
    rotations first and the velocity operations after would not be: a swap clicked
    before a quarter turn becomes a swap and two negations after it.
    """
    shortest: Dict[CanonicalKey, Tuple[str, ...]] = {
        (IDENTITY_PERMUTATION, IDENTITY_MAP): ()
    }
    level = [((), TransformCanonicalState())]
    while len(shortest) < N_SIMPLIFY_STATES:
        next_level = []
        for names, state in level:
            for name in SIMPLIFY_ORDER:
                moved = copy.copy(state)
                moved.apply_transform(name)
                key = (moved.grid, moved.velocity)
                if key not in shortest:
                    shortest[key] = names + (name,)
                    next_level.append((names + (name,), moved))
        if not next_level:
            raise RuntimeError(
                f"the operations reach {len(shortest)} of {N_SIMPLIFY_STATES} "
                "grid and velocity maps"
            )
        level = next_level
    return shortest


@dataclass
class TransformCanonicalState:
    """What a chain of transformations does, independent of how it was clicked.

    A flip or rotation acts on the grid, the coordinates and the velocity together
    (one element of the eight maps of the square), so the chain's flips and rotations
    are tracked as one composed grid reordering (``grid``, by
    :meth:`GridPermutation.then` over :data:`GRID_TRANSFORMS`), which fixes the map of
    the coordinates too. The velocity operations act on the velocity alone, and do not
    commute with the flips and rotations nor with each other, so the velocity is
    tracked as the whole map of its saved components (``velocity``, a signed
    permutation). The scales commute with everything.
    """

    grid: GridPermutation = IDENTITY_PERMUTATION
    velocity: PlaneMap = IDENTITY_MAP
    velocity_scale: float = 1.0
    coord_scale: float = 1.0

    def apply_transform(self, transformation: str) -> None:
        """Apply a transformation to update canonical state."""
        base_name, param = parse_parametric_transform(transformation)

        if base_name in GEOMETRIC_MAPS:
            self.grid = self.grid.then(GRID_TRANSFORMS[base_name])
            self.velocity = compose_maps(GEOMETRIC_MAPS[base_name], self.velocity)
        elif base_name in VELOCITY_MAPS:
            self.velocity = compose_maps(VELOCITY_MAPS[base_name], self.velocity)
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

    def to_minimal_operations(self) -> List[str]:
        """The shortest list that does what the tracked chain does
        (:func:`_shortest_lists`), then the scales, which commute with everything."""
        result = list(_shortest_lists()[(self.grid, self.velocity)])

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
        >>> simplify_transformations(["flip_ud", "flip_lr"])
        ["rotate_180"]
        >>> simplify_transformations(["swap_ux_uy", "rotate_90_cw"])
        ["swap_ux_uy", "rotate_90_cw"]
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
