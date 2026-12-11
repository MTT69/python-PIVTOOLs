"""calibration.record — one ``.mat`` model record, saved into the calibration source.

A single MATLAB-inspectable record per model, replacing the three legacy formats
(pinhole .mat, stereo .mat, polynomial in config.yaml). Models are written **into
the calibration source folder** (``config.get_calibration_source(idx)``), so a
project can hold many runs and each calibration lives with the images it came from.
No ``base_path/calibration`` fallback.

Directory layout (root = ``<source>/calibration`` or, for container sources,
``<source>.parent/calibration/<source>.stem``; see ``root_for_source``):

    <root>/Cam{N}/{board}_planar/model/model_{model_type}.mat            (mono)
    <root>/stereo_{board}_cam{A}_cam{B}/model/stereo_model_{model_type}.mat  (stereo)

Filenames are per model type (``model_pinhole.mat`` / ``model_polynomial.mat`` ...)
so fitting a second type never clobbers the first. ``resolve_mono_path`` /
``resolve_stereo_path`` pick the file; when several types exist and no type is
requested, resolution errors listing them — never a silent pick.

Every record stamps ``contract_version`` and the resolved world frame so a stale
model can never be silently misread.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from scipy.io import loadmat, savemat
from scipy.io.matlab import MatReadError

# Canonical home is pivtools_core (the settings sidecar and image loaders need
# it without importing pivtools_gui); re-exported here for existing callers.
from pivtools_core.calibration_settings import root_for_source  # noqa: F401
from pivtools_core.config_schema.board_preset import FRONT_SIDE

from .camera_model import (
    CameraModel,
    DistortionModel,
    Polynomial3DModel,
    PolynomialModel,
    ScaleFactorModel,
)
from .detection.charuco import CHARUCO_MIN_OPENCV, opencv_major_minor
from .frames import CONTRACT_VERSION

# A mono model is a 3D pinhole, a single-plane polynomial, a single-view 3D
# polynomial, or a uniform scale factor. All expose ``back_project_to_plane`` so the
# apply path treats them identically; the pinhole and 3D polynomial additionally
# expose ``project`` / ``jacobian`` for stereo reconstruction.
MonoModel = Union[CameraModel, PolynomialModel, Polynomial3DModel, ScaleFactorModel]


class OutdatedRecordError(ValueError):
    """A calibration record made by an older PIVTOOLs that this build will not read.

    Its message is the one sentence the user acts on (the file was made by an older
    PIVTOOLs, please recalibrate), so a route shows it verbatim. A ``ValueError`` so
    every caller that already refuses a bad record refuses this one too.
    """


# ---------------------------------------------------------------------------
# Path resolution (into the calibration source folder)
# ---------------------------------------------------------------------------


def mono_model_dir_for_source(source: Path, camera: int, board: str) -> Path:
    return root_for_source(source) / f"Cam{camera}" / f"{board}_planar" / "model"


def stereo_model_dir_for_source(source: Path, cam1: int, cam2: int, board: str) -> Path:
    """Rig-level dir for a stereo pair calibrated with ``board``.

    The pair is canonicalised (ascending) so ``(2, 1)`` and ``(1, 2)`` resolve to ONE
    record rather than silently forking two calibrations of the same physical pair.
    The record itself still stores ``cam1``/``cam2`` in the order
    the solve used.

    The board is part of the path, as for mono (``Cam{N}/{board}_planar``) and joint
    (``joint_{board}``) dirs: without it, dotboard, ChArUco and stepped calibrations of
    one pair shared one model file, one ``inputs.mat`` and one figures folder and
    silently overwrote each other.

    ``board`` is the bare board name (``"dotboard"``, ``"charuco"``, ``"stepped"``).
    An underscore is rejected: it would make the dir name ambiguous to parse
    (``settings_seed`` splits it on ``_``), and it catches a fused config ``active``
    name such as ``"stereo_charuco"`` that would otherwise silently resolve to a
    ``stereo_stereo_charuco_...`` dir no calibration ever wrote.
    """
    if not isinstance(board, str) or not board or "_" in board:
        raise ValueError(
            f"stereo model dir needs a bare board name (e.g. 'charuco'), got {board!r}"
        )
    a, b = sorted((int(cam1), int(cam2)))
    return root_for_source(source) / f"stereo_{board}_cam{a}_cam{b}" / "model"


def joint_model_dir_for_source(source: Path, board: str) -> Path:
    """Rig-level dir for the unified joint multi-camera record (one file, all cameras)."""
    return root_for_source(source) / f"joint_{board}" / "model"


def joint_model_dir(config, source_path_idx: int, board: str) -> Path:
    return joint_model_dir_for_source(
        config.get_calibration_source(source_path_idx), board
    )


def calibration_output_root(config, source_path_idx: int = 0) -> Path:
    """Root for calibration output, derived from the configured calibration SOURCE."""
    return root_for_source(config.get_calibration_source(source_path_idx))


def mono_model_dir(config, source_path_idx: int, camera: int, board: str) -> Path:
    return mono_model_dir_for_source(
        config.get_calibration_source(source_path_idx), camera, board
    )


def stereo_model_dir(
    config, source_path_idx: int, cam1: int, cam2: int, board: str
) -> Path:
    return stereo_model_dir_for_source(
        config.get_calibration_source(source_path_idx), cam1, cam2, board
    )


# ---------------------------------------------------------------------------
# World frame provenance
# ---------------------------------------------------------------------------


@dataclass
class WorldFrame:
    """The world frame of a calibration, stored once in its record.

    Made by ``world_frame.resolve_frame`` (or, for the scale factor, from its direction
    pair). The world point of a board-frame point ``p`` (mm) is

        world = rotation @ (p - origin_board_mm) + (origin_mm[0], origin_mm[1], 0)

    ``rotation`` is a proper signed permutation (det +1) taking the board frame's axes to
    the world's, so the world frame is right-handed. Its +Z = +X x +Y is the board's own
    +Z: on a dot board it leaves the front face, as in DaVis, so it points toward camera 1
    when camera 1 sees the front face and away from it when camera 1 sees the back; on a
    ChArUco board it leaves the printed face, toward camera 1. The board frame is the board
    drawing's own (DaVis's world frame for a LaVision plate; for ChArUco x along the corner
    columns, y up the printed board).

    ``mode`` names the source: ``clicks`` (origin, +X, +Y clicked on camera 1's datum
    view), ``fiducials`` (the drawing's frame, read from a preset's fiducials), ``image``
    (the image-anchored default: +X the board axis nearest image-right, +Y the one nearest
    image-up) or ``scale_factor``. ``origin_px`` / ``x_axis_px`` / ``y_axis_px`` are, on
    camera 1's datum view, the origin and one point along each of +X and +Y: the clicked
    dots in ``clicks`` mode, otherwise the frame's origin and one pitch along each axis
    mapped into the image (for drawing the frame's arrows). They are for drawing only:
    when the datum view cannot map them (too few points on the origin's plane, or points
    in line) they are None and ``arrows_note`` says why; ``arrows_note`` is "" otherwise.
    """

    mode: str
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    origin_board_mm: np.ndarray = field(default_factory=lambda: np.zeros(3))
    # World (X, Y) mm of the origin. A non-zero value translates every world point
    # before the pose fit, so the baked R, t (and the calibrated PIV coordinates) read
    # in the user's frame.
    origin_mm: np.ndarray = field(default_factory=lambda: np.zeros(2))
    origin_px: Optional[np.ndarray] = None
    x_axis_px: Optional[np.ndarray] = None
    y_axis_px: Optional[np.ndarray] = None
    arrows_note: str = ""
    # Per-camera (X, Y) mm placement into the SHARED multi-camera rig frame, computed
    # post-fit by the global-coordinate chain (datum + overlap pairs) and added to
    # every calibrated coordinate at apply time. None / absent == (0, 0) == this camera
    # is its own frame. Distinct from origin_mm (which is fit-time, baked into R, t):
    # world_offset_mm is applied AFTER back-projection. Regenerating the model builds a
    # fresh WorldFrame, so a stale global placement can never bleed into the next run.
    world_offset_mm: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.rotation = np.asarray(self.rotation, dtype=np.float64).reshape(3, 3)
        self.origin_board_mm = np.asarray(
            self.origin_board_mm, dtype=np.float64
        ).reshape(3)
        self.origin_mm = np.asarray(self.origin_mm, dtype=np.float64).reshape(2)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass
class MonoRecord:
    camera: int
    board_type: str  # 'dotboard' | 'charuco'
    camera_model: MonoModel  # CameraModel (pinhole) or PolynomialModel
    world_frame: WorldFrame
    per_view_rms: List[float] = field(default_factory=list)
    board_meta: Dict[str, Any] = field(default_factory=dict)
    contract_version: int = CONTRACT_VERSION


@dataclass
class JointRecord:
    """Unified multi-camera calibration: all cameras + one shared released board, one file.

    The joint solve (``joint.run_joint``) puts every camera in ONE world frame and fits a
    single released board they all agree on. Storage is unified (this record), but downstream
    consumers still want a per-camera ``CameraModel``; ``models[cam]`` and the
    ``load_camera_model`` resolver provide that view without callers knowing the file is joint.
    """

    cameras: List[int]
    board_type: str  # joint_driver.JOINT_BOARDS: 'dotboard' | 'stepped' | 'charuco'
    models: Dict[int, CameraModel]  # per-camera pinhole (datum-view pose)
    # Each dot's key -> its released (x, y, z) mm. A flat board's key is its (X, Y)
    # world-grid index, a stepped board's its drawing label (i, j, level, lattice
    # number; world_frame.stepped_board_keys).
    board: Dict[Tuple[int, ...], np.ndarray]
    world_frame: WorldFrame
    spacing_mm: float = 0.0
    board_release: str = "full3d"
    per_camera_rms: Dict[int, float] = field(default_factory=dict)
    rms_px: float = 0.0
    board_meta: Dict[str, Any] = field(default_factory=dict)
    # Pose-diversity diagnostic as the flat parallel-array dict from
    # ``joint.pose_diversity_to_meta`` (inflate with ``joint.pose_diversity_from_meta``).
    # A solve output, so a typed field rather than ``board_meta`` (which leaks into every
    # per-camera MonoRecord). Always written with every field of
    # :data:`POSE_DIVERSITY_KEYS` (``save_joint`` refuses one without); a record without
    # the variable, or missing a field of it, is stale and ``load_joint`` raises naming
    # it. Never default a missing field inside a present block.
    pose_diversity: Dict[str, Any] = field(default_factory=dict)
    # Cameras whose k2 the solve held at 0 (few labelled images and fit.fix_k2 set).
    # Always written; a record without the variable is stale and ``load_joint`` raises.
    k2_fixed_cameras: List[int] = field(default_factory=list)
    model_type: str = "pinhole"
    contract_version: int = CONTRACT_VERSION


# A non-empty self_cal block without a field every self-calibration writes
# (``self_cal.baked_block``) was not written by this PIVTOOLs: its extrinsics may hold
# a bake it does not describe, so it is never read with a stand-in and the remedy is a
# new model. Every reader of the block refuses it with this sentence, naming the fields.
SELF_CAL_BLOCK_STALE = (
    "the stored self-calibration lacks {fields}, which this PIVTOOLs writes with every "
    "self-calibration: it is stale; regenerate the stereo model and re-run "
    "self-calibration"
)

# The applied laser-sheet correction of a self_cal block: zero on a baked block, whose
# correction lives in the extrinsics.
SELF_CAL_APPLIED_FIELDS = ("z_offset", "tilt_x", "tilt_y")


@dataclass
class StereoRecord:
    cam1: int
    cam2: int
    board_type: str
    # Pinhole (CameraModel) or single-view 3D polynomial (Polynomial3DModel), both in
    # the shared world frame. A polynomial pair has no extrinsic pose, so R/T are None.
    model1: Union[CameraModel, Polynomial3DModel]
    model2: Union[CameraModel, Polynomial3DModel]
    R_stereo: Optional[np.ndarray]  # cam1 -> cam2; None for a polynomial pair
    T_stereo: Optional[np.ndarray]  # cam1 -> cam2 (3,1); None for a polynomial pair
    world_frame: WorldFrame
    per_view_rms1: List[float] = field(default_factory=list)
    per_view_rms2: List[float] = field(default_factory=list)
    board_meta: Dict[str, Any] = field(default_factory=dict)
    # Stereo self-calibration result (Wieneke disparity minimisation), written by a
    # post-model self-cal run (self_cal.baked_block, its only writer). Empty == no
    # self-cal == sheet at the datum plane. Every written block carries:
    # - the applied sheet z_offset (mm), tilt_x/tilt_y (rad): zero, as the correction
    #   is baked into the extrinsics, and baked=1;
    # - fitted_z_offset/fitted_tilt_x/fitted_tilt_y: the total sheet over all bakes,
    #   in the clicked frame; last_fitted_*: this run's increment; n_bakes;
    # - the cumulative map cum_rvec_x/y/z and cum_t_x/y/z;
    # - the run: converged, final_rms_disparity (px), n_iterations, n_images,
    #   window_size (px), overlap (%);
    # - source: always "auto", recording that the sheet was fitted from the particle
    #   images' disparity; nothing reads it but the result payload, which echoes it.
    # A non-empty block missing a field is stale (SELF_CAL_BLOCK_STALE). Regenerating
    # the stereo model builds a fresh record with this empty, so a stale offset can
    # never bleed into the next run.
    self_cal: Dict[str, Any] = field(default_factory=dict)
    contract_version: int = CONTRACT_VERSION

    def _applied_sheet(self, field_name: str) -> float:
        """One field of the applied sheet correction: 0.0 with no self-calibration
        (an empty block), else the stored value.

        Raises:
            ValueError: The block is not empty and lacks a field of
                :data:`SELF_CAL_APPLIED_FIELDS` (:data:`SELF_CAL_BLOCK_STALE`, naming
                each missing one).
        """
        if not self.self_cal:
            return 0.0
        missing = [k for k in SELF_CAL_APPLIED_FIELDS if k not in self.self_cal]
        if missing:
            raise ValueError(SELF_CAL_BLOCK_STALE.format(fields=", ".join(missing)))
        return float(self.self_cal[field_name])

    @property
    def sc_z_offset(self) -> float:
        return self._applied_sheet("z_offset")

    @property
    def sc_tilt_x(self) -> float:
        return self._applied_sheet("tilt_x")

    @property
    def sc_tilt_y(self) -> float:
        return self._applied_sheet("tilt_y")


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------


def _empty_if_none(arr: Optional[np.ndarray]) -> np.ndarray:
    return np.array([]) if arr is None else np.asarray(arr, dtype=np.float64)


def _world_frame_to_dict(wf: WorldFrame) -> Dict[str, Any]:
    return {
        "mode": str(wf.mode),
        "origin_px": _empty_if_none(wf.origin_px),
        "x_axis_px": _empty_if_none(wf.x_axis_px),
        "y_axis_px": _empty_if_none(wf.y_axis_px),
        "arrows_note": str(wf.arrows_note),
        "rotation": np.asarray(wf.rotation, dtype=np.float64),
        "origin_board_mm": np.asarray(wf.origin_board_mm, dtype=np.float64),
        "origin_mm": np.asarray(wf.origin_mm, dtype=np.float64),
        "world_offset_mm": _empty_if_none(wf.world_offset_mm),
    }


def _world_frame_from(obj, path: Path) -> WorldFrame:
    """Inverse of ``_world_frame_to_dict``. Every field is always written, so a missing one
    raises (stale file); an empty array field is the writer's encoding of None."""

    def arr_or_none(v):
        a = np.asarray(v, dtype=np.float64).reshape(-1)
        return None if a.size == 0 else a

    def req(name):
        return _require_attr(obj, name, path, "world_frame")

    def text(v) -> str:
        # loadmat reads an empty string back as an empty char array.
        return "" if np.asarray(v).size == 0 else str(_scalar(v))

    return WorldFrame(
        mode=str(_scalar(req("mode"))),
        origin_px=arr_or_none(req("origin_px")),
        x_axis_px=arr_or_none(req("x_axis_px")),
        y_axis_px=arr_or_none(req("y_axis_px")),
        arrows_note=text(req("arrows_note")),
        rotation=np.asarray(req("rotation"), dtype=np.float64),
        origin_board_mm=np.asarray(req("origin_board_mm"), dtype=np.float64),
        origin_mm=np.asarray(req("origin_mm"), dtype=np.float64),
        world_offset_mm=arr_or_none(req("world_offset_mm")),
    )


def _camera_to_dict(cm: CameraModel) -> Dict[str, Any]:
    return {
        "camera_matrix": np.asarray(cm.K, dtype=np.float64),
        "dist_coeffs": np.asarray(cm.dist, dtype=np.float64).reshape(1, -1),
        "R": np.asarray(cm.R, dtype=np.float64),
        "t": np.asarray(cm.t, dtype=np.float64).reshape(3, 1),
        "rvec": cm.rvec.reshape(3, 1),
        "image_width": int(cm.image_size[0]),
        "image_height": int(cm.image_size[1]),
        "distortion_model": str(cm.distortion_model.value),
        "rms": float(cm.rms),
    }


def _camera_from(obj) -> CameraModel:
    return CameraModel(
        K=np.asarray(obj.camera_matrix, dtype=np.float64).reshape(3, 3),
        dist=np.asarray(obj.dist_coeffs, dtype=np.float64).reshape(-1),
        R=np.asarray(obj.R, dtype=np.float64).reshape(3, 3),
        t=np.asarray(obj.t, dtype=np.float64).reshape(3, 1),
        image_size=(int(_scalar(obj.image_width)), int(_scalar(obj.image_height))),
        distortion_model=DistortionModel(str(_scalar(obj.distortion_model))),
        rms=float(_scalar(obj.rms)),
    )


def _polynomial_to_dict(pm: PolynomialModel) -> Dict[str, Any]:
    return {
        "coeffs_x": np.asarray(pm.coeffs_x, dtype=np.float64).reshape(1, -1),
        "coeffs_y": np.asarray(pm.coeffs_y, dtype=np.float64).reshape(1, -1),
        "x0": float(pm.x0),
        "sx": float(pm.sx),
        "y0": float(pm.y0),
        "sy": float(pm.sy),
        "image_width": int(pm.image_size[0]),
        "image_height": int(pm.image_size[1]),
        "rms_x_mm": float(pm.rms_x_mm),
        "rms_y_mm": float(pm.rms_y_mm),
    }


def _polynomial_from(obj) -> PolynomialModel:
    return PolynomialModel(
        coeffs_x=np.asarray(obj.coeffs_x, dtype=np.float64).reshape(-1),
        coeffs_y=np.asarray(obj.coeffs_y, dtype=np.float64).reshape(-1),
        x0=float(_scalar(obj.x0)),
        sx=float(_scalar(obj.sx)),
        y0=float(_scalar(obj.y0)),
        sy=float(_scalar(obj.sy)),
        image_size=(int(_scalar(obj.image_width)), int(_scalar(obj.image_height))),
        rms_x_mm=float(_scalar(obj.rms_x_mm)),
        rms_y_mm=float(_scalar(obj.rms_y_mm)),
    )


def _polynomial3d_to_dict(pm: Polynomial3DModel) -> Dict[str, Any]:
    return {
        "coeffs_u": np.asarray(pm.coeffs_u, dtype=np.float64).reshape(1, -1),
        "coeffs_v": np.asarray(pm.coeffs_v, dtype=np.float64).reshape(1, -1),
        "x0": float(pm.x0),
        "sx": float(pm.sx),
        "y0": float(pm.y0),
        "sy": float(pm.sy),
        "z0": float(pm.z0),
        "sz": float(pm.sz),
        "image_width": int(pm.image_size[0]),
        "image_height": int(pm.image_size[1]),
        "rms_px": float(pm.rms_px),
        "plane_rms_px": np.asarray(pm.plane_rms_px, dtype=np.float64).reshape(1, -1),
    }


def _polynomial3d_from(obj) -> Polynomial3DModel:
    return Polynomial3DModel(
        coeffs_u=np.asarray(obj.coeffs_u, dtype=np.float64).reshape(-1),
        coeffs_v=np.asarray(obj.coeffs_v, dtype=np.float64).reshape(-1),
        x0=float(_scalar(obj.x0)),
        sx=float(_scalar(obj.sx)),
        y0=float(_scalar(obj.y0)),
        sy=float(_scalar(obj.sy)),
        z0=float(_scalar(obj.z0)),
        sz=float(_scalar(obj.sz)),
        image_size=(int(_scalar(obj.image_width)), int(_scalar(obj.image_height))),
        rms_px=float(_scalar(obj.rms_px)),
        plane_rms_px=tuple(np.asarray(obj.plane_rms_px, dtype=np.float64).reshape(-1)),
    )


def _scale_factor_to_dict(sf: ScaleFactorModel) -> Dict[str, Any]:
    return {
        "origin_px": np.asarray(sf.origin_px, dtype=np.float64).reshape(1, 2),
        "mm_per_pixel": float(sf.mm_per_pixel),
        "x_dir": str(sf.x_dir),
        "y_dir": str(sf.y_dir),
    }


def _scale_factor_from(obj, path: Path) -> ScaleFactorModel:
    def req(name):
        return _require_attr(obj, name, path, "scale_factor_model")

    return ScaleFactorModel(
        origin_px=np.asarray(obj.origin_px, dtype=np.float64).reshape(2),
        mm_per_pixel=float(_scalar(obj.mm_per_pixel)),
        x_dir=str(_scalar(req("x_dir"))),
        y_dir=str(_scalar(req("y_dir"))),
    )


def _check_contract(mat: dict, path: Path) -> int:
    """Compare a record's stamped ``contract_version`` with ``CONTRACT_VERSION``.

    The comparison keeps the module's promise that a stale model is never silently
    misread. A missing stamp or an older version is an ``OutdatedRecordError``
    (recalibrate); a newer version was written by a newer PIVTOOLs and says so.
    """
    if "contract_version" not in mat:
        raise _outdated(path)
    v = int(_scalar(mat["contract_version"]))
    if v < CONTRACT_VERSION:
        raise _outdated(path)
    if v > CONTRACT_VERSION:
        raise ValueError(
            f"{path} was made by a newer PIVTOOLs (contract_version {v}; this build "
            f"reads {CONTRACT_VERSION}), please update PIVTOOLs"
        )
    return v


def _outdated(path: Path) -> OutdatedRecordError:
    """The one refusal for a record made by an older PIVTOOLs."""
    return OutdatedRecordError(
        f"{path} was made by an older PIVTOOLs, please recalibrate"
    )


def _opencv_stamp(board_type: str) -> Dict[str, str]:
    """The ``opencv_version`` variable a ChArUco record is written with (empty otherwise)."""
    return {"opencv_version": cv2.__version__} if board_type == "charuco" else {}


def _check_opencv_stamp(mat: dict, board_type: str, path: Path) -> None:
    """Refuse a ChArUco record written with OpenCV older than ``CHARUCO_MIN_OPENCV``.

    A record with no stamp predates the stamp, so it was made with the older OpenCV too.
    Other board types carry no stamp and pass.
    """
    if board_type != "charuco":
        return
    if "opencv_version" not in mat:
        raise _outdated(path)
    stamp = str(_scalar(mat["opencv_version"]))
    written_with = opencv_major_minor(stamp)
    if written_with is None:
        raise ValueError(f"{path}: unreadable opencv_version stamp {stamp!r}")
    if written_with < CHARUCO_MIN_OPENCV:
        raise _outdated(path)


def _scalar(v):
    """Coerce a squeeze_me=loadmat scalar/0-d array to a python scalar/str."""
    a = np.asarray(v)
    if a.ndim == 0:
        return a.item()
    if a.size == 1:
        return a.reshape(-1)[0]
    return v


def _missing_field(path: Path, key: str) -> ValueError:
    """The error every forward-only reader raises for an always-written field that is absent."""
    return ValueError(
        f"{path}: missing field {key!r}: it was written by an older build; regenerate it"
    )


def _require(mat: Dict[str, Any], key: str, path: Path) -> Any:
    """``mat[key]`` for a top-level variable every current writer emits.

    A missing variable means the file predates the field: raise naming the file and the
    field instead of reading a default (forward-only, no silent fallback).
    """
    if key not in mat:
        raise _missing_field(path, key)
    return mat[key]


def _require_attr(obj: Any, name: str, path: Path, block: str) -> Any:
    """``obj.name`` for a struct field every current writer emits; ``block`` names the
    enclosing variable so the error reads ``'world_frame.origin_px'``."""
    if name not in getattr(obj, "_fieldnames", ()):
        raise _missing_field(path, f"{block}.{name}")
    return getattr(obj, name)


def _meta_to_dict(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Mat-safe meta: strings pass through, dicts nest as structs, rest -> ndarray."""
    out: Dict[str, Any] = {}
    for k, v in meta.items():
        if isinstance(v, str):
            out[k] = v
        elif isinstance(v, dict):
            out[k] = _meta_to_dict(v)
        else:
            out[k] = np.asarray(v)
    return out or {"_empty": 0}


def _meta_from(obj) -> Dict[str, Any]:
    """Inverse of ``_meta_to_dict``: a loaded mat-struct (has ``_fieldnames``)
    recurses to a nested dict; every other field is coerced by ``_scalar``. Note
    ``squeeze_me`` collapses size-1 arrays to scalars, so single-view diagnostics
    return as scalars — callers must ``np.asarray(...).reshape(-1)`` before indexing."""
    out: Dict[str, Any] = {}
    for name in getattr(obj, "_fieldnames", []):
        if name == "_empty":
            continue
        v = getattr(obj, name)
        out[name] = _meta_from(v) if hasattr(v, "_fieldnames") else _scalar(v)
    return out


def format_excluded_views(excluded: Sequence[Tuple[int, int]]) -> str:
    """``[(cam, frame), ...]`` -> ``"cam:frame,cam:frame"`` (``""`` when none).

    The joint ``board_meta["excluded_views"]`` field. Stored as one string rather than an
    (N, 2) array because ``squeeze_me`` would collapse an N <= 1 array to a different shape
    on load; a string round-trips unchanged. Frames are 1-based, as the user sees them.
    """
    return ",".join(f"{int(c)}:{int(f)}" for c, f in excluded)


# One row per image of a multi-camera calibration, stored in its record's
# ``board_meta["image_rows"]`` (:func:`format_image_rows`): how the image was labelled, its
# dot count, its solve residual in px (pinhole) or mm (polynomial), and why it is left out.
IMAGE_ROW_KEYS = (
    "camera",
    "frame",
    "labelled_by",
    "partner",
    "moved_board",
    "n",
    "rms_px",
    "rms_mm",
    "reason",
)
IMAGE_ROWS_MISSING = (
    "{path} holds no per-image rows, so it was made by an older PIVTOOLs: generate the "
    "multi-camera model again"
)
IMAGE_ROWS_MALFORMED = "{path} holds malformed per-image rows: {why}"
IMAGE_ROW_RESIDUAL_NOT_FINITE = (
    "camera {camera} image {frame}'s solve residual is {value} {units}, not a number"
)


def require_finite_residual(row: Dict[str, Any]) -> None:
    """``ValueError`` (:data:`IMAGE_ROW_RESIDUAL_NOT_FINITE`, naming the image) when a
    per-image row's residual (``rms_px`` or ``rms_mm``) is present and not finite: a
    residual is a number or absent (None), never NaN or infinite."""
    for units in ("px", "mm"):
        value = row[f"rms_{units}"]
        if value is not None and not math.isfinite(value):
            raise ValueError(
                IMAGE_ROW_RESIDUAL_NOT_FINITE.format(
                    camera=row["camera"], frame=row["frame"], value=value, units=units
                )
            )


def format_image_rows(rows: Sequence[Dict[str, Any]]) -> str:
    """The per-image rows as the one JSON string ``board_meta["image_rows"]`` holds.

    A string, as ``excluded_views`` is one: ``squeeze_me`` would reshape a struct array of
    one row, and JSON keeps each row's nulls. A residual that is not finite is refused
    (:func:`require_finite_residual`), never saved as a JSON ``NaN``."""
    for row in rows:
        require_finite_residual(row)
    return json.dumps(
        [{k: row[k] for k in IMAGE_ROW_KEYS} for row in rows], allow_nan=False
    )


def parse_image_rows(board_meta: Dict[str, Any], path: Any) -> List[Dict[str, Any]]:
    """The per-image rows of a multi-camera record (:func:`format_image_rows`).

    Raises:
        ValueError: The record holds none (:data:`IMAGE_ROWS_MISSING`), or they are not a
            list of rows with exactly :data:`IMAGE_ROW_KEYS`, each residual finite or
            absent (:func:`require_finite_residual`).
    """
    if "image_rows" not in board_meta:
        raise ValueError(IMAGE_ROWS_MISSING.format(path=path))
    value = board_meta["image_rows"]
    if not isinstance(value, str):
        raise ValueError(
            IMAGE_ROWS_MALFORMED.format(path=path, why=f"not text: {value!r}")
        )
    try:
        rows = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(IMAGE_ROWS_MALFORMED.format(path=path, why=exc)) from exc
    if not isinstance(rows, list) or not all(
        isinstance(r, dict) and tuple(r) == IMAGE_ROW_KEYS for r in rows
    ):
        raise ValueError(
            IMAGE_ROWS_MALFORMED.format(
                path=path, why=f"each row must hold {', '.join(IMAGE_ROW_KEYS)}"
            )
        )
    for row in rows:
        try:
            require_finite_residual(row)
        except ValueError as exc:
            raise ValueError(IMAGE_ROWS_MALFORMED.format(path=path, why=exc)) from exc
    return rows


def parse_excluded_views(value: Any) -> List[Tuple[int, int]]:
    """Inverse of :func:`format_excluded_views`, from a value as ``_meta_from`` returns it.

    ``savemat`` writes ``""`` as an empty char array, which loads back as a size-0 ``<U``
    ndarray, so that form also means "none". Anything else that is not a well-formed
    ``"cam:frame,..."`` string raises ``ValueError``.
    """
    if isinstance(value, np.ndarray) and value.dtype.kind == "U" and value.size == 0:
        return []
    if not isinstance(value, str):
        raise ValueError(
            f"excluded_views must be a 'cam:frame,...' string, got {type(value).__name__}"
        )
    if value == "":
        return []
    out: List[Tuple[int, int]] = []
    for item in value.split(","):
        cam, sep, frame = item.partition(":")
        if not sep or not cam.strip().isdigit() or not frame.strip().isdigit():
            raise ValueError(f"excluded_views: malformed entry {item!r} in {value!r}")
        out.append((int(cam), int(frame)))
    return out


# The side whose two levels give a stepped drawing's level offset: every drawing has a
# front side (a custom stepped board has only that one), and a preset's back side holds
# the same two lattices.
_LEVEL_OFFSET_SIDE = FRONT_SIDE


def _level_offset_mm(drawing: Dict[str, Any]) -> float:
    """The in-plane offset of a stepped drawing's second level from its first, mm.

    A custom stepped board offsets its second lattice by one ``level_offset_mm`` along
    both axes; this is that value read back from any stepped drawing.

    Raises:
        ValueError: The front side does not have two levels, or its second level is
            offset by different amounts along x and y, which one ``level_offset_mm``
            cannot describe.
    """
    levels = drawing["sides"][_LEVEL_OFFSET_SIDE]["levels"]
    if len(levels) != 2:
        raise ValueError(
            f"a stepped drawing's {_LEVEL_OFFSET_SIDE} side has {len(levels)} levels, "
            "not 2"
        )
    first, second = (
        np.asarray(lv.get("offset_mm") or (0.0, 0.0), dtype=np.float64) for lv in levels
    )
    dx, dy = (float(v) for v in second - first)
    if dx != dy:
        raise ValueError(
            f"the stepped drawing's second level is offset by ({dx}, {dy}) mm from its "
            "first; a record's level_offset_mm describes an equal offset along x and y"
        )
    return dx


def geometry_meta(
    board: str,
    params: Any,
    *,
    model_type: Optional[str] = None,
    datum_frame: Optional[int] = None,
    datum_camera: Optional[int] = None,
) -> Dict[str, Any]:
    """Board geometry + datum, for stamping into ``board_meta["geometry"]``.

    Makes a saved model self-describing: the geometry that produced it travels with the
    record, so neither config nor the GUI panel is needed to interpret a model. Duck-typed
    on ``params`` (DotBoardParams / CharucoParams) to avoid importing the
    detection layer into the storage layer. Every key is a valid MATLAB identifier (no
    leading ``_`` or digit) so ``_meta_to_dict`` round-trips it as a nested struct.

    A dot board (flat or stepped) stamps its pitch (``dot_spacing_mm``) and, when the
    drawing gives one, its dot diameter; a stepped board adds its step, the second
    level's offset and the plate thickness. These are the keys
    ``settings_seed`` rebuilds a custom dot board from.

    Raises:
        ValueError: A stepped drawing whose level offset one value cannot describe
            (see :func:`_level_offset_mm`).
    """
    g: Dict[str, Any] = {"board_type": str(board)}
    if board in ("dotboard", "stepped"):
        drawing = params.board
        g["dot_spacing_mm"] = float(params.dot_spacing_mm)
        diameter = (drawing.get("mark") or {}).get("diameter_mm")
        if diameter is not None:
            g["dot_diameter_mm"] = float(diameter)
    if board == "charuco":
        g["squares_h"] = int(params.squares_h)
        g["squares_v"] = int(params.squares_v)
        g["square_size_m"] = float(params.square_size_m)
        g["marker_ratio"] = float(params.marker_ratio)
        g["aruco_dict"] = str(params.aruco_dict)
        g["min_corners"] = int(params.min_corners)
    elif board == "stepped":
        g["step_height_mm"] = float(drawing["step_mm"])
        g["level_offset_mm"] = _level_offset_mm(drawing)
        thickness = (drawing.get("plate") or {}).get("thickness_mm")
        if thickness is not None:
            g["board_thickness_mm"] = float(thickness)
    if model_type is not None:
        g["model_type"] = str(model_type)
    if datum_frame is not None:
        g["datum_frame"] = int(datum_frame)
    if datum_camera is not None:
        g["datum_camera"] = int(datum_camera)
    return g


# A model summary names the view its world frame was set on; a record without it predates
# the stamp (``stamp_datum_view``).
DATUM_VIEW_NOT_RECORDED = (
    "{path}: the model does not record the view its world frame was set on: it was made "
    "by an older PIVTOOLs, please regenerate it"
)


# A scale-factor record stamps the time between frames it was generated with
# (``pipeline.build_scale_factor_record``); a record without it predates the stamp.
DT_NOT_RECORDED = (
    "{path}: the model does not record its dt (the time between the two frames of a "
    "pair): it was made by an older PIVTOOLs, please regenerate it"
)


# A model fitted to a board stores the board's geometry (``geometry_meta``); a record
# without it predates the stamp.
GEOMETRY_NOT_RECORDED = (
    "{path}: the model does not record the board geometry it was fitted with: it was "
    "made by an older PIVTOOLs, please regenerate it"
)


def stamp_datum_view(
    board_meta: Dict[str, Any], *, datum_frame: int, datum_camera: int
) -> None:
    """Stamp the view a record's world frame was set on (its datum) into the record's
    geometry block, so the GUI draws the frame on that image whatever the form's datum is
    now. ``datum_frame`` is the view's frame number as the GUI numbers it (from 1);
    ``datum_camera`` is camera 1 of a stereo pair. Every record generate stamps it,
    after the solve has stamped the geometry block (``geometry_meta``)."""
    geometry = board_meta["geometry"]
    geometry["datum_frame"] = int(datum_frame)
    geometry["datum_camera"] = int(datum_camera)


def datum_view(board_meta: Dict[str, Any], path: Path) -> Tuple[int, int]:
    """``(datum_frame, datum_camera)`` a record's geometry block names
    (:func:`stamp_datum_view`).

    Raises:
        ValueError: The record names no datum view (``DATUM_VIEW_NOT_RECORDED``).
    """
    geometry = board_meta.get("geometry") or {}
    if geometry.get("datum_frame") is None or geometry.get("datum_camera") is None:
        raise ValueError(DATUM_VIEW_NOT_RECORDED.format(path=path))
    return int(geometry["datum_frame"]), int(geometry["datum_camera"])


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------


def _model_type_of(cm: MonoModel) -> str:
    """The ``model_type`` tag a model serialises under (the load dispatch key)."""
    if isinstance(cm, ScaleFactorModel):
        return "scale_factor"
    if isinstance(cm, Polynomial3DModel):
        return "polynomial3d"
    if isinstance(cm, PolynomialModel):
        return "polynomial"
    return "pinhole"


def _model_to_dict(cm: MonoModel, data: Dict[str, Any]) -> None:
    """Write the type-specific model block into ``data`` (keyed by model_type)."""
    if isinstance(cm, ScaleFactorModel):
        data["scale_factor_model"] = _scale_factor_to_dict(cm)
    elif isinstance(cm, Polynomial3DModel):
        data["polynomial3d_model"] = _polynomial3d_to_dict(cm)
    elif isinstance(cm, PolynomialModel):
        data["polynomial_model"] = _polynomial_to_dict(cm)
    else:
        data["camera_model"] = _camera_to_dict(cm)


KNOWN_MODEL_TYPES = ("pinhole", "polynomial", "polynomial3d", "scale_factor")

# Stereo records hold either a pinhole pair (rig R/t) or a polynomial3d pair
# (reconstruction-only); the planar polynomial and scale factor are mono-only.
STEREO_MODEL_TYPES = ("pinhole", "polynomial3d")


def _resolve_record_path(
    model_dir: Path,
    model_type: Optional[str],
    known: Tuple[str, ...],
    prefix: str,
    kind: str,
) -> Path:
    """Resolve the per-type record file in ``model_dir`` for an optional type.

    Files are named ``{prefix}_{type}.mat``. A requested type -> that file (or
    ``FileNotFoundError`` naming what is present). No type and exactly one
    candidate -> that file. Several candidates and no requested type ->
    ``ValueError`` listing them (no silent pick). Nothing usable ->
    ``FileNotFoundError``.
    """
    model_dir = Path(model_dir)
    present = {
        t: model_dir / f"{prefix}_{t}.mat"
        for t in known
        if (model_dir / f"{prefix}_{t}.mat").exists()
    }
    if model_type is not None:
        if model_type not in known:
            raise ValueError(
                f"unknown {kind} model_type {model_type!r} (known: {', '.join(known)})"
            )
        if model_type in present:
            return present[model_type]
        found = f" (found: {', '.join(sorted(present))})" if present else ""
        raise FileNotFoundError(f"no {model_type} {kind} model in {model_dir}{found}")
    if len(present) == 1:
        return next(iter(present.values()))
    if not present:
        raise FileNotFoundError(f"{kind} calibration model not found in {model_dir}")
    raise ValueError(
        f"multiple {kind} models in {model_dir}: {', '.join(sorted(present))} — "
        f"specify model_type to pick one"
    )


def resolve_mono_path(model_dir: Path, model_type: Optional[str] = None) -> Path:
    """Path of the mono record in ``model_dir`` (see ``_resolve_record_path``)."""
    return _resolve_record_path(
        model_dir, model_type, KNOWN_MODEL_TYPES, "model", "mono"
    )


def resolve_stereo_path(model_dir: Path, model_type: Optional[str] = None) -> Path:
    """Path of the stereo record in ``model_dir`` (see ``_resolve_record_path``)."""
    return _resolve_record_path(
        model_dir, model_type, STEREO_MODEL_TYPES, "stereo_model", "stereo"
    )


# Joint records currently hold a pinhole rig (the DaVis-matching solve).
JOINT_MODEL_TYPES = ("pinhole",)
# A joint board's dot key widths: a flat board's (X, Y) world-grid index, a stepped board's
# drawing label (i, j, level, lattice number).
JOINT_BOARD_KEY_WIDTHS = (2, 4)
# A joint solve gives every camera, and the rig, a finite reprojection RMS; a record
# without one is not written, so no reader meets a camera with no residual.
JOINT_CAMERA_RMS_MISSING = (
    "the joint model holds no reprojection RMS for camera {camera}, so it is not saved"
)
JOINT_CAMERA_RMS_NOT_FINITE = (
    "the joint model holds camera {camera}'s reprojection RMS as {value}, not a number, "
    "so it is not saved"
)
JOINT_RMS_NOT_FINITE = (
    "the joint model holds its reprojection RMS as {value}, not a number, so it is not "
    "saved"
)
# Every joint solve measures how varied its board poses were (joint.pose_diversity).
JOINT_POSE_DIVERSITY_MISSING = (
    "the joint model holds no pose-diversity diagnostic, so it is not saved"
)
JOINT_POSE_DIVERSITY_INCOMPLETE = (
    "the joint model's pose-diversity diagnostic has no {field}, so it is not saved"
)
# The pose-diversity block's per-camera fields (``joint.pose_diversity_to_meta`` writes
# each as a (1, C) array ordered by the block's ``cameras``).
POSE_DIVERSITY_CAMERA_FIELDS = (
    "n_views",
    "n_views_tilt_above_floor",
    "tilt_deg_min",
    "tilt_deg_median",
    "tilt_deg_max",
    "tilt_azimuth_spread_deg",
    "tilt_anisotropy",
    "standoff_mm_min",
    "standoff_mm_median",
    "standoff_mm_max",
    "standoff_range_fraction",
    "depth_ratio_max",
    "flag_low_tilt",
    "flag_single_azimuth",
    "flag_constant_standoff",
    "view_rms_median_px",
)
# Every field of the pose-diversity block: the rig's, each camera's, and the per-view
# rows (``view_cam``/``view_index`` key the view each row is).
POSE_DIVERSITY_KEYS = (
    "cameras",
    "tilt_floor_deg",
    "board_planarity_rms_mm",
    "degenerate",
    *POSE_DIVERSITY_CAMERA_FIELDS,
    "view_cam",
    "view_index",
    "view_rms_px",
    "view_flagged",
)


def resolve_joint_path(model_dir: Path, model_type: Optional[str] = None) -> Path:
    """Path of the joint record in ``model_dir`` (see ``_resolve_record_path``)."""
    return _resolve_record_path(
        model_dir, model_type, JOINT_MODEL_TYPES, "joint_model", "joint"
    )


def _model_from(mat, model_type: str, path: Path) -> MonoModel:
    """Reconstruct a model from a loaded ``.mat`` given its ``model_type`` tag.

    Unknown tags raise rather than silently loading as pinhole — a corrupted or
    future-format record must fail visibly. A missing tag also raises at the call
    sites (``load_mono`` / ``load_stereo``); there is no legacy pinhole default.
    """
    if model_type == "scale_factor":
        return _scale_factor_from(_require(mat, "scale_factor_model", path), path)
    if model_type == "polynomial3d":
        return _polynomial3d_from(_require(mat, "polynomial3d_model", path))
    if model_type == "polynomial":
        return _polynomial_from(_require(mat, "polynomial_model", path))
    if model_type == "pinhole":
        return _camera_from(_require(mat, "camera_model", path))
    raise ValueError(
        f"unknown calibration model_type tag {model_type!r} "
        f"(known: {', '.join(KNOWN_MODEL_TYPES)})"
    )


def save_mono(record: MonoRecord, model_dir: Path) -> Path:
    """Write a mono model record to ``<model_dir>/model_{model_type}.mat``."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    cm = record.camera_model
    path = model_dir / f"model_{_model_type_of(cm)}.mat"
    data = {
        "contract_version": int(record.contract_version),
        "model_type": _model_type_of(cm),
        "board_type": str(record.board_type),
        "camera": int(record.camera),
        "world_frame": _world_frame_to_dict(record.world_frame),
        "per_view_rms": np.asarray(record.per_view_rms, dtype=np.float64).reshape(
            1, -1
        ),
        "board_meta": _meta_to_dict(record.board_meta),
        **_opencv_stamp(record.board_type),
    }
    _model_to_dict(cm, data)
    savemat(str(path), data, oned_as="row")
    return path


def _loadmat_record(path: Path) -> dict:
    """``loadmat`` for a record file; a truncated or non-MAT file raises ``ValueError``
    naming the file (scipy's ``MatReadError`` is not a ``ValueError``, and the routes
    translate ``ValueError`` into a visible error — never a 500 or a silent "no model").
    """
    try:
        return loadmat(str(path), squeeze_me=True, struct_as_record=False)
    except (MatReadError, ValueError) as exc:
        raise ValueError(f"{path} is not a readable calibration record: {exc}") from exc


def load_mono(path: Path, model_type: Optional[str] = None) -> MonoRecord:
    """Load a mono record. ``path`` is the file or its model dir; for a dir the
    per-type resolver picks the file (``model_type`` required only when several
    types exist). A requested type that mismatches the file's stored tag raises."""
    path = Path(path)
    if path.is_dir():
        path = resolve_mono_path(path, model_type)
    if not path.exists():
        raise FileNotFoundError(f"calibration model not found: {path}")
    mat = _loadmat_record(path)
    # The contract first: an older record's layout differs, so parsing it would raise a
    # missing-field or attribute error instead of the one recalibrate sentence.
    contract_version = _check_contract(mat, path)
    if "model_type" not in mat:
        raise ValueError(
            f"{path} has no model_type tag — not a PIVTOOLs per-type record"
        )
    tag = str(_scalar(mat["model_type"]))
    if model_type is not None and tag != model_type:
        raise ValueError(f"requested {model_type!r} model but {path} stores {tag!r}")
    model: MonoModel = _model_from(mat, tag, path)
    _check_opencv_stamp(mat, str(_scalar(_require(mat, "board_type", path))), path)
    return MonoRecord(
        camera=int(_scalar(_require(mat, "camera", path))),
        board_type=str(_scalar(_require(mat, "board_type", path))),
        camera_model=model,
        world_frame=_world_frame_from(_require(mat, "world_frame", path), path),
        per_view_rms=list(
            np.asarray(_require(mat, "per_view_rms", path), dtype=np.float64).reshape(
                -1
            )
        ),
        board_meta=_meta_from(_require(mat, "board_meta", path)),
        contract_version=contract_version,
    )


def save_stereo(record: StereoRecord, model_dir: Path) -> Path:
    """Write a stereo model record to ``<model_dir>/stereo_model_{model_type}.mat``."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_type = _model_type_of(record.model1)
    path = model_dir / f"stereo_model_{model_type}.mat"
    if model_type == "polynomial3d":
        m1, m2 = (
            _polynomial3d_to_dict(record.model1),
            _polynomial3d_to_dict(record.model2),
        )
    else:
        m1, m2 = _camera_to_dict(record.model1), _camera_to_dict(record.model2)
    data = {
        "contract_version": int(record.contract_version),
        "board_type": str(record.board_type),
        "model_type": model_type,
        "cam1": int(record.cam1),
        "cam2": int(record.cam2),
        "model1": m1,
        "model2": m2,
        # A polynomial pair has no extrinsic pose; store empty R/T (read back as None).
        "R_stereo": (
            _empty_if_none(record.R_stereo).reshape(3, 3)
            if record.R_stereo is not None
            else np.array([])
        ),
        "T_stereo": (
            _empty_if_none(record.T_stereo).reshape(3, 1)
            if record.T_stereo is not None
            else np.array([])
        ),
        "world_frame": _world_frame_to_dict(record.world_frame),
        "per_view_rms1": np.asarray(record.per_view_rms1, dtype=np.float64).reshape(
            1, -1
        ),
        "per_view_rms2": np.asarray(record.per_view_rms2, dtype=np.float64).reshape(
            1, -1
        ),
        "board_meta": _meta_to_dict(record.board_meta),
        "self_cal": _meta_to_dict(record.self_cal),
        **_opencv_stamp(record.board_type),
    }
    savemat(str(path), data, oned_as="row")
    return path


def load_stereo(path: Path, model_type: Optional[str] = None) -> StereoRecord:
    """Load a stereo record. ``path`` is the file or its model dir; for a dir the
    per-type resolver picks the file (``model_type`` required only when several
    types exist). A requested type that mismatches the file's stored tag raises."""
    path = Path(path)
    if path.is_dir():
        path = resolve_stereo_path(path, model_type)
    if not path.exists():
        raise FileNotFoundError(f"calibration stereo model not found: {path}")
    mat = _loadmat_record(path)
    # The contract first: an older record's layout differs, so parsing it would raise a
    # missing-field or attribute error instead of the one recalibrate sentence.
    contract_version = _check_contract(mat, path)
    if "model_type" not in mat:
        raise ValueError(
            f"{path} has no model_type tag — not a PIVTOOLs per-type stereo record"
        )
    tag = str(_scalar(mat["model_type"]))
    if model_type is not None and tag != model_type:
        raise ValueError(
            f"requested {model_type!r} stereo model but {path} stores {tag!r}"
        )
    model_type = tag
    if model_type == "polynomial3d":
        model1 = _polynomial3d_from(_require(mat, "model1", path))
        model2 = _polynomial3d_from(_require(mat, "model2", path))
    elif model_type == "pinhole":
        model1 = _camera_from(_require(mat, "model1", path))
        model2 = _camera_from(_require(mat, "model2", path))
    else:
        raise ValueError(
            f"unknown stereo model_type tag {model_type!r} "
            f"(known for stereo: {', '.join(STEREO_MODEL_TYPES)})"
        )
    _check_opencv_stamp(mat, str(_scalar(_require(mat, "board_type", path))), path)
    R_raw = np.asarray(_require(mat, "R_stereo", path), dtype=np.float64).reshape(-1)
    T_raw = np.asarray(_require(mat, "T_stereo", path), dtype=np.float64).reshape(-1)
    if model_type == "polynomial3d":
        # A polynomial pair has no extrinsic pose; the writer stores empty R/T.
        for name, raw in (("R_stereo", R_raw), ("T_stereo", T_raw)):
            if raw.size:
                raise ValueError(
                    f"{path}: {name} has size {raw.size} but a polynomial3d pair stores "
                    "no pose (size 0) — not a record this build wrote; regenerate it"
                )
        R_stereo = T_stereo = None
    else:
        for name, raw, want in (("R_stereo", R_raw, 9), ("T_stereo", T_raw, 3)):
            if raw.size != want:
                raise ValueError(
                    f"{path}: pinhole {name} has size {raw.size}, expected {want} — "
                    "stale or damaged record; regenerate it"
                )
        R_stereo = R_raw.reshape(3, 3)
        T_stereo = T_raw.reshape(3, 1)
    return StereoRecord(
        cam1=int(_scalar(_require(mat, "cam1", path))),
        cam2=int(_scalar(_require(mat, "cam2", path))),
        board_type=str(_scalar(_require(mat, "board_type", path))),
        model1=model1,
        model2=model2,
        R_stereo=R_stereo,
        T_stereo=T_stereo,
        world_frame=_world_frame_from(_require(mat, "world_frame", path), path),
        per_view_rms1=list(
            np.asarray(_require(mat, "per_view_rms1", path), dtype=np.float64).reshape(
                -1
            )
        ),
        per_view_rms2=list(
            np.asarray(_require(mat, "per_view_rms2", path), dtype=np.float64).reshape(
                -1
            )
        ),
        board_meta=_meta_from(_require(mat, "board_meta", path)),
        # Always written; an empty block means no self-calibration was run.
        self_cal=_meta_from(_require(mat, "self_cal", path)),
        contract_version=contract_version,
    )


def record_pair(record: StereoRecord, requested: Sequence[int]) -> Tuple[int, int]:
    """The record's ``(cam1, cam2)``, checked against the requested camera pair.

    ``stereo_model_dir_for_source`` canonicalises the pair, so a request for ``(1, 2)``
    loads a record solved as ``(2, 1)``. ``model1`` / ``model2`` (and
    ``per_view_rms1`` / ``per_view_rms2``) belong to ``record.cam1`` / ``record.cam2``,
    so every consumer must index camera data by the order returned here, never by the
    request's order. Pairing by request order silently applies one camera's model to
    the other camera's data.

    Raises ``ValueError`` when the requested cameras are not the record's cameras.
    """
    pair = (int(record.cam1), int(record.cam2))
    if {int(c) for c in requested} != set(pair):
        raise ValueError(
            f"stereo record is for cameras {pair} but cameras "
            f"{[int(c) for c in requested]} were requested"
        )
    return pair


def save_joint(record: JointRecord, model_dir: Path) -> Path:
    """Write a unified joint multi-camera record to ``<model_dir>/joint_model_{type}.mat``.

    Refuses (``ValueError``, nothing written) a camera with no reprojection RMS
    (:data:`JOINT_CAMERA_RMS_MISSING`), or one that is not finite
    (:data:`JOINT_CAMERA_RMS_NOT_FINITE`), and a rig RMS that is not finite
    (:data:`JOINT_RMS_NOT_FINITE`), and a record with no pose-diversity diagnostic
    (:data:`JOINT_POSE_DIVERSITY_MISSING`) or one missing a field of
    :data:`POSE_DIVERSITY_KEYS` (:data:`JOINT_POSE_DIVERSITY_INCOMPLETE`).
    """
    cams = [int(c) for c in record.cameras]
    for c in cams:
        if c not in record.per_camera_rms:
            raise ValueError(JOINT_CAMERA_RMS_MISSING.format(camera=c))
        rms = float(record.per_camera_rms[c])
        if not math.isfinite(rms):
            raise ValueError(JOINT_CAMERA_RMS_NOT_FINITE.format(camera=c, value=rms))
    if not math.isfinite(float(record.rms_px)):
        raise ValueError(JOINT_RMS_NOT_FINITE.format(value=float(record.rms_px)))
    if not record.pose_diversity:
        raise ValueError(JOINT_POSE_DIVERSITY_MISSING)
    for key in POSE_DIVERSITY_KEYS:
        if key not in record.pose_diversity:
            raise ValueError(JOINT_POSE_DIVERSITY_INCOMPLETE.format(field=key))
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / f"joint_model_{record.model_type}.mat"
    cam_models = []
    for c in cams:
        d = _camera_to_dict(record.models[c])
        d["camera"] = int(c)
        d["cam_rms"] = float(record.per_camera_rms[c])
        cam_models.append(d)
    keys = sorted(record.board)
    data = {
        "contract_version": int(record.contract_version),
        "model_type": str(record.model_type),
        "board_type": str(record.board_type),
        "cameras": np.asarray(cams, dtype=np.int64).reshape(1, -1),
        "camera_models": cam_models,  # -> struct array (one per camera)
        "board_index": np.asarray(keys, dtype=np.int64).reshape(len(keys), -1),
        "board_xyz": np.asarray(
            [record.board[k] for k in keys], dtype=np.float64
        ).reshape(-1, 3),
        "world_frame": _world_frame_to_dict(record.world_frame),
        "spacing_mm": float(record.spacing_mm),
        "board_release": str(record.board_release),
        "rms_px": float(record.rms_px),
        "board_meta": _meta_to_dict(record.board_meta),
        "pose_diversity": _meta_to_dict(record.pose_diversity),
        "k2_fixed_cameras": np.asarray(
            [int(c) for c in record.k2_fixed_cameras], dtype=np.int64
        ).reshape(1, -1),
        **_opencv_stamp(record.board_type),
    }
    savemat(str(path), data, oned_as="row")
    return path


def load_joint(path: Path, model_type: Optional[str] = None) -> JointRecord:
    """Load a unified joint record (file or its model dir)."""
    path = Path(path)
    if path.is_dir():
        path = resolve_joint_path(path, model_type)
    if not path.exists():
        raise FileNotFoundError(f"calibration joint model not found: {path}")
    mat = _loadmat_record(path)
    # The contract first: an older record's layout differs, so parsing it would raise a
    # missing-field or attribute error instead of the one recalibrate sentence.
    contract_version = _check_contract(mat, path)
    if "model_type" not in mat:
        raise ValueError(f"{path} has no model_type tag — not a PIVTOOLs joint record")
    tag = str(_scalar(mat["model_type"]))
    if model_type is not None and tag != model_type:
        raise ValueError(
            f"requested {model_type!r} joint model but {path} stores {tag!r}"
        )
    _check_opencv_stamp(mat, str(_scalar(_require(mat, "board_type", path))), path)
    cams = [
        int(c)
        for c in np.asarray(_require(mat, "cameras", path), dtype=np.int64).reshape(-1)
    ]
    cm_raw = _require(mat, "camera_models", path)
    cm_list = list(np.atleast_1d(cm_raw))  # struct array -> list of mat_structs
    models, per_cam_rms = {}, {}
    for obj in cm_list:
        c = int(_scalar(_require_attr(obj, "camera", path, "camera_models")))
        models[c] = _camera_from(obj)
        per_cam_rms[c] = float(
            _scalar(_require_attr(obj, "cam_rms", path, "camera_models"))
        )
    idx = np.atleast_2d(np.asarray(_require(mat, "board_index", path), dtype=np.int64))
    xyz = np.asarray(_require(mat, "board_xyz", path), dtype=np.float64).reshape(-1, 3)
    if idx.shape[1] not in JOINT_BOARD_KEY_WIDTHS or len(idx) != len(xyz):
        raise ValueError(
            f"{path}: board_index is {idx.shape[0]} x {idx.shape[1]} for "
            f"{len(xyz)} board points; the file is damaged, please recalibrate"
        )
    board = {tuple(int(v) for v in i): xyz[n] for n, i in enumerate(idx)}
    pose_diversity = _meta_from(_require(mat, "pose_diversity", path))
    if not pose_diversity:
        raise _missing_field(path, "pose_diversity")
    for key in POSE_DIVERSITY_KEYS:
        if key not in pose_diversity:
            raise _missing_field(path, f"pose_diversity.{key}")
    return JointRecord(
        cameras=cams,
        board_type=str(_scalar(_require(mat, "board_type", path))),
        models=models,
        board=board,
        world_frame=_world_frame_from(_require(mat, "world_frame", path), path),
        spacing_mm=float(_scalar(_require(mat, "spacing_mm", path))),
        board_release=str(_scalar(_require(mat, "board_release", path))),
        per_camera_rms=per_cam_rms,
        rms_px=float(_scalar(_require(mat, "rms_px", path))),
        board_meta=_meta_from(_require(mat, "board_meta", path)),
        pose_diversity=pose_diversity,
        k2_fixed_cameras=[
            int(c)
            for c in np.asarray(
                _require(mat, "k2_fixed_cameras", path), dtype=np.int64
            ).reshape(-1)
        ],
        model_type=tag,
        contract_version=contract_version,
    )


def _find_joint_record(
    model_dir: Path, camera: int, model_type: Optional[str]
) -> Optional["JointRecord"]:
    """The joint record covering ``camera`` for a per-camera mono ``model_dir``, or None.

    The mono dir is ``<root>/Cam{N}/{board}_planar/model``; the joint record (if any) lives at
    the rig-level sibling ``<root>/joint_{board}/model``. Returns None when no joint record is
    present or it does not include ``camera`` (so callers fall back to the legacy mono file).
    """
    model_dir = Path(model_dir)
    parent = model_dir.parent.name
    if not parent.endswith("_planar") or len(model_dir.parents) < 3:
        return None
    board = parent[: -len("_planar")]
    joint_dir = model_dir.parents[2] / f"joint_{board}" / "model"
    if not joint_dir.is_dir():
        return None
    try:
        jp = resolve_joint_path(joint_dir, model_type)
    except (FileNotFoundError, ValueError):
        return None
    jr = load_joint(jp)
    return jr if camera in jr.models else None


def _present_mono_types(model_dir: Path) -> set:
    """Mono record model types present on disk in ``model_dir`` (by ``model_{type}.mat``)."""
    model_dir = Path(model_dir)
    return {t for t in KNOWN_MODEL_TYPES if (model_dir / f"model_{t}.mat").exists()}


def mono_record_for_camera(
    model_dir: Path, camera: int, model_type: Optional[str] = None
) -> MonoRecord:
    """A per-camera ``MonoRecord``, preferring a joint record, else the legacy mono file.

    The apply path consumes a ``MonoRecord`` and handles every model type, so this returns one:
    from the unified joint file (wrapped as a pinhole MonoRecord) when present, else the
    legacy per-camera record unchanged. Only where the model is loaded changes — never the
    back-projection math.

    The unified joint record is pinhole-only (``JOINT_MODEL_TYPES``), so it is preferred ONLY
    for a pinhole or unspecified request — never for a polynomial/scale-factor one, otherwise a
    leftover pinhole joint file would silently shadow a per-camera polynomial calibration (e.g.
    after running ``detect-joint`` in both modes on one source). For an unspecified request,
    a pinhole joint record coexisting with a non-pinhole per-camera record is genuinely
    ambiguous, so we raise (matching ``_resolve_record_path``'s "no silent pick") rather than
    guess; a coexisting *pinhole* mono is fine — the joint solve supersedes it.
    """
    if model_type in (None, "pinhole"):
        jr = _find_joint_record(model_dir, camera, "pinhole")
        if jr is not None:
            if model_type is None:
                others = _present_mono_types(model_dir) - {"pinhole"}
                if others:
                    raise ValueError(
                        f"{model_dir}: a pinhole joint record and per-camera "
                        f"{sorted(others)} record(s) both exist — pass model_type to choose "
                        f"(the joint solve is pinhole; a polynomial joint run writes per-camera "
                        f"files)"
                    )
            return MonoRecord(
                camera=int(camera),
                board_type=jr.board_type,
                camera_model=jr.models[camera],
                world_frame=jr.world_frame,
                per_view_rms=[jr.per_camera_rms[camera]],
                board_meta={**jr.board_meta, "spacing_mm": jr.spacing_mm, "joint": 1},
            )
    return load_mono(model_dir, model_type)


def load_camera_model(
    model_dir: Path, camera: int, model_type: Optional[str] = None
) -> Tuple[CameraModel, WorldFrame]:
    """Per-camera (CameraModel, WorldFrame), joint-preferred. Pinhole only (raises otherwise)."""
    rec = mono_record_for_camera(model_dir, camera, model_type)
    if not isinstance(rec.camera_model, CameraModel):
        raise ValueError(
            f"load_camera_model: {model_dir} holds a {type(rec.camera_model).__name__}, "
            f"not a pinhole CameraModel"
        )
    return rec.camera_model, rec.world_frame
