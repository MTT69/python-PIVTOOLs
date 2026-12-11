"""The dot detector's labels against DaVis's marks on real calibration views.

DaVis's ``MarkPositionTable.xml`` is a comparison, never truth: a second, closed detector.
The label rule (:func:`compare_with_davis`) matches the two labelings by label, never by
nearest pixel. Per detector lattice, the detections within a quarter pitch of a DaVis mark
vote for one of the 8 axis symmetries, one integer shift and one DaVis level. A nearby pair
that disagrees with the voted relation is a label conflict, and a label pair farther apart
than a quarter pitch is a far match. Labels identical to DaVis means both are zero on every
lattice that has enough pairs to vote.

Also here: reading a DaVis ``.im7`` view at native bit depth through the production
calibration reader, DaVis's marks and world positions, its bundle-refined board and pinhole
calibration, and world-frame clicks on DaVis's marks for a view the board's fiducials cannot
label.
"""

from __future__ import annotations

import itertools
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree

from pivtools_core.image_handling.calibration_loader import read_calibration_frame_at
from pivtools_gui.calibration.detection.base import DetectionResult

IM7_FORMAT = "B%05d.im7"
IM7_TYPE = "lavision_im7"
MARK_TABLE = "MarkPositionTable.xml"

# A detection and a DaVis mark are the same dot within a quarter of the lattice pitch.
# The nearest other site is at least 0.7 pitch away (the other lattice of a stepped
# board, at half a pitch along both axes), so a quarter pitch never pairs neighbours.
DAVIS_MATCH_PITCH = 0.25
# Fewer nearest-neighbour pairs than this cannot vote a label relation for a lattice.
MIN_PAIRS_FOR_RELATION = 8
# The 8 integer axis symmetries (swap, then flip either axis) a label relation can take.
SYMMETRIES = tuple(
    np.diag([sx, sy]) @ (np.array([[0, 1], [1, 0]]) if swap else np.eye(2, dtype=int))
    for swap, sx, sy in itertools.product((False, True), (1, -1), (1, -1))
)
# The percentile reported for the centre distance.
REPORT_PERCENTILE = 95


@dataclass(frozen=True)
class DavisMarks:
    """One camera's marks in one DaVis view."""

    index: np.ndarray  # (N, 3) int, DaVis Index x, y, z
    px: np.ndarray  # (N, 2) RawPos x (column), y (row)


@dataclass(frozen=True)
class DavisComparison:
    """The detector's labelled dots against one DaVis view."""

    n_davis: int
    n_detected: int
    relation: Dict[str, dict]  # per detector lattice: symmetry, shift, DaVis z, votes
    unvoted_lattices: Tuple[str, ...]  # lattices with too few pairs to vote a relation
    n_conflicts: int  # nearby pairs whose labels disagree with the voted relation
    n_far: int  # label pairs farther apart than a quarter pitch
    ours_px: np.ndarray  # (m, 2) detector centre of each label-matched dot
    davis_px: np.ndarray  # (m, 2) DaVis centre of the same dot

    @property
    def shared_fraction(self) -> float:
        return len(self.ours_px) / self.n_davis

    @property
    def labels_identical(self) -> bool:
        """Every lattice voted, with no label conflict and no far match."""
        return not self.unvoted_lattices and self.n_conflicts == 0 and self.n_far == 0

    def centre_stats(self) -> dict:
        """Distance from the detector's centres to DaVis's (detector minus DaVis), px.

        ``residual_median_px`` is the median distance left after removing a least-squares
        shift and one isotropic scale about the marks' centroid,
        ``ours - davis = t + k (davis - centroid)``. ``scale_pct`` is 100 k.
        """
        diff = self.ours_px - self.davis_px
        mean = diff.mean(axis=0)
        dist = np.linalg.norm(diff, axis=1)
        rel = self.davis_px - self.davis_px.mean(axis=0)
        design = np.zeros((2 * len(rel), 3))
        design[0::2, 0] = 1.0
        design[1::2, 1] = 1.0
        design[:, 2] = rel.ravel()
        coef, *_ = np.linalg.lstsq(design, diff.ravel(), rcond=None)
        residual = (diff.ravel() - design @ coef).reshape(-1, 2)
        return {
            "median_px": float(np.median(dist)),
            "mean_dx_px": float(mean[0]),
            "mean_dy_px": float(mean[1]),
            f"p{REPORT_PERCENTILE}_px": float(np.percentile(dist, REPORT_PERCENTILE)),
            "scale_pct": float(100.0 * coef[2]),
            "residual_median_px": float(np.median(np.linalg.norm(residual, axis=1))),
        }

    def summary(self) -> dict:
        return {
            "n_davis": self.n_davis,
            "n_detected": self.n_detected,
            "n_shared": len(self.ours_px),
            "shared_fraction": round(self.shared_fraction, 4),
            "n_conflicts": self.n_conflicts,
            "n_far": self.n_far,
            "unvoted_lattices": self.unvoted_lattices,
            **{k: round(v, 4) for k, v in self.centre_stats().items()},
        }


def davis_marks(table: Path, camera: int, view: int) -> DavisMarks:
    """DaVis Index and RawPos of every mark in one camera's ``view`` (1-based).

    A DaVis table lists one ``<Camera>`` element per camera, named by ``CameraNumber``,
    each holding that camera's ``<View>`` elements in order.
    """
    for cam in ET.parse(table).getroot().findall("Camera"):
        if int(cam.get("CameraNumber")) != camera:
            continue
        marks = cam.findall("View")[view - 1].findall("Mark")
        index = [[int(m.find("Index").get(k)) for k in "xyz"] for m in marks]
        px = [[float(m.find("RawPos").get(k)) for k in "xy"] for m in marks]
        return DavisMarks(
            np.array(index, dtype=int).reshape(-1, 3),
            np.array(px, dtype=np.float64).reshape(-1, 2),
        )
    raise ValueError(f"{table} has no camera {camera}")


def davis_world(table: Path, camera: int, view: int) -> np.ndarray:
    """DaVis ``RawPos`` (x, y) px and ``WorldPos`` (x, y, z) mm of every mark in one camera's
    ``view`` (1-based), shape (N, 5)."""
    for cam in ET.parse(table).getroot().findall("Camera"):
        if int(cam.get("CameraNumber")) != camera:
            continue
        marks = cam.findall("View")[view - 1].findall("Mark")
        rows = [
            [float(m.find("RawPos").get(k)) for k in "xy"]
            + [float(m.find("WorldPos").get(k)) for k in "xyz"]
            for m in marks
        ]
        return np.array(rows, dtype=np.float64).reshape(-1, 5)
    raise ValueError(f"{table} has no camera {camera}")


def spacing_px(points: np.ndarray) -> float:
    """Median nearest-neighbour distance of ``points``: the local pitch in pixels."""
    return float(np.median(cKDTree(points).query(points, k=2)[0][:, 1]))


def compare_with_davis(result: DetectionResult, davis: DavisMarks) -> DavisComparison:
    """Match the detector's dots to DaVis's marks by label, never by nearest pixel.

    Per detector lattice, the detections within ``DAVIS_MATCH_PITCH`` of a DaVis mark vote
    for one symmetry M, one shift s and one DaVis level z, with DaVis index
    (x, y) = M @ (i, j) + s. The relation with the most votes is applied to every labelled
    dot of that lattice; a dot whose mapped index DaVis also marks is a shared dot. The
    nearby pairs that voted otherwise are label conflicts.

    ``result`` needs ``image_points``, ``grid_indices`` and ``lattice``.
    """
    pts = np.asarray(result.image_points, dtype=np.float64).reshape(-1, 2)
    index = np.asarray(result.grid_indices, dtype=int).reshape(-1, 2)
    lattice = np.asarray(result.lattice).astype(str)
    tree = cKDTree(davis.px)
    relation: Dict[str, dict] = {}
    unvoted = []
    n_conflicts = 0
    for name in sorted(set(lattice.tolist())):
        sel = np.flatnonzero(lattice == name)
        dist, j = tree.query(pts[sel])
        near = dist <= DAVIS_MATCH_PITCH * spacing_px(pts[sel])
        if near.sum() < MIN_PAIRS_FOR_RELATION:
            unvoted.append(name)
            continue
        ours_ij, theirs = index[sel[near]], davis.index[j[near]]
        best = None
        for M in SYMMETRIES:
            cand = np.column_stack([theirs[:, :2] - ours_ij @ M.T, theirs[:, 2]])
            keys, counts = np.unique(cand, axis=0, return_counts=True)
            k = int(np.argmax(counts))
            if best is None or counts[k] > best[2]:
                best = (M, keys[k], int(counts[k]))
        M, key, votes = best
        relation[name] = {
            "M": M.tolist(),
            "shift": key[:2].tolist(),
            "z": int(key[2]),
            "votes": votes,
            "n_pairs": int(near.sum()),
        }
        n_conflicts += int(near.sum()) - votes
    davis_key = {tuple(k): i for i, k in enumerate(davis.index.tolist())}
    ours_i, davis_i = [], []
    for i in range(len(pts)):
        r = relation.get(lattice[i])
        if r is None:
            continue
        xy = np.array(r["M"]) @ index[i] + np.array(r["shift"])
        k = davis_key.get((int(xy[0]), int(xy[1]), r["z"]))
        if k is not None:
            ours_i.append(i)
            davis_i.append(k)
    ours_px, davis_px = pts[ours_i], davis.px[davis_i]
    gap = np.linalg.norm(ours_px - davis_px, axis=1)
    return DavisComparison(
        n_davis=len(davis.px),
        n_detected=len(pts),
        relation=relation,
        unvoted_lattices=tuple(unvoted),
        n_conflicts=n_conflicts,
        n_far=int((gap > DAVIS_MATCH_PITCH * spacing_px(pts)).sum()),
        ours_px=ours_px,
        davis_px=davis_px,
    )


def read_im7_native(folder: Path, camera: int, frame: int, num_cameras: int):
    """One ``.im7`` frame at native bit depth (``normalize_uint8=False``).

    The calibration routes hand the detector the sensor values; an 8-bit normalised
    frame is a different input from the one production detects on. Each DaVis camera
    folder holds single-camera files, so the reader gets the subfolder flag and the
    rig's camera count.
    """
    return read_calibration_frame_at(
        folder,
        camera,
        frame,
        IM7_FORMAT,
        IM7_TYPE,
        num_cameras=num_cameras,
        use_camera_subfolders=True,
        use_cache=False,
        normalize_uint8=False,
    )


def davis_clicks(world: np.ndarray, pitch: float) -> dict:
    """World-frame clicks on DaVis's marks (rows of :func:`davis_world`): the mark nearest
    DaVis's world origin with a marked neighbour one pitch along +X and one along +Y (up the
    board), and its world position as ``origin_mm``."""
    at = {
        (int(round(w[2] / pitch)), int(round(w[3] / pitch))): n
        for n, w in enumerate(world)
    }
    usable = [k for k in at if (k[0] + 1, k[1]) in at and (k[0], k[1] + 1) in at]
    o = min(usable, key=lambda k: k[0] ** 2 + k[1] ** 2)
    return {
        "origin": {"px": world[at[o], :2].tolist()},
        "x_axis": {"px": world[at[(o[0] + 1, o[1])], :2].tolist()},
        "y_axis": {"px": world[at[(o[0], o[1] + 1)], :2].tolist()},
        "origin_mm": world[at[o], 2:4].tolist(),
    }


# One bundle-refined position per mark index: the same float in every view and camera of
# the table (measured on Bailey: identical), so any difference means a different board.
FITTED_BOARD_READ_TOL_MM = 1e-9


def davis_fitted_board(table: Path) -> Dict[Tuple[int, int, int], np.ndarray]:
    """DaVis's bundle-refined board: ``{Index (x, y, z): FittedWorldPos (mm)}``.

    A bundled DaVis calibration refines the board's marks, and its per-view poses and its
    FitError are on this board, not on the drawing's ``WorldPos``. Every view and camera of
    the table lists the same fitted position for a mark; a table that does not is refused.
    """
    board: Dict[Tuple[int, int, int], np.ndarray] = {}
    for cam in ET.parse(table).getroot().findall("Camera"):
        for view in cam.findall("View"):
            for m in view.findall("Mark"):
                index = tuple(int(m.find("Index").get(k)) for k in "xyz")
                xyz = np.array([float(m.find("FittedWorldPos").get(k)) for k in "xyz"])
                seen = board.setdefault(index, xyz)
                if np.abs(seen - xyz).max() > FITTED_BOARD_READ_TOL_MM:
                    raise ValueError(
                        f"{table}: mark {index} has two fitted positions, {seen} and {xyz}"
                    )
    return board


@dataclass(frozen=True)
class DavisPinholePose:
    """One camera at one view of a DaVis pinhole calibration: world -> camera,
    ``x_cam = R @ x + T``, the world being that view's bundle-refined board frame (mm, see
    :func:`davis_fitted_board`), then OpenCV's pinhole ``K`` and ``dist`` (k1, k2, p1, p2, 0)
    on normalised coordinates. ``fit_error_px`` is the camera's FitError RMS."""

    R: np.ndarray
    T: np.ndarray
    focal_px: float
    K: np.ndarray
    dist: np.ndarray
    fit_error_px: float

    @property
    def centre(self) -> np.ndarray:
        """The camera centre in the view's board frame (mm)."""
        return -self.R.T @ self.T

    def project(self, points: np.ndarray) -> np.ndarray:
        """Pixels ``(N, 2)`` of board-frame points ``(N, 3)`` (mm) through this camera."""
        px, _ = cv2.projectPoints(
            np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3),
            cv2.Rodrigues(self.R)[0],
            self.T,
            self.K,
            self.dist,
        )
        return px.reshape(-1, 2)


def _axis_rotation(axis: int, angle: float) -> np.ndarray:
    """The right-handed rotation by ``angle`` (rad) about coordinate axis ``axis``."""
    rvec = np.zeros(3)
    rvec[axis] = angle
    return cv2.Rodrigues(rvec)[0]


def davis_pinhole_poses(
    calibration_xml: Path,
) -> Dict[int, Dict[int, DavisPinholePose]]:
    """``{view (1-based): {camera: pose}}`` of a DaVis ``PinholeOpenCV`` ``Calibration.xml``.

    Each ``<CoordinateSystem>`` of ``<CoordinateSystemsForEachView>`` is one view, in order,
    holding one ``<CoordinateMapper>`` per camera. ``RotationAngles`` (Rx, Ry, Rz, rad) compose
    as ``R = Rz @ Ry @ Rx`` and ``TranslationMm`` is ``T`` in ``x_cam = R @ x + T``: read this
    way, a bundled rig's camera-to-camera pose is the same in every view (to 1e-9 mm on
    Bailey's six-view calibration), which no other order or sign gives.
    ``FocalLengthPixel`` is in mm despite its name; over ``SensorPixelSizeMm`` it is pixels.
    ``PrincipalPoint`` is in pixels with RawPos's origin, and the radial and tangential
    coefficients are OpenCV's on normalised coordinates: read this way, DaVis's marks
    reproject from its fitted board at its FitError.
    """
    root = ET.parse(calibration_xml).getroot()
    out: Dict[int, Dict[int, DavisPinholePose]] = {}
    systems = root.find("CoordinateSystemsForEachView").findall("CoordinateSystem")
    for view, system in enumerate(systems, start=1):
        for mapper in system.findall("CoordinateMapper"):
            p = mapper.find("PinholeParameters")
            internal = p.find("InternalCameraParameters")
            external = p.find("ExternalCameraParameters")
            ang = [
                float(external.find("RotationAngles").get(k))
                for k in ("Rx", "Ry", "Rz")
            ]
            R = (
                _axis_rotation(2, ang[2])
                @ _axis_rotation(1, ang[1])
                @ _axis_rotation(0, ang[0])
            )
            T = np.array(
                [
                    float(external.find("TranslationMm").get(k))
                    for k in ("Tx", "Ty", "Tz")
                ]
            )
            focal = float(internal.find("FocalLengthPixel").get("x")) / float(
                internal.find("SensorPixelSizeMm").get("Value")
            )
            pp = internal.find("PrincipalPoint")
            K = np.array(
                [
                    [focal, 0.0, float(pp.get("x"))],
                    [0.0, focal, float(pp.get("y"))],
                    [0.0, 0.0, 1.0],
                ]
            )
            radial = internal.find("RadialDistortion")
            tangential = internal.find("TangentialDistortion")
            dist = np.array(
                [
                    float(radial.get("radialDistortionCoefficient1")),
                    float(radial.get("radialDistortionCoefficient2")),
                    float(tangential.get("tangentialDistortionCoefficient1")),
                    float(tangential.get("tangentialDistortionCoefficient2")),
                    0.0,
                ]
            )
            fit_error = float(p.find("CommonParameters").find("FitError").get("RMS"))
            out.setdefault(view, {})[int(mapper.get("CameraIdentifier"))] = (
                DavisPinholePose(R, T, focal, K, dist, fit_error)
            )
    return out
