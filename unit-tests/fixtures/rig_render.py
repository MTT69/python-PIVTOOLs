"""Rendered images of a dot board seen by a rigid multi-camera rig with known poses.

Every camera of the rig images the board at every board position. Each image is rendered by
``dot_board_render.render_board_at`` (area-supersampled marks, blur, noise), fiducials
included, so the production dot detector labels it as it labels a real view. Chosen images can
have their fiducial rings drawn as plain dots: the detector then cannot read the fiducials
and asks for clicks there.

Frames. The world frame is the drawing's DaVis board frame at board position 1 (x along the
drawing's i, y up the board, z out of the front toward the cameras). Each camera has a fixed
world -> camera pose (``R``, ``t``: ``x_cam = R x_world + t``), and each board position a
board -> world pose. A camera's centre in the world is ``-R.T @ t``.

Clicks. The three dots a pairing clicks are drawing dots both images show: an origin, the dot
one pitch along +X (drawing i + 1) and the dot one pitch up the board (drawing j - 1). The
pixel clicked is the dot's exact projection, the truth.
"""

from __future__ import annotations

import dataclasses
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from dot_board_render import render_board_at

from fixtures.calibration_boards import dot_board
from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration import global_grid as GG
from pivtools_gui.calibration.boards import load_preset
from pivtools_gui.calibration.detection.base import DetectionResult
from pivtools_gui.calibration.detection.dot_board import (
    DotBoardDetector,
    DotBoardParams,
    detector_board,
)
from pivtools_gui.calibration.detection.dots import NEEDS_CLICKS, OK
from pivtools_gui.calibration.world_frame import label_clicks

ImageKey = Tuple[int, int]  # (camera, 1-based frame)

QR7 = "lavision-qr7-560-21.2"
SIZE = (1024, 768)
# Focal length (px): at the 700 mm standoff a camera sees about 500 mm of the board plane
# across its 1024 px, so the 424 mm wide QR7 fills most of a convergent camera's frame and
# its 10.6 mm dots are about 22 px across.
FOCAL_PX = 1434.0
STANDOFF_MM = 700.0
# A camera looks along world -z at the board's front: image x along world x, image y down
# the board (world -y).
_FACING = np.diag([1.0, -1.0, -1.0])
# Board tilts of the positions after the first (rad, about the board's x and y axes) and
# their shifts (mm): tilt fixes the intrinsics, and every tilt keeps the fiducial rings in
# view of the cameras that see them.
TILT_X_RAD, TILT_Y_RAD = 0.3, 0.15
SHIFT_MM = (15.0, 15.0, 30.0)
# The custom board: the QR7's pitch and dot, drawn 21 x 15 dots with no fiducials.
CUSTOM_EXTENT = {"A": (21, 15)}


def camera_matrix(focal_px: float = FOCAL_PX, size=SIZE) -> np.ndarray:
    """A distortion-free camera with its principal point at the image centre."""
    W, H = size
    return np.array(
        [[focal_px, 0.0, (W - 1) / 2.0], [0.0, focal_px, (H - 1) / 2.0], [0, 0, 1.0]]
    )


@dataclasses.dataclass(frozen=True)
class Camera:
    """A rig camera: its matrix and its world -> camera pose."""

    K: np.ndarray
    R: np.ndarray
    t: np.ndarray

    @property
    def centre(self) -> np.ndarray:
        """The camera centre in the world frame (mm)."""
        return -self.R.T @ self.t


def aimed_camera(
    centre: Sequence[float], target: Sequence[float], K: np.ndarray
) -> Camera:
    """A camera at world ``centre`` turned about its y axis to look at world ``target``,
    image y running down the board."""
    c, g = np.asarray(centre, float), np.asarray(target, float)
    # The optical axis in the world is R.T @ e_z = (-sin yaw, 0, -cos yaw): toward the target.
    yaw = np.arctan2(c[0] - g[0], c[2] - g[2])
    R = cv2.Rodrigues(np.array([0.0, yaw, 0.0]))[0] @ _FACING
    axis = R.T @ np.array([0.0, 0.0, 1.0])
    assert np.allclose(axis, (g - c) / np.linalg.norm(g - c)), "camera not aimed"
    return Camera(K, R, -R @ c)


@dataclasses.dataclass(frozen=True)
class RigImage:
    """One camera's rendered image of the board at one position, and its truth: one row
    per dot drawn wholly inside the frame."""

    camera: int
    frame: int
    image: np.ndarray
    px: np.ndarray  # (N, 2) exact projection of each dot centre, image-down
    index: np.ndarray  # (N, 2) drawing label (i, j)
    fiducials_hidden: bool

    def px_of(self, ij: Sequence[int]) -> List[float]:
        """The truth pixel of drawing dot ``ij``."""
        hit = np.flatnonzero((self.index[:, 0] == ij[0]) & (self.index[:, 1] == ij[1]))
        assert len(hit) == 1, f"camera {self.camera} image {self.frame} shows no {ij}"
        return [float(v) for v in self.px[hit[0]]]


@dataclasses.dataclass
class RenderedRig:
    """A rig's rendered images, keyed ``(camera, frame)`` (frames 1-based), with the truth."""

    board: dict
    params: DotBoardParams
    cameras: Dict[int, Camera]
    board_poses: Dict[int, Tuple[np.ndarray, np.ndarray]]  # board -> world, per frame
    images: Dict[ImageKey, RigImage]
    size: Tuple[int, int]

    @property
    def camera_ids(self) -> List[int]:
        return sorted(self.cameras)

    @property
    def n_frames(self) -> int:
        return len(self.board_poses)

    @property
    def pitch_mm(self) -> float:
        return float(self.board["pitch_mm"])

    def load(self, camera: int, frame: int) -> np.ndarray:
        """The image of ``camera`` at ``frame`` (1-based), as ``detect_paired_images`` loads it."""
        return self.images[(int(camera), int(frame))].image

    def detect(self) -> Dict[int, List[DetectionResult]]:
        """Every image through the production dot detector, no clicks."""
        detector = DotBoardDetector(self.params)
        return {
            c: [
                detector.detect(self.images[(c, f)].image)
                for f in range(1, self.n_frames + 1)
            ]
            for c in self.camera_ids
        }

    def image_size_by_cam(self) -> Dict[int, Tuple[int, int]]:
        return {c: self.size for c in self.camera_ids}

    def truth_global_index(self, key: ImageKey, det: DetectionResult) -> np.ndarray:
        """The drawing-frame world-grid index (i - ox, oy - j) of each of ``det``'s points,
        read from the truth dot nearest each point (the drawing's frame, origin at its
        ``origin_index``)."""
        img = self.images[key]
        ox, oy = self.board.get("origin_index") or (0, 0)
        near = nearest_truth(img, det.image_points)
        ij = img.index[near]
        return np.column_stack([ij[:, 0] - ox, oy - ij[:, 1]]).astype(np.int64)


# A detected dot is its truth dot within this many pixels: the dots are over 40 px apart and
# a rendered dot's detected centre is a small fraction of a pixel from its projection.
MATCH_PX = 2.0


def nearest_truth(img: RigImage, points: np.ndarray) -> np.ndarray:
    """Row of ``img``'s truth nearest each of ``points``; each must be within ``MATCH_PX``."""
    pts = np.asarray(points, float).reshape(-1, 2)
    d = np.linalg.norm(pts[:, None, :] - img.px[None, :, :], axis=2)
    near = d.argmin(axis=1)
    worst = float(d[np.arange(len(pts)), near].max()) if len(pts) else 0.0
    assert worst <= MATCH_PX, (
        f"camera {img.camera} image {img.frame}: a detected dot is {worst:.2f} px from "
        "every truth dot"
    )
    return near


def board_pose(
    rng: np.random.Generator, centre_mm: np.ndarray, at_mm: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """A board -> world pose tilting the board about its centre (``centre_mm``, board frame)
    and putting that centre at world ``at_mm`` plus a random shift."""
    tilt = np.array(
        [
            rng.uniform(-TILT_X_RAD, TILT_X_RAD),
            rng.uniform(-TILT_Y_RAD, TILT_Y_RAD),
            0.0,
        ]
    )
    R = cv2.Rodrigues(tilt)[0]
    shift = np.array([rng.uniform(-s, s) for s in SHIFT_MM])
    return R, np.asarray(at_mm, float) + shift - R @ centre_mm


def board_centre_mm(board: dict, extent: Optional[dict] = None) -> np.ndarray:
    """The centre of the board's front level-0 lattice in its DaVis board frame (mm)."""
    lv = board["sides"]["front"]["levels"][0]
    nx, ny = (lv["nx"], lv["ny"]) if lv.get("nx") else extent[lv["lattice"]]
    p = float(board["pitch_mm"])
    off = np.array(lv.get("offset_mm") or [0.0, 0.0], float)
    ox, oy = board.get("origin_index") or (0, 0)
    return np.array(
        [off[0] + (nx - 1) * p / 2 - ox * p, oy * p - off[1] - (ny - 1) * p / 2, 0.0]
    )


def render_rig(
    board: dict,
    cameras: Dict[int, Camera],
    board_poses: Dict[int, Tuple[np.ndarray, np.ndarray]],
    *,
    hide_fiducials: Sequence[ImageKey] = (),
    extent: Optional[dict] = None,
    size: Tuple[int, int] = SIZE,
    seed: int = 0,
) -> RenderedRig:
    """Render every camera's image at every board position.

    ``board_poses[f] = (R, t)`` maps the board's DaVis frame to the world at frame ``f``.
    ``hide_fiducials`` lists the ``(camera, frame)`` images whose fiducial rings are drawn as
    plain dots. ``extent`` sizes a custom board's lattice. Each image's noise has its own seed.
    """
    hidden = {(int(c), int(f)) for c, f in hide_fiducials}
    if hidden:
        forms = {
            fd["form"]
            for lv in board["sides"]["front"]["levels"]
            for fd in lv.get("fiducials") or []
        }
        if forms != {"opencircle"}:
            raise ValueError(
                f"only open-circle fiducials can be hidden; the board has {sorted(forms)}"
            )
    images = {}
    for c, cam in cameras.items():
        for f, (Rb, tb) in board_poses.items():
            r = render_board_at(
                board,
                size=size,
                K=cam.K,
                R=cam.R @ Rb,
                t=cam.R @ tb + cam.t,
                extent=extent,
                rings_as_dots=(c, f) in hidden,
                seed=seed + 100 * c + f,
            )
            images[(c, f)] = RigImage(c, f, r.image, r.px, r.index, (c, f) in hidden)
    return RenderedRig(
        board=board,
        params=DotBoardParams(board),
        cameras=dict(cameras),
        board_poses=dict(board_poses),
        images=images,
        size=size,
    )


def qr7() -> dict:
    """The QR7 preset drawing: a flat board with three open-circle fiducials."""
    return load_preset(QR7)


def custom_board(pitch_mm: float, dot_diameter_mm: float) -> dict:
    """A custom flat dot board's drawing (no fiducials, no size: render it with an extent)."""
    return detector_board(dot_board(pitch_mm=pitch_mm, dot_diameter_mm=dot_diameter_mm))


def convergent_rig(
    board: dict,
    n_frames: int,
    *,
    hide_fiducials: Sequence[ImageKey] = (),
    extent: Optional[dict] = None,
    camera_x_mm: Mapping[int, float] = None,
    seed: int = 0,
) -> RenderedRig:
    """Cameras side by side at the standoff, each aimed at the board's centre at position 1;
    position 1 is the board as drawn (the world frame), the rest tilted and shifted."""
    camera_x_mm = camera_x_mm or {1: -100.0, 2: 100.0, 3: 0.0}
    centre = board_centre_mm(board, extent)
    K = camera_matrix()
    cameras = {
        c: aimed_camera(centre + [dx, 0.0, STANDOFF_MM], centre, K)
        for c, dx in camera_x_mm.items()
    }
    rng = np.random.default_rng(seed)
    poses = {1: (np.eye(3), np.zeros(3))}
    for f in range(2, n_frames + 1):
        poses[f] = board_pose(rng, centre, centre)
    return render_rig(
        board, cameras, poses, hide_fiducials=hide_fiducials, extent=extent, seed=seed
    )


# The chain rig: three parallel cameras CHAIN_SPACING_MM apart, each seeing about 500 mm of
# the board plane. A board position centred CHAIN_NEAR_MM right of a camera is seen with its
# fiducial rings (which sit at and right of the board's centre) by that camera and the next,
# and not at all by the camera after, which is farther than the board's half width plus its
# own half field of view. Measured on the rendered images: every image is either labelled by
# the rings or blank (``test_calibration_joint_rendered.py``).
CHAIN_SPACING_MM = 320.0
CHAIN_NEAR_MM = (137.0, 162.0)  # board centre right of camera 1, then of camera 2


def chain_rig(n_per_pair: int, *, seed: int = 0) -> RenderedRig:
    """Three parallel cameras; positions 1..n_per_pair are seen by cameras 1 and 2 only, the
    next n_per_pair by cameras 2 and 3 only. No position is seen by all three cameras."""
    board = qr7()
    centre = board_centre_mm(board)
    K = camera_matrix()
    cameras = {
        c: Camera(
            K,
            _FACING,
            -_FACING @ (centre + [(c - 1) * CHAIN_SPACING_MM, 0.0, STANDOFF_MM]),
        )
        for c in (1, 2, 3)
    }
    rng = np.random.default_rng(seed)
    poses = {}
    for f in range(1, 2 * n_per_pair + 1):
        pair = 0 if f <= n_per_pair else 1
        at = centre + [pair * CHAIN_SPACING_MM + CHAIN_NEAR_MM[pair], 0.0, 0.0]
        if f in (1, n_per_pair + 1):
            poses[f] = (np.eye(3), at - centre)
        else:
            poses[f] = board_pose(rng, centre, at)
    # Position 1 is the world frame: re-express every pose relative to it.
    R1, t1 = poses[1]
    poses = {f: (R1.T @ R, R1.T @ (t - t1)) for f, (R, t) in poses.items()}
    cameras = {
        c: Camera(cam.K, cam.R @ R1, cam.R @ t1 + cam.t) for c, cam in cameras.items()
    }
    return render_rig(board, cameras, poses, seed=seed)


# ---------------------------------------------------------------------------
# Scripted clicks: the same three dots in both images of each walk step
# ---------------------------------------------------------------------------


def click_request(img: RigImage, dots: Sequence[Sequence[int]]) -> dict:
    """The click request on three drawing dots (origin, +X, +Y), as the GUI sends it."""
    req = {
        role: {"px": img.px_of(ij)}
        for role, ij in zip(CR.CLICK_ROLES, dots, strict=True)
    }
    req["origin_mm"] = None
    return req


def shared_dots(
    a: RigImage, b: RigImage, margin_px: float = 60.0
) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    """Three dots both images show at least ``margin_px`` inside the frame: an origin, the dot
    along +X (i + 1) and the dot up the board (j - 1); the origin nearest the shared dots'
    mean label, so the clicks sit in the middle of what both images see."""

    def inside(img: RigImage) -> set:
        W, H = img.image.shape[1], img.image.shape[0]
        ok = (
            (img.px[:, 0] > margin_px)
            & (img.px[:, 0] < W - 1 - margin_px)
            & (img.px[:, 1] > margin_px)
            & (img.px[:, 1] < H - 1 - margin_px)
        )
        return {tuple(int(v) for v in ij) for ij in img.index[ok]}

    both = inside(a) & inside(b)
    usable = [o for o in both if (o[0] + 1, o[1]) in both and (o[0], o[1] - 1) in both]
    assert usable, (
        f"camera {a.camera} image {a.frame} and camera {b.camera} image {b.frame} share no three dots"
    )
    mean = np.mean(list(both), axis=0)
    o = min(usable, key=lambda k: (np.hypot(k[0] - mean[0], k[1] - mean[1]), k))
    return o, (o[0] + 1, o[1]), (o[0], o[1] - 1)


@dataclasses.dataclass
class ClickScript:
    """The clicks a user makes along the walk, scripted from the truth.

    ``dots(image, partner)`` chooses the drawing dots clicked in each image of a pairing, as
    ``(dots in the step's image, dots in its partner)``: the same dots for an honest click,
    different ones to model a wrong pick. ``records`` holds each needs-clicks image's
    labelling record (its first pairing's clicks, detected), for its later pairings.
    """

    rig: RenderedRig
    detections: Dict[int, List[DetectionResult]]
    dots: Callable[[RigImage, RigImage], Tuple[Sequence, Sequence]] = None
    records: Dict[ImageKey, Tuple[DetectionResult, dict]] = dataclasses.field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        if self.dots is None:

            def same(img: RigImage, partner: RigImage):
                d = shared_dots(img, partner)
                return d, d

            self.dots = same

    def _det(self, key: ImageKey) -> DetectionResult:
        return self.detections[key[0]][key[1] - 1]

    def side(self, key: ImageKey, dots: Sequence) -> dict:
        """One side of a pairing: ``{camera, frame, clicks}`` with its stored click record.

        An image the detector labelled has its clicks snapped to its labels. An image that
        needs clicks is detected from its first clicks, and its record is the labelled
        record of those clicks; its later clicks are snapped onto that detection."""
        img = self.rig.images[key]
        req = click_request(img, dots)
        det = self._det(key)
        if det.status == OK:
            rec = label_clicks(det, {r: req[r]["px"] for r in CR.CLICK_ROLES})
        elif det.status == NEEDS_CLICKS and key not in self.records:
            clicked = CR.detect_clicked(img.image, self.rig.board, req)
            rec = CR.clicked_record(req, clicked)
            self.records[key] = (clicked, rec)
        elif det.status == NEEDS_CLICKS:
            clicked = self.records[key][0]
            rec = label_clicks(clicked, {r: req[r]["px"] for r in CR.CLICK_ROLES})
        else:
            raise AssertionError(f"camera {key[0]} image {key[1]} is {det.status}")
        return {"camera": key[0], "frame": key[1], "clicks": rec}

    def datum_clicks(self, datum: ImageKey, dots: Sequence) -> dict:
        """The datum's click record (origin, +X, +Y), labelling it when it needs clicks."""
        return self.side(datum, dots)["clicks"]

    def walk(
        self, params, datum_frame: int, datum_clicks: Optional[dict] = None
    ) -> Tuple[List[dict], List[GG.WalkStep]]:
        """Follow ``joint_walk`` step by step, as the GUI does: after each saved pairing the
        walk is read again and the next untied step is clicked against its partner.
        Returns the pairings in the order saved and the final walk."""
        pairings: List[dict] = []
        tied: set = set()
        while True:
            steps = GG.joint_walk(self.detections, params, datum_frame, pairings, [])
            todo = [s for s in steps if s.partner is not None and s.image not in tied]
            if not todo:
                return pairings, steps
            step = todo[0]
            img, partner = self.rig.images[step.image], self.rig.images[step.partner]
            img_dots, partner_dots = self.dots(img, partner)
            pairings.append(
                {
                    "a": self.side(step.partner, partner_dots),
                    "b": self.side(step.image, img_dots),
                }
            )
            tied.add(step.image)
