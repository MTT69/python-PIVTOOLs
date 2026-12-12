"""Synthetic views of a dot-board drawing for the dot detector's tests.

A pinhole camera looks at one side of the board (the front by default). Every level of that side is a plane: level 0
at depth 0, level 1 `step_mm` further from the camera. A camera behind the board sees the drawing mirrored, because
the drawing indices are laid out as seen from the front. Each mark is rendered by area supersampling: every pixel is split into
SUPERSAMPLE x SUPERSAMPLE sub-pixels, each sub-pixel centre is mapped back to its level's plane through that
plane's homography, and the mark's coverage of the pixel is the fraction of sub-pixels inside it. Dots are discs,
open-circle fiducials are annuli of the dot's outer diameter, and between-site fiducials are a triangle or a
square drawn as on the real LaVision Type 11 and Type 7 plates: the middle of the mark's extent is on its drawing
position, and the triangle's tip points along its row of dots, to drawing +i on the front and -i on the back (always to
the right for a camera that sees the board upright). The image is then blurred by a Gaussian, given Gaussian noise and
quantised. The truth of a dot is the exact projection of its circle centre.

Pixel convention: (0, 0) is the centre of the top-left pixel, x right, y down (the detector's).

World frame of the returned pose: the DaVis board frame of the drawing. x = (off_x + i p) - ox p and
y = oy p - (off_y + j p), with (ox, oy) the drawing's `origin_index` ((0, 0) when it has none); +z = x cross y points
out of the front; the front near level is at z = 0, its far level at -step, the back near level at -thickness and the
back far level at -(thickness - step).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

SUPERSAMPLE = (
    6  # sub-pixels per pixel side: coverage quantised to 1/36, far below the noise
)
RING_HOLE_RATIO = 0.45  # hole diameter / outer diameter of an open-circle fiducial
# Sizes of the between-site fiducials, fractions of the pitch, measured on real Type 11 and Type 7 views.
TRIANGLE_SIDE_PER_PITCH = 0.23
RECTANGLE_PER_PITCH = (0.2, 0.2)  # width, height
FOCAL_PER_WIDTH = 1.2  # focal length / image width (about a 45 degree field of view)
FOOTPRINT_SAMPLES = (
    32  # outline points projected to bound a mark's footprint in the image
)
FOOTPRINT_PAD_PX = 2  # pixels added around a projected footprint
FULL_SCALE_8BIT = 255.0
FULL_SCALE_12BIT = 4095.0  # a 12-bit camera stored in 16-bit words
DARK_LEVEL, BRIGHT_LEVEL = (
    0.15,
    0.75,
)  # board and mark levels as fractions of full scale (no clipping)
NOISE_FRACTION = 0.01  # Gaussian read noise, fraction of full scale


@dataclass
class Render:
    """A rendered view and its truth (one row per mark drawn wholly inside the frame)."""

    image: np.ndarray
    px: np.ndarray  # (N, 2) projected circle centres
    index: np.ndarray  # (N, 2) drawing index
    lattice: np.ndarray  # (N,) "A" or "B"
    level: np.ndarray  # (N,) 0 near, 1 far
    K: np.ndarray | None = None  # (3, 3) camera matrix, no distortion
    R: np.ndarray | None = None  # (3, 3) board (DaVis) frame -> camera rotation
    t: np.ndarray | None = None  # (3,) board (DaVis) frame -> camera translation, mm
    # One row per fiducial drawn wholly inside the frame: its drawing form ("opencircle", "triangle", "rectangle"),
    # the projection of its drawing position (a ring's circle centre; the middle of a triangle's or square's
    # extent), and its level.
    fiducial_kind: np.ndarray | None = None  # (M,)
    fiducial_px: np.ndarray | None = None  # (M, 2)
    fiducial_level: np.ndarray | None = None  # (M,)


def _rotation(tilt_deg: tuple[float, float, float]) -> np.ndarray:
    rx, ry, rz = np.radians(tilt_deg)
    Rx = np.array(
        [[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]]
    )
    Ry = np.array(
        [[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]]
    )
    Rz = np.array(
        [[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]]
    )
    return Rz @ Ry @ Rx


def render_board(
    board: dict,
    *,
    size: tuple[int, int],
    tilt_deg=(12.0, -15.0, 4.0),
    fill: float = 0.8,
    extent: dict | None = None,
    rings_as_dots: bool = False,
    bright: bool | None = None,
    dtype=np.uint16,
    blur_px: float = 1.0,
    seed: int = 0,
    side: str = "front",
) -> Render:
    """Render one side of `board` (a board-drawing dict) into an image of `size` = (W, H).

    extent: {lattice letter: (nx, ny)} for levels whose drawing has no size (custom boards). rings_as_dots draws the
    open-circle fiducials as plain dots (a view whose fiducials cannot be read). bright: dot polarity (default from
    the drawing, bright when it does not say). The board's level-0 extent spans `fill` of the shorter image side.
    side: "front" or "back", the side the camera sees; the back needs the drawing's plate thickness.
    """
    W, H = size
    pitch = float(board["pitch_mm"])
    levels = board["sides"][side]["levels"]
    # a camera behind the board sees the drawing's x axis reversed
    mirror = -1.0 if side == "back" else 1.0
    nx0, ny0 = _level_dims(levels, extent)[0]
    off0 = np.array(levels[0].get("offset_mm") or [0.0, 0.0], float)
    centre = np.array(
        [
            mirror * (off0[0] + (nx0 - 1) * pitch / 2),
            off0[1] + (ny0 - 1) * pitch / 2,
            0.0,
        ]
    )
    f = FOCAL_PER_WIDTH * W
    span = max(nx0 - 1, ny0 - 1) * pitch
    dist = f * span / (fill * min(W, H))
    K = np.array([[f, 0.0, (W - 1) / 2.0], [0.0, f, (H - 1) / 2.0], [0.0, 0.0, 1.0]])
    return _render(
        board,
        size,
        K,
        _rotation(tilt_deg),
        np.array([0.0, 0.0, dist]),
        centre,
        extent=extent,
        rings_as_dots=rings_as_dots,
        bright=bright,
        dtype=dtype,
        blur_px=blur_px,
        seed=seed,
        side=side,
    )


def render_board_at(
    board: dict,
    *,
    size: tuple[int, int],
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    extent: dict | None = None,
    rings_as_dots: bool = False,
    bright: bool | None = None,
    dtype=np.uint16,
    blur_px: float = 1.0,
    seed: int = 0,
    side: str = "front",
    relief_mm: Callable[[int, int], float] | None = None,
) -> Render:
    """Render one side of `board` seen by a camera at a given pose: the same image model as
    :func:`render_board`, with the camera placed by the caller.

    K is the (3, 3) camera matrix (no distortion); R, t map the drawing's DaVis board frame (the module docstring's
    world frame) to the camera, x_cam = R x + t. The other arguments are :func:`render_board`'s. Marks outside the
    frame are not drawn and have no truth row, so a pose that misses the board gives a blank image.

    ``relief_mm(i, j)``, when given, lifts mark (i, j) of every level off the drawn plane by that many mm toward the
    camera, for a board that is not flat: each mark is drawn as a flat disc at its lifted depth and its truth pixel is
    its lifted centre's projection. The returned R, t stay those of the flat drawing.
    """
    D, c = _davis_frame(board, side)
    R_render = np.asarray(R, float) @ D
    return _render(
        board,
        size,
        np.asarray(K, float),
        R_render,
        np.asarray(t, float).reshape(3) - R_render @ c,
        np.zeros(3),
        extent=extent,
        rings_as_dots=rings_as_dots,
        bright=bright,
        dtype=dtype,
        blur_px=blur_px,
        seed=seed,
        side=side,
        relief_mm=relief_mm,
    )


def _level_dims(levels: list, extent: dict | None) -> list:
    """(nx, ny) of each level: the drawing's, else `extent`'s for its lattice."""
    dims = []
    for lv in levels:
        nx, ny = lv.get("nx"), lv.get("ny")
        if nx is None:
            nx, ny = extent[lv["lattice"]]
        dims.append((nx, ny))
    return dims


def _davis_frame(board: dict, side: str) -> tuple[np.ndarray, np.ndarray]:
    """``(D, c)`` relating the render frame P (drawing x mirrored for the back, drawing y, depth from the camera) to
    the DaVis frame Q of the module docstring: P = D (Q - c'), with c = -D c'."""
    pitch = float(board["pitch_mm"])
    ox, oy = (float(v) * pitch for v in board.get("origin_index") or (0, 0))
    if side == "back":
        return np.diag([-1.0, -1.0, 1.0]), np.array(
            [-ox, oy, float(board["plate"]["thickness_mm"])]
        )
    return np.diag([1.0, -1.0, -1.0]), np.array([ox, oy, 0.0])


def _render(
    board: dict,
    size: tuple[int, int],
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    centre: np.ndarray,
    *,
    extent: dict | None,
    rings_as_dots: bool,
    bright: bool | None,
    dtype,
    blur_px: float,
    seed: int,
    side: str,
    relief_mm: Callable[[int, int], float] | None = None,
) -> Render:
    """Render one side of `board` with a render-frame point P going to the camera as R (P - centre) + t.

    ``relief_mm(i, j)`` lifts each mark toward the camera (render-frame depth decreases); see :func:`render_board_at`.
    """
    W, H = size
    pitch = float(board["pitch_mm"])
    r_dot = 0.5 * float(board["mark"]["diameter_mm"])
    step = float(board.get("step_mm") or 0.0)
    levels = board["sides"][side]["levels"]
    mirror = -1.0 if side == "back" else 1.0
    if bright is None:
        bright = (board["mark"].get("polarity") or "bright_on_dark") == "bright_on_dark"
    dims = _level_dims(levels, extent)

    def plane_h(z: float) -> np.ndarray:
        """Board plane (X, Y) at depth z -> image."""
        return (
            K
            @ np.c_[
                mirror * R[:, 0], R[:, 1], R @ (np.array([0.0, 0.0, z]) - centre) + t
            ]
        )

    marks = []  # (kind, level, lattice, index, centre (X, Y), extra)
    ring_sites = {}
    fid_between = []
    for li, lv in enumerate(levels):
        for fd in lv.get("fiducials") or []:
            idx = np.array(fd["index"], float)
            if fd["form"] == "opencircle":
                ring_sites[(li, int(idx[0]), int(idx[1]))] = True
            elif fd["form"] in ("triangle", "rectangle"):
                off = np.array(lv.get("offset_mm") or [0.0, 0.0], float)
                fid_between.append((fd["form"], li, off + idx * pitch))
    for li, (lv, (nx, ny)) in enumerate(zip(levels, dims, strict=True)):
        off = np.array(lv.get("offset_mm") or [0.0, 0.0], float)
        missing = {tuple(int(v) for v in m) for m in lv.get("missing") or []}
        for i in range(nx):
            for j in range(ny):
                if (i, j) in missing:
                    continue
                kind = (
                    "ring" if (li, i, j) in ring_sites and not rings_as_dots else "dot"
                )
                marks.append(
                    (
                        kind,
                        li,
                        lv["lattice"],
                        (i, j),
                        off + np.array([i, j], float) * pitch,
                    )
                )
    cover = np.zeros((H, W), np.float64)
    sub = (np.arange(SUPERSAMPLE) + 0.5) / SUPERSAMPLE - 0.5
    truth_px, truth_idx, truth_lat, truth_lev = [], [], [], []
    fid_kind, fid_px, fid_lev = [], [], []
    shapes = [(kind, li, XY, (lat, idx)) for kind, li, lat, idx, XY in marks]
    shapes += [(form, li, XY, None) for form, li, XY in fid_between]
    for kind, li, XY, label in shapes:
        lift = (
            relief_mm(*label[1]) if relief_mm is not None and label is not None else 0.0
        )
        Hm = plane_h(li * step - lift)
        Hinv = np.linalg.inv(Hm)
        reach = (
            r_dot
            if kind in ("dot", "ring")
            else pitch * max(TRIANGLE_SIDE_PER_PITCH, RECTANGLE_PER_PITCH[0])
        )
        ang = np.linspace(0, 2 * np.pi, FOOTPRINT_SAMPLES, endpoint=False)
        ring = (
            np.c_[
                XY[0] + reach * np.cos(ang),
                XY[1] + reach * np.sin(ang),
                np.ones(FOOTPRINT_SAMPLES),
            ]
            @ Hm.T
        )
        ring = ring[:, :2] / ring[:, 2:3]
        x0 = int(np.floor(ring[:, 0].min())) - FOOTPRINT_PAD_PX
        x1 = int(np.ceil(ring[:, 0].max())) + FOOTPRINT_PAD_PX + 1
        y0 = int(np.floor(ring[:, 1].min())) - FOOTPRINT_PAD_PX
        y1 = int(np.ceil(ring[:, 1].max())) + FOOTPRINT_PAD_PX + 1
        c_img = Hm @ np.array([XY[0], XY[1], 1.0])
        c_img = c_img[:2] / c_img[2]
        in_frame = x0 >= 0 and y0 >= 0 and x1 <= W and y1 <= H
        if label is not None and in_frame:
            truth_px.append(c_img)
            truth_idx.append(label[1])
            truth_lat.append(label[0])
            truth_lev.append(li)
        if in_frame and kind != "dot":
            fid_kind.append("opencircle" if kind == "ring" else kind)
            fid_px.append(c_img)
            fid_lev.append(li)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if x1 <= x0 or y1 <= y0:
            continue
        xs = (np.arange(x0, x1)[:, None] + sub[None, :]).ravel()
        ys = (np.arange(y0, y1)[:, None] + sub[None, :]).ravel()
        gx, gy = np.meshgrid(xs, ys)
        q = np.c_[gx.ravel(), gy.ravel(), np.ones(gx.size)] @ Hinv.T
        bx = q[:, 0] / q[:, 2] - XY[0]
        by = q[:, 1] / q[:, 2] - XY[1]
        if kind == "dot":
            inside = bx * bx + by * by <= r_dot * r_dot
        elif kind == "ring":
            d2 = bx * bx + by * by
            inside = (d2 <= r_dot * r_dot) & (d2 > (RING_HOLE_RATIO * r_dot) ** 2)
        elif kind == "rectangle":
            w, h = (
                RECTANGLE_PER_PITCH[0] * pitch / 2,
                RECTANGLE_PER_PITCH[1] * pitch / 2,
            )
            inside = (np.abs(bx) <= w) & (np.abs(by) <= h)
        else:  # equilateral triangle, middle of its extent on the drawing position, tip to the camera's right
            h = TRIANGLE_SIDE_PER_PITCH * pitch * np.sqrt(3) / 2
            along = mirror * bx
            inside = (along >= -h / 2) & (np.abs(by) <= (h / 2 - along) / np.sqrt(3))
        frac = inside.reshape(y1 - y0, SUPERSAMPLE, x1 - x0, SUPERSAMPLE).mean(
            axis=(1, 3)
        )
        cover[y0:y1, x0:x1] = np.maximum(cover[y0:y1, x0:x1], frac)
    full = FULL_SCALE_8BIT if dtype == np.uint8 else FULL_SCALE_12BIT
    lo, hi = DARK_LEVEL * full, BRIGHT_LEVEL * full
    img = lo + (hi - lo) * cover if bright else hi - (hi - lo) * cover
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), blur_px).astype(np.float64)
    rng = np.random.default_rng(seed)
    noise_sd = NOISE_FRACTION * full
    img = np.clip(np.rint(img + rng.normal(0.0, noise_sd, img.shape)), 0, full).astype(
        dtype
    )
    D, c = _davis_frame(board, side)
    return Render(
        img,
        np.array(truth_px).reshape(-1, 2),
        np.array(truth_idx, int).reshape(-1, 2),
        np.array(truth_lat),
        np.array(truth_lev, int),
        K=K,
        R=R @ D,
        t=R @ (c - centre) + t,
        fiducial_kind=np.array(fid_kind, dtype=str),
        fiducial_px=np.array(fid_px, float).reshape(-1, 2),
        fiducial_level=np.array(fid_lev, int),
    )
