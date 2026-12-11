"""The user's three clicks: they name sites of the grown grid and fix its axes, signs and origin.

A click record (pixel positions use the same convention as the detector's points: (0, 0) is the centre of the
top-left pixel, x right, y down):

    origin, x_axis, y_axis   pixel (x, y). origin is a dot; x_axis a dot along the board's +x (increasing first
                             index) from it; y_axis a dot along the second index, in the sense y_axis_along names.
                             Any number of pitches.
    y_axis_along             "+j" (the y click is a dot of increasing second index, down the drawing seen from the
                             front) or "-j" (decreasing, up the drawing: the +Y of the board frame, so a click set
                             meant in the world frame reads as it is meant)
    origin_mm (optional)     where the origin dot sits, in mm along +x and +y from index (0, 0) of its own lattice.
                             Absent, the origin dot is index (0, 0). It must be whole pitches, since the labels are
                             drawing indices.
    clicked_level            stepped boards: "peak" (the face raised toward the camera) or "trough" (recessed), the
                             face the origin dot is on
    side                     stepped boards: "front" or "back", the face of the board the camera sees
"""

from __future__ import annotations

import numpy as np

from pivtools_core.config_schema.board_preset import STEPPED_BOARD

from .fiducials import (
    Label,
    Site,
    board_side_levels,
    is_number,
    level_info,
    plate_label,
)
from .find import Candidates
from .geometry import UNION_BASIS
from .marks import LOG_RADIUS_PER_SIGMA

CLICK_KEYS = ("origin", "x_axis", "y_axis")
Y_AXIS_ALONG = {
    "+j": 1,
    "-j": -1,
}  # the sense of the second drawing index the y click lies along
CLICK_KEYS_STEPPED = ("clicked_level", "side")
CLICKED_LEVEL = {"peak": 0, "trough": 1}  # level 0 is the one nearest the camera
WHOLE_PITCH_TOL = 1e-9  # origin_mm / pitch must be an integer up to float rounding


def click_xy(v: object, key: str) -> np.ndarray:
    """A click field's value ``v`` as two finite numbers, or ValueError naming the field ``key``."""
    if not (
        isinstance(v, (list, tuple, np.ndarray))
        and len(v) == 2
        and all(is_number(x) for x in v)
    ):
        raise ValueError(f"clicks {key} must be two finite numbers, got {v!r}")
    return np.asarray(v, float)


def check_clicks(clicks: dict, board: dict) -> dict:
    """Validate a click record against the (validated) board drawing; raise ValueError naming the malformed field."""
    if not isinstance(clicks, dict):
        raise ValueError(
            f"clicks must be a click record dict, got {type(clicks).__name__}"
        )
    stepped = board["kind"] == STEPPED_BOARD
    need = CLICK_KEYS + ("y_axis_along",) + (CLICK_KEYS_STEPPED if stepped else ())
    missing = [k for k in need if k not in clicks]
    if missing:
        raise ValueError(
            f"clicks lack {missing}; a click record needs {list(need)} (origin_mm optional)"
        )
    out = {k: click_xy(clicks[k], k) for k in CLICK_KEYS}
    along = clicks["y_axis_along"]
    if not isinstance(along, str) or along not in Y_AXIS_ALONG:
        raise ValueError(
            f"clicks y_axis_along must be one of {list(Y_AXIS_ALONG)}, got {along!r}"
        )
    out["y_sign"] = Y_AXIS_ALONG[along]
    oi = np.zeros(2)
    if clicks.get("origin_mm") is not None:
        if not board.get("pitch_mm"):
            raise ValueError("origin_mm needs the board drawing's pitch_mm")
        oi = click_xy(clicks["origin_mm"], "origin_mm") / float(board["pitch_mm"])
        if not np.allclose(oi, np.round(oi), atol=WHOLE_PITCH_TOL):
            raise ValueError(
                f"origin_mm {clicks['origin_mm']} is not whole pitches of {board['pitch_mm']} mm; the "
                "labels are drawing indices"
            )
        oi = np.round(oi)
    out["origin_index"] = oi
    sides = dict(board_side_levels(board))
    if stepped:
        if not isinstance(clicks["clicked_level"], str) or (
            clicks["clicked_level"] not in CLICKED_LEVEL
        ):
            raise ValueError(
                f"clicked_level must be 'peak' or 'trough', got {clicks['clicked_level']!r}"
            )
        if not isinstance(clicks["side"], str) or clicks["side"] not in sides:
            raise ValueError(
                f"side must be one of {sorted(sides)}, got {clicks['side']!r}"
            )
        out["level"] = CLICKED_LEVEL[clicks["clicked_level"]]
        out["side"] = clicks["side"]
    else:
        if len(sides) != 1:
            raise ValueError(
                f"a flat board drawing must have one side, this one has {sorted(sides)}"
            )
        out["level"] = 0
        out["side"] = next(iter(sides))
    return out


def _snap_click(c: Candidates, xy: np.ndarray) -> int | None:
    """The candidate whose mark holds the click: nearest candidate within its blob radius sqrt(2) sigma, or None."""
    if len(c.pos) == 0:
        return None
    d = np.hypot(*(c.pos - xy).T)
    inside = np.nonzero(d <= LOG_RADIUS_PER_SIGMA * c.sigma)[0]
    return int(inside[np.argmin(d[inside])]) if len(inside) else None


def click_sites(
    all_marks: dict, c: Candidates, ck: dict
) -> tuple[Site, Site, Site] | str:
    """The grown-grid site of each click: (origin, +x, +y) keys, or a reason naming the click.

    A click snaps to the detected candidate whose blob holds it, then to the measured mark whose fitted centre lies
    within that blob's radius. Clicks do not seed or extend the grid; a click that is not on a grown site needs new
    clicks.
    """
    keys = list(all_marks)
    centres = np.array([all_marks[k].params[:2] for k in keys])
    out = []
    for name, field in (("origin", "origin"), ("+x", "x_axis"), ("+y", "y_axis")):
        j = _snap_click(c, ck[field])
        if j is None:
            return f"the {name} click is not on a detected mark"
        d = np.hypot(*(centres - c.pos[j]).T)
        q = int(np.argmin(d))
        if d[q] > LOG_RADIUS_PER_SIGMA * c.sigma[j]:
            return f"the {name} click is on a mark that is not a site of the grown grid"
        out.append(keys[q])
    if len(set(out)) < 3:
        return "two clicks are on the same dot"
    return tuple(out)


def click_frame(
    k_o: Site, k_x: Site, k_y: Site, union: bool, y_sign: int
) -> np.ndarray | str:
    """Signed permutation R taking plate offsets from the origin (grid frame) to drawing +x, +y; or a reason.

    The index difference origin to +x gives the axis and sign of +x, origin to the y click those of +y times y_sign
    (+1: the y click is along +j; -1: along -j), any number of pitches. Each difference must lie along one grid axis (one component zero): a diagonal difference is refused. On
    a stepped A+B lattice the differences are taken in plate coordinates, and the +x and +y dots must be on the
    origin's level (same parity class).
    """
    M = UNION_BASIS if union else np.eye(2)
    R = np.zeros((2, 2), int)
    axes = []
    for row, (name, k) in enumerate((("+x", k_x), ("+y", k_y))):
        dk = np.array(k) - np.array(k_o)
        if union and dk.sum() % 2:
            return f"the {name} click is on the other level; click a dot on the origin's level"
        d = M @ dk
        if np.all(d == 0):
            return f"the {name} click is on the origin dot"
        if d[0] != 0 and d[1] != 0:
            return f"the {name} click is diagonal to the grid; click a dot along a row or column"
        ax = 0 if d[0] != 0 else 1
        axes.append(ax)
        R[row, ax] = int(np.sign(d[ax])) * (y_sign if row == 1 else 1)
    if axes[0] == axes[1]:
        return "the +x and +y clicks lie along the same grid line; click +y along the other one"
    return R


def click_labels(
    all_marks: dict, union: bool, ck: dict, board: dict, k_o: Site, R: np.ndarray
) -> tuple[dict[Site, Label], int] | str:
    """Board labels of every mark from the clicks: (labels, marks off the drawing) or a reason string.

    A mark at plate offset X from the origin (pitch units in the grid frame) sits at drawing position: the clicked
    level's offset + origin_mm / pitch + R X. Marks of the origin's parity class are on the clicked level, the others
    on the other level; the drawing must agree.
    """
    M = UNION_BASIS if union else np.eye(2)
    levels = dict(board_side_levels(board))[ck["side"]]
    lat_info = level_info(levels)
    if ck["level"] >= len(levels):
        return (
            f"the clicked level {ck['level']} is not on the drawing's {ck['side']} side"
        )
    base = levels[ck["level"]][1] + ck["origin_index"]
    labels, off = {}, 0
    for k in all_marks:
        dk = np.array(k) - np.array(k_o)
        same = not union or dk.sum() % 2 == 0
        lab = plate_label(base + R @ (M @ dk.astype(float)), lat_info)
        if lab is None:
            off += 1
            continue
        want = ck["level"] if same else 1 - ck["level"]
        if lab[2] != want:
            return (
                f"the clicks put a mark of the {'origin' if same else 'other'} level on the drawing's level "
                f"{lab[2]}; origin_mm or clicked_level does not match the drawing"
            )
        labels[k] = lab
    return labels, off
