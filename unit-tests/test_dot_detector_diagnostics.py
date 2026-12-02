"""The dot detector's diagnostics (`DotDetection.info`) account for every mark it measures and every mark it drops.

Some branches never occur on a clean synthetic render (an opposite-polarity texture ranked above the board, a mark
with no vanishing-line pole, an outline the glint-excluding fit cannot measure). Those tests wrap the one internal
function that decides the branch, so the branch runs on a real render through `detect_dots`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from dot_board_render import render_board

import pivtools_gui.calibration.detection.dots.api as api
import pivtools_gui.calibration.detection.dots.marks as marks
from pivtools_gui.calibration.detection.dots import OK, detect_dots

BOARDS = Path(__file__).resolve().parent / "fixtures" / "dot_boards"
# A stepped board seen this steeply grows its two levels as separate lattices: at 40 deg the second level merges by
# its half-cell offset, at 55 deg its parallax offset is too close to half a cell and the merge is refused.
STEEP_TILTS = {"merged": (40.0, 0.0, 0.0), "refused": (55.0, 0.0, 5.0)}
STEPPED_SIZE = (1800, 1600)
FLAT_SIZE = (1600, 1200)


def _board(name: str) -> dict:
    return yaml.safe_load((BOARDS / f"{name}.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def stepped_board() -> dict:
    return _board("lavision-309-15-3")


@pytest.fixture(scope="module")
def steep_images(stepped_board) -> dict:
    return {
        name: render_board(
            stepped_board, size=STEPPED_SIZE, tilt_deg=tilt, seed=2
        ).image
        for name, tilt in STEEP_TILTS.items()
    }


@pytest.fixture(scope="module")
def flat_view():
    board = _board("lavision-qr7-560-21.2")
    return board, render_board(board, size=FLAT_SIZE, bright=False, seed=1).image


@pytest.mark.parametrize("view", sorted(STEEP_TILTS))
def test_fit_drops_are_counted_on_the_lattice_that_dropped_them(
    stepped_board, steep_images, view
):
    """The chosen lattice's fit_dropped holds its own drops only; each merge candidate carries its own."""
    det = detect_dots(steep_images[view], stepped_board)
    assert det.status == OK, det.reason
    _, sites, fitted = det.info["polarity_trials"][-1]
    assert sum(det.info["fit_dropped"].values()) == sites - fitted
    assert det.info["merge"], "a steep stepped view tries to merge its second level"
    for cand in det.info["merge"]:
        assert sum(cand["fit_dropped"].values()) == cand["sites"] - cand["fitted"]
    assert det.info["merge"][-1]["result"] == (
        "merged"
        if view == "merged"
        else "parallax offset too close to half a cell: the index of the second level is ambiguous"
    )


def test_the_chosen_lattice_is_never_merged_with_itself(
    stepped_board, steep_images, monkeypatch
):
    """When the strongest lattice is of the other polarity and fails, the board is a later lattice; the merge loop
    must not fit the board again as its own second level."""
    image = steep_images["merged"]
    reference = detect_dots(image, stepped_board)
    find_lattices, fit_lattice = api.find_lattices, api.fit_lattice

    def dark_ranked_first(c, stepped, pol, used):
        found, tried = find_lattices(c, stepped, pol, used)
        if pol < 0:
            for lat in found:
                lat.energy *= 1e6
        return found, tried

    fitted = []

    def dark_fails(f, c, lat, pol, stepped, why, timings):
        fitted.append(id(lat))
        return {} if pol < 0 else fit_lattice(f, c, lat, pol, stepped, why, timings)

    monkeypatch.setattr(api, "find_lattices", dark_ranked_first)
    monkeypatch.setattr(api, "fit_lattice", dark_fails)
    det = detect_dots(image, stepped_board)

    assert det.info["polarity_trials"][0][0] == -1, "the dark lattice is tried first"
    assert len(fitted) == len(set(fitted)), "a lattice was fitted twice"
    assert det.status == OK and det.info["union_lattice"]
    np.testing.assert_array_equal(det.points_px, reference.points_px)
    np.testing.assert_array_equal(det.index, reference.index)


def _marks_accounted(info: dict) -> int:
    return (
        info.get("dropped_partly_hidden", 0)
        + info["dropped_no_pole"]
        + info["dropped_by_consistency"]
        + info["n_marks"]
    )


def test_every_labelled_mark_is_returned_or_counted_as_dropped(
    stepped_board, steep_images
):
    det = detect_dots(steep_images["merged"], stepped_board)
    assert det.status == OK, det.reason
    assert _marks_accounted(det.info) == det.info["n_labelled"]


def test_marks_without_a_usable_vanishing_line_pole_are_counted(flat_view, monkeypatch):
    """A mark whose pole is missing, or further than a mark radius from its outline centre, is dropped and counted."""
    board, image = flat_view
    vanishing_pole = api.vanishing_pole
    n_none, n_far = (
        3,
        2,
    )  # the first marks asked for a pole get none, the next ones a pole far from the mark
    far_px = 1e6  # beyond any mark radius
    asked = []

    def pole(params, k, centres, plate, same_plane):
        asked.append(k)
        if len(asked) <= n_none:
            return None
        if len(asked) <= n_none + n_far:
            return np.asarray(params[:2], float) + far_px
        return vanishing_pole(params, k, centres, plate, same_plane)

    monkeypatch.setattr(api, "vanishing_pole", pole)
    det = detect_dots(image, board)
    assert det.status == OK, det.reason
    assert det.info["dropped_no_pole"] == n_none + n_far
    assert _marks_accounted(det.info) == det.info["n_labelled"]


def test_marks_measured_without_the_arc_exclusion_are_counted(flat_view, monkeypatch):
    """Where the glint-excluding outline fit fails, the plain fit measures the mark; info counts those marks."""
    board, image = flat_view
    clean = detect_dots(image, board)
    assert clean.status == OK, clean.reason
    assert clean.info["measured_without_arc_exclusion"] == 0

    fit_outline = marks.fit_outline

    def arcs_fail(img, centre, shape, polarity, exclusion):
        if exclusion == "arcs":
            return None, "arc exclusion forced to fail"
        return fit_outline(img, centre, shape, polarity, exclusion)

    monkeypatch.setattr(marks, "fit_outline", arcs_fail)
    det = detect_dots(image, board)
    assert det.status == OK, det.reason
    assert det.info["measured_without_arc_exclusion"] == det.info["n_marks"]
