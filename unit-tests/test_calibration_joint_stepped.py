"""Stepped boards in the multi-camera calibration.

A stepped board's dots lie on two levels, each its own lattice, so they are not one grid of
whole pitches. In the multi-camera solve each dot keeps its drawing label (index, level,
lattice) as its identity, and the shared board is the drawing's 3D dot positions under camera
1's world frame (each level at its own height) instead of a flat grid at z = 0. A flat board
is placed and solved exactly as before (``fixtures.joint_flat_golden``).

Synthetic rigs (``fixtures.joint_views_stepped``): exact projections of the 309-15-3 preset's
front face, so a solve recovers the truth.
"""

from __future__ import annotations

import numpy as np
from fixtures import joint_flat_golden as FLAT
from fixtures import joint_views as J
from fixtures import joint_views_stepped as S

from pivtools_core.config_schema.board_preset import LATTICES
from pivtools_gui.calibration import click_records as CR
from pivtools_gui.calibration.global_grid import resolve_joint_grid

CAMERAS = (1, 2, 3)
# Machine precision for a solve compared with its golden, relative to each array's largest
# entry: a few thousand float64 ulps, room for another machine's BLAS rounding and none for
# a change of the maths.
MACHINE_RTOL = 1e-12


def _labelled_rig(n_frames: int):
    imgs, truth = S.rig(n_frames, CAMERAS)
    dets = {
        c: [S.labelled(imgs[(c, f)]) for f in range(1, n_frames + 1)] for c in CAMERAS
    }
    return imgs, truth, dets


def _drawing_key(img: S.Image) -> np.ndarray:
    """The joint key of each truth dot: drawing index, level, lattice number."""
    lattice_no = np.array([LATTICES.index(name) for name in img.lattice])
    return np.column_stack([img.ij, img.level, lattice_no]).astype(np.int64)


def test_a_flat_board_is_labelled_and_solved_exactly_as_before(
    tmp_path, monkeypatch, single_opencv_thread
):
    """The flat rig's labels are identical and its rig and intrinsics equal to machine
    precision to those of the code before stepped boards joined (``joint_flat_golden.npz``).
    One OpenCV thread: two runs on one machine then agree bit for bit (measured)."""
    monkeypatch.setattr(CR, "detect_clicked", J.detect_clicked)
    golden = np.load(FLAT.GOLDEN)

    got = FLAT.solve(tmp_path)

    assert sorted(got) == sorted(golden.files)
    for name in golden.files:
        if name.startswith("index_") or name == "board_index":
            np.testing.assert_array_equal(got[name], golden[name], err_msg=name)
        else:
            scale = float(np.max(np.abs(golden[name])))
            np.testing.assert_allclose(
                got[name],
                golden[name],
                rtol=0.0,
                atol=MACHINE_RTOL * scale,
                err_msg=name,
            )


def test_a_stepped_rig_its_fiducials_label_is_placed_on_its_drawing_labels_and_heights():
    imgs, _, dets = _labelled_rig(3)
    origin_mm = (40.0, -25.0)

    grid = resolve_joint_grid(dets, S.PARAMS, 1, None, origin_mm, [], [])

    assert grid.errors == []
    assert set(grid.index) == {(c, f - 1) for c, f in imgs}
    for (c, f), img in imgs.items():
        np.testing.assert_array_equal(grid.index[(c, f - 1)], _drawing_key(img))
        # The drawing's own frame (no clicks): world = drawing mm moved by the typed origin.
        expected = S.drawing_mm(img.ij, img.lattice, img.level)
        expected[:, :2] += origin_mm
        np.testing.assert_allclose(grid.points[(c, f - 1)], expected, atol=1e-9)
    # Each level at its own height: the front's top level at 0, its far level a step deeper.
    z = grid.points[(1, 0)][:, 2]
    level = imgs[(1, 1)].level
    assert set(np.unique(z[level == 0])) == {0.0}
    np.testing.assert_allclose(z[level == 1], -S.STEP_MM)
