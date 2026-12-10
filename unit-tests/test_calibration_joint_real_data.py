"""Multi-camera labels and the rigid-rig solve on the real DaVis calibration runs.

Every image goes through the production dot detector at native bit depth, then the
multi-camera labelling (``global_grid.detect_paired_images`` and
``global_grid.resolve_joint_grid``) and, where the board allows it, the rigid-rig solve
(``joint.run_joint``). DaVis's ``MarkPositionTable.xml`` is the comparison for the labels and
its ``Calibration.xml`` for the camera positions: a second, closed calibration, not truth.

* Stepped boards (Andre's three projects and Zefanya on the 309-15-3, a two-camera Type 11
  run): every image the fiducials label is labelled with no clicks, identically to DaVis,
  under one relation for the whole rig. The multi-camera solve places a board on one flat
  lattice, so it refuses a stepped board, naming each image.
* Bailey (QR7, two cameras, six positions): the two cameras never see the same dot (their
  fields of view abut on the board), so every image that needs clicks is tied to the same
  camera at another position, as a user picks that partner in the walk. The clicks are
  DaVis's own marks. The labels then equal DaVis's, and the solved camera positions are
  compared with DaVis's six-view pinhole calibration.

Merle's QR7 run is not used: its views are overexposed (``test_calibration_acceptance.py``).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pytest
from davis_compare import (
    MARK_TABLE,
    compare_with_davis,
    davis_marks,
    davis_pinhole_poses,
    davis_world,
    read_im7_native,
)
from fixtures.walk_clicks import ClickScript

from pivtools_gui.calibration import global_grid as GG
from pivtools_gui.calibration.boards import load_preset
from pivtools_gui.calibration.detection.dot_board import (
    DotBoardDetector,
    DotBoardParams,
)
from pivtools_gui.calibration.detection.dots import NEEDS_CLICKS, OK
from pivtools_gui.calibration.joint import run_joint
from pivtools_gui.calibration.joint_driver import image_rows
from pivtools_gui.calibration.world_frame import GridIndexError, frame_grid_index

pytestmark = [pytest.mark.slow, pytest.mark.real_data]

QR7 = "lavision-qr7-560-21.2"
BOARD_309 = "lavision-309-15-3"
TYPE_11 = "lavision-type-11"
ANDRE = "andre/Project_FlowMaster_260129_{}/Properties/Calibration"
TYPE_11_RIG = (
    "davis_models_2026-10/stereo calibration/Properties/Calibration History/"
    "Calibration_261029_102816 n view pinhole"
)
BAILEY_RUN = (
    "bailey_calibration/Calibration History/"
    "Calibration_260328_105335 good pinhole 6 view"
)
# The pass mark on a camera position against DaVis's calibration (mm).
CAMERA_POSITION_TOL_MM = 0.1
# A DaVis bundled rig's camera-to-camera pose read from its views agrees to float rounding
# (measured on Bailey: under 1e-9 mm).
RIG_READ_TOL_MM = 1e-6
# Our world X, Y of a dot and DaVis's WorldPos of the same mark differ by one in-plane
# rigid motion; what is left is DaVis's float rounding of its mm (measured: under 1e-9 mm).
FRAME_MAP_TOL_MM = 1e-6


@dataclass(frozen=True)
class Run:
    """One DaVis calibration run: its folder under the volume and its board preset."""

    name: str
    folder: str
    preset: str
    cameras: Tuple[int, ...] = (1, 2)


STEPPED_RUNS = (
    Run("andre_x0_2", ANDRE.format("103855_x0_2"), BOARD_309),
    Run("andre_x-50", ANDRE.format("141523_x-50"), BOARD_309),
    Run("andre_x25", ANDRE.format("152105_x25"), BOARD_309),
    Run("zefanya", "zefanya/Calibration", BOARD_309),
    Run("type11_rig", TYPE_11_RIG, TYPE_11),
)
BAILEY = Run("bailey", BAILEY_RUN, QR7)
# Bailey's images whose fiducial rings are out of view (as the acceptance test pins them).
BAILEY_NEEDS_CLICKS = {(1, 3), (1, 4), (1, 5), (1, 6), (2, 1), (2, 2), (2, 4)}


class RealRun:
    """A run's images (read once, at native bit depth), detections and DaVis marks."""

    def __init__(self, root: Path, run: Run):
        self.run = run
        self.dir = root / run.folder
        self.board = load_preset(run.preset)
        self.params = DotBoardParams(self.board)
        self.table = self.dir / "camera1" / MARK_TABLE
        counts = {
            c: len(list((self.dir / f"camera{c}").glob("B?????.im7")))
            for c in run.cameras
        }
        assert len(set(counts.values())) == 1, counts
        self.n_frames = counts[run.cameras[0]]
        self._images: Dict[Tuple[int, int], np.ndarray] = {}

    def load(self, camera: int, frame: int) -> np.ndarray:
        key = (int(camera), int(frame))
        if key not in self._images:
            self._images[key] = read_im7_native(
                self.dir / f"camera{camera}", key[0], key[1], len(self.run.cameras)
            )
        return self._images[key]

    def detect(self):
        detector = DotBoardDetector(self.params)
        return {
            c: [detector.detect(self.load(c, f)) for f in range(1, self.n_frames + 1)]
            for c in self.run.cameras
        }

    def image_size_by_cam(self) -> Dict[int, Tuple[int, int]]:
        return {c: self.load(c, 1).shape[::-1] for c in self.run.cameras}


def _globally_labelled(det, global_index: np.ndarray):
    """``det`` labelled with its global (X, Y) labels, for DaVis's label comparison (whose
    eight axis symmetries take up the global frame's orientation)."""
    return dataclasses.replace(det, grid_indices=np.asarray(global_index, dtype=int))


def _assert_one_relation_with_davis(
    run: RealRun, images: Dict[Tuple[int, int], object]
):
    """Every image's labels identical to DaVis's (no conflict, no far match, every lattice
    voted), all under one symmetry and shift, each lattice on the DaVis level our detection
    gives it. Returns the relation ``(M, shift)``."""
    relations = set()
    for (c, f), det in sorted(images.items()):
        cmp = compare_with_davis(det, davis_marks(run.table, c, f))
        summary = cmp.summary()
        print(f"\n[{run.run.name} camera {c} image {f}] {summary}")
        assert cmp.labels_identical, (c, f, summary)
        for lattice, rel in cmp.relation.items():
            levels = set(np.asarray(det.level)[np.asarray(det.lattice) == lattice])
            assert levels == {rel["z"]}, (c, f, lattice, levels, rel)
            relations.add(
                (tuple(map(tuple, rel["M"])), tuple(int(v) for v in rel["shift"]))
            )
    assert len(relations) == 1, relations
    return relations.pop()


# ---------------------------------------------------------------------------
# (f) Stepped boards: zero-click labels equal DaVis's; the solve refuses the board
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("run", STEPPED_RUNS, ids=[r.name for r in STEPPED_RUNS])
def test_f_zero_click_labels_on_a_stepped_rig_equal_davis_and_its_placement_is_refused_by_name(
    real_calibration_data, run
):
    real = RealRun(real_calibration_data, run)
    dets = real.detect()

    grid = GG.resolve_joint_grid(dets, real.params, 1, None, None, [], [])

    labelled = {
        (r.camera, r.frame): grid.detections_by_cam[r.camera][r.frame - 1]
        for r in grid.images
        if r.labelled_by == GG.LABELLED_BY_FIDUCIALS
    }
    assert {c for c, _ in labelled} == set(run.cameras)
    assert grid.frame is not None and grid.frame.mode == "fiducials"
    _assert_one_relation_with_davis(real, labelled)

    # The multi-camera solve needs one flat lattice: each labelled image is refused by name.
    with pytest.raises(GridIndexError) as refusal:
        frame_grid_index(grid.frame, labelled[(1, 1)], real.params)
    assert grid.index == {}
    assert grid.errors == [
        f"camera {c} image {f}: {refusal.value}" for c, f in sorted(labelled)
    ]


# ---------------------------------------------------------------------------
# (g) Bailey: the walk clicked on DaVis's marks; labels and camera positions
# ---------------------------------------------------------------------------


def _davis_grid(run: RealRun, key) -> Dict[Tuple[int, int], List[float]]:
    """DaVis's marks of one image: world (X, Y) in pitches -> RawPos px."""
    pitch = float(run.board["pitch_mm"])
    return {
        (int(round(w[2] / pitch)), int(round(w[3] / pitch))): w[:2].tolist()
        for w in davis_world(run.table, *key)
    }


def _three_marks(run: RealRun, a, b):
    """An origin, +X and +Y (DaVis's world, +Y up the board) that DaVis marks in both
    images, the origin nearest the shared marks' centroid; None when there are none."""
    A, B = _davis_grid(run, a), _davis_grid(run, b)
    both = A.keys() & B.keys()
    ok = [o for o in both if (o[0] + 1, o[1]) in both and (o[0], o[1] + 1) in both]
    if not ok:
        return None
    m = np.mean(list(both), axis=0)
    o = min(ok, key=lambda k: (np.hypot(k[0] - m[0], k[1] - m[1]), k))
    return o, (o[0] + 1, o[1]), (o[0], o[1] + 1)


def _davis_clicks(run: RealRun, dets) -> ClickScript:
    """The walk's clicks on DaVis's marks: the step's proposed partner when DaVis marks three
    dots in both, else the first of the step's candidates that has them, as a user picks a
    partner from the walk's list."""

    def pick(step: GG.WalkStep):
        for partner in [step.partner, *step.candidates]:
            dots = _three_marks(run, step.image, partner)
            if dots is not None:
                return partner, dots, dots
        raise AssertionError(f"no partner of {step.image} shares three DaVis marks")

    return ClickScript(
        detections=dets,
        board=run.board,
        load=run.load,
        px_of=lambda key, dot: _davis_grid(run, key)[dot],
        pick=pick,
    )


@pytest.fixture(scope="module")
def bailey(real_calibration_data):
    """Bailey through the walk: ``(run, detections, pairings, grid)``."""
    run = RealRun(real_calibration_data, BAILEY)
    dets = run.detect()
    pairings, _ = _davis_clicks(run, dets).walk(run.params, datum_frame=1)
    paired = GG.detect_paired_images(dets, run.params, run.load, 1, None, pairings)
    grid = GG.resolve_joint_grid(paired, run.params, 1, None, None, pairings, [])
    return run, dets, pairings, grid


def test_g_baileys_cameras_share_no_dot_at_any_position(real_calibration_data):
    """Why every Bailey image that needs clicks is tied to its own camera at another
    position: DaVis marks no dot in both cameras at any position."""
    run = RealRun(real_calibration_data, BAILEY)
    for f in range(1, run.n_frames + 1):
        assert not _davis_grid(run, (1, f)).keys() & _davis_grid(run, (2, f)).keys(), f


def test_g_bailey_labels_through_the_walk_equal_davis(bailey):
    run, dets, pairings, grid = bailey
    needs = {
        (c, f + 1)
        for c in dets
        for f, d in enumerate(dets[c])
        if d.status == NEEDS_CLICKS
    }
    assert needs == BAILEY_NEEDS_CLICKS
    assert all(d.status in (OK, NEEDS_CLICKS) for c in dets for d in dets[c])

    assert grid.errors == []
    rows = {(r.camera, r.frame): r for r in grid.images}
    assert {
        k for k, r in rows.items() if r.labelled_by == GG.LABELLED_BY_PAIRING
    } == BAILEY_NEEDS_CLICKS
    assert len(grid.index) == 2 * run.n_frames
    _assert_one_relation_with_davis(
        run,
        {
            (c, v + 1): _globally_labelled(grid.detections_by_cam[c][v], idx)
            for (c, v), idx in grid.index.items()
        },
    )


def test_g_davis_poses_read_as_one_rigid_rig_in_every_view(real_calibration_data):
    """The verifier's reading of DaVis's Calibration.xml: camera 2's pose in camera 1's
    frame is the same in all six views of the bundled calibration."""
    poses = davis_pinhole_poses(real_calibration_data / BAILEY_RUN / "Calibration.xml")
    assert sorted(poses) == list(range(1, 7))
    stereo = [_stereo(v[1].R, v[1].T, v[2].R, v[2].T) for v in poses.values()]
    for R, T in stereo[1:]:
        np.testing.assert_allclose(T, stereo[0][1], atol=RIG_READ_TOL_MM)
        np.testing.assert_allclose(R, stereo[0][0], atol=1e-12)


def _stereo(R1, T1, R2, T2):
    """Camera 2's pose in camera 1's frame: ``R = R2 R1^T``, ``T = T2 - R T1``."""
    R = R2 @ R1.T
    return R, np.asarray(T2).ravel() - R @ np.asarray(T1).ravel()


def _datum_to_davis(run: RealRun, grid, relation) -> Tuple[np.ndarray, np.ndarray]:
    """``(R, t)`` taking our world (mm) to DaVis's view-1 world, fitted on the datum image:
    our world X, Y of each dot against DaVis's WorldPos of the same mark (by label). Both
    worlds are the board at position 1 with z toward the cameras, so the map is an in-plane
    rotation and shift; z is kept."""
    M, shift = np.array(relation[0]), np.array(relation[1])
    pitch = float(run.board["pitch_mm"])
    labels = grid.index[(1, 0)]
    ours = labels * pitch
    marks = davis_marks(run.table, 1, 1)
    world = davis_world(run.table, 1, 1)
    row = {tuple(ix[:2]): n for n, ix in enumerate(marks.index.tolist())}
    pairs = [
        (o, world[row[k], 2:4])
        for o, ij in zip(ours, labels, strict=True)
        if (k := tuple(int(v) for v in M @ ij + shift)) in row
    ]
    A = np.array([p[0] for p in pairs], float)
    B = np.array([p[1] for p in pairs], float)
    H = (A - A.mean(0)).T @ (B - B.mean(0))
    U, _, Vt = np.linalg.svd(H)
    R2 = Vt.T @ U.T
    assert np.linalg.det(R2) > 0, "our world and DaVis's have opposite handedness"
    t2 = B.mean(0) - R2 @ A.mean(0)
    resid = np.abs(A @ R2.T + t2 - B).max()
    assert resid < FRAME_MAP_TOL_MM, resid
    R = np.eye(3)
    R[:2, :2] = R2
    return R, np.array([t2[0], t2[1], 0.0])


@pytest.mark.xfail(
    strict=True,
    reason=(
        "measured: camera 2's position in camera 1's frame differs from DaVis's by "
        "(0.91, -0.05, 12.69) mm, the depth term; the focal lengths differ by -0.28 % and "
        "+0.25 % and the camera depths by -0.22 % and +0.27 %, so the two solves trade focal "
        "length against depth on these near-frontal long-lens views; the 0.1 mm mark is "
        "open, not loosened"
    ),
)
def test_g_bailey_camera_positions_match_davis_within_a_tenth_of_a_mm(
    bailey, single_opencv_thread, make_figures
):
    """Solve the rig from the walk's labels and compare where it puts the cameras with
    DaVis's six-view pinhole calibration: camera 2's position in camera 1's frame (no world
    frame involved) and each camera's centre in DaVis's world (the board at position 1)."""
    run, _, pairings, grid = bailey
    relation = _assert_one_relation_with_davis(
        run,
        {
            (c, v + 1): _globally_labelled(grid.detections_by_cam[c][v], idx)
            for (c, v), idx in grid.index.items()
        },
    )
    result = run_joint(
        grid.detections_by_cam,
        grid.index,
        float(run.board["pitch_mm"]),
        datum_camera=1,
        datum_view=0,
        image_size_by_cam=run.image_size_by_cam(),
    )
    rows = image_rows(grid.images, result.pose_diversity.view_rms_px, "px")
    if make_figures:
        path = _bailey_figure(run, grid, pairings, rows)
        print(f"\nfigure: {path}")

    davis = davis_pinhole_poses(run.dir / "Calibration.xml")[1]
    m1, m2 = result.models[1], result.models[2]
    _, T_ours = _stereo(m1.R, m1.t, m2.R, m2.t)
    _, T_davis = _stereo(davis[1].R, davis[1].T, davis[2].R, davis[2].T)
    R_map, t_map = _datum_to_davis(run, grid, relation)
    centres = {
        c: R_map @ (-m.R.T @ m.t).ravel() + t_map for c, m in result.models.items()
    }
    print(
        f"\nrms {result.rms_px:.4f} px; per image: "
        + ", ".join(f"c{r['camera']}f{r['frame']} {r['rms_px']:.3f}" for r in rows)
    )
    print(
        f"focal px ours {m1.K[0, 0]:.1f} {m2.K[0, 0]:.1f}, DaVis "
        f"{davis[1].focal_px:.1f} {davis[2].focal_px:.1f}"
    )
    print(
        f"camera 2 in camera 1's frame (mm): ours {T_ours.round(3)}, DaVis "
        f"{T_davis.round(3)}, difference {(T_ours - T_davis).round(3)}"
    )
    print(
        f"baseline (mm): ours {np.linalg.norm(T_ours):.3f}, DaVis "
        f"{np.linalg.norm(T_davis):.3f}"
    )
    for c in (1, 2):
        print(
            f"camera {c} centre in DaVis's world (mm): ours {centres[c].round(3)}, "
            f"DaVis {davis[c].centre.round(3)}, difference "
            f"{(centres[c] - davis[c].centre).round(3)}"
        )

    assert np.abs(T_ours - T_davis).max() < CAMERA_POSITION_TOL_MM
    for c in (1, 2):
        assert np.abs(centres[c] - davis[c].centre).max() < CAMERA_POSITION_TOL_MM


# ---------------------------------------------------------------------------
# Debug figure
# ---------------------------------------------------------------------------

FIGURE_DIR = Path(__file__).resolve().parent.parent / "figures" / "debug"
# Display: every FIGURE_STRIDE-th pixel, grey levels stretched between these percentiles.
FIGURE_STRIDE = 8
FIGURE_PERCENTILES = (1, 99)


def _bailey_figure(run: RealRun, grid, pairings: Sequence[dict], rows) -> Path:
    """Each image with its dots coloured by global X (one colour per board column across
    all images), the three clicked dots of each pairing marked, and in each title how it
    was labelled and its reprojection RMS."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_key = {(r["camera"], r["frame"]): r for r in rows}
    clicks: Dict[Tuple[int, int], List[np.ndarray]] = {}
    for p in pairings:
        for s in ("a", "b"):
            key = (p[s]["camera"], p[s]["frame"])
            clicks.setdefault(key, []).append(
                np.array(
                    [
                        p[s]["clicks"][role]["px"]
                        for role in ("origin", "x_axis", "y_axis")
                    ]
                )
            )
    gx = np.concatenate([g[:, 0] for g in grid.index.values()])
    norm = matplotlib.colors.Normalize(gx.min(), gx.max())
    cams, n = run.run.cameras, run.n_frames
    fig, axes = plt.subplots(
        len(cams), n, figsize=(4.0 * n, 4.6 * len(cams)), layout="constrained"
    )
    for ci, c in enumerate(cams):
        for f in range(1, n + 1):
            ax = axes[ci, f - 1]
            img = run.load(c, f)[::FIGURE_STRIDE, ::FIGURE_STRIDE].astype(float)
            lo, hi = np.percentile(img, FIGURE_PERCENTILES)
            ax.imshow(img, cmap="gray", vmin=lo, vmax=hi)
            idx = grid.index.get((c, f - 1))
            det = grid.detections_by_cam[c][f - 1]
            if idx is not None:
                pts = det.image_points / FIGURE_STRIDE
                sc = ax.scatter(
                    pts[:, 0], pts[:, 1], c=idx[:, 0], cmap="turbo", norm=norm, s=6
                )
            for tri in clicks.get((c, f), []):
                t = tri / FIGURE_STRIDE
                ax.plot(t[:, 0], t[:, 1], "w^", ms=7, mec="k")
                ax.plot(
                    [t[1, 0], t[0, 0], t[2, 0]], [t[1, 1], t[0, 1], t[2, 1]], "w-", lw=1
                )
            r = by_key[(c, f)]
            how = f"labelled by {r['labelled_by']}"
            if r["partner"] is not None:
                how = f"tied to cam {r['partner'][0]} image {r['partner'][1]}"
                how += ", moved board" if r["moved_board"] else ""
            rms = "not solved" if r["rms_px"] is None else f"RMS {r['rms_px']:.3f} px"
            ax.set_title(
                f"cam {c}, image {f}\n{how}\n{r['n']} dots, {rms}",
                fontsize=9,
                color="red" if r["moved_board"] else "black",
            )
            ax.set_xlabel(f"x (px / {FIGURE_STRIDE})")
            if f == 1:
                ax.set_ylabel(f"y (px / {FIGURE_STRIDE})")
    fig.colorbar(
        sc, ax=axes, shrink=0.8, label="global X label (board column, pitches)"
    )
    fig.suptitle(
        "Bailey (QR7, 2 cameras x 6 positions) through the multi-camera walk, clicked on "
        "DaVis's marks\ndots coloured by global X label; white triangles = the three "
        "clicked dots (origin, +X, +Y) of each pairing; red title = tied by a moved-board "
        "link; RMS = reprojection RMS of the rigid-rig solve",
        fontsize=11,
    )
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / f"{date.today().isoformat()}-multicamera-walk-bailey.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
