"""Flips and rotations on runs as the production writers leave them.

Each run is made the way PIVTOOLs makes it: the PIV savers write the uncalibrated
files, the calibration apply (a scale-factor model) writes the calibrated run and the
merger writes the merged one. Each transform is applied as a user applies it, through
the vector viewer (on one frame, then to every frame) and through ``pivtools-cli
transform`` (the list over the whole run; the Merged tree is one tree for all cameras,
transformed once with one list).

* Undoing a transform in the viewer gives back the files exactly, field by field,
  coordinates and grid layout record included: four quarter turns, a quarter turn
  each way, and each flip or half turn twice. (The command line applies one list to
  the data the run was made with, so a list and its undoing cancel before anything
  is written.)
* A half turn writes exactly what a vertical then a horizontal flip writes: clicked
  one after the other in the viewer, or given as one list to the command line.
* A known flow (``u = U - Omega*y + C*x*y``, ``v = Omega*x``, stresses varying in space
  with non-zero ``UV``) reads, after a transform, as the same flow seen in the turned
  or mirrored frame.
* The vorticity the statistics compute from the transformed run is the old vorticity
  carried to the new positions, with its sign kept by a rotation and reversed by a
  flip.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple
from unittest import mock

import numpy as np
import pytest
import scipy.io
from fixtures.configs import make_test_config
from fixtures.vector_sets import grid_px, write_coordinates

from pivtools_cli import cli
from pivtools_cli.piv.piv_result import (
    PIVEnsemblePassResult,
    PIVEnsembleResult,
    PIVPassResult,
    PIVResult,
)
from pivtools_cli.piv.save_results import (
    save_ensemble_result_distributed,
    save_piv_result_distributed,
)
from pivtools_core.config import get_config
from pivtools_gui.calibration import runio
from pivtools_gui.calibration.pipeline import build_scale_factor_record
from pivtools_gui.transforms import VectorTransformProcessor
from pivtools_gui.transforms.transform_operations import (
    APPLIED_KEY,
    GRID_TRANSFORMS,
    TRANSFORM_RULES_KEY,
    load_mat_for_transform,
    mat_dict_to_saveable,
    save_mat_from_transform,
)
from pivtools_gui.vector_merging.vector_merger import VectorMerger
from pivtools_gui.vector_statistics.instantaneous_statistics import (
    VectorStatisticsProcessor,
)

N_FRAMES = 2
VECTOR_FORMAT = "B%05d.mat"
ENSEMBLE_FILE = "ensemble_result.mat"
# rows, cols of the vector grid: not square, so a re-layout that forgets to turn
# the grid changes the shape as well as the values.
GRID = (4, 6)
PASSES = (GRID,)
PX_PER_MM = 10.0
DT_S = 1e-3
IMAGE_HEIGHT_PX = 512
# Camera 1 has +X up the image, so the calibration apply turns its grid a quarter
# turn; camera 2 is laid out like the image and sits 6.4 mm to the left of camera 1,
# so the two overlap for the merger.
CAMERA_AXES = {1: ("up", "left"), 2: ("right", "up")}
CAMERA_ORIGIN_PX = {1: (0.0, 0.0), 2: (64.0, 0.0)}
SEED = 7

# Each map as the transform is defined: a turn or mirror of the plane about the
# coordinate origin, as the rows of its matrix.
PLANE_MAPS = {
    "rotate_90_cw": ((0, 1), (-1, 0)),
    "rotate_90_ccw": ((0, -1), (1, 0)),
    "rotate_180": ((-1, 0), (0, -1)),
    "flip_lr": ((-1, 0), (0, 1)),
    "flip_ud": ((1, 0), (0, -1)),
}
ROUND_TRIPS = {
    "four_quarter_turns_cw": ["rotate_90_cw"] * 4,
    "quarter_turn_cw_then_ccw": ["rotate_90_cw", "rotate_90_ccw"],
    "flip_ud_twice": ["flip_ud", "flip_ud"],
    "flip_lr_twice": ["flip_lr", "flip_lr"],
    "rotate_180_twice": ["rotate_180", "rotate_180"],
}

# The known flow, in the calibrated units (m/s against mm).
U0 = 2.0
OMEGA = 0.05
C_SHEAR = 0.002
STRESS_UU = (0.4, 0.01)  # UU = a + b*x
STRESS_VV = (0.3, -0.02)  # VV = a + b*y
STRESS_UV = (-0.05, 0.001)  # UV = a + b*x*y
# Velocities and stresses are stored as float32.
FLOAT32_RTOL = 2e-6
FLOAT32_ATOL = 1e-6


# --------------------------------------------------------------------------
# The runs, as the writers leave them
# --------------------------------------------------------------------------


def _uncal_dir(base: Path, cam: int, kind: str) -> Path:
    return base / "uncalibrated_piv" / str(N_FRAMES) / f"Cam{cam}" / kind


def _cal_dir(base: Path, cam: int, kind: str) -> Path:
    return base / "calibrated_piv" / str(N_FRAMES) / f"Cam{cam}" / kind


def _merged_dir(base: Path, kind: str) -> Path:
    return base / "calibrated_piv" / str(N_FRAMES) / "Merged" / kind


def _f32(rng: np.random.Generator, loc: float, scale: float, shape) -> np.ndarray:
    return rng.normal(loc, scale, shape).astype(np.float32)


def _write_uncalibrated_instantaneous(out: Path, rng: np.random.Generator) -> None:
    for frame in range(1, N_FRAMES + 1):
        ux = _f32(rng, 3.0, 1.0, GRID)
        ux[0, 1] = np.nan
        result = PIVResult()
        result.add_pass(
            PIVPassResult(
                ux_mat=ux,
                uy_mat=_f32(rng, -1.0, 1.0, GRID),
                b_mask=rng.random(GRID) < 0.2,
                window_size=(32, 32),
            )
        )
        save_piv_result_distributed(
            result, out, frame, vector_fmt=VECTOR_FORMAT, save_mode="minimal"
        )
    write_coordinates(out, PASSES)


def _write_uncalibrated_ensemble(out: Path, rng: np.random.Generator) -> None:
    h, w = GRID
    gx, gy = grid_px(GRID)
    uu = _f32(rng, 0.37, 0.05, GRID)
    uu[1, 2] = np.nan
    result = PIVEnsembleResult()
    result.add_pass(
        PIVEnsemblePassResult(
            ux_mat=_f32(rng, 4.0, 0.5, GRID),
            uy_mat=_f32(rng, -2.0, 0.5, GRID),
            UU_stress=uu,
            VV_stress=_f32(rng, 0.2, 0.05, GRID),
            UV_stress=_f32(rng, -0.05, 0.02, GRID),
            peakheight=rng.uniform(0.2, 1.0, GRID).astype(np.float32),
            nan_reason=np.zeros(GRID, dtype=np.int32),
            sig_AB_x=_f32(rng, 2.0, 0.1, GRID),
            sig_AB_y=_f32(rng, 2.1, 0.1, GRID),
            sig_AB_xy=_f32(rng, 0.0, 0.05, GRID),
            sig_A_x=_f32(rng, 1.2, 0.05, GRID),
            sig_A_y=_f32(rng, 1.3, 0.05, GRID),
            sig_A_xy=_f32(rng, 0.0, 0.01, GRID),
            c_A=_f32(rng, 0.01, 0.001, GRID),
            c_B=_f32(rng, 0.01, 0.001, GRID),
            c_AB=_f32(rng, 0.005, 0.001, GRID),
            b_mask=rng.random(GRID) < 0.2,
            pred_x=_f32(rng, 4.0, 0.5, GRID),
            pred_y=_f32(rng, -2.0, 0.5, GRID),
            padded_pred_x=_f32(rng, 4.0, 0.5, (h + 2, w + 2)),
            padded_pred_y=_f32(rng, -2.0, 0.5, (h + 2, w + 2)),
            window_size=(32, 32),
            win_ctrs_x=gx[0].astype(np.float32),
            win_ctrs_y=gy[:, 0].astype(np.float32),
        )
    )
    save_ensemble_result_distributed(
        result, out, gradient_correction=True, image_height=IMAGE_HEIGHT_PX
    )
    write_coordinates(out, PASSES)


def _calibrate(base: Path, cam: int, kind: str) -> Path:
    uncal, cal = _uncal_dir(base, cam, kind), _cal_dir(base, cam, kind)
    record = build_scale_factor_record(
        camera=cam,
        origin_px=CAMERA_ORIGIN_PX[cam],
        px_per_mm=PX_PER_MM,
        dt=DT_S,
        x_dir=CAMERA_AXES[cam][0],
        y_dir=CAMERA_AXES[cam][1],
    )
    glob = ENSEMBLE_FILE if kind == "ensemble" else "B*.mat"
    runio.calibrate_mono_run(record, uncal, cal, dt=DT_S, vector_glob=glob)
    return cal


def _calibrated_run(base: Path, cam: int, kind: str) -> Path:
    rng = np.random.default_rng(SEED + cam)
    writer = (
        _write_uncalibrated_ensemble
        if kind == "ensemble"
        else _write_uncalibrated_instantaneous
    )
    writer(_uncal_dir(base, cam, kind), rng)
    return _calibrate(base, cam, kind)


def _merged_run(base: Path, kind: str) -> Path:
    for cam in CAMERA_AXES:
        _calibrated_run(base, cam, kind)
    res = VectorMerger(
        base,
        list(CAMERA_AXES),
        type_name=kind,
        num_frame_pairs=N_FRAMES,
        vector_format=VECTOR_FORMAT,
    ).run()
    assert res["success"], res
    return _merged_dir(base, kind)


# Each run by name, as its type of result and whether it is the merged tree.
RUNS: Dict[str, Tuple[str, bool]] = {
    "calibrated_instantaneous": ("instantaneous", False),
    "calibrated_ensemble": ("ensemble", False),
    "merged_instantaneous": ("instantaneous", True),
    "merged_ensemble": ("ensemble", True),
}


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """The working folder every transform reads its config.yaml from."""
    make_test_config(
        tmp_path,
        {
            "paths": {
                "base_paths": [str(tmp_path)],
                "camera_count": len(CAMERA_AXES),
                "camera_numbers": list(CAMERA_AXES),
            },
            "images": {"num_images": N_FRAMES, "vector_format": [VECTOR_FORMAT]},
        },
    )
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _build(base: Path, run: str) -> Path:
    kind, merged = RUNS[run]
    return _merged_run(base, kind) if merged else _calibrated_run(base, 1, kind)


# --------------------------------------------------------------------------
# The two ways a user applies a transform
# --------------------------------------------------------------------------


def _apply_in_viewer(base: Path, run: str, name: str) -> None:
    """The viewer's flow: the transform on frame 1, then applied to every frame."""
    kind, merged = RUNS[run]
    res = VectorTransformProcessor(
        base_path=base,
        transformations=[name],
        camera=1,
        type_name=kind,
        use_merged=merged,
    ).transform_single_frame(frame=1, camera=1, transformation=name)
    assert res["success"], res
    res = VectorTransformProcessor(
        base_path=base,
        transformations=[],
        camera=1,
        type_name=kind,
        use_merged=merged,
    ).transform_all_frames(
        source_frame=1, source_camera=1, cameras=None if merged else [1]
    )
    assert res["success"], res


def _cli_transform(*options: str) -> int:
    """Run ``pivtools-cli transform`` with ``options``; its exit code."""
    with mock.patch.object(sys, "argv", ["pivtools-cli", "transform", *options]):
        with pytest.raises(SystemExit) as info:
            cli.main()
    return info.value.code


def _apply_from_cli(base: Path, run: str, name: str) -> None:
    """The CLI's flow: ``pivtools-cli transform`` with the operation over the whole
    run, camera 1's tree or the Merged tree."""
    kind, merged = RUNS[run]
    target = ["--source-endpoint", "merged"] if merged else ["--camera", "1"]
    assert _cli_transform("--operations", name, "--type-name", kind, *target) == 0


FLOWS: Dict[str, Callable[[Path, str, str], None]] = {
    "viewer": _apply_in_viewer,
    "cli": _apply_from_cli,
}
RUN_FLOWS = [(run, flow) for run in RUNS for flow in FLOWS]
RUN_FLOW_IDS = [f"{run}-{flow}" for run, flow in RUN_FLOWS]
VIEWER_RUN_FLOWS = [(run, flow) for run, flow in RUN_FLOWS if flow == "viewer"]
VIEWER_RUN_FLOW_IDS = [f"{run}-{flow}" for run, flow in VIEWER_RUN_FLOWS]


# --------------------------------------------------------------------------
# Reading a run back, field by field
# --------------------------------------------------------------------------


def _contents(path: Path) -> Dict[str, np.ndarray]:
    """Every array a .mat file holds, keyed ``variable[index].field``. A transform's
    bookkeeping is left out: the record of its rules, and an empty record of the
    transformations applied (what a transform and its undoing leave)."""
    out: Dict[str, np.ndarray] = {}
    for var, value in scipy.io.loadmat(str(path)).items():
        value = np.asarray(value)
        if var.startswith("__") or var == TRANSFORM_RULES_KEY:
            continue
        if var == APPLIED_KEY and value.size == 0:
            continue
        if value.dtype.names is None:
            out[var] = value
            continue
        for i, element in enumerate(value.flat):
            for field in value.dtype.names:
                out[f"{var}[{i}].{field}"] = np.asarray(element[field])
    return out


def _run_contents(data_dir: Path) -> Dict[str, Dict[str, np.ndarray]]:
    return {p.name: _contents(p) for p in sorted(data_dir.glob("*.mat"))}


def _assert_same_run(got, want) -> None:
    assert got.keys() == want.keys()
    for name, fields in want.items():
        assert got[name].keys() == fields.keys(), name
        for key, arr in fields.items():
            assert got[name][key].dtype == arr.dtype, (name, key)
            np.testing.assert_array_equal(got[name][key], arr, err_msg=f"{name} {key}")


@pytest.mark.parametrize("trip", ROUND_TRIPS.values(), ids=ROUND_TRIPS.keys())
@pytest.mark.parametrize(("run", "flow"), VIEWER_RUN_FLOWS, ids=VIEWER_RUN_FLOW_IDS)
def test_undoing_a_transform_gives_back_the_files(workspace, run, flow, trip):
    data_dir = _build(workspace, run)
    before = _run_contents(data_dir)

    for name in trip:
        FLOWS[flow](workspace, run, name)

    _assert_same_run(_run_contents(data_dir), before)


@pytest.mark.parametrize(("run", "flow"), RUN_FLOWS, ids=RUN_FLOW_IDS)
def test_a_half_turn_writes_what_the_two_flips_write(tmp_path, monkeypatch, run, flow):
    written = {}
    for label, steps in (
        ("half_turn", ["rotate_180"]),
        ("two_flips", ["flip_ud", "flip_lr"]),
    ):
        base = tmp_path / label
        base.mkdir()
        workspace = _workspace_in(base, monkeypatch)
        data_dir = _build(workspace, run)
        if flow == "cli":
            # One list for the data the run was made with.
            FLOWS[flow](workspace, run, ",".join(steps))
        else:
            for name in steps:
                FLOWS[flow](workspace, run, name)
        written[label] = _run_contents(data_dir)

    _assert_same_run(written["two_flips"], written["half_turn"])


def _workspace_in(base: Path, monkeypatch) -> Path:
    make_test_config(
        base,
        {
            "paths": {
                "base_paths": [str(base)],
                "camera_count": len(CAMERA_AXES),
                "camera_numbers": list(CAMERA_AXES),
            },
            "images": {"num_images": N_FRAMES, "vector_format": [VECTOR_FORMAT]},
        },
    )
    monkeypatch.chdir(base)
    return base


# --------------------------------------------------------------------------
# The Merged tree from the CLI: one tree, one list
# --------------------------------------------------------------------------


def _configure_lists(lists: Dict[int, List[str]]) -> None:
    """Store each camera's transform list in config.yaml, as the viewer does."""
    config = get_config()
    for cam, ops in lists.items():
        config.set_camera_transforms(cam, ops)
    config.save()


def test_the_merged_tree_takes_the_list_one_camera_holds(tmp_path, monkeypatch):
    """The viewer stores the Merged tree's list under the camera on screen; the CLI
    transforms the tree with it as it does with the same list on the command line."""
    written = {}
    for label in ("configured", "operations"):
        base = tmp_path / label
        base.mkdir()
        workspace = _workspace_in(base, monkeypatch)
        data_dir = _build(workspace, "merged_instantaneous")
        if label == "configured":
            _configure_lists({1: ["rotate_90_cw"]})
            code = _cli_transform("--source-endpoint", "merged")
        else:
            code = _cli_transform("--source-endpoint", "merged", "-o", "rotate_90_cw")
        assert code == 0
        written[label] = _run_contents(data_dir)

    _assert_same_run(written["configured"], written["operations"])


def test_the_merged_tree_refuses_different_lists(workspace, capsys):
    data_dir = _build(workspace, "merged_instantaneous")
    before = _run_contents(data_dir)
    _configure_lists({1: ["flip_ud"], 2: ["rotate_180"]})

    assert _cli_transform("--source-endpoint", "merged") == 1

    out = capsys.readouterr().out
    assert "camera 1: flip_ud; camera 2: rotate_180" in out
    _assert_same_run(_run_contents(data_dir), before)


def test_a_camera_selection_on_the_merged_tree_is_refused(workspace, capsys):
    data_dir = _build(workspace, "merged_instantaneous")
    before = _run_contents(data_dir)

    code = _cli_transform("--source-endpoint", "merged", "-o", "flip_ud", "-c", "1")

    assert code == 1
    assert "--camera does not apply to the Merged tree" in capsys.readouterr().out
    _assert_same_run(_run_contents(data_dir), before)


# --------------------------------------------------------------------------
# A known flow, seen from the turned or mirrored frame
# --------------------------------------------------------------------------


def _velocity(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return U0 - OMEGA * y + C_SHEAR * x * y, OMEGA * x


def _vorticity(x: np.ndarray) -> np.ndarray:
    """dv/dx - du/dy of :func:`_velocity`."""
    return 2.0 * OMEGA - C_SHEAR * x


def _stresses(x, y) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        STRESS_UU[0] + STRESS_UU[1] * x,
        STRESS_VV[0] + STRESS_VV[1] * y,
        STRESS_UV[0] + STRESS_UV[1] * x * y,
    )


def _coords(data_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    c = load_mat_for_transform(data_dir / "coordinates.mat")["coordinates"]
    return np.asarray(c.x, dtype=float), np.asarray(c.y, dtype=float)


def _vector_files(data_dir: Path) -> List[Path]:
    return sorted(p for p in data_dir.glob("*.mat") if p.name != "coordinates.mat")


def _result_key(mat: dict) -> str:
    return "ensemble_result" if "ensemble_result" in mat else "piv_result"


def _write_known_flow(data_dir: Path) -> None:
    """Put the known flow on the run's own grid, keeping every other field."""
    x, y = _coords(data_dir)
    ux, uy = _velocity(x, y)
    uu, vv, uv = _stresses(x, y)
    for path in _vector_files(data_dir):
        mat = load_mat_for_transform(path)
        result = mat[_result_key(mat)]
        result.ux = ux.astype(np.float32)
        result.uy = uy.astype(np.float32)
        if hasattr(result, "UV_stress"):
            result.UU_stress = uu.astype(np.float32)
            result.VV_stress = vv.astype(np.float32)
            result.UV_stress = uv.astype(np.float32)
        save_mat_from_transform(path, mat_dict_to_saveable(mat, path))


def _flow_in_new_frame(name: str, x_new: np.ndarray, y_new: np.ndarray):
    """The known flow seen in the frame ``name`` maps to: the velocity and stresses
    that were at ``M^T p'`` carried by ``M`` (the map is orthogonal)."""
    m = np.asarray(PLANE_MAPS[name], dtype=float)
    x_old = m[0, 0] * x_new + m[1, 0] * y_new
    y_old = m[0, 1] * x_new + m[1, 1] * y_new
    u, v = _velocity(x_old, y_old)
    vel = np.einsum("ij,j...->i...", m, np.stack([u, v]))
    uu, vv, uv = _stresses(x_old, y_old)
    t = np.array([[uu, uv], [uv, vv]])
    t_new = np.einsum("ik,kl...,jl->ij...", m, t, m)
    return vel[0], vel[1], t_new[0, 0], t_new[1, 1], t_new[0, 1]


@pytest.mark.parametrize("name", PLANE_MAPS)
@pytest.mark.parametrize(("run", "flow"), RUN_FLOWS, ids=RUN_FLOW_IDS)
def test_the_known_flow_reads_as_the_same_flow_in_the_new_frame(
    workspace, run, flow, name
):
    data_dir = _build(workspace, run)
    _write_known_flow(data_dir)
    x0, y0 = _coords(data_dir)

    FLOWS[flow](workspace, run, name)

    x, y = _coords(data_dir)
    m = np.asarray(PLANE_MAPS[name], dtype=float)
    layout = GRID_TRANSFORMS[name]
    np.testing.assert_allclose(x, layout.apply(m[0, 0] * x0 + m[0, 1] * y0))
    np.testing.assert_allclose(y, layout.apply(m[1, 0] * x0 + m[1, 1] * y0))
    ux, uy, uu, vv, uv = _flow_in_new_frame(name, x, y)
    for path in _vector_files(data_dir):
        mat = load_mat_for_transform(path)
        result = mat[_result_key(mat)]
        got = {"ux": result.ux, "uy": result.uy}
        want = {"ux": ux, "uy": uy}
        if hasattr(result, "UV_stress"):
            got.update(UU=result.UU_stress, VV=result.VV_stress, UV=result.UV_stress)
            want.update(UU=uu, VV=vv, UV=uv)
        for key, value in want.items():
            np.testing.assert_allclose(
                np.asarray(got[key], dtype=float),
                value,
                rtol=FLOAT32_RTOL,
                atol=FLOAT32_ATOL,
                err_msg=f"{path.name} {key} after {name}",
            )


# --------------------------------------------------------------------------
# The vorticity the statistics compute from a transformed run
# --------------------------------------------------------------------------


def _mean_vorticity(base: Path, data_dir: Path) -> np.ndarray:
    proc = VectorStatisticsProcessor(
        data_dir=data_dir,
        base_dir=base,
        num_frame_pairs=N_FRAMES,
        vector_format=VECTOR_FORMAT,
        type_name="instantaneous",
        camera=1,
    )
    result = proc.process(
        requested_statistics=["mean_velocity", "mean_vorticity"], save_figures=False
    )
    assert result["success"], result.get("error")
    stats = scipy.io.loadmat(str(proc.mean_stats_dir / "mean_stats.mat"))
    return np.asarray(stats["piv_result"].reshape(-1)[0]["vorticity"], dtype=float)


# A rotation keeps the sense of a spin; a mirror reverses it.
VORTICITY_SIGN = {name: round(np.linalg.det(m)) for name, m in PLANE_MAPS.items()}


@pytest.mark.parametrize("name", PLANE_MAPS)
@pytest.mark.parametrize("flow", FLOWS)
def test_the_vorticity_moves_with_the_flow_and_flips_sign_in_a_mirror(
    workspace, flow, name
):
    run = "calibrated_instantaneous"
    data_dir = _build(workspace, run)
    _write_known_flow(data_dir)
    x, _ = _coords(data_dir)
    before = _mean_vorticity(workspace, data_dir)
    # The verifier: the statistics read the known flow's vorticity before any transform.
    np.testing.assert_allclose(before, _vorticity(x), rtol=1e-4, atol=1e-6)

    FLOWS[flow](workspace, run, name)

    after = _mean_vorticity(workspace, data_dir)
    np.testing.assert_allclose(
        after,
        VORTICITY_SIGN[name] * GRID_TRANSFORMS[name].apply(before),
        rtol=1e-4,
        atol=1e-6,
    )


# --------------------------------------------------------------------------
# A transform the viewer left on a frame, then the CLI with the same list
# --------------------------------------------------------------------------


@pytest.mark.parametrize("run", ["calibrated_instantaneous", "calibrated_ensemble"])
def test_the_cli_applies_the_list_once_over_a_frame_the_viewer_transformed(
    tmp_path, monkeypatch, run
):
    """A click in the viewer transforms frame 1 and saves its list to config.yaml; the
    CLI then applies that list to the original data, frame 1 included, exactly as on a
    run the viewer never touched, and leaves no backup behind."""
    kind, _ = RUNS[run]
    written = {}
    for label in ("viewer_then_cli", "cli_alone"):
        base = tmp_path / label
        base.mkdir()
        workspace = _workspace_in(base, monkeypatch)
        data_dir = _build(workspace, run)
        if label == "viewer_then_cli":
            res = VectorTransformProcessor(
                base_path=workspace,
                transformations=["rotate_90_cw"],
                camera=1,
                type_name=kind,
            ).transform_single_frame(frame=1, camera=1, transformation="rotate_90_cw")
            assert res["success"], res
            code = _cli_transform("--camera", "1", "--type-name", kind)
        else:
            code = _cli_transform(
                "-o", "rotate_90_cw", "--camera", "1", "--type-name", kind
            )
        assert code == 0
        written[label] = _run_contents(data_dir)

    _assert_same_run(written["viewer_then_cli"], written["cli_alone"])


# --------------------------------------------------------------------------
# A pass with no valid vector is laid out with its coordinates
# --------------------------------------------------------------------------

# A coarse pass then the final one, both not square, so a re-layout that skips a pass
# leaves its arrays the shape of the old grid.
TWO_PASSES = ((2, 3), GRID)


def _write_two_pass_instantaneous(
    out: Path, rng: np.random.Generator, all_nan: Tuple[int, int]
) -> None:
    """Two-pass frames as the PIV saver writes them; in ``all_nan`` (frame, 0-based
    pass) every vector failed, so its ux and uy are all NaN and its b_mask holds."""
    for frame in range(1, N_FRAMES + 1):
        result = PIVResult()
        for pass_idx, shape in enumerate(TWO_PASSES):
            ux = _f32(rng, 3.0, 1.0, shape)
            uy = _f32(rng, -1.0, 1.0, shape)
            if (frame, pass_idx) == all_nan:
                ux[:] = np.nan
                uy[:] = np.nan
            result.add_pass(
                PIVPassResult(
                    ux_mat=ux,
                    uy_mat=uy,
                    b_mask=rng.random(shape) < 0.5,
                    window_size=(32, 32),
                )
            )
        save_piv_result_distributed(
            result, out, frame, vector_fmt=VECTOR_FORMAT, save_mode="minimal"
        )
    write_coordinates(out, TWO_PASSES)


def _passes(path: Path, var: str) -> List:
    value = load_mat_for_transform(path)[var]
    if isinstance(value, np.ndarray) and value.dtype == object:
        return list(value.flat)
    return [value]


# Each pass's all-NaN case: frame 1 is the one the viewer applies the transform on.
ALL_NAN_PASSES = [(frame, p) for frame in (1, 2) for p in range(len(TWO_PASSES))]


@pytest.mark.parametrize("name", ["rotate_90_cw", "flip_ud"])
@pytest.mark.parametrize(
    "all_nan", ALL_NAN_PASSES, ids=lambda fp: f"frame{fp[0]}-pass{fp[1]}"
)
@pytest.mark.parametrize("flow", FLOWS)
def test_an_all_nan_pass_is_laid_out_with_its_coordinates(
    workspace, flow, all_nan, name
):
    kind = "instantaneous"
    _write_two_pass_instantaneous(
        _uncal_dir(workspace, 1, kind), np.random.default_rng(SEED), all_nan
    )
    data_dir = _calibrate(workspace, 1, kind)
    files = _vector_files(data_dir)
    masks = {
        p.name: [np.asarray(r.b_mask) for r in _passes(p, "piv_result")] for p in files
    }
    # The verifier: the run holds the all-NaN pass the case is about.
    nan_file = data_dir / (VECTOR_FORMAT % all_nan[0])
    assert np.all(np.isnan(_passes(nan_file, "piv_result")[all_nan[1]].ux))

    FLOWS[flow](workspace, "calibrated_instantaneous", name)

    coords = _passes(data_dir / "coordinates.mat", "coordinates")
    layout = GRID_TRANSFORMS[name]
    for path in files:
        for i, result in enumerate(_passes(path, "piv_result")):
            where = f"{path.name} pass {i}"
            assert np.shape(result.ux) == np.shape(coords[i].x), where
            np.testing.assert_array_equal(
                np.asarray(result.b_mask),
                layout.apply(masks[path.name][i]),
                err_msg=where,
            )
