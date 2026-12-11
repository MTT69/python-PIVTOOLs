"""A PIV run writes coordinates.mat before it correlates anything.

The window grid depends only on the config and the camera's image shape, so it is
known before the first pair. Written first, every folder a reader can open holds the
grid its vectors sit on, including the folder of a run still writing (the Run PIV live
preview) and of one that stopped part way. The early file does not make an unfinished
run look finished, nor stop a resume or a re-run: those follow the run manifest.

Usage:
    pytest unit-tests/test_coordinates_written_first.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.io
import tifffile
from fixtures.configs import make_test_config

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pivtools_core.config import Config

FRAME_SHAPE = (64, 64)
NUM_PAIRS = 4
SHIFT_PX = 2
COORDINATES = "coordinates.mat"


def _particle_frame(rng: np.random.Generator) -> np.ndarray:
    """A sparse random particle-like frame, uint16, never constant."""
    frame = np.zeros(FRAME_SHAPE, np.uint16)
    ys = rng.integers(0, FRAME_SHAPE[0], 120)
    xs = rng.integers(0, FRAME_SHAPE[1], 120)
    frame[ys, xs] = rng.integers(1000, 4000, 120).astype(np.uint16)
    return frame


def _make_config(tmp_path: Path) -> Config:
    """One camera, A/B TIFF pairs shifted SHIFT_PX in x; one instantaneous pass at
    32 px with 50% overlap, two ensemble passes."""
    source = tmp_path / "source"
    source.mkdir()
    rng = np.random.default_rng(3)
    for idx in range(1, NUM_PAIRS + 1):
        a = _particle_frame(rng)
        tifffile.imwrite(source / f"B{idx:05d}_A.tif", a)
        tifffile.imwrite(source / f"B{idx:05d}_B.tif", np.roll(a, SHIFT_PX, axis=1))
    base = tmp_path / "output"
    base.mkdir()
    overrides = {
        "calibration": {"active": "scale_factor"},
        "paths": {
            "source_paths": [str(source)],
            "base_paths": [str(base)],
            "camera_count": 1,
            "camera_numbers": [1],
        },
        "images": {
            "num_images": NUM_PAIRS,
            "image_format": ["B%05d_A.tif", "B%05d_B.tif"],
            "image_type": "standard",
            "start_index": 1,
            "frame_stride": 0,
            "pair_stride": 1,
            "pairing_preset": "ab_format",
            "vector_format": ["B%05d.mat"],
        },
        "processing": {
            "backend": "cpu",
            "omp_threads": 1,
            "dask_workers_per_node": 1,
            "dask_memory_limit": "2GB",
            "dask_max_in_flight_per_worker": 1,
        },
        "batches": {"size": 1},
        "instantaneous_piv": {
            "window_size": [[32, 32]],
            "overlap": [50],
            "runs": [1],
            "peak_finder": "gauss3",
        },
        "ensemble_piv": {
            "window_size": [[32, 32], [32, 32]],
            "overlap": [50, 50],
            "type": ["std", "std"],
            "runs": [2],
            "fit_method": "kspace",
        },
        "outlier_detection": {"enabled": False},
        "ensemble_outlier_detection": {"methods": []},
        "filters": [],
        "masking": {"enabled": False},
    }
    return Config(path=str(make_test_config(tmp_path, overrides)))


@pytest.fixture
def threads_client():
    """An in-process Dask client (threads), so monkeypatched functions apply."""
    from dask.distributed import Client

    from pivtools_cli.piv_cluster.cluster import LOOPBACK_ANY_PORT

    client = Client(
        processes=False,
        n_workers=1,
        threads_per_worker=1,
        dashboard_address=LOOPBACK_ANY_PORT,
        worker_dashboard_address=LOOPBACK_ANY_PORT,
    )
    try:
        yield client
    finally:
        client.close()


def _folder_state(folder: Path) -> dict:
    """What a reader opening ``folder`` now would find."""
    names = sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []
    return {
        "coordinates": COORDINATES in names,
        "vector_files": [n for n in names if n.startswith("B") and n.endswith(".mat")],
        "ensemble_result": "ensemble_result.mat" in names,
    }


def _coordinate_grids(path: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    coords = np.atleast_1d(
        scipy.io.loadmat(str(path), struct_as_record=False, squeeze_me=True)[
            "coordinates"
        ]
    )
    return [(np.asarray(c.x), np.asarray(c.y)) for c in coords]


# ------------------------------------------------------------- instantaneous


def test_instantaneous_writes_coordinates_before_the_first_pair_is_correlated(
    tmp_path, monkeypatch, threads_client
):
    from pivtools_core import instantaneous

    cfg = _make_config(tmp_path)
    out = tmp_path / "inst_out"
    log = tmp_path / "seen.jsonl"
    real = instantaneous.correlate_and_save_batch

    def watching(*args, **kwargs):
        # Dask pickles the task function by value, so what it saw goes to disk.
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(_folder_state(out)) + "\n")
        return real(*args, **kwargs)

    monkeypatch.setattr(instantaneous, "correlate_and_save_batch", watching)

    instantaneous.run_instantaneous_piv(
        config=cfg,
        client=threads_client,
        camera_num=1,
        source_path=Path(cfg.source_paths[0]),
        output_path=out,
        base_path=Path(cfg.base_paths[0]),
    )

    seen = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(seen) == NUM_PAIRS
    assert seen[0] == {
        "coordinates": True,
        "vector_files": [],
        "ensemble_result": False,
    }
    assert all(state["coordinates"] for state in seen)


# ------------------------------------------------------------- ensemble


def _import_ensemble_entry(tmp_path: Path, monkeypatch):
    """Import ``pivtools_core.ensemble`` with ``tmp_path`` as the working folder."""
    monkeypatch.chdir(tmp_path)
    from pivtools_core import ensemble

    return ensemble


def test_ensemble_writes_coordinates_before_the_first_pass(
    tmp_path, monkeypatch, threads_client
):
    """The pass loop runs on the client, so what each pass sees is recorded there."""
    cfg = _make_config(tmp_path)
    ensemble = _import_ensemble_entry(tmp_path, monkeypatch)
    out = tmp_path / "ens_out"
    seen = []
    real = ensemble.process_pass_worker_accumulate

    def watching(*args, **kwargs):
        seen.append(_folder_state(out))
        return real(*args, **kwargs)

    monkeypatch.setattr(ensemble, "process_pass_worker_accumulate", watching)

    ensemble.run_ensemble_piv(
        config=cfg,
        client=threads_client,
        camera_num=1,
        source_path=cfg.source_paths[0],
        output_path=out,
        base_path=cfg.base_paths[0],
    )

    assert [s["coordinates"] for s in seen] == [True, True]
    assert seen[0]["ensemble_result"] is False


# ------------------------------------------------------------- the grid written first


def _grid_after_the_run(cfg: Config, folder: Path, ensemble: bool) -> list:
    """The grids a correlator built after the run gives, written to ``folder``."""
    from pivtools_cli.piv.piv_backend.factory import make_correlator_backend
    from pivtools_cli.piv.save_results import (
        save_coordinates_from_config_distributed,
        save_ensemble_coordinates_from_config_distributed,
    )

    cache = make_correlator_backend(cfg, camera=1, ensemble=ensemble).get_cache_data()
    writer = (
        save_ensemble_coordinates_from_config_distributed
        if ensemble
        else save_coordinates_from_config_distributed
    )
    runs = cfg.ensemble_runs_0based if ensemble else cfg.instantaneous_runs_0based
    folder.mkdir()
    return _coordinate_grids(Path(writer(cfg, folder, cache, runs)))


def test_the_grid_written_first_is_the_grid_the_vectors_sit_on(
    tmp_path, monkeypatch, threads_client
):
    """The vectors of every saved pass have the grid's shape, and a correlator built
    after the run gives the same grid: nothing in the run moved it."""
    from pivtools_core import instantaneous

    cfg = _make_config(tmp_path)
    inst_out = tmp_path / "inst_out"
    instantaneous.run_instantaneous_piv(
        config=cfg,
        client=threads_client,
        camera_num=1,
        source_path=Path(cfg.source_paths[0]),
        output_path=inst_out,
        base_path=Path(cfg.base_paths[0]),
    )
    ensemble = _import_ensemble_entry(tmp_path, monkeypatch)
    ens_out = tmp_path / "ens_out"
    ensemble.run_ensemble_piv(
        config=cfg,
        client=threads_client,
        camera_num=1,
        source_path=cfg.source_paths[0],
        output_path=ens_out,
        base_path=cfg.base_paths[0],
    )

    for out, result, struct, is_ensemble in [
        (inst_out, "B00001.mat", "piv_result", False),
        (ens_out, "ensemble_result.mat", "ensemble_result", True),
    ]:
        written = _coordinate_grids(out / COORDINATES)
        after = _grid_after_the_run(cfg, tmp_path / f"after_{out.name}", is_ensemble)
        assert len(written) == len(after)
        for (wx, wy), (ax, ay) in zip(written, after, strict=True):
            np.testing.assert_array_equal(wx, ax)
            np.testing.assert_array_equal(wy, ay)
        passes = np.atleast_1d(
            scipy.io.loadmat(
                str(out / result), struct_as_record=False, squeeze_me=True
            )[struct]
        )
        saved = [
            (np.asarray(p.ux).shape, grid[0].shape)
            for p, grid in zip(passes, written, strict=True)
            if np.asarray(p.ux).size
        ]
        assert saved, f"{result} saved no pass"
        assert all(ux_shape == grid_shape for ux_shape, grid_shape in saved)


@pytest.mark.parametrize(
    "is_ensemble", [False, True], ids=["instantaneous", "ensemble"]
)
def test_a_coordinates_write_that_dies_midway_leaves_the_previous_file_whole(
    tmp_path, monkeypatch, is_ensemble
):
    """A resume rewrites coordinates.mat while a viewer may be reading the folder."""
    import pivtools_cli.piv.save_results as save_results
    from pivtools_cli.piv.piv_backend.factory import make_correlator_backend

    cfg = _make_config(tmp_path)
    cache = make_correlator_backend(
        cfg, camera=1, ensemble=is_ensemble
    ).get_cache_data()
    out = tmp_path / "out"
    out.mkdir()
    (out / COORDINATES).write_bytes(b"the grid a reader is using")

    def dies_midway(path, *args, **kwargs):
        Path(path).write_bytes(b"half a file")
        raise OSError("disk full")

    monkeypatch.setattr(save_results.scipy.io, "savemat", dies_midway)
    writer = (
        save_results.save_ensemble_coordinates_from_config_distributed
        if is_ensemble
        else save_results.save_coordinates_from_config_distributed
    )
    with pytest.raises(OSError, match="disk full"):
        writer(cfg, out, cache)

    assert (out / COORDINATES).read_bytes() == b"the grid a reader is using"
    assert [p.name for p in out.iterdir()] == [COORDINATES]


@pytest.mark.parametrize("mode", ["instantaneous", "ensemble"])
def test_the_path_check_measures_the_coordinates_temp_file(tmp_path, mode):
    """The Windows path-length check measures every name a run writes, the atomic
    write's temp file included."""
    from pivtools_core.atomic_write import atomic_temp_name_pattern
    from pivtools_core.run_manifest import _planned_output_names

    planned = _planned_output_names(_make_config(tmp_path), mode)

    assert COORDINATES in planned
    assert atomic_temp_name_pattern(COORDINATES) in planned


# ------------------------------------------------------------- the manifest decides


def _run(units, decisions, cfg, mode, process_unit, resume_from_pass=0) -> None:
    from pivtools_core.run_manifest import code_identity, run_units

    run_units(
        units,
        decisions,
        mode=mode,
        n_pairs=cfg.num_frame_pairs,
        run_id="test-run",
        resume_from_pass=resume_from_pass,
        code=code_identity(),
        save_snapshot=lambda unit: Path("config_snapshot.yaml"),
        process_unit=process_unit,
        stop_requested=lambda: False,
    )


def _preflight(units, mode, *, overwrite=False, resume_from_pass=0, num_passes=None):
    from pivtools_core.run_manifest import code_identity, preflight

    return preflight(
        units,
        mode=mode,
        resume_from_pass=resume_from_pass,
        overwrite=overwrite,
        num_passes=num_passes,
        code=code_identity(),
    )


def test_an_instantaneous_run_that_failed_after_its_coordinates_is_still_unfinished(
    tmp_path, monkeypatch, threads_client
):
    """Its folder holds coordinates.mat and no vectors; the manifest says failed, so
    the folder is not read, a plain re-run is refused, and an overwrite re-runs it."""
    from pivtools_core import instantaneous
    from pivtools_core.run_manifest import (
        RunFailed,
        RunRefused,
        UnfinishedRunError,
        plan_run_units,
        read_manifest,
        require_finished_run,
    )

    cfg = _make_config(tmp_path)
    units = plan_run_units(cfg, "instantaneous")
    (unit,) = units
    real = instantaneous.correlate_and_save_batch

    def process_unit(u):
        instantaneous.run_instantaneous_piv(
            config=cfg,
            client=threads_client,
            camera_num=u.camera,
            source_path=u.source_path,
            output_path=u.output_path,
            base_path=u.base_path,
        )
        instantaneous._require_all_vector_files(u.output_path, cfg)

    def correlation_fails(*args, **kwargs):
        raise RuntimeError("correlation failed")

    monkeypatch.setattr(instantaneous, "correlate_and_save_batch", correlation_fails)
    with pytest.raises(RunFailed, match="correlation failed"):
        _run(
            units,
            _preflight(units, "instantaneous"),
            cfg,
            "instantaneous",
            process_unit,
        )

    assert _folder_state(unit.output_path) == {
        "coordinates": True,
        "vector_files": [],
        "ensemble_result": False,
    }
    assert read_manifest(unit.output_path / "run_manifest.json")["status"] == "failed"
    with pytest.raises(UnfinishedRunError, match="'failed'"):
        require_finished_run(unit.output_path)
    with pytest.raises(RunRefused, match="holds an unfinished run"):
        _preflight(units, "instantaneous")

    monkeypatch.setattr(instantaneous, "correlate_and_save_batch", real)
    decisions = _preflight(units, "instantaneous", overwrite=True)
    _run(units, decisions, cfg, "instantaneous", process_unit)

    assert read_manifest(unit.output_path / "run_manifest.json")["status"] == "complete"
    require_finished_run(unit.output_path)
    assert len(_folder_state(unit.output_path)["vector_files"]) == NUM_PAIRS


def test_an_ensemble_run_that_failed_in_pass_2_resumes_with_its_coordinates(
    tmp_path, monkeypatch, threads_client
):
    """The early coordinates.mat sits beside pass 1's result; the resume from pass 2
    is allowed, rewrites the same grid and completes."""
    from functools import partial

    from pivtools_core.run_manifest import (
        RunFailed,
        plan_run_units,
        read_manifest,
        record_pass_saved,
        require_finished_run,
    )

    cfg = _make_config(tmp_path)
    # A resume loads the passes before it from the saved result, so pass 1 is saved.
    cfg.data["ensemble_piv"]["runs"] = [1, 2]
    ensemble = _import_ensemble_entry(tmp_path, monkeypatch)
    units = plan_run_units(cfg, "ensemble")
    (unit,) = units
    real = ensemble.process_pass_worker_accumulate

    def process_unit(u):
        ensemble.run_ensemble_piv(
            config=cfg,
            client=threads_client,
            camera_num=u.camera,
            source_path=u.source_path,
            output_path=u.output_path,
            base_path=u.base_path,
            on_pass_saved=partial(record_pass_saved, u.output_path),
        )
        ensemble._require_complete_ensemble(u.output_path, cfg)

    def pass_2_fails(*args, **kwargs):
        if kwargs["pass_idx"] == 1:
            raise RuntimeError("pass 2 failed")
        return real(*args, **kwargs)

    monkeypatch.setattr(ensemble, "process_pass_worker_accumulate", pass_2_fails)
    with pytest.raises(RunFailed, match="pass 2 failed"):
        _run(
            units,
            _preflight(units, "ensemble", num_passes=2),
            cfg,
            "ensemble",
            process_unit,
        )

    manifest = read_manifest(unit.output_path / "run_manifest.json")
    assert (manifest["status"], manifest["passes_completed"]) == ("failed", 1)
    first_grid = _coordinate_grids(unit.output_path / COORDINATES)

    monkeypatch.setattr(ensemble, "process_pass_worker_accumulate", real)
    cfg.data["ensemble_piv"]["resume_from_pass"] = 2
    decisions = _preflight(units, "ensemble", resume_from_pass=2, num_passes=2)
    assert decisions == {unit.output_path: "resume"}
    _run(units, decisions, cfg, "ensemble", process_unit, resume_from_pass=2)

    manifest = read_manifest(unit.output_path / "run_manifest.json")
    assert (manifest["status"], manifest["passes_completed"]) == ("complete", 2)
    require_finished_run(unit.output_path)
    for (fx, fy), (rx, ry) in zip(
        first_grid, _coordinate_grids(unit.output_path / COORDINATES), strict=True
    ):
        np.testing.assert_array_equal(fx, rx)
        np.testing.assert_array_equal(fy, ry)
