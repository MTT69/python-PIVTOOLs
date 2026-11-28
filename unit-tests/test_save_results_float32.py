"""Float32 on-disk contract for uncalibrated results, and ensemble resume.

Uncalibrated PIV results (instantaneous ``B%05d.mat`` and ``ensemble_result.mat``)
store every float field as float32 (MATLAB ``single``), so each value computed in
float32 reads back exactly. Float16 rounding would cost about 0.004 px at 9 px and
0.016 px at 40 px, and would save every x.5 window centre at or above 1024 px 0.5 px
off. Files holding float64 fields load unchanged.

Ensemble resume reloads the passes already done from the saved file. The saved
``UU_stress`` is gradient-corrected; the in-memory ``PIVEnsemblePassResult.UU_stress``
is the uncorrected stress that the writer corrects. The loader therefore reads the
``*_uncorrected`` stresses, so the correction is applied once, and refuses a file
that lacks them.

Ground truth throughout is the in-memory arrays handed to the writer.
"""

from pathlib import Path

import numpy as np
import pytest
import scipy.io

from pivtools_cli.piv.piv_result import (
    PIVEnsemblePassResult,
    PIVEnsembleResult,
    PIVPassResult,
    PIVResult,
)
from pivtools_cli.piv.save_results import (
    load_ensemble_result,
    save_ensemble_result_distributed,
    save_piv_result_distributed,
)
from pivtools_cli.processing.dask_pipeline import extract_predictor_field
from pivtools_core.vector_loading import read_mat_contents

# Window grid of the synthetic passes, and the image height the gradient correction
# needs. Centres start above 2048 px, where float16 spacing is 2 px.
GRID = (5, 6)
IMAGE_HEIGHT = 4800
CENTRE_START_PX = 2048.5
CENTRE_STEP_PX = 300.25

INSTANTANEOUS_FLOAT_FIELDS = {
    # on-disk name: in-memory attribute of PIVPassResult
    "ux": "ux_mat",
    "uy": "uy_mat",
    "win_ctrs_x": "win_ctrs_x",
    "win_ctrs_y": "win_ctrs_y",
    "peak_mag": "peak_mag",
    "peak_ratio": "peak_ratio",
    "predictor_field": "predictor_field",
}

ENSEMBLE_FLOAT_FIELDS = {
    # on-disk name: in-memory attribute of PIVEnsemblePassResult (no correction)
    "ux": "ux_mat",
    "uy": "uy_mat",
    "UU_stress": "UU_stress",
    "VV_stress": "VV_stress",
    "UV_stress": "UV_stress",
    "UU_stress_uncorrected": "UU_stress",
    "VV_stress_uncorrected": "VV_stress",
    "UV_stress_uncorrected": "UV_stress",
    "peakheight": "peakheight",
    "sig_AB_x": "sig_AB_x",
    "sig_AB_y": "sig_AB_y",
    "sig_AB_xy": "sig_AB_xy",
    "sig_A_x": "sig_A_x",
    "sig_A_y": "sig_A_y",
    "sig_A_xy": "sig_A_xy",
    "c_A": "c_A",
    "c_B": "c_B",
    "c_AB": "c_AB",
    "win_ctrs_x": "win_ctrs_x",
    "win_ctrs_y": "win_ctrs_y",
    "pred_x": "pred_x",
    "pred_y": "pred_y",
    "padded_pred_x": "padded_pred_x",
    "padded_pred_y": "padded_pred_y",
}


# --------------------------------------------------------------------------- fixtures


def _gaussian_f32(
    rng: np.random.Generator, mean: float, sigma: float, shape
) -> np.ndarray:
    """Gaussian float32 samples (mean, sigma); their values carry more mantissa
    bits than float16 holds."""
    return (mean + sigma * rng.standard_normal(shape)).astype(np.float32)


def _centres(n: int, offset: float) -> np.ndarray:
    """Window centres above 2048 px with .5 and .25 fractions float16 cannot hold."""
    return (CENTRE_START_PX + offset + CENTRE_STEP_PX * np.arange(n)).astype(np.float32)


def _instantaneous_result(n_passes: int = 3, seed: int = 0) -> PIVResult:
    rng = np.random.default_rng(seed)
    h, w = GRID
    result = PIVResult()
    for p in range(n_passes):
        ux = _gaussian_f32(rng, 40.3, 0.5, (h, w))
        uy = _gaussian_f32(rng, -9.3, 0.5, (h, w))
        ux[0, 0] = np.nan
        uy[1, 2] = np.nan
        peak_mag = rng.uniform(0.0, 1.0, (h, w, 1)).astype(np.float32)
        peak_mag[2, 3, 0] = np.nan
        predictor = _gaussian_f32(rng, 20.0, 15.0, (h, w, 2))
        predictor[3, 1, :] = np.nan
        nan_mask = np.zeros((h, w), dtype=bool)
        nan_mask[0, 0] = True
        result.add_pass(
            PIVPassResult(
                n_windows=np.array([h, w], dtype=np.int32),
                ux_mat=ux,
                uy_mat=uy,
                nan_mask=nan_mask,
                peak_mag=peak_mag,
                peak_ratio=rng.uniform(1.0, 1e5, (h, w)).astype(np.float32),
                peak_choice=np.ones((h, w), dtype=np.int64),
                predictor_field=predictor,
                b_mask=np.zeros((h, w), dtype=bool),
                window_size=(16, 16),
                win_ctrs_x=_centres(w, 0.25 * p),
                win_ctrs_y=_centres(h, 0.5 * p),
                nan_reason=nan_mask.astype(np.int8),
            )
        )
    return result


def _ensemble_pass(rng: np.random.Generator, p: int) -> PIVEnsemblePassResult:
    h, w = GRID
    ux = _gaussian_f32(rng, 40.3, 0.5, (h, w))
    ux[0, 0] = np.nan
    uu = _gaussian_f32(rng, 0.37, 0.05, (h, w))
    uu[0, 0] = np.nan
    pred_x = (
        ux + _gaussian_f32(rng, 0.0, 0.01, (h, w))
        if p
        else np.zeros((h, w), np.float32)
    )
    return PIVEnsemblePassResult(
        ux_mat=ux,
        uy_mat=_gaussian_f32(rng, -9.3, 0.5, (h, w)),
        UU_stress=uu,
        VV_stress=_gaussian_f32(rng, 0.2, 0.05, (h, w)),
        UV_stress=_gaussian_f32(rng, -0.05, 0.02, (h, w)),
        peakheight=rng.uniform(0.2, 1.0, (h, w)).astype(np.float32),
        nan_reason=np.zeros((h, w), dtype=np.int32),
        sig_AB_x=_gaussian_f32(rng, 2.0, 0.1, (h, w)),
        sig_AB_y=_gaussian_f32(rng, 2.1, 0.1, (h, w)),
        sig_AB_xy=_gaussian_f32(rng, 0.0, 0.05, (h, w)),
        # Non-zero sig_A: the particle term of the gradient correction is exercised.
        sig_A_x=_gaussian_f32(rng, 1.2, 0.05, (h, w)),
        sig_A_y=_gaussian_f32(rng, 1.3, 0.05, (h, w)),
        sig_A_xy=_gaussian_f32(rng, 0.0, 0.01, (h, w)),
        c_A=_gaussian_f32(rng, 0.01, 0.001, (h, w)),
        c_B=_gaussian_f32(rng, 0.01, 0.001, (h, w)),
        c_AB=_gaussian_f32(rng, 0.005, 0.001, (h, w)),
        b_mask=np.zeros((h, w), dtype=bool),
        pred_x=pred_x,
        pred_y=_gaussian_f32(rng, -9.3, 0.5, (h, w))
        if p
        else np.zeros((h, w), np.float32),
        padded_pred_x=_gaussian_f32(rng, 40.0, 0.5, (h + 2, w + 2)),
        padded_pred_y=_gaussian_f32(rng, -9.0, 0.5, (h + 2, w + 2)),
        window_size=(16, 16),
        win_ctrs_x=_centres(w, 0.25 * p),
        win_ctrs_y=_centres(h, 0.5 * p),
    )


def _ensemble_result(n_passes: int = 4, seed: int = 1) -> PIVEnsembleResult:
    rng = np.random.default_rng(seed)
    result = PIVEnsembleResult()
    for p in range(n_passes):
        result.add_pass(_ensemble_pass(rng, p))
    return result


def _load_struct(path: Path, key: str) -> np.ndarray:
    return scipy.io.loadmat(str(path), struct_as_record=False, squeeze_me=True)[key]


def _assert_every_float_field_float32(structs, path: Path) -> None:
    """No float field of any pass, data or empty placeholder, is stored as float64."""
    for i, s in enumerate(structs):
        for name in s._fieldnames:
            arr = np.asarray(getattr(s, name))
            if arr.dtype.kind == "f":
                assert arr.dtype == np.float32, (
                    f"{path.name} pass {i} field {name} is {arr.dtype}"
                )


def _save_ensemble(result, out_dir: Path, gradient_correction: bool) -> Path:
    return Path(
        save_ensemble_result_distributed(
            result,
            out_dir,
            gradient_correction=gradient_correction,
            image_height=IMAGE_HEIGHT,
        )
    )


# --------------------------------------------------------------------------- writer


def test_instantaneous_full_mode_round_trips_every_float_field_as_float32(
    tmp_path, make_figures, output_dir
):
    """Every float field of a full-mode B-file reads back bit-exact as float32,
    NaNs and window centres above 2048 px included. Pass 0 is not in runs_to_save,
    so its empty placeholders are checked for dtype too."""
    result = _instantaneous_result(n_passes=3)
    path = Path(
        save_piv_result_distributed(
            result, tmp_path, frame_number=1, runs_to_save=[1, 2], save_mode="full"
        )
    )
    structs = _load_struct(path, "piv_result")

    _assert_every_float_field_float32(structs, path)
    for p in (1, 2):
        for disk_name, attr in INSTANTANEOUS_FLOAT_FIELDS.items():
            on_disk = np.asarray(getattr(structs[p], disk_name))
            in_memory = np.squeeze(getattr(result.passes[p], attr))
            assert on_disk.dtype == np.float32, f"pass {p} {disk_name}"
            assert np.array_equal(on_disk, in_memory, equal_nan=True), (
                f"pass {p} {disk_name} differs from memory"
            )

    if make_figures:
        _figure_centre_error(
            result.passes[1].win_ctrs_x, structs[1].win_ctrs_x, output_dir
        )


def test_ensemble_four_passes_round_trip_every_float_field_as_float32(tmp_path):
    """Every float field of every pass of a 4-pass ensemble file reads back bit-exact
    as float32 (no gradient correction, so each saved stress is the in-memory one)."""
    result = _ensemble_result(n_passes=4)
    path = _save_ensemble(result, tmp_path, gradient_correction=False)
    structs = _load_struct(path, "ensemble_result")

    _assert_every_float_field_float32(structs, path)
    for p in range(4):
        for disk_name, attr in ENSEMBLE_FLOAT_FIELDS.items():
            on_disk = np.asarray(getattr(structs[p], disk_name))
            in_memory = getattr(result.passes[p], attr)
            assert on_disk.dtype == np.float32, f"pass {p} {disk_name}"
            assert np.array_equal(on_disk, in_memory, equal_nan=True), (
                f"pass {p} {disk_name} differs from memory"
            )


def test_ensemble_gradient_corrected_file_has_no_float64_field(tmp_path):
    """With the gradient correction on, the correction fields (computed at save time)
    are stored as float32 like the rest, and the uncorrected stresses are the
    in-memory ones bit for bit."""
    result = _ensemble_result(n_passes=4)
    path = _save_ensemble(result, tmp_path, gradient_correction=True)
    structs = _load_struct(path, "ensemble_result")

    _assert_every_float_field_float32(structs, path)
    for p in range(4):
        assert np.asarray(structs[p].UU_window_correction).size, f"pass {p}"
        for comp in ("UU", "VV", "UV"):
            assert np.array_equal(
                np.asarray(getattr(structs[p], f"{comp}_stress_uncorrected")),
                getattr(result.passes[p], f"{comp}_stress"),
                equal_nan=True,
            ), f"pass {p} {comp}_stress_uncorrected"


COORDS_IMAGE_SHAPE = (96, 128)


def _coords_config(tmp_path: Path):
    """A one-pair config with two instantaneous and two ensemble passes."""
    import cv2
    from fixtures.configs import make_test_config

    from pivtools_core.config import Config

    src = tmp_path / "source"
    src.mkdir()
    blank = np.zeros(COORDS_IMAGE_SHAPE, dtype=np.uint8)
    for side in ("A", "B"):
        if not cv2.imwrite(str(src / f"B00001_{side}.tif"), blank):
            raise OSError(f"cv2.imwrite failed for {src / f'B00001_{side}.tif'}")
    passes = {"window_size": [[32, 32], [16, 16]], "overlap": [50, 50], "runs": [2]}
    path = make_test_config(
        tmp_path,
        {
            "calibration": {"active": "scale_factor"},
            "paths": {
                "source_paths": [str(src)],
                "base_paths": [str(tmp_path / "output")],
                "camera_count": 1,
                "camera_numbers": [1],
            },
            "images": {
                "num_images": 1,
                "image_format": ["B%05d_A.tif", "B%05d_B.tif"],
                "image_type": "standard",
                "start_index": 1,
                "frame_stride": 0,
                "pair_stride": 1,
                "pairing_preset": "ab_format",
                "vector_format": ["B%05d.mat"],
            },
            "processing": {"backend": "cpu", "omp_threads": 1},
            "batches": {"size": 1},
            "instantaneous_piv": {**passes, "peak_finder": "gauss3"},
            "ensemble_piv": {**passes, "type": ["std", "std"], "fit_method": "kspace"},
            "outlier_detection": {"enabled": False},
            "filters": [],
            "masking": {"enabled": False},
        },
    )
    return Config(path=str(path))


@pytest.mark.parametrize("ensemble", [False, True], ids=["instantaneous", "ensemble"])
def test_coordinates_file_is_float32_whatever_the_centre_dtype(tmp_path, ensemble):
    """coordinates.mat stores x and y as float32 even when the correlator's window
    centres are float64, and the values are the 1-based centre grid. Pass 1 is not
    in runs, so its empty placeholders are checked too."""
    from pivtools_cli.piv.piv_backend.factory import make_correlator_backend
    from pivtools_cli.piv.save_results import (
        save_coordinates_from_config_distributed,
        save_ensemble_coordinates_from_config_distributed,
    )

    config = _coords_config(tmp_path)
    cache = dict(
        make_correlator_backend(config, camera=1, ensemble=ensemble).get_cache_data()
    )
    for key in ("win_ctrs_x", "win_ctrs_y"):
        cache[key] = [np.asarray(c, dtype=np.float64) for c in cache[key]]
    writer = (
        save_ensemble_coordinates_from_config_distributed
        if ensemble
        else save_coordinates_from_config_distributed
    )
    path = Path(
        writer(config, tmp_path / "coords", correlator_cache=cache, runs_to_save=[1])
    )
    coords = _load_struct(path, "coordinates")

    _assert_every_float_field_float32(coords, path)
    x_expected, y_expected = np.meshgrid(
        cache["win_ctrs_x"][1] + 1, cache["win_ctrs_y"][1] + 1, indexing="xy"
    )
    assert np.asarray(coords[0].x).size == 0
    assert np.array_equal(np.asarray(coords[1].x), x_expected.astype(np.float32))
    assert np.array_equal(np.asarray(coords[1].y), y_expected.astype(np.float32))


# --------------------------------------------------------------------------- loader


def test_float64_instantaneous_file_loads_through_read_mat_contents(tmp_path):
    """A B-file holding float64 fields (here float16-rounded values, as older writers
    produced) loads with its values unchanged."""
    rng = np.random.default_rng(2)
    ux = _gaussian_f32(rng, 40.3, 0.5, GRID).astype(np.float16).astype(np.float64)
    uy = _gaussian_f32(rng, -9.3, 0.5, GRID).astype(np.float16).astype(np.float64)
    st = np.empty((1,), dtype=[("ux", object), ("uy", object), ("b_mask", object)])
    st["ux"][0], st["uy"][0] = ux, uy
    st["b_mask"][0] = np.zeros(GRID, dtype=bool)
    path = tmp_path / "B00001.mat"
    scipy.io.savemat(str(path), {"piv_result": st}, oned_as="row")

    arr = read_mat_contents(str(path), run_index=0)
    assert np.array_equal(arr[0, 0], ux)
    assert np.array_equal(arr[0, 1], uy)


def _rewrite_float_fields_as_float64(src: Path, dst: Path) -> None:
    """The same ensemble struct with every float field float64."""
    mat = scipy.io.loadmat(str(src))
    er = mat["ensemble_result"].reshape(-1)
    for i in range(er.shape[0]):
        for name in er.dtype.names:
            arr = np.asarray(er[name][i])
            if arr.dtype.kind == "f":
                er[name][i] = arr.astype(np.float64)
    scipy.io.savemat(str(dst), {"ensemble_result": er}, oned_as="row")


def test_float64_ensemble_file_loads_and_predictor_is_float32(tmp_path):
    """A float64 ensemble file loads through load_ensemble_result with its values
    unchanged, and the predictor extracted from it is float32."""
    result = _ensemble_result(n_passes=4)
    f32_path = _save_ensemble(result, tmp_path / "f32", gradient_correction=False)
    f64_path = tmp_path / "float64_ensemble_result.mat"
    _rewrite_float_fields_as_float64(f32_path, f64_path)

    loaded, n = load_ensemble_result(f64_path)
    assert n == 4
    for p in range(4):
        for attr in ("ux_mat", "uy_mat", "UU_stress", "pred_x", "win_ctrs_x"):
            got = getattr(loaded.passes[p], attr)
            assert got.dtype == np.float64, f"pass {p} {attr}"
            assert np.array_equal(
                got, getattr(result.passes[p], attr), equal_nan=True
            ), f"pass {p} {attr}"
    predictor = extract_predictor_field(loaded.passes[-1])
    assert predictor.dtype == np.float32
    assert np.array_equal(
        predictor, extract_predictor_field(result.passes[-1]), equal_nan=True
    )


# --------------------------------------------------------------------------- resume


def test_resume_predictor_equals_in_memory_predictor_bit_for_bit(tmp_path):
    """Save, load_ensemble_result, extract_predictor_field: the predictor a resumed
    run starts from is the one the straight run used."""
    result = _ensemble_result(n_passes=4)
    path = _save_ensemble(result, tmp_path, gradient_correction=True)

    loaded, _ = load_ensemble_result(path, passes_to_load=[0, 1, 2])
    resumed = extract_predictor_field(loaded.passes[-1])
    straight = extract_predictor_field(result.passes[2])
    assert resumed.dtype == straight.dtype == np.float32
    assert np.array_equal(resumed, straight, equal_nan=True)


def test_resume_from_pass_3_saves_the_straight_runs_stresses(
    tmp_path, make_figures, output_dir
):
    """The resume path (ensemble.py) loads passes 1-2 from the saved file, computes
    passes 3-4, and saves all four with the gradient correction. Every float field of
    every pass, UU_stress and UU_stress_uncorrected included, must equal the straight
    run's file: the correction is applied once to the uncorrected stress."""
    result = _ensemble_result(n_passes=4)
    straight_path = _save_ensemble(result, tmp_path / "straight", True)

    loaded, n = load_ensemble_result(straight_path, passes_to_load=[0, 1])
    assert n == 2
    resumed_result = PIVEnsembleResult()
    for pass_result in loaded.passes + result.passes[2:]:
        resumed_result.add_pass(pass_result)
    resumed_path = _save_ensemble(resumed_result, tmp_path / "resumed", True)

    straight = _load_struct(straight_path, "ensemble_result")
    resumed = _load_struct(resumed_path, "ensemble_result")
    for p in range(4):
        for name in straight[p]._fieldnames:
            a = np.asarray(getattr(straight[p], name))
            b = np.asarray(getattr(resumed[p], name))
            assert a.dtype == b.dtype, f"pass {p + 1} {name}"
            assert np.array_equal(a, b, equal_nan=True), (
                f"pass {p + 1} {name}: resumed differs from straight"
            )

    if make_figures:
        _figure_resume_stresses(straight, resumed, output_dir)


def _drop_uncorrected_fields(src: Path, dst: Path) -> None:
    """An ensemble file holding corrected stresses but no *_uncorrected fields."""
    er = scipy.io.loadmat(str(src))["ensemble_result"].reshape(-1)
    keep = [n for n in er.dtype.names if not n.endswith("_uncorrected")]
    out = np.empty(er.shape, dtype=[(n, object) for n in keep])
    for n in keep:
        out[n] = er[n]
    scipy.io.savemat(str(dst), {"ensemble_result": out}, oned_as="row")


def test_resume_refuses_a_file_without_uncorrected_stresses(tmp_path):
    """Without *_uncorrected the loader cannot hand back the uncorrected stress, and
    loading the corrected one would apply the correction twice. It refuses, naming
    the missing field."""
    path = _save_ensemble(_ensemble_result(n_passes=4), tmp_path, True)
    stale = tmp_path / "stale_ensemble_result.mat"
    _drop_uncorrected_fields(path, stale)

    with pytest.raises(ValueError, match="UU_stress_uncorrected"):
        load_ensemble_result(stale, passes_to_load=[0, 1])


def test_load_keeps_passes_saved_empty(tmp_path):
    """A pass left out of runs_to_save is saved empty and loads as an empty pass;
    the *_uncorrected refusal applies only to passes that hold stresses."""
    result = _ensemble_result(n_passes=3)
    path = Path(
        save_ensemble_result_distributed(
            result, tmp_path, runs_to_save=[1, 2], gradient_correction=False
        )
    )
    loaded, n = load_ensemble_result(path)
    assert n == 3
    assert loaded.passes[0].ux_mat is None
    assert loaded.passes[0].UU_stress is None
    assert np.array_equal(
        loaded.passes[2].UU_stress, result.passes[2].UU_stress, equal_nan=True
    )


# Synthetic Poiseuille set (unit-tests/generate_poiseuille_ensemble.py; images are
# git-ignored, so the end-to-end test skips without them).
POISEUILLE_DIR = Path(__file__).resolve().parent / "poiseuille_ensemble"
RESUME_FROM_PASS = 3  # 1-based, as in config ensemble_piv.resume_from_pass


def _ensemble_config(src: Path, base: Path, num_pairs: int, resume: int):
    """A 4-pass ensemble run (32 std, then three 16 single), every pass saved,
    gradient correction on."""
    from fixtures.configs import make_test_config

    from pivtools_core.config import Config

    median = {"type": "median_2d", "threshold": 3.0, "epsilon": 0.1, "size": 5}
    infill = {
        "mid_pass": {"method": "nearest", "parameters": {}},
        "final_pass": {"method": "nearest", "parameters": {}},
    }
    path = make_test_config(
        base.parent,
        {
            "calibration": {"active": "scale_factor"},
            "paths": {
                "source_paths": [str(src)],
                "base_paths": [str(base)],
                "camera_count": 1,
                "camera_numbers": [1],
            },
            "images": {
                "num_images": num_pairs,
                "image_format": ["B%05d_A.tif", "B%05d_B.tif"],
                "image_type": "standard",
                "start_index": 1,
                "frame_stride": 0,
                "pair_stride": 1,
                "pairing_preset": "ab_format",
            },
            "processing": {
                "backend": "cpu",
                "omp_threads": 2,
                "dask_workers_per_node": 2,
                "dask_memory_limit": "4GB",
                "dask_max_in_flight_per_worker": 3,
            },
            "batches": {"size": 10},
            "ensemble_piv": {
                "window_size": [[32, 32], [16, 16], [16, 16], [16, 16]],
                "overlap": [50, 50, 50, 50],
                "type": ["std", "single", "single", "single"],
                "sum_window": [32, 32],
                "sum_fitting_window": [16, 16],
                "sum_fitting_window_enabled": True,
                "runs": [1, 2, 3, 4],
                "fit_method": "kspace",
                "gradient_correction": True,
                "predictor_smoothing": False,
                "resume_from_pass": resume,
            },
            "outlier_detection": {"enabled": True, "methods": [median]},
            "infilling": infill,
            "ensemble_outlier_detection": {"enabled": True, "methods": [median]},
            "ensemble_infilling": infill,
            "filters": [],
            "masking": {"enabled": False},
        },
    )
    return Config(path=str(path))


def _run_ensemble(config, src: Path, base: Path, seed_file: Path | None) -> Path:
    from dask.distributed import Client

    from pivtools_cli.piv.save_results import get_ensemble_output_path
    from pivtools_cli.piv_cluster.cluster import LOOPBACK_ANY_PORT
    from pivtools_core.ensemble import run_ensemble_piv

    out = get_ensemble_output_path(config, camera=1, use_uncalibrated=True)
    if seed_file is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "ensemble_result.mat").write_bytes(seed_file.read_bytes())
    client = Client(
        processes=False,
        n_workers=2,
        threads_per_worker=1,
        dashboard_address=LOOPBACK_ANY_PORT,
        worker_dashboard_address=LOOPBACK_ANY_PORT,
    )
    try:
        run_ensemble_piv(
            config=config,
            client=client,
            camera_num=1,
            source_path=src,
            output_path=out,
            base_path=base,
        )
    finally:
        client.close()
    return out / "ensemble_result.mat"


@pytest.mark.slow
def test_production_resume_from_pass_3_reproduces_the_straight_run(tmp_path):
    """run_ensemble_piv straight through, then again with resume_from_pass = 3 seeded
    with the straight run's file. Every float field of every pass of the two final
    files is bit-equal, UU_stress and UU_stress_uncorrected included."""
    import json

    params_path = POISEUILLE_DIR / "params.json"
    if not params_path.exists() or not (POISEUILLE_DIR / "B00001_A.tif").exists():
        pytest.skip(
            f"Synthetic data not found at {POISEUILLE_DIR}. "
            "Run: cd unit-tests && python generate_poiseuille_ensemble.py"
        )
    n = json.loads(params_path.read_text())["num_pairs"]
    src = tmp_path / "source"
    src.mkdir()
    for i in range(1, n + 1):
        for side in ("_A.tif", "_B.tif"):
            name = f"B{i:05d}{side}"
            (src / name).write_bytes((POISEUILLE_DIR / name).read_bytes())

    straight_base = tmp_path / "straight" / "output"
    straight_base.mkdir(parents=True)
    straight_path = _run_ensemble(
        _ensemble_config(src, straight_base, n, 0), src, straight_base, None
    )
    resumed_base = tmp_path / "resumed" / "output"
    resumed_base.mkdir(parents=True)
    resumed_path = _run_ensemble(
        _ensemble_config(src, resumed_base, n, RESUME_FROM_PASS),
        src,
        resumed_base,
        straight_path,
    )

    straight = _load_struct(straight_path, "ensemble_result")
    resumed = _load_struct(resumed_path, "ensemble_result")
    assert len(straight) == len(resumed) == 4
    _assert_every_float_field_float32(resumed, resumed_path)
    for p in range(4):
        assert np.asarray(straight[p].UU_stress).size, f"pass {p + 1} has no stress"
        for name in straight[p]._fieldnames:
            a = np.asarray(getattr(straight[p], name))
            b = np.asarray(getattr(resumed[p], name))
            assert np.array_equal(a, b, equal_nan=True), (
                f"pass {p + 1} {name}: resumed run differs from straight run"
            )


# --------------------------------------------------------------------------- statistics

# A hard case for the one-pass variance E[u^2] - E[u]^2: large mean, small spread.
# Accumulated in float32 it has about 39 % rms relative error, with negative
# variances.
STATS_N_FRAMES = 5000
STATS_MEAN_PX = 40.0
STATS_SIGMA_PX = 0.1
STATS_GRID = (8, 10)
STATS_VARIANCE_REL_TOL = 1e-6
# Means of float32 values summed in float64 agree with numpy's float64 mean to ~1e-15.
MEAN_REL_TOL = 1e-12


def _write_float32_frames(data_dir: Path, u: np.ndarray, v: np.ndarray) -> None:
    data_dir.mkdir(parents=True)
    dt = np.dtype([("ux", object), ("uy", object), ("b_mask", object)])
    for i in range(u.shape[0]):
        pr = np.empty((1,), dtype=dt)
        pr[0]["ux"], pr[0]["uy"] = u[i], v[i]
        pr[0]["b_mask"] = np.zeros(u.shape[1:], dtype=bool)
        scipy.io.savemat(str(data_dir / f"B{i + 1:05d}.mat"), {"piv_result": pr})
    h, w = u.shape[1:]
    x, y = np.meshgrid(np.arange(w) * 16.0 + 8, np.arange(h) * 16.0 + 8)
    c = np.empty((1,), dtype=[("x", object), ("y", object)])
    c[0]["x"], c[0]["y"] = x, y
    scipy.io.savemat(str(data_dir / "coordinates.mat"), {"coordinates": c})


@pytest.mark.slow
def test_mean_stresses_from_float32_files_accumulate_in_float64(
    tmp_path, make_figures, output_dir
):
    """The production statistics processor on float32 B-files: N = 5000, U = 40 px,
    sigma = 0.1 px. Reference is the two-pass float64 variance of the same values."""
    from pivtools_gui.vector_statistics.instantaneous_statistics import (
        VectorStatisticsProcessor,
    )

    rng = np.random.default_rng(5)
    shape = (STATS_N_FRAMES, *STATS_GRID)
    u = (STATS_MEAN_PX + STATS_SIGMA_PX * rng.standard_normal(shape)).astype(np.float32)
    v = (0.3 * STATS_MEAN_PX + STATS_SIGMA_PX * rng.standard_normal(shape)).astype(
        np.float32
    )
    data_dir = tmp_path / "data"
    _write_float32_frames(data_dir, u, v)

    proc = VectorStatisticsProcessor(
        data_dir=data_dir,
        base_dir=tmp_path,
        num_frame_pairs=STATS_N_FRAMES,
        vector_format="B%05d.mat",
        type_name="instantaneous",
        camera=1,
    )
    out = proc.process(
        requested_statistics=["mean_velocity", "mean_stresses"], save_figures=False
    )
    assert out.get("success"), out.get("error")
    stats = _load_struct(proc.mean_stats_dir / "mean_stats.mat", "piv_result")
    el = stats[0] if isinstance(stats, np.ndarray) else stats

    u64 = u.astype(np.float64)
    ref_var = ((u64 - u64.mean(axis=0)) ** 2).mean(axis=0)
    rel_err = (np.asarray(el.uu, np.float64) - ref_var) / ref_var
    assert np.abs(rel_err).max() < STATS_VARIANCE_REL_TOL, (
        f"max variance relative error {np.abs(rel_err).max():.3e}"
    )
    np.testing.assert_allclose(
        np.asarray(el.ux, np.float64), u64.mean(axis=0), rtol=MEAN_REL_TOL
    )

    if make_figures:
        m32 = np.nanmean(u, axis=0)
        rel32 = (np.nanmean(u**2, axis=0) - m32**2 - ref_var) / ref_var
        _figure_stats_error(rel32, rel_err, output_dir)


# --------------------------------------------------------------------------- figures


def _savefig(fig, slug: str, output_dir: Path) -> None:
    path = output_dir / f"save-results-float32-{slug}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"figure: {path}")


def _figure_centre_error(
    true_x: np.ndarray, saved_x: np.ndarray, output_dir: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # A typical window grid: centres every 8 px from 7.5 px (16 px windows, 50 %).
    x = np.arange(7.5, 4600.0, 8.0, dtype=np.float32)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.step(
        x,
        x.astype(np.float16).astype(np.float64) - x,
        where="mid",
        label="float16, centres every 8 px from 7.5 px",
    )
    ax.plot(
        true_x,
        np.asarray(saved_x, np.float64) - true_x,
        "o",
        label="float32 file (this test)",
    )
    ax.set_xlabel("window centre x (px)")
    ax.set_ylabel("saved - true (px)")
    ax.set_title(
        "Saved window centre error: float16 rounds x.5 centres >= 1024 px by 0.5 px;\n"
        "the float32 writer stores them exactly (round-trip test)"
    )
    ax.legend()
    _savefig(fig, "centre-roundtrip", output_dir)
    plt.close(fig)


def _figure_resume_stresses(straight, resumed, output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.5))
    passes = np.arange(1, 5)
    for name in ("UU_stress", "UU_stress_uncorrected"):
        d = [
            np.nanmax(
                np.abs(
                    np.asarray(getattr(resumed[p], name), np.float64)
                    - np.asarray(getattr(straight[p], name), np.float64)
                )
            )
            for p in range(4)
        ]
        ax.plot(passes, d, "o-", label=name)
    ax.set_xticks(passes)
    ax.set_xlabel("pass")
    ax.set_ylabel("max |resumed - straight| (px^2)")
    ax.set_title(
        "Ensemble resume from pass 3, gradient correction on: saved stresses vs a\n"
        "straight run (synthetic 4-pass result; 0 = correction applied once)"
    )
    ax.legend()
    _savefig(fig, "resume-stresses", output_dir)
    plt.close(fig)


def _figure_stats_error(rel32: np.ndarray, rel64: np.ndarray, output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.5))
    floor = 1e-16
    ax.hist(
        np.log10(np.abs(rel32).ravel() + floor),
        bins=30,
        label="float32 accumulation",
    )
    ax.hist(
        np.log10(np.abs(rel64).ravel() + floor),
        bins=30,
        label="production, float64 accumulation",
    )
    ax.axvline(
        np.log10(STATS_VARIANCE_REL_TOL), color="k", ls="--", label="tolerance 1e-6"
    )
    ax.set_xlabel("log10 |variance relative error|")
    ax.set_ylabel("windows")
    ax.set_title(
        f"Mean-stress uu from float32 files, N={STATS_N_FRAMES}, U={STATS_MEAN_PX:g} px, "
        f"sigma={STATS_SIGMA_PX:g} px,\nagainst the two-pass float64 reference"
    )
    ax.legend()
    _savefig(fig, "stats-float64-accumulation", output_dir)
    plt.close(fig)
