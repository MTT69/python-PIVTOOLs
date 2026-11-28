"""A failed PIV run fails visibly: it raises, so the process exits non-zero.

Before these tests every behaviour below was silent: the ensemble correlator logged a failed batch or a C error code and returned the batch
as if it had been correlated, the ensemble driver never compared the pairs it
accumulated with the pairs the run is labelled with, a result with no passes was
"saved" by returning a filename that was never written, a blank pair was logged
by its index inside its batch, and a dead Dask worker surfaced as an opaque
cancelled-future error.

Usage:
    pytest unit-tests/test_failed_runs_fail.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
from fixtures.configs import make_test_config

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pivtools_core.config import Config

FRAME_SHAPE = (64, 64)
NUM_PAIRS = 4
SHIFT_PX = 2
# ERROR_OUT_OF_BOUNDS in the C libraries' common.h: any non-zero code is a failure.
C_ERROR_CODE = 9
# Peak heights are normalised to at most 1 in ensemble and are far below this
# in instantaneous, so a peak-magnitude test at this threshold rejects all.
REJECT_EVERY_PEAK = 1e12


def _particle_frame(rng: np.random.Generator) -> np.ndarray:
    """A sparse random particle-like frame, uint16, never constant."""
    frame = np.zeros(FRAME_SHAPE, np.uint16)
    ys = rng.integers(0, FRAME_SHAPE[0], 120)
    xs = rng.integers(0, FRAME_SHAPE[1], 120)
    frame[ys, xs] = rng.integers(1000, 4000, 120).astype(np.uint16)
    return frame


def _write_rig(source: Path, num_pairs: int = NUM_PAIRS) -> None:
    """A/B TIFF pairs; B is A rolled by SHIFT_PX in x, so every pair correlates."""
    rng = np.random.default_rng(3)
    source.mkdir(parents=True)
    for idx in range(1, num_pairs + 1):
        a = _particle_frame(rng)
        tifffile.imwrite(source / f"B{idx:05d}_A.tif", a)
        tifffile.imwrite(source / f"B{idx:05d}_B.tif", np.roll(a, SHIFT_PX, axis=1))


def _make_config(tmp_path: Path, batch_size: int = 1) -> Config:
    """One-camera standard TIFF config, two ensemble passes, over a new A/B rig."""
    source = tmp_path / "source"
    _write_rig(source)
    return _config_for(tmp_path, source, batch_size)


def _config_for(
    tmp_path: Path, source: Path, batch_size: int = 1, images: dict | None = None
) -> Config:
    """The one-camera config of ``_make_config`` over an existing ``source``;
    ``images`` updates the images section (pairing, patterns, loops)."""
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
            "dask_max_in_flight_per_worker": 2,
        },
        "batches": {"size": batch_size},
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
        # No ensemble outlier test, as these runs had before the template: the
        # template's median test would change what the ensemble passes keep.
        "ensemble_outlier_detection": {"methods": []},
        "filters": [],
        "masking": {"enabled": False},
    }
    overrides["images"].update(images or {})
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


def _import_ensemble_entry(tmp_path: Path, monkeypatch):
    """Import ``pivtools_core.ensemble``, whose module body reads ./config.yaml."""
    monkeypatch.chdir(tmp_path)
    from pivtools_core import ensemble

    return ensemble


def _pair_batch(cfg: Config) -> np.ndarray:
    """The first two pairs of the rig as a (2, 2, H, W) float32 batch."""
    from pivtools_core.image_handling.load_images import load_images

    return load_images(1, cfg, batch_size=2)[:2].compute()


# ------------------------------------------------------------- ensemble correlator


def test_ensemble_c_error_code_raises_naming_the_code(tmp_path, monkeypatch):
    """A non-zero code from the fused triple correlation is a failed batch."""
    from pivtools_cli.piv.piv_backend.cpu_ensemble import EnsembleCorrelatorCPU
    from pivtools_core.run_errors import EnsembleCorrelationError

    cfg = _make_config(tmp_path)
    correlator = EnsembleCorrelatorCPU(cfg, camera=1)
    monkeypatch.setattr(
        EnsembleCorrelatorCPU,
        "_run_correlation_accumulate_triple",
        lambda self, *a, **k: C_ERROR_CODE,
    )
    with pytest.raises(
        EnsembleCorrelationError,
        match=rf"Pass 1: .*error code {C_ERROR_CODE}: ERROR_OUT_OF_BOUNDS",
    ):
        correlator.correlate_batch_for_accumulation(_pair_batch(cfg), cfg, pass_idx=0)


@pytest.mark.parametrize("phase", ["accumulate", "warp_sums", "mean_subtracted"])
def test_ensemble_refuses_a_non_finite_pixel_from_preprocessing(tmp_path, phase):
    """A NaN at the same pixel of every pair would otherwise pass for a pixel without
    data; pixels without data come only from the mask and the warp."""
    from pivtools_cli.piv.piv_backend.cpu_ensemble import EnsembleCorrelatorCPU
    from pivtools_core.run_errors import EnsembleCorrelationError

    cfg = _make_config(tmp_path)
    correlator = EnsembleCorrelatorCPU(cfg, camera=1)
    batch = _pair_batch(cfg).astype(np.float32)
    batch[:, :, 10, 20] = np.nan
    match = r"pixel\(s\) of the preprocessed frames are not finite"
    if phase == "accumulate":
        with pytest.raises(EnsembleCorrelationError, match=match):
            correlator.correlate_batch_for_accumulation(batch, cfg, pass_idx=0)
    elif phase == "warp_sums":
        with pytest.raises(ValueError, match=match):
            correlator.compute_warp_sums_only(batch, cfg, pass_idx=0)
    else:
        mean = np.zeros(FRAME_SHAPE, np.float32)
        with pytest.raises(ValueError, match=match):
            correlator.correlate_mean_subtracted_batch(
                batch, cfg, pass_idx=0, A_mean=mean, B_mean=mean
            )


def test_ensemble_mean_subtraction_leaves_the_callers_batch_unchanged(tmp_path):
    """The 'image' background subtracts the mean images from its own copies: the
    batch, which a worker may hold for the next pass, is not written (pass 0, no
    warp and no pixel mask, used to hand out views of the batch)."""
    from pivtools_cli.piv.piv_backend.cpu_ensemble import EnsembleCorrelatorCPU

    cfg = _make_config(tmp_path)
    correlator = EnsembleCorrelatorCPU(cfg, camera=1)
    batch = _pair_batch(cfg).astype(np.float32)
    before = batch.copy()
    mean = np.full(FRAME_SHAPE, 100.0, np.float32)
    correlator.correlate_mean_subtracted_batch(
        batch, cfg, pass_idx=0, A_mean=mean, B_mean=mean
    )
    np.testing.assert_array_equal(batch, before)


def test_background_correlation_c_error_raises(tmp_path, monkeypatch):
    """A non-zero code from the C call that correlates the mean images (the
    'correlation' background) fails the pass instead of leaving zero planes."""
    from pivtools_cli.piv.piv_backend.cpu_ensemble import EnsembleCorrelatorCPU
    from pivtools_cli.piv.piv_backend.single_pass_accumulator import (
        SinglePassAccumulator,
    )
    from pivtools_core.run_errors import EnsembleCorrelationError

    cfg = _make_config(tmp_path)
    EnsembleCorrelatorCPU(cfg, camera=1)  # loads the class-level library
    monkeypatch.setattr(
        EnsembleCorrelatorCPU._lib_corr,
        "bulkxcorr2d_accumulate_triple",
        lambda *args: C_ERROR_CODE,
    )
    acc = SinglePassAccumulator(cfg, 1)
    mean = np.ones(FRAME_SHAPE, np.float32)
    with pytest.raises(
        EnsembleCorrelationError,
        match=rf"Pass 1: .*error code {C_ERROR_CODE}: ERROR_OUT_OF_BOUNDS",
    ):
        acc._correlate_mean_images(mean, mean, 0)


def test_c_error_names_match_the_c_header():
    """Both correlators name C error codes from one table; it must equal the
    ERROR_* defines the C libraries return."""
    import re

    from pivtools_cli.piv.piv_backend.c_error_codes import C_ERROR_NAMES

    header = Path(__file__).resolve().parent.parent / "pivtools_cli/lib/common.h"
    defines = {
        int(value): name
        for name, value in re.findall(
            r"#define\s+(ERROR_\w+)\s+(\d+)", header.read_text(encoding="utf-8")
        )
        if name != "ERROR_NONE"
    }
    assert {code: label.split()[0] for code, label in C_ERROR_NAMES.items()} == defines


def test_ensemble_correlation_exception_raises_with_the_original_error(
    tmp_path, monkeypatch
):
    """An exception inside the correlation call is not swallowed; the message keeps
    the original type and text, because ``__cause__`` does not cross Dask."""
    from pivtools_cli.piv.piv_backend.cpu_ensemble import EnsembleCorrelatorCPU
    from pivtools_core.run_errors import EnsembleCorrelationError

    cfg = _make_config(tmp_path)
    correlator = EnsembleCorrelatorCPU(cfg, camera=1)

    def failing(self, *args, **kwargs):
        raise MemoryError("plane buffer (test)")

    monkeypatch.setattr(
        EnsembleCorrelatorCPU, "_run_correlation_accumulate_triple", failing
    )
    with pytest.raises(
        EnsembleCorrelationError,
        match=r"Pass 1: ensemble correlation failed: MemoryError: plane buffer \(test\)",
    ):
        correlator.correlate_batch_for_accumulation(_pair_batch(cfg), cfg, pass_idx=0)


def test_ensemble_preprocessing_exception_raises(tmp_path, monkeypatch):
    """A failure while warping a pass-2 batch used to be logged, after which the
    batch was correlated from whatever the buffers held."""
    from pivtools_cli.piv.piv_backend.cpu_ensemble import EnsembleCorrelatorCPU
    from pivtools_core.run_errors import EnsembleCorrelationError

    cfg = _make_config(tmp_path)
    correlator = EnsembleCorrelatorCPU(cfg, camera=1)

    def failing(self, *args, **kwargs):
        raise ValueError("predictor grid (test)")

    monkeypatch.setattr(EnsembleCorrelatorCPU, "_get_im_mesh", failing)
    predictor = np.zeros((3, 3, 2), np.float32)
    with pytest.raises(
        EnsembleCorrelationError,
        match=r"Pass 2: ensemble preprocessing failed: ValueError: predictor grid",
    ):
        correlator.correlate_batch_for_accumulation(
            _pair_batch(cfg), cfg, pass_idx=1, predictor_field=predictor
        )


def test_ensemble_mean_subtracted_c_error_code_raises(tmp_path, monkeypatch):
    """The 'image' background method's phase-B correlation checks its code too."""
    from pivtools_cli.piv.piv_backend.cpu_ensemble import EnsembleCorrelatorCPU
    from pivtools_core.run_errors import EnsembleCorrelationError

    cfg = _make_config(tmp_path)
    correlator = EnsembleCorrelatorCPU(cfg, camera=1)
    monkeypatch.setattr(
        EnsembleCorrelatorCPU,
        "_run_correlation_accumulate_triple",
        lambda self, *a, **k: C_ERROR_CODE,
    )
    mean = np.zeros(FRAME_SHAPE, np.float32)
    with pytest.raises(
        EnsembleCorrelationError, match=rf"Pass 1: .*error code {C_ERROR_CODE}"
    ):
        correlator.correlate_mean_subtracted_batch(
            _pair_batch(cfg), cfg, pass_idx=0, A_mean=mean, B_mean=mean
        )


# ------------------------------------------------------------- ensemble driver


@pytest.mark.parametrize("bg_method", ["correlation", "image"])
def test_ensemble_pass_refuses_a_pair_count_that_differs_from_the_run(
    tmp_path, monkeypatch, threads_client, bg_method
):
    """A pass that accumulated fewer pairs than the run is labelled with raises,
    naming both counts. 'image' also checks its phase-A mean-image sweep."""
    from pivtools_core.run_errors import PairCountError

    cfg = _make_config(tmp_path)
    cfg.data["ensemble_piv"]["background_subtraction_method"] = bg_method
    ensemble = _import_ensemble_entry(tmp_path, monkeypatch)
    short = cfg.num_frame_pairs - 1
    zeros = np.zeros(FRAME_SHAPE, np.float32)

    def one_pair_lost(**kwargs):
        return {"n_images": short, "warp_A_sum": zeros, "warp_B_sum": zeros}

    monkeypatch.setattr(ensemble, "correlate_worker_batches", one_pair_lost)
    phase = "Phase A of pass 1" if bg_method == "image" else "Pass 1"
    with pytest.raises(
        PairCountError,
        match=rf"{phase}: .*{short} image pairs.*{cfg.num_frame_pairs} pairs",
    ):
        ensemble.process_pass_worker_accumulate(
            client=threads_client,
            num_chunks=NUM_PAIRS,
            workers=list(threads_client.ncores()),
            scattered_config=cfg,
            pass_idx=0,
            scattered_predictor=None,
            scattered={"cache": None, "masks": None},
            config=cfg,
            output_path=tmp_path / "out",
            camera_num=1,
            source_path=cfg.source_paths[0],
            pixel_mask=None,
        )


def test_ensemble_pass_raises_the_worker_tasks_error(
    tmp_path, monkeypatch, threads_client
):
    """A worker's accumulation task that failed ends the pass with its error."""
    from pivtools_core.run_errors import EnsembleCorrelationError

    cfg = _make_config(tmp_path)
    ensemble = _import_ensemble_entry(tmp_path, monkeypatch)

    def batch_failed(**kwargs):
        raise EnsembleCorrelationError("Pass 1: fused triple correlation (test)")

    monkeypatch.setattr(ensemble, "correlate_worker_batches", batch_failed)
    with pytest.raises(EnsembleCorrelationError, match=r"triple correlation \(test\)"):
        ensemble.process_pass_worker_accumulate(
            client=threads_client,
            num_chunks=NUM_PAIRS,
            workers=list(threads_client.ncores()),
            scattered_config=cfg,
            pass_idx=0,
            scattered_predictor=None,
            scattered={"cache": None, "masks": None},
            config=cfg,
            output_path=tmp_path / "out",
            camera_num=1,
            source_path=cfg.source_paths[0],
            pixel_mask=None,
        )
    # The progress poller is stopped on failure too, not left polling forever.
    import threading

    assert not [t for t in threading.enumerate() if t.name == "ensemble-progress-pass1"]


# ------------------------------------------------------------- saving


def test_instantaneous_result_with_no_passes_raises_and_writes_nothing(tmp_path):
    """The writer used to warn and return the name of a file it never wrote."""
    from pivtools_cli.piv.piv_result import PIVResult
    from pivtools_cli.piv.save_results import save_piv_result_distributed
    from pivtools_core.run_errors import EmptyResultError

    with pytest.raises(EmptyResultError, match=r"pair 3 has no passes"):
        save_piv_result_distributed(PIVResult(), tmp_path, 3)
    assert list(tmp_path.iterdir()) == []


def test_ensemble_result_with_no_passes_raises_and_writes_nothing(tmp_path):
    from pivtools_cli.piv.piv_result import PIVEnsembleResult
    from pivtools_cli.piv.save_results import save_ensemble_result_distributed
    from pivtools_core.run_errors import EmptyResultError

    with pytest.raises(EmptyResultError, match=r"ensemble_result\.mat.*no passes"):
        save_ensemble_result_distributed(PIVEnsembleResult(), tmp_path)
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------------------- blank pair


def _instantaneous_cache(cfg: Config) -> dict:
    from pivtools_cli.piv.piv_backend.cpu_instantaneous import (
        InstantaneousCorrelatorCPU,
    )

    return InstantaneousCorrelatorCPU(cfg, camera=1).get_cache_data()


@pytest.mark.parametrize("batch_size, blank_slot", [(1, 0), (2, 1)])
def test_instantaneous_all_invalid_pair_is_named_by_its_global_pair(
    tmp_path, batch_size, blank_slot
):
    """A pair whose every vector is invalid aborts naming the pair as numbered in
    the run (the output file's number), not its index inside its batch."""
    from pivtools_cli.piv.piv import _process_and_save_batch
    from pivtools_core.run_errors import EmptyVectorFieldError

    cfg = _make_config(tmp_path)
    batch = _pair_batch(cfg)[:batch_size].copy()
    batch[blank_slot] = 0.0
    first_pair = 3 - blank_slot
    out = tmp_path / "vectors"
    with pytest.raises(EmptyVectorFieldError, match=r"^pair 3: all 9 vectors invalid"):
        _process_and_save_batch(
            batch,
            first_pair,
            cfg,
            None,
            None,
            _instantaneous_cache(cfg),
            out,
            None,
            cfg.vector_format,
        )
    assert not out.exists()


def test_empty_vector_field_error_survives_pickling():
    """Dask moves a worker's exception to the client by pickling it."""
    import pickle

    from pivtools_core.run_errors import EmptyVectorFieldError

    err = EmptyVectorFieldError(
        batch_index=1,
        pass_number=2,
        n_vectors=49,
        reasons="49 peak-fit failure",
        pair=7,
    )
    back = pickle.loads(pickle.dumps(err))
    assert type(back) is EmptyVectorFieldError
    assert str(back) == str(err)
    assert (back.batch_index, back.pass_number, back.n_vectors, back.pair) == (
        1,
        2,
        49,
        7,
    )
    assert back.reasons == "49 peak-fit failure"


def test_with_pair_keeps_every_fact_and_sets_the_pair():
    from pivtools_core.run_errors import EmptyVectorFieldError

    err = EmptyVectorFieldError(
        batch_index=1, pass_number=2, n_vectors=9, reasons="9 outlier detection"
    )
    named = err.with_pair(first_pair=6)
    assert (named.batch_index, named.pass_number, named.n_vectors, named.pair) == (
        1,
        2,
        9,
        7,
    )
    assert str(named).startswith("pair 7: all 9 vectors invalid in pass 2 (9 outlier")


def test_instantaneous_all_invalid_pair_counts_its_reasons(tmp_path):
    """A threshold that rejects every vector is as common a cause as a bad frame,
    so the error counts the failing pair's vectors by reason. A peak-magnitude
    threshold above any normalised peak height rejects all 9 vectors of a good
    pair as outliers."""
    from pivtools_cli.piv.piv import _process_and_save_batch
    from pivtools_core.run_errors import EmptyVectorFieldError

    cfg = _make_config(tmp_path)
    cfg.data["outlier_detection"] = {
        "enabled": True,
        "methods": [{"type": "peak_mag", "threshold": REJECT_EVERY_PEAK}],
    }
    with pytest.raises(
        EmptyVectorFieldError,
        match=r"^pair 1: all 9 vectors invalid in pass 1 \(9 outlier detection "
        r"\(primary peak\)\);.*outlier or peak-fit setting",
    ):
        _process_and_save_batch(
            _pair_batch(cfg)[:1].copy(),
            1,
            cfg,
            None,
            None,
            _instantaneous_cache(cfg),
            tmp_path / "vectors",
            None,
            cfg.vector_format,
        )


def test_ensemble_pass_with_no_valid_vector_raises_naming_camera_and_pass(
    tmp_path, monkeypatch, threads_client
):
    """Every vector of an ensemble pass rejected (here by a peak-magnitude
    threshold above any normalised peak height): infilling has no donor, so the
    run stops naming the camera, the pass and the reasons."""
    from pivtools_core.run_errors import EmptyPassError

    cfg = _make_config(tmp_path)
    cfg.data["ensemble_outlier_detection"] = {
        "enabled": True,
        "methods": [{"type": "peak_mag", "threshold": REJECT_EVERY_PEAK}],
    }
    ensemble = _import_ensemble_entry(tmp_path, monkeypatch)
    with pytest.raises(
        EmptyPassError,
        match=r"^camera 1, pass 1: no valid vector among 9 correlated windows "
        r"\(9 velocity outlier\)",
    ):
        ensemble.run_ensemble_piv(
            config=cfg,
            client=threads_client,
            camera_num=1,
            source_path=cfg.source_paths[0],
            output_path=tmp_path / "ensemble_out",
            base_path=cfg.base_paths[0],
        )


def _constant_frame_message(pair: int, frame: str, where: Path, what: str) -> str:
    import re

    return (
        rf"pair {pair} of camera 1: frame {frame} \({re.escape(str(where))}\) is "
        rf"constant \({what}\)"
    )


@pytest.mark.parametrize(
    "pair, frame, value, what",
    [
        (4, "B", 0, "every finite pixel is 0"),
        (3, "A", np.iinfo(np.uint16).max, "every finite pixel is 65535"),
    ],
)
def test_loading_a_constant_frame_names_its_pair_and_file(
    tmp_path, pair, frame, value, what
):
    """A constant frame (one value in every pixel) is a blank pair. Ensemble has
    no per-pair vectors to notice it, so the image source refuses it, naming the
    pair as numbered in the run and the file to look at. Batches of 3 over 4
    pairs leave an uneven last chunk, which holds pair 4."""
    from pivtools_core.image_handling.load_images import load_images
    from pivtools_core.run_errors import BlankPairError

    cfg = _make_config(tmp_path)
    victim = cfg.source_paths[0] / f"B{pair:05d}_{frame}.tif"
    tifffile.imwrite(victim, np.full(FRAME_SHAPE, value, np.uint16))
    images = load_images(1, cfg, batch_size=3)
    assert images.chunks[0] == (3, 1)
    expected = _constant_frame_message(pair, frame, victim, what)
    with pytest.raises(BlankPairError, match=expected):
        images.compute()
    clean_chunk = 1 if pair <= 3 else 0
    images.blocks[clean_chunk].compute(scheduler="synchronous")


def test_a_frame_with_no_finite_pixel_is_constant(tmp_path):
    """An all-NaN float frame carries no particle image either (NaN != NaN, so a
    plain min == max test would pass it)."""
    from pivtools_core.image_handling.load_images import load_images
    from pivtools_core.run_errors import BlankPairError

    cfg = _make_config(tmp_path)
    victim = cfg.source_paths[0] / "B00002_B.tif"
    tifffile.imwrite(victim, np.full(FRAME_SHAPE, np.nan, np.float32))
    expected = _constant_frame_message(2, "B", victim, "no finite pixel")
    with pytest.raises(BlankPairError, match=expected):
        load_images(1, cfg, batch_size=1).blocks[1].compute(scheduler="synchronous")


def test_time_resolved_constant_frame_names_the_pair_that_reads_it(tmp_path):
    """Time-resolved pairing (frame_stride 1): pair n is files n and n + 1, so a
    constant B00003.tif is frame B of pair 2."""
    from pivtools_core.image_handling.load_images import load_images
    from pivtools_core.run_errors import BlankPairError

    source = tmp_path / "source"
    source.mkdir()
    rng = np.random.default_rng(5)
    for idx in range(1, 6):
        tifffile.imwrite(source / f"B{idx:05d}.tif", _particle_frame(rng))
    victim = source / "B00003.tif"
    tifffile.imwrite(victim, np.zeros(FRAME_SHAPE, np.uint16))
    cfg = _config_for(
        tmp_path,
        source,
        images={
            "num_images": 5,
            "image_format": ["B%05d.tif"],
            "frame_stride": 1,
            "pairing_preset": "time_resolved",
        },
    )
    assert cfg.num_frame_pairs == 4
    images = load_images(1, cfg, batch_size=1)
    expected = _constant_frame_message(2, "B", victim, "every finite pixel is 0")
    with pytest.raises(BlankPairError, match=expected):
        images.blocks[1].compute(scheduler="synchronous")
    images.blocks[0].compute(scheduler="synchronous")


def test_multi_loop_constant_frame_names_the_run_pair_and_its_loop(tmp_path):
    """Two loops of 3 pairs: loop 1's pair 2 is pair 5 of the run, and the file
    named is in loop 1's own folder."""
    from pivtools_core.image_handling.load_images import load_images
    from pivtools_core.run_errors import BlankPairError

    for loop in (0, 1):
        _write_rig(tmp_path / f"run_{loop}", num_pairs=3)
    victim = tmp_path / "run_1" / "B00002_A.tif"
    tifffile.imwrite(victim, np.zeros(FRAME_SHAPE, np.uint16))
    cfg = _config_for(
        tmp_path, tmp_path / "run_0", images={"num_images": 3, "num_loops": 2}
    )
    assert cfg.num_frame_pairs == 6
    images = load_images(1, cfg, batch_size=1)
    expected = _constant_frame_message(5, "A", victim, "every finite pixel is 0")
    with pytest.raises(BlankPairError, match=expected):
        images.compute()


def test_a_frame_with_one_bright_pixel_is_not_constant(tmp_path):
    """The test is exact: one pixel off the cheap subsample still counts."""
    from pivtools_core.image_handling.load_images import load_images

    cfg = _make_config(tmp_path)
    nearly_blank = np.zeros(FRAME_SHAPE, np.uint16)
    nearly_blank[1, 1] = 5
    tifffile.imwrite(cfg.source_paths[0] / "B00002_A.tif", nearly_blank)
    pairs = load_images(1, cfg, batch_size=2).compute()
    assert pairs[1, 0, 1, 1] == 5


def test_blank_pair_error_survives_pickling():
    import pickle

    from pivtools_core.run_errors import BlankPairError

    err = BlankPairError(
        pair=3, camera=2, frame="B", value=0.0, location="C:/data/B00003_B.tif"
    )
    back = pickle.loads(pickle.dumps(err))
    assert type(back) is BlankPairError
    assert str(back) == str(err)
    assert (back.pair, back.camera, back.frame, back.value, back.location) == (
        3,
        2,
        "B",
        0.0,
        "C:/data/B00003_B.tif",
    )


# ------------------------------------------------------------- worker death


def _die() -> None:
    """A task that kills its worker process, as the OOM killer would."""
    import os

    os._exit(137)


@pytest.mark.slow
def test_a_dead_worker_is_named_in_the_error():
    """A worker killed mid-task reaches the user as a named worker death, not an
    opaque KilledWorker or cancelled-future message. allowed-failures 0 makes the
    scheduler give up after the first death instead of retrying three times."""
    import dask
    from dask.distributed import Client, LocalCluster

    from pivtools_cli.piv_cluster.cluster import LOOPBACK_ANY_PORT, naming_worker_death
    from pivtools_core.run_errors import WorkerDiedError

    with dask.config.set({"distributed.scheduler.allowed-failures": 0}):
        cluster = LocalCluster(
            n_workers=1,
            threads_per_worker=1,
            processes=True,
            dashboard_address=LOOPBACK_ANY_PORT,
        )
        client = Client(cluster)
        try:
            future = client.submit(_die, pure=False)
            with pytest.raises(
                WorkerDiedError, match=r"pair batch: a Dask worker died"
            ):
                with naming_worker_death("pair batch"):
                    future.result(timeout=120)
        finally:
            client.close()
            cluster.close()


@pytest.mark.slow
def test_a_task_pinned_to_a_dead_worker_fails_instead_of_hanging(tmp_path, monkeypatch):
    """Ensemble pins each worker's accumulation task to that worker. When the
    worker dies its nanny restarts it on a new address, so the pinned task can
    never be placed again; with no no-workers timeout the run waited forever.
    The cluster the run builds (make_cluster, two workers) must fail the task
    within the timeout, reported as a dead worker. The timeout is shortened here
    so the test does not wait the production length."""
    from pivtools_cli.piv_cluster import cluster as cluster_module
    from pivtools_cli.piv_cluster.cluster import make_cluster, naming_worker_death
    from pivtools_core.run_errors import WorkerDiedError

    cfg = _make_config(tmp_path)
    cfg.data["processing"]["dask_workers_per_node"] = 2
    monkeypatch.setattr(cluster_module, "NO_WORKERS_TIMEOUT", "10s")
    cluster, client = make_cluster(cfg)
    try:
        pinned_to = list(client.ncores())[0]
        future = client.submit(_die, workers=[pinned_to], pure=False)
        with pytest.raises(
            WorkerDiedError, match=r"pass 1 correlation: a Dask worker died"
        ):
            with naming_worker_death("pass 1 correlation"):
                future.result(timeout=120)
    finally:
        client.close()
        cluster.close()


def test_a_cancelled_future_is_named_as_lost_work(threads_client):
    """A future whose data died with its worker is cancelled by the scheduler;
    waiting on it raises FutureCancelledError, which is named the same way."""
    import time

    from pivtools_cli.piv_cluster.cluster import naming_worker_death
    from pivtools_core.run_errors import WorkerDiedError

    future = threads_client.submit(time.sleep, 5, pure=False)
    future.cancel()
    with pytest.raises(WorkerDiedError, match=r"FutureCancelledError"):
        with naming_worker_death("pass 1 correlation"):
            future.result(timeout=30)


def test_worker_died_error_survives_pickling():
    import pickle

    from pivtools_core.run_errors import WorkerDiedError

    err = WorkerDiedError("pass 1: a Dask worker died")
    back = pickle.loads(pickle.dumps(err))
    assert type(back) is WorkerDiedError and str(back) == str(err)


# ------------------------------------------------------------- entry points


class _FakeClient:
    """Just enough of a Dask client for main() to reach its camera loop."""

    dashboard_link = "http://127.0.0.1:0/status"

    def scheduler_info(self) -> dict:
        return {"workers": {}}


def _entry_point(tmp_path: Path, monkeypatch, module_name: str, cfg: Config):
    """``pivtools_core.<module_name>`` whose ``main()`` reads ``cfg``.

    ``main()`` reads its config through ``Config()``; the test hands it ``cfg``,
    so values a test sets after the read reach the run.
    """
    import importlib

    monkeypatch.chdir(tmp_path)
    module = importlib.import_module(f"pivtools_core.{module_name}")
    monkeypatch.setattr(module, "Config", lambda: cfg)
    monkeypatch.setattr(module, "validate_config", lambda c, modes: (True, "", []))
    monkeypatch.setattr(module, "log_validation_result", lambda *a, **k: None)
    monkeypatch.setattr(module, "shutdown_cluster", lambda client, cluster: None)
    return module


@pytest.mark.parametrize("module_name", ["instantaneous", "ensemble"])
def test_main_does_not_swallow_a_pipeline_exception(tmp_path, monkeypatch, module_name):
    """main() lets a failure out. Regression guard for the removed catch-all
    that turned every failure into exit 0 (2370ed3)."""
    module = _entry_point(tmp_path, monkeypatch, module_name, _make_config(tmp_path))

    def cluster_fails(**kwargs):
        raise RuntimeError("cluster start failed (test)")

    monkeypatch.setattr(module, "start_cluster", cluster_fails)
    with pytest.raises(RuntimeError, match=r"cluster start failed \(test\)"):
        module.main()


@pytest.mark.parametrize(
    "module_name, runner",
    [("instantaneous", "run_instantaneous_piv"), ("ensemble", "run_ensemble_piv")],
)
def test_main_names_a_dead_worker_and_the_unit_it_was_running(
    tmp_path, monkeypatch, module_name, runner
):
    """The dead worker is named with its unit, in the run's error and the unit's
    manifest; the run is a failed run (``RunFailed``)."""
    import json

    from dask.distributed import KilledWorker

    from pivtools_core.run_errors import RunFailed

    cfg = _make_config(tmp_path)
    module = _entry_point(tmp_path, monkeypatch, module_name, cfg)
    monkeypatch.setattr(
        module, "start_cluster", lambda **kwargs: (object(), _FakeClient())
    )

    def worker_killed(**kwargs):
        # KilledWorker's message reads last_worker.address (a WorkerState).
        last_worker = SimpleNamespace(address="tcp://127.0.0.1:1")
        raise KilledWorker("correlate-abc", last_worker, allowed_failures=3)

    monkeypatch.setattr(module, runner, worker_killed)
    with pytest.raises(
        RunFailed,
        match=rf"1 of 1 run unit\(s\) failed:\n  - camera 1 of path 0 "
        rf"\({_re_path(cfg.source_paths[0])}\): WorkerDiedError: camera 1 of path 0 "
        rf"\({_re_path(cfg.source_paths[0])}\): a Dask worker died.*KilledWorker",
    ):
        module.main()
    manifest_path = (
        Path(cfg.base_paths[0])
        / "uncalibrated_piv"
        / str(cfg.num_frame_pairs)
        / "Cam1"
        / module_name
        / "run_manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert manifest["error"].startswith("WorkerDiedError: camera 1 of path 0")


def _re_path(path: Path) -> str:
    import re

    return re.escape(str(path))


# ------------------------------------------------------------- ensemble predictor


@pytest.mark.parametrize(
    "method", ["correlate_batch_for_accumulation", "compute_warp_sums_only", "mean"]
)
def test_ensemble_pass_2_without_a_predictor_raises(tmp_path, method):
    """A later pass with no predictor used to correlate unwarped images (and
    report them as warped results) after a warning."""
    from pivtools_cli.piv.piv_backend.cpu_ensemble import EnsembleCorrelatorCPU

    cfg = _make_config(tmp_path)
    correlator = EnsembleCorrelatorCPU(cfg, camera=1)
    batch = _pair_batch(cfg)
    with pytest.raises(ValueError, match=r"Pass 2: no predictor from pass 1"):
        if method == "mean":
            mean = np.zeros(FRAME_SHAPE, np.float32)
            correlator.correlate_mean_subtracted_batch(
                batch, cfg, pass_idx=1, A_mean=mean, B_mean=mean
            )
        else:
            getattr(correlator, method)(batch, cfg, pass_idx=1)


def test_ensemble_predictor_on_the_wrong_grid_raises(tmp_path):
    """A predictor whose grid is not the previous pass's used to be warned about
    and then warped with mismatched maps."""
    from pivtools_cli.piv.piv_backend.cpu_ensemble import EnsembleCorrelatorCPU
    from pivtools_core.run_errors import EnsembleCorrelationError

    cfg = _make_config(tmp_path)
    correlator = EnsembleCorrelatorCPU(cfg, camera=1)
    wrong = np.zeros((2, 2, 2), np.float32)
    with pytest.raises(
        EnsembleCorrelationError,
        match=r"ValueError: Pass 2: the predictor's grid is \(2, 2\), but pass 1's "
        r"window grid is \(3, 3\)",
    ):
        correlator.correlate_batch_for_accumulation(
            _pair_batch(cfg), cfg, pass_idx=1, predictor_field=wrong
        )


def test_reducing_two_worker_results_keeps_the_predictor_from_either_side():
    """Only the worker that ran batch 0 carries the predictor and the masks; the
    reduction used to take them from its first argument alone."""
    from pivtools_cli.processing.dask_pipeline import reduce_ensemble_results

    plane = np.ones((9, 4, 4), np.float32)
    image = np.ones(FRAME_SHAPE, np.float32)
    sums = {
        "corr_AA_sum": plane,
        "corr_BB_sum": plane,
        "corr_AB_sum": plane,
        "warp_A_sum": image,
        "warp_B_sum": image,
        "warp_A_count": np.full(FRAME_SHAPE, 2, np.int32),
        "warp_B_count": np.full(FRAME_SHAPE, 2, np.int32),
        "n_images": 2,
        "n_win_x": 3,
        "n_win_y": 3,
    }
    metadata = {
        "smoothed_predictor": np.full((3, 3, 2), 0.5, np.float32),
        "padded_predictor": np.full((5, 5, 2), 0.5, np.float32),
        "vector_mask": np.zeros((3, 3), bool),
        "n_pre": (1, 1),
        "n_post": (1, 1),
        "first_pair_A": image,
        "first_pair_B": image,
    }
    merged = reduce_ensemble_results(dict(sums), {**sums, **metadata})
    for key, value in metadata.items():
        assert merged[key] is value, key
    assert merged["n_images"] == 4
    assert np.all(merged["warp_A_count"] == 4) and np.all(merged["warp_B_count"] == 4)


def test_ensemble_pass_2_without_its_smoothed_predictor_raises(
    tmp_path, monkeypatch, threads_client
):
    """The accumulator used to warn and save pass 2's residual displacements as
    if absolute when no smoothed predictor reached it."""
    from pivtools_cli.processing import dask_pipeline

    cfg = _make_config(tmp_path)
    ensemble = _import_ensemble_entry(tmp_path, monkeypatch)
    real = dask_pipeline.correlate_worker_batches

    def predictor_lost(**kwargs):
        result = real(**kwargs)
        if kwargs["pass_idx"] > 0:
            result.pop("smoothed_predictor")
        return result

    monkeypatch.setattr(ensemble, "correlate_worker_batches", predictor_lost)
    with pytest.raises(ValueError, match=r"Pass 2: no smoothed predictor"):
        ensemble.run_ensemble_piv(
            config=cfg,
            client=threads_client,
            camera_num=1,
            source_path=cfg.source_paths[0],
            output_path=tmp_path / "ensemble_out",
            base_path=cfg.base_paths[0],
        )
