"""
Dask-Native Instantaneous PIV Processing

Entry point for instantaneous PIV with true Dask patterns:
- rechunk: Group images for batched processing
- map_blocks: Apply filters lazily per-chunk
- sliding window: Parallel I/O with bounded memory
- submit: One task per chunk for correlation

Usage:
    python -m pivtools_core.instantaneous

config.yaml is read by :func:`main`, not at import, so a refused file is reported
by the run that needs it.
"""

import gc
import logging
import os
import signal
import sys
import time
from pathlib import Path
from typing import List, Optional

from dask.distributed import Client, as_completed

from pivtools_cli.piv.piv_backend.factory import make_correlator_backend
from pivtools_cli.piv.save_results import save_coordinates_from_config_distributed
from pivtools_cli.piv_cluster.cluster import (
    naming_worker_death,
    shutdown_cluster,
    start_cluster,
)
from pivtools_cli.processing.dask_pipeline import (
    correlate_and_save_batch,
    create_filter_pipeline,
    scatter_immutable_data,
)
from pivtools_cli.processing.unique_scatter import scatter_unique
from pivtools_core.config import Config
from pivtools_core.image_handling.load_images import (
    compute_vector_mask,
    load_images,
    load_mask_for_camera,
)
from pivtools_core.run_errors import run_as_script
from pivtools_core.run_manifest import (
    RunUnit,
    code_identity,
    fail_current_unit,
    plan_run_units,
    preflight,
    refuse_overlong_output_paths,
    run_units,
)
from pivtools_core.validation import (
    log_validation_result,
    validate_config,
)

logger = logging.getLogger(__name__)


def process_instantaneous_sliding_window(
    client,
    images,
    num_chunks,
    scattered_config,
    scattered,
    output_path,
    config,
):
    """
    Process instantaneous PIV using sliding window.

    Unlike ensemble, no accumulation chain - tasks are independent.
    Can process in any order using as_completed().

    Memory: ~2 batches per worker (bounded)
    I/O: Parallel (max_in_flight concurrent disk reads)
    """

    num_workers = config.dask_workers_per_node
    max_in_flight_per_worker = config.dask_max_in_flight_per_worker
    max_in_flight = min(num_workers * max_in_flight_per_worker, num_chunks)

    pending = {}  # correlation Future -> chunk_idx
    next_to_submit = 0
    all_saved_paths = []
    completed_count = 0
    last_reported_pct = -1  # Track last reported percentage to avoid duplicates

    logger.info(
        f"  Sliding window: {num_workers} workers x {max_in_flight_per_worker} per worker "
        f"= {max_in_flight} max_in_flight ({num_chunks} chunks total)"
    )

    # Fill initial window (NO worker pinning → parallel I/O!)
    while next_to_submit < min(max_in_flight, num_chunks):
        # Calculate frame number for this chunk
        chunk_start = sum(images.chunks[0][:next_to_submit])

        # Submit filter (parallel I/O - no worker pinning)
        filter_future = client.compute(images.blocks[next_to_submit])

        corr_future = client.submit(
            correlate_and_save_batch,
            filter_future,
            chunk_start + 1,  # 1-indexed frame number
            scattered_config,
            scattered["cache"],
            scattered["masks"],
            scattered["valid"],
            output_path,
            config.instantaneous_runs_0based,
            config.vector_format,
            pure=False,
        )
        pending[corr_future] = next_to_submit
        next_to_submit += 1

    logger.info(
        f"  Initial window filled: {len(pending)}/{max_in_flight} tasks in flight"
    )

    # Process as tasks complete (any order is fine for instantaneous)
    ac = as_completed(list(pending.keys()))
    for completed in ac:
        try:
            saved_paths = completed.result()
        except BaseException:
            # The unit has failed; drop its queued work so the next unit does not
            # wait behind it. A task already executing on a worker still runs to
            # its end (Dask cannot interrupt a running task). A failed cancel must
            # not replace the unit's own error, so it is logged and the original
            # error re-raised.
            try:
                client.cancel(list(pending.keys()), force=True)
            except Exception:
                logger.exception("Cancelling the failed unit's queued work failed")
            raise
        all_saved_paths.extend(saved_paths)

        del pending[completed]
        completed_count += 1

        # Submit replacement to keep window full
        if next_to_submit < num_chunks:
            chunk_start = sum(images.chunks[0][:next_to_submit])
            filter_future = client.compute(images.blocks[next_to_submit])
            corr_future = client.submit(
                correlate_and_save_batch,
                filter_future,
                chunk_start + 1,
                scattered_config,
                scattered["cache"],
                scattered["masks"],
                scattered["valid"],
                output_path,
                config.instantaneous_runs_0based,
                config.vector_format,
                pure=False,
            )
            pending[corr_future] = next_to_submit
            ac.add(corr_future)
            next_to_submit += 1

        # Progress logging - report each new percentage point
        current_pct = round((completed_count / num_chunks) * 100)
        if current_pct > last_reported_pct:
            logger.info(
                f"  Correlation progress: {current_pct}% ({len(pending)} in flight)"
            )
            last_reported_pct = current_pct

    return all_saved_paths


# Global references for clean shutdown
_client = None
_cluster = None
_shutdown_requested = False


def signal_handler(signum, frame):
    """Handle termination signals for clean shutdown."""
    global _shutdown_requested
    _shutdown_requested = True
    sig_name = (
        signal.Signals(signum).name if hasattr(signal, "Signals") else str(signum)
    )
    logger.info(f"Received signal {sig_name}, initiating clean shutdown...")
    print(f"\n[CANCELLED] Received signal {sig_name}, shutting down...", flush=True)
    # Before the teardown below ends the process: the unit in progress did not
    # finish, so its manifest must not stay 'running'.
    fail_current_unit(f"cancelled by signal {sig_name}")

    # Suppress noisy distributed logs during teardown
    import logging as _logging

    for name in [
        "distributed.worker",
        "distributed.scheduler",
        "distributed.nanny",
        "distributed.core",
        "distributed.comm",
        "distributed.comm.tcp",
        "distributed.batched",
        "tornado.application",
        "tornado.general",
    ]:
        _logging.getLogger(name).setLevel(_logging.CRITICAL)

    # Close Dask client and cluster if they exist
    try:
        if _client is not None:
            logger.info("Cancelling pending futures...")
            # Shutdown must continue even if the cancel fails (no futures, already
            # cancelled, scheduler gone), so the failure is only logged.
            try:
                _client.cancel(_client.futures, force=True)
            except Exception:
                logger.debug("Cancelling pending futures failed", exc_info=True)

            logger.info("Closing Dask client...")
            _client.close(timeout=5)
    except Exception as e:
        logger.warning(f"Error closing client: {e}")

    # Small delay to let workers finish cleanly
    import time as _time

    _time.sleep(0.5)

    try:
        if _cluster is not None:
            logger.info("Closing Dask cluster...")
            _cluster.close(timeout=5)
    except Exception as e:
        logger.warning(f"Error closing cluster: {e}")

    logger.info("Shutdown complete.")
    print("[CANCELLED] Shutdown complete.", flush=True)

    # Force exit to ensure all subprocesses terminate
    os._exit(1)


# Register signal handlers
signal.signal(signal.SIGTERM, signal_handler)
signal.signal(signal.SIGINT, signal_handler)


def run_instantaneous_piv(
    config: Config,
    client: Client,
    camera_num: int,
    source_path: Path,
    output_path: Path,
    base_path: Path,
    vector_masks: Optional[List] = None,
    pixel_mask: Optional = None,
) -> List[str]:
    """
    Run Dask-native instantaneous PIV processing for one camera.

    Flow:
    1. Save coordinates
    2. Load images (lazy, batch-sized chunks — no rechunk needed)
    3. Apply all filters via map_blocks
    4. Process using sliding window (parallel I/O with bounded memory)

    The coordinates come first: the window grid depends only on the config and
    the camera's image shape, so every folder a reader can open (the Run PIV live
    preview of this run, or a run that stopped part way) holds the grid its
    vectors sit on.

    Args:
        config: Configuration object
        client: Dask distributed client
        camera_num: Camera number to process
        source_path: Path to source images
        output_path: Path for output files
        base_path: Base path for intermediate outputs (e.g., filter debug)
        vector_masks: Pre-computed vector masks per pass
        pixel_mask: Pixel mask for preprocessing

    Returns:
        List of saved file paths
    """
    # 1. Save coordinates, before any pair is correlated
    logger.info("Saving coordinates...")
    temp_correlator = make_correlator_backend(config, camera=camera_num)
    correlator_cache = temp_correlator.get_cache_data()
    scattered_cache_for_coords = scatter_unique(
        client, correlator_cache, broadcast=True
    )

    coords_future = client.submit(
        save_coordinates_from_config_distributed,
        config,
        output_path,
        scattered_cache_for_coords,
        config.instantaneous_runs_0based,
    )
    coords_future.result()
    logger.info(f"  Coordinates saved to {output_path}")

    # 2. Load images (lazy, already batched — no rechunk needed)
    batch_size = config.batch_size
    logger.info(f"Loading images for camera {camera_num} (batch_size={batch_size})...")
    images = load_images(camera_num, config, source=source_path, batch_size=batch_size)
    logger.info(
        f"  Loaded: shape={images.shape}, {len(images.chunks[0])} chunks of size {images.chunks[0][0]}"
    )

    # 3. Scatter immutable data once
    logger.info("Scattering immutable data...")
    scattered = scatter_immutable_data(
        client, config, camera_num, vector_masks, pixel_mask, ensemble=False
    )

    # 4. Optional gain-normalisation pre-pass (two extra reads of the data)
    frame_gains = None
    if config.gain_normalisation:
        from pivtools_cli.preprocessing.gain_normalisation import (
            compute_and_save_frame_gains,
        )

        frame_gains = compute_and_save_frame_gains(
            images, pixel_mask, output_path, camera_num, source_path
        )

    # 5. Apply all filters via map_blocks
    logger.info("Creating filter pipeline...")
    # Pass base_path to save intermediate filter outputs when filters are configured
    save_intermediate = base_path if config.filters else None
    images = create_filter_pipeline(
        images,
        config,
        pixel_mask,
        save_intermediate_base=save_intermediate,
        frame_gains=frame_gains,
    )

    # 6. Process using sliding window for parallel I/O with bounded memory
    num_chunks = len(images.chunks[0])
    logger.info(f"Processing {num_chunks} chunks using sliding window...")

    # Scatter config once to avoid repeated serialization
    scattered_config = scatter_unique(client, config, broadcast=True)

    # Use sliding window: parallel I/O without loading all data into RAM
    all_saved_paths = process_instantaneous_sliding_window(
        client=client,
        images=images,
        num_chunks=num_chunks,
        scattered_config=scattered_config,
        scattered=scattered,
        output_path=output_path,
        config=config,
    )

    return all_saved_paths


def _require_all_vector_files(output_path: Path, config: Config) -> None:
    """The last check before a unit is marked complete: every pair has its file."""
    expected = [config.vector_format % i for i in range(1, config.num_frame_pairs + 1)]
    present = set(os.listdir(output_path))
    missing = [name for name in expected if name not in present]
    if missing:
        raise RuntimeError(
            f"{len(missing)} of {len(expected)} vector files missing in "
            f"{output_path} (first: {missing[:5]})"
        )


def main(overwrite: bool = False):
    """Main entry point for instantaneous PIV processing.

    Every unit (one dataset, one camera) gets a ``run_manifest.json``. Before the
    cluster starts, every unit's output folder is checked and a populated one is
    refused (``RunRefused``), unless ``overwrite`` clears them all first. A unit
    that fails is marked ``failed`` and the other units still run; the run then
    raises ``RunFailed`` naming every failed unit, so the process exits non-zero.

    Raises:
        ConfigRefused: config.yaml fails the schema (``ConfigSyntaxError`` when it
            is not valid YAML); nothing was run.
    """
    start_time = time.time()
    config = Config()
    # This process's own OpenMP/BLAS pool; each worker pins its own when the
    # cluster starts.
    os.environ["OMP_NUM_THREADS"] = str(config.omp_threads)

    # Validate configuration
    # Before the output folders are checked or (with overwrite) cleared, so a
    # removed option name refuses the run with nothing touched.
    is_valid, error_msg, warnings = validate_config(config, ("instantaneous",))
    log_validation_result(is_valid, error_msg, warnings, config)

    if not is_valid:
        sys.exit(1)

    units = plan_run_units(config, "instantaneous")
    refuse_overlong_output_paths(config, "instantaneous", units)
    code = code_identity()
    decisions = preflight(
        units,
        mode="instantaneous",
        resume_from_pass=0,
        overwrite=overwrite,
        num_passes=None,
        code=code,
    )

    # Set up environment
    os.environ["MALLOC_TRIM_THRESHOLD_"] = "0"
    worker_omp_threads = str(config.omp_threads)

    global _client, _cluster

    try:
        # Start Dask cluster
        logger.info("Starting Dask cluster...")
        cluster, client = start_cluster(
            config=config,
            worker_omp_threads=worker_omp_threads,
        )
        _cluster = cluster
        _client = client
        logger.info("Dask cluster started successfully")
        print(f"Dask dashboard available at: {client.dashboard_link}", flush=True)
        if config.open_dashboard:
            import webbrowser

            webbrowser.open(client.dashboard_link)

        # Log worker info
        info = client.scheduler_info()
        for w, meta in info["workers"].items():
            logger.info(f"Worker {w}: pid={meta.get('pid')}, host={meta.get('host')}")

        # Generate run timestamp for config traceability
        from datetime import datetime

        run_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

        logger.info("")
        logger.info("=" * 80)
        logger.info("INSTANTANEOUS PIV PROCESSING (DASK-NATIVE)")
        logger.info(
            f"Processing {len(config.active_paths)} path(s), "
            f"{len(config.camera_numbers)} camera(s)"
        )
        logger.info("=" * 80)

        def save_snapshot(unit: RunUnit) -> Path:
            """Save the timestamped config copy of the unit's dataset."""
            snapshot = config.save_timestamped_copy(
                unit.base_path, timestamp=run_timestamp
            )
            logger.info(f"Config saved to: {snapshot}")
            logger.info("")
            position = config.active_paths.index(unit.path_idx) + 1
            logger.info(f"PATH SET {position} of {len(config.active_paths)}")
            logger.info(f"  Source: {unit.source_path}")
            logger.info(f"  Base: {unit.base_path}")
            return snapshot

        def process_unit(unit: RunUnit) -> None:
            """One camera of one dataset, ending with its completeness check."""
            camera_num = unit.camera
            output_path = unit.output_path
            logger.info("")
            logger.info(f"Processing camera {camera_num}...")

            # Load mask
            mask = load_mask_for_camera(
                camera_num, config, source_path_idx=unit.path_idx
            )

            # Compute vector masks
            vector_masks = None
            if config.masking_enabled and mask is not None:
                logger.info("Computing vector masks...")
                vector_masks = compute_vector_mask(
                    mask, config, camera_num, ensemble=False
                )
                logger.info(f"  Vector masks: {len(vector_masks)} passes")

            # Run PIV
            logger.info("=" * 60)
            logger.info(f"INSTANTANEOUS PIV: Camera {camera_num}")
            logger.info(f"  Image files: {config.num_images}")
            logger.info(f"  Frame pairs: {config.num_frame_pairs}")
            logger.info(f"  Batch size: {config.batch_size}")
            logger.info(f"  Output: {output_path}")
            logger.info("=" * 60)

            with naming_worker_death(unit.label):
                saved_paths = run_instantaneous_piv(
                    config=config,
                    client=client,
                    camera_num=camera_num,
                    source_path=unit.source_path,
                    output_path=output_path,
                    base_path=unit.base_path,
                    vector_masks=vector_masks,
                    pixel_mask=mask,
                )
            _require_all_vector_files(output_path, config)
            logger.info("")
            logger.info("=" * 60)
            logger.info(f"INSTANTANEOUS PIV COMPLETE: {len(saved_paths)} results saved")
            logger.info("=" * 60)

            # Clean up (local only — gc.collect on workers historically caused SIGSEGV (attributed to FFTW plan teardown; FFTW is gone and this is unverified against the codelet engine — guard retained))
            gc.collect()

        # A unit's failure is recorded and the remaining units still run; the run
        # then raises RunFailed naming every failure.
        run_units(
            units,
            decisions,
            mode="instantaneous",
            n_pairs=config.num_frame_pairs,
            run_id=run_timestamp,
            resume_from_pass=0,
            code=code,
            save_snapshot=save_snapshot,
            process_unit=process_unit,
            stop_requested=lambda: _shutdown_requested,
        )

    # A failure outside a unit (cluster start, a manifest write) stops the run and
    # propagates after the cluster is shut down, so the process exits non-zero
    # with the message (the CLI wrapper prints it; a script run prints the
    # failure line the GUI reads, then the traceback).
    finally:
        shutdown_cluster(_client, _cluster)

        end_time = time.time()
        elapsed = end_time - start_time

        if _shutdown_requested:
            print(f"[CANCELLED] Run cancelled after {elapsed:.2f} seconds", flush=True)
        else:
            print(f"Total elapsed time: {elapsed:.2f} seconds", flush=True)


if __name__ == "__main__":
    run_as_script(main)
