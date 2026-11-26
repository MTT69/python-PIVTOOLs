import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
from dask import array as da

from pivtools_cli.piv.piv_backend.factory import make_correlator_backend
from pivtools_cli.piv.piv_result import PIVResult
from pivtools_cli.piv.save_results import (
    save_corr_plane_dump,
    save_piv_result_distributed,
)
from pivtools_core.config import Config
from pivtools_core.run_errors import EmptyVectorFieldError


def _batch_policy(config: Config) -> int:
    if config.backend == "gpu":
        # Batch memory is about batch_size x H x W x bytes_per_pixel x intermediates,
        # and must stay below GPU RAM times a safety factor.
        return 8  # e.g. start with 8 and tune
    else:
        return 1


def _process_and_save_batch(
    image_batch: da.Array,
    start_img_idx: int,
    config: Config,
    scattered_masks,
    scattered_valid,
    scattered_cache,
    output_path: Path,
    runs_to_save: Optional[List[int]],
    vector_format: str,
) -> str:
    """
    Combined PIV processing and saving for a single image pair.

    This function is designed to be called via client.map() for efficient
    batch submission of tasks. It combines PIV computation and saving into
    a single atomic operation to reduce task graph complexity.

    Parameters
    ----------
    image_pair : da.Array
        Dask array slice of shape (2, H, W) containing one image pair.
    frame_number : int
        Frame number (1-based) for output filename.
    config : Config
        Configuration object.
    scattered_masks : Future or None
        Scattered reference to vector masks.
    scattered_valid : Future or None
        Scattered reference to the camera's pixel validity map (True = data),
        None without a pixel mask.
    scattered_cache : Future
        Scattered reference to correlator cache.
    output_path : Path
        Directory where .mat file will be saved.
    runs_to_save : Optional[List[int]]
        List of pass indices (0-based) to save.
    vector_format : str
        Format string for output filenames.

    Returns
    -------
    str
        Path to the saved file.
    """
    # Process PIV. The correlator names a pair by its slot in the batch; only
    # here is the batch's first pair number known.
    try:
        piv_results = _piv_inst_batch(
            image_batch, config, scattered_masks, scattered_valid, scattered_cache
        )
    except EmptyVectorFieldError as exc:
        raise exc.with_pair(start_img_idx) from exc

    # Save immediately to avoid accumulating results in memory
    saved_paths = []
    for i, piv_result in enumerate(piv_results):
        img_idx = start_img_idx + i
        path = save_piv_result_distributed(
            piv_result,
            output_path,
            img_idx,
            runs_to_save,
            vector_format,
            save_mode=config.instantaneous_save_mode,
            do_compression=config.instantaneous_save_compression,
        )
        saved_paths.append(path)

        if config.dump_correlation_planes:
            save_corr_plane_dump(piv_result, output_path, img_idx, vector_format)
            # Free the plane payloads before the next pair is processed
            for pass_result in piv_result.passes:
                pass_result.debug_dump = None

    return saved_paths


def _piv_inst_batch(
    image_block: da.Array,
    config: Config,
    vector_masks: Optional[List[np.ndarray]],
    pixel_valid: Optional[np.ndarray],
    correlator_cache: dict,
) -> PIVResult:
    try:
        # Handle both Dask arrays and numpy arrays
        if hasattr(image_block, "compute"):
            image_block = image_block.compute()

        logging.debug(
            f"Starting PIV processing for image block with shape {image_block.shape}"
        )
        correlator = make_correlator_backend(config, precomputed_cache=correlator_cache)
        piv_results = correlator.correlate_batch(
            image_block,
            config=config,
            vector_masks=vector_masks,
            pixel_valid=pixel_valid,
        )
    except EmptyVectorFieldError:
        # Expected failure: the caller names the pair, the client reports it.
        raise
    except Exception as e:
        # Fail visibly: a single PIVResult here violates the list contract the
        # caller iterates over (piv.py:_process_and_save_batch), which previously
        # masked the real error as "'PIVResult' object is not iterable". Surface
        # the actual exception (e.g. the native warp access violation) instead.
        logging.error(f"PIV processing failed: {str(e)}", exc_info=True)
        raise
    return piv_results
