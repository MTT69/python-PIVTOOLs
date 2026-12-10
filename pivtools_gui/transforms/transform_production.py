#!/usr/bin/env python3
"""
transform_production.py

Production module for applying geometric transformations to PIV vector fields.
- Supports YAML config or hardcoded variables for CLI use
- Transforms PIV vector files and coordinates
- Does NOT transform statistics files (user must recalculate)
- Uses per-camera transform configuration
- Can be run from command line or called from GUI

Pattern matches: planar_calibration_production.py
"""

import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from pivtools_core.config import Config, get_config
from pivtools_core.paths import list_vector_files
from pivtools_gui.utils.worker_pool import get_max_workers, worker_initializer

from .transform_operations import (
    apply_transformation_to_coordinates,
    apply_transformation_to_piv_result,
    compose_into_grid_record,
    coordinate_runs_with_data,
    load_mat_for_transform,
    load_required_coords_for_transform,
    mat_dict_to_saveable,
    require_current_transform_rules,
    save_mat_from_transform,
    simplify_transformations,
    stamp_transform_rules,
    transformed_coords_to_saveable,
)

# ===================== CONFIGURATION =====================

# BASE_DIR: Root directory containing PIV data
BASE_DIR = "/path/to/experiment"

# CAMERA TRANSFORMS: Per-camera transformation operations
# These will be simplified before application
CAMERA_TRANSFORMS = {
    1: ["flip_ud"],
    2: ["rotate_90_cw"],
}

# DATA TYPE
TYPE_NAME = "instantaneous"
USE_MERGED = False

# USE_CONFIG_DIRECTLY: If True, load settings from config.yaml
USE_CONFIG_DIRECTLY = True

# LOGGING SETUP
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ===================== HELPER FUNCTIONS =====================


def get_data_dir(
    base_dir: Path,
    num_frame_pairs: int,
    camera: int,
    type_name: str,
    use_merged: bool,
    use_stereo: bool = False,
    stereo_camera_pair: Optional[tuple] = None,
) -> Path:
    """Build path to calibrated PIV data directory."""
    num_str = str(num_frame_pairs)
    if use_stereo:
        if stereo_camera_pair is None:
            raise ValueError("stereo_camera_pair required when use_stereo=True")
        cam_pair_str = f"Cam{stereo_camera_pair[0]}_Cam{stereo_camera_pair[1]}"
        return base_dir / "stereo_calibrated" / num_str / cam_pair_str / type_name
    elif use_merged:
        return (
            base_dir
            / "calibrated_piv"
            / num_str
            / "merged"
            / f"Cam{camera}"
            / type_name
        )
    else:
        return base_dir / "calibrated_piv" / num_str / f"Cam{camera}" / type_name


# ===================== PROCESSOR CLASS =====================


class TransformProcessor:
    """
    Production class for applying transformations to PIV data.

    Designed for:
    - GUI integration with progress callbacks
    - Command-line execution via __main__
    - Per-camera transform configuration from YAML

    NOTE: This processor does NOT transform statistics files.
    Users must manually recalculate statistics after applying transforms.
    """

    def __init__(
        self,
        base_dir: Path,
        camera_transforms: Dict[int, List[str]],
        type_name: str = "instantaneous",
        use_merged: bool = False,
        use_stereo: bool = False,
        stereo_camera_pair: Optional[tuple] = None,
        config: Optional[Config] = None,
    ):
        """
        Initialize the transform processor.

        Parameters
        ----------
        base_dir : Path
            Base directory containing PIV data
        camera_transforms : dict
            Dictionary mapping camera numbers to transform lists
        type_name : str
            Data type ('instantaneous', 'ensemble')
        use_merged : bool
            Whether to transform merged data
        use_stereo : bool
            Whether to transform stereo data
        stereo_camera_pair : tuple, optional
            Camera pair (cam1, cam2) for stereo paths
        config : Config, optional
            Config object for accessing settings
        """
        self.base_dir = Path(base_dir)
        self.type_name = type_name
        self.use_merged = use_merged
        self.use_stereo = use_stereo
        self.stereo_camera_pair = stereo_camera_pair
        self._config = config or get_config()

        # Simplify transforms before storing
        self.camera_transforms = {}
        for cam, ops in camera_transforms.items():
            simplified = simplify_transformations(ops)
            if simplified:  # Only store non-empty
                self.camera_transforms[cam] = simplified

        logger.info(f"Simplified transforms: {self.camera_transforms}")

    def process_camera(
        self,
        camera: int,
        progress_callback: Optional[Callable[[Dict], None]] = None,
    ) -> Dict:
        """
        Apply transformations to a single camera's data.

        Transforms:
        - Vector files in calibrated_piv/{N}/Cam{camera}/{type}/
        - Coordinates in coordinates.mat

        Does NOT transform statistics files.

        Parameters
        ----------
        camera : int
            Camera number (1-based)
        progress_callback : callable, optional
            Progress callback function

        Returns
        -------
        dict
            Result with success, transformed_files, elapsed_time, error
        """
        start_time = time.time()

        transforms = self.camera_transforms.get(camera, [])
        if not transforms:
            return {
                "success": True,
                "message": f"No transforms configured for camera {camera}",
                "transformed_files": 0,
            }

        logger.info(f"Processing camera {camera} with transforms: {transforms}")

        try:
            data_dir = get_data_dir(
                self.base_dir,
                self._config.num_frame_pairs,
                camera,
                self.type_name,
                self.use_merged,
                self.use_stereo,
                self.stereo_camera_pair,
            )

            if not data_dir.exists():
                return {
                    "success": False,
                    "error": f"Data directory not found: {data_dir}",
                }

            # Build file list from config vector_format
            if self.type_name == "ensemble":
                ensemble_file = data_dir / "ensemble_result.mat"
                vector_files = [ensemble_file] if ensemble_file.exists() else []
            else:
                vector_files = list_vector_files(
                    data_dir,
                    self._config.vector_format,
                    self._config.num_frame_pairs,
                )

            total_files = len(vector_files)
            processed_files = 0

            # Transform coordinates first (once), before any vector file.
            coords_file, coords_mat = load_required_coords_for_transform(data_dir)
            require_current_transform_rules(coords_mat, coords_file)
            logger.info("Transforming coordinates...")
            coords = coords_mat["coordinates"]
            coord_runs = coordinate_runs_with_data(coords)
            for trans in transforms:
                if isinstance(coords, np.ndarray) and coords.dtype == object:
                    for run_idx in range(coords.size):
                        apply_transformation_to_coordinates(coords, run_idx + 1, trans)
                else:
                    apply_transformation_to_coordinates(coords, 1, trans)
            compose_into_grid_record(coords_mat, coords_file, coord_runs, transforms)
            save_mat_from_transform(
                coords_file, transformed_coords_to_saveable(coords_mat)
            )
            logger.info("Coordinates transformed.")

            # Transform vector files in parallel. Files a worker reports as not
            # written, with why; the camera fails naming them.
            not_written: List[str] = []
            num_workers = get_max_workers(len(vector_files))

            with ProcessPoolExecutor(
                max_workers=num_workers, initializer=worker_initializer
            ) as executor:
                futures = {}
                for mat_file in vector_files:
                    future = executor.submit(
                        _transform_vector_file_worker,
                        str(mat_file),
                        transforms,
                    )
                    futures[future] = mat_file

                for future in as_completed(futures):
                    reason = future.result()
                    if reason is None:
                        processed_files += 1
                    else:
                        not_written.append(f"{futures[future]} ({reason})")
                    if progress_callback:
                        progress = (
                            int(processed_files / total_files * 100)
                            if total_files > 0
                            else 100
                        )
                        progress_callback(
                            {
                                "progress": progress,
                                "processed_files": processed_files,
                                "total_files": total_files,
                            }
                        )

            elapsed_time = time.time() - start_time
            if not_written:
                return {
                    "success": False,
                    "error": f"{len(not_written)} of {total_files} files were not "
                    f"transformed: {', '.join(sorted(not_written))}",
                    "elapsed_time": elapsed_time,
                }

            return {
                "success": True,
                "camera": camera,
                "transforms": transforms,
                "transformed_files": processed_files,
                "total_files": total_files,
                "elapsed_time": elapsed_time,
            }

        except Exception as e:
            logger.exception(f"Error processing camera {camera}: {e}")
            return {
                "success": False,
                "error": str(e),
                "elapsed_time": time.time() - start_time,
            }

    def process_all_cameras(
        self,
        progress_callback: Optional[Callable[[Dict], None]] = None,
    ) -> Dict:
        """Process all cameras with configured transforms."""
        results = {}
        total_cameras = len(self.camera_transforms)

        for idx, camera in enumerate(self.camera_transforms.keys()):
            logger.info(f"Processing camera {camera} ({idx + 1}/{total_cameras})")

            result = self.process_camera(camera, None)
            results[camera] = result

            if progress_callback:
                progress_callback(
                    {
                        "progress": int((idx + 1) / total_cameras * 100),
                        "current_camera": camera,
                        "processed_cameras": idx + 1,
                        "total_cameras": total_cameras,
                    }
                )

        return {
            "success": all(r.get("success", False) for r in results.values()),
            "camera_results": results,
        }


def _transform_vector_file_worker(
    mat_file_path: str, transforms: List[str]
) -> Optional[str]:
    """Transform one vector file in place, in a worker process.

    Every run with vectors gets ``transforms``; any transform the viewer left pending
    on the file, and its backup, is dropped, since the file now holds the configured
    list applied whole.

    Returns:
        None once the file is written; otherwise why it was not, as
        "ExceptionType: message" (refused by ``require_current_transform_rules`` or
        for a field no rule covers, or not readable or writable). A refused file is
        left as it was.
    """
    # Import inside worker for multiprocessing compatibility
    from pivtools_core.vector_loading import is_run_valid

    mat_file = Path(mat_file_path)
    try:
        mat = load_mat_for_transform(mat_file)
        require_current_transform_rules(mat, mat_file)
        result_key = next(
            (k for k in ("ensemble_result", "piv_result") if k in mat), None
        )
        if result_key is None:
            raise ValueError(f"{mat_file} holds no piv_result or ensemble_result")

        piv_result = mat[result_key]
        runs = (
            piv_result
            if isinstance(piv_result, np.ndarray) and piv_result.dtype == object
            else [piv_result]
        )
        for pr in runs:
            if is_run_valid(pr, fields=("ux",), require_2d=False, reject_all_nan=True):
                for trans in transforms:
                    apply_transformation_to_piv_result(pr, trans)

        for key in ("pending_transformations", f"{result_key}_original"):
            mat.pop(key, None)
        stamp_transform_rules(mat)
        save_mat_from_transform(mat_file, mat_dict_to_saveable(mat))
        return None

    except Exception as e:  # a worker process: the reason goes back to the caller
        logger.error(f"Error transforming {mat_file_path}: {e}")
        return f"{type(e).__name__}: {e}"


# ===================== CLI ENTRY POINT =====================

if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("Transform Production - Starting")
    logger.info("=" * 60)

    if USE_CONFIG_DIRECTLY:
        logger.info("Loading settings from config.yaml")
        config = get_config()

        camera_transforms = config.transforms_cameras
        type_name = config.transforms_type_name

        if not camera_transforms:
            logger.error("No transforms configured. Add transforms to config.yaml.")
            exit(1)

        # Loop through active_paths for batch processing
        active_paths = config.active_paths
        logger.info(f"Processing {len(active_paths)} active path(s)")
        logger.info(f"Camera transforms: {camera_transforms}")
        logger.info(f"Type: {type_name}")

        results = []
        for path_idx in active_paths:
            base_dir = config.base_paths[path_idx]
            logger.info("")
            logger.info("=" * 40)
            logger.info(f"Path {path_idx + 1}/{len(active_paths)}: {base_dir}")
            logger.info("=" * 40)

            processor = TransformProcessor(
                base_dir=base_dir,
                camera_transforms=camera_transforms,
                type_name=type_name,
                use_merged=USE_MERGED,
                config=config,
            )

            result = processor.process_all_cameras()
            result["path_idx"] = path_idx
            result["base_dir"] = str(base_dir)
            results.append(result)

            if result["success"]:
                for cam, res in result["camera_results"].items():
                    logger.info(
                        f"  Camera {cam}: {res.get('transformed_files', 0)} files"
                    )
            else:
                logger.error(f"Path {path_idx + 1}: FAILED")
                for cam, res in result["camera_results"].items():
                    if not res.get("success"):
                        logger.error(f"    Camera {cam}: {res.get('error')}")

        # Summary
        logger.info("")
        logger.info("=" * 60)
        logger.info("SUMMARY")
        logger.info("=" * 60)
        success_count = sum(1 for r in results if r["success"])
        for r in results:
            status = "OK" if r["success"] else "FAILED"
            logger.info(f"  Path {r['path_idx'] + 1}: {status}")
        logger.info(f"Total: {success_count}/{len(results)} paths succeeded")
        logger.info("")
        logger.info("NOTE: Statistics files were NOT transformed.")
        logger.info("Please recalculate statistics if needed.")

        all_success = all(r["success"] for r in results)
        exit(0 if all_success else 1)
    else:
        logger.info("Using hardcoded settings")
        config = get_config()

        base_dir = BASE_DIR
        camera_transforms = CAMERA_TRANSFORMS
        type_name = TYPE_NAME

        logger.info(f"Base dir: {base_dir}")
        logger.info(f"Camera transforms: {camera_transforms}")
        logger.info(f"Type: {type_name}")

        if not camera_transforms:
            logger.error("No transforms configured. Set CAMERA_TRANSFORMS.")
            exit(1)

        processor = TransformProcessor(
            base_dir=base_dir,
            camera_transforms=camera_transforms,
            type_name=type_name,
            use_merged=USE_MERGED,
            config=config,
        )

        result = processor.process_all_cameras()

        logger.info("=" * 60)
        if result["success"]:
            logger.info("Transformation completed successfully")
            for cam, res in result["camera_results"].items():
                logger.info(
                    f"  Camera {cam}: {res.get('transformed_files', 0)} files in {res.get('elapsed_time', 0):.2f}s"
                )
            logger.info("")
            logger.info("NOTE: Statistics files were NOT transformed.")
            logger.info("Please recalculate statistics if needed.")
        else:
            logger.error("Transformation failed for some cameras")
            for cam, res in result["camera_results"].items():
                if not res.get("success"):
                    logger.error(f"  Camera {cam}: {res.get('error')}")

        exit(0 if result["success"] else 1)
