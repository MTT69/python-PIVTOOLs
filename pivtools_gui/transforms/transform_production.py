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

from pivtools_core.config import Config, get_config
from pivtools_core.paths import get_data_paths, list_vector_files
from pivtools_gui.utils.worker_pool import get_max_workers, worker_initializer

from .transform_operations import (
    PENDING_KEY,
    apply_transformation_to_coordinates,
    compose_into_grid_record,
    coordinate_runs_with_data,
    load_mat_for_transform,
    load_required_coords_for_transform,
    mat_dict_to_saveable,
    refused_frames,
    require_current_transform_rules,
    restore_original_coordinates,
    restore_original_frame,
    result_key_of,
    save_mat_from_transform,
    simplify_transformations,
    stamp_transform_rules,
    transform_result_runs,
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

    def _data_dir(self, camera: int) -> Path:
        """The result tree to transform, where the writers put it
        (:func:`get_data_paths`; the Merged tree is the vector merger's)."""
        return get_data_paths(
            base_dir=self.base_dir,
            num_frame_pairs=self._config.num_frame_pairs,
            cam=camera,
            type_name=self.type_name,
            use_merged=self.use_merged,
            use_stereo=self.use_stereo,
            stereo_camera_pair=self.stereo_camera_pair,
        )["data_dir"]

    def merged_transforms(self) -> List[str]:
        """The one list the Merged tree is transformed with.

        The Merged tree is one tree for all cameras, so the cameras holding a list
        must hold the same one; cameras with none are passed over.

        Raises:
            ValueError: the cameras hold different lists, naming each.
        """
        lists = {tuple(ops) for ops in self.camera_transforms.values()}
        if len(lists) > 1:
            held = "; ".join(
                f"camera {cam}: {', '.join(ops)}"
                for cam, ops in sorted(self.camera_transforms.items())
            )
            raise ValueError(
                "the Merged tree is one tree for all cameras, so it takes one list "
                f"of transforms, but the cameras hold different lists ({held})"
            )
        return list(lists.pop()) if lists else []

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

        Raises
        ------
        ValueError
            The processor is for the Merged tree, which :meth:`process_merged`
            transforms once for all cameras.
        """
        if self.use_merged:
            raise ValueError(
                "the Merged tree is one tree for all cameras: transform it with "
                "process_merged, not per camera"
            )
        transforms = self.camera_transforms.get(camera, [])
        if not transforms:
            return {
                "success": True,
                "message": f"No transforms configured for camera {camera}",
                "transformed_files": 0,
            }

        logger.info(f"Processing camera {camera} with transforms: {transforms}")
        result = self._transform_tree(
            self._data_dir(camera), transforms, f"camera {camera}", progress_callback
        )
        if result["success"]:
            result["camera"] = camera
        return result

    def process_merged(
        self,
        progress_callback: Optional[Callable[[Dict], None]] = None,
    ) -> Dict:
        """Apply the transformations to the Merged tree, once for all cameras.

        Transforms the vector files and coordinates.mat in the tree the vector
        merger writes, calibrated_piv/{N}/Merged/{type}/, with
        :meth:`merged_transforms`. Does NOT transform statistics files.

        Returns
        -------
        dict
            Result with success, transformed_files, elapsed_time, error

        Raises
        ------
        ValueError
            The processor is not for the Merged tree.
        """
        if not self.use_merged:
            raise ValueError(
                "process_merged transforms the Merged tree; this processor was made "
                "for the per-camera trees (use_merged=False)"
            )
        try:
            transforms = self.merged_transforms()
        except ValueError as e:
            return {"success": False, "error": str(e)}
        if not transforms:
            return {
                "success": True,
                "message": "No transforms configured for the Merged tree",
                "transformed_files": 0,
            }
        logger.info(f"Processing the Merged tree with transforms: {transforms}")
        camera = next(iter(self.camera_transforms))
        return self._transform_tree(
            self._data_dir(camera), transforms, "the Merged tree", progress_callback
        )

    def _transform_tree(
        self,
        data_dir: Path,
        transforms: List[str],
        label: str,
        progress_callback: Optional[Callable[[Dict], None]],
    ) -> Dict:
        """Transform the coordinates and every vector file of one result tree.

        Returns
        -------
        dict
            Result with success, transforms, transformed_files, total_files,
            elapsed_time; error (naming the files not written) when it fails.
        """
        start_time = time.time()
        try:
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

            # The coordinates are read and checked first, and every vector file is
            # checked in memory: a file refused on its own stops the tree before
            # anything is written. coordinates.mat is written last, once every
            # vector file is, so a failed write never leaves the coordinates
            # transformed over vectors that are not.
            coords_file, coords_mat = load_required_coords_for_transform(data_dir)
            require_current_transform_rules(coords_mat, coords_file)
            refused = refused_frames(
                _transform_vector_file_worker,
                [(f, (str(f), transforms)) for f in vector_files],
            )
            if refused:
                return {
                    "success": False,
                    "error": f"{len(refused)} of {total_files} files would be "
                    f"refused, so nothing was transformed: {', '.join(refused)}",
                    "elapsed_time": time.time() - start_time,
                }

            # Transform vector files in parallel. Files a worker reports as not
            # written, with why; the tree fails naming them.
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
                    f"transformed: {', '.join(sorted(not_written))}. "
                    f"{coords_file} was left as it was.",
                    "elapsed_time": elapsed_time,
                }

            # The configured list is applied to the coordinates from before any
            # viewer transform, as it is to each vector file.
            restore_original_coordinates(coords_mat)
            coords = coords_mat["coordinates"]
            coord_runs = coordinate_runs_with_data(coords)
            for trans in transforms:
                for run_idx in coord_runs:
                    apply_transformation_to_coordinates(coords, run_idx + 1, trans)
            compose_into_grid_record(coords_mat, coords_file, coord_runs, transforms)
            save_mat_from_transform(
                coords_file, transformed_coords_to_saveable(coords_mat)
            )

            return {
                "success": True,
                "transforms": transforms,
                "transformed_files": processed_files,
                "total_files": total_files,
                "elapsed_time": time.time() - start_time,
            }

        except Exception as e:
            logger.exception(f"Error transforming {label}: {e}")
            return {
                "success": False,
                "error": str(e),
                "elapsed_time": time.time() - start_time,
            }

    def process_all_cameras(
        self,
        progress_callback: Optional[Callable[[Dict], None]] = None,
    ) -> Dict:
        """Process each camera's tree with its configured transforms. Not for the
        Merged tree (:meth:`process_camera` refuses it)."""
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

    def process_trees(self) -> Dict:
        """Transform every tree this processor is for: the Merged tree once
        (:meth:`process_merged`), or each configured camera's tree
        (:meth:`process_all_cameras`).

        Returns
        -------
        dict
            ``success`` and ``tree_results``, each tree's result by its name
            ("Merged" or "Camera k").
        """
        if self.use_merged:
            tree_results = {"Merged": self.process_merged()}
        else:
            tree_results = {
                f"Camera {cam}": res
                for cam, res in self.process_all_cameras()["camera_results"].items()
            }
        return {
            "success": all(r.get("success", False) for r in tree_results.values()),
            "tree_results": tree_results,
        }


def _transform_vector_file_worker(
    mat_file_path: str, transforms: List[str], write: bool = True
) -> Optional[str]:
    """Transform one vector file in place, in a worker process.

    The configured list is applied to the file's data from before any viewer
    transform: a frame the viewer transformed is first put back from its backup, so
    the list is applied once. Every run with vectors gets ``transforms``; the
    viewer's pending list and backup are dropped, since the file now holds the
    configured list applied whole.

    Args:
        mat_file_path: The vector file.
        transforms: The transformations, in order.
        write: False to check the file only: everything is done in memory and
            nothing is saved (``refused_frames``).

    Returns:
        None once the file is written (or, with ``write`` False, would be);
        otherwise why it was not, as "ExceptionType: message" (refused by
        ``require_current_transform_rules`` or for a field no rule covers, or not
        readable or writable). A refused file is left as it was.
    """
    mat_file = Path(mat_file_path)
    try:
        mat = load_mat_for_transform(mat_file)
        require_current_transform_rules(mat, mat_file)
        if not any(k in mat for k in ("ensemble_result", "piv_result")):
            raise ValueError(f"{mat_file} holds no piv_result or ensemble_result")
        restore_original_frame(mat)
        mat.pop(PENDING_KEY, None)
        transform_result_runs(mat[result_key_of(mat)], transforms)
        if write:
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

            result = processor.process_trees()
            result["path_idx"] = path_idx
            result["base_dir"] = str(base_dir)
            results.append(result)

            if result["success"]:
                for tree, res in result["tree_results"].items():
                    logger.info(f"  {tree}: {res.get('transformed_files', 0)} files")
            else:
                logger.error(f"Path {path_idx + 1}: FAILED")
                for tree, res in result["tree_results"].items():
                    if not res.get("success"):
                        logger.error(f"    {tree}: {res.get('error')}")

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

        result = processor.process_trees()

        logger.info("=" * 60)
        if result["success"]:
            logger.info("Transformation completed successfully")
            for tree, res in result["tree_results"].items():
                logger.info(
                    f"  {tree}: {res.get('transformed_files', 0)} files in {res.get('elapsed_time', 0):.2f}s"
                )
            logger.info("")
            logger.info("NOTE: Statistics files were NOT transformed.")
            logger.info("Please recalculate statistics if needed.")
        else:
            logger.error("Transformation failed for some trees")
            for tree, res in result["tree_results"].items():
                if not res.get("success"):
                    logger.error(f"  {tree}: {res.get('error')}")

        exit(0 if result["success"] else 1)
