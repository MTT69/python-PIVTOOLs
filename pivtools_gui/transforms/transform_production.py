"""
transform_production.py

Applies a configured list of geometric transformations to a whole calibrated
result tree (per camera, or the Merged tree once): the vector files and
coordinates.mat. Statistics files are not transformed (recalculate them). Run by
``pivtools-cli transform``.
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
    apply_transformation_to_coordinates,
    compose_into_grid_record,
    configured_list_to_apply,
    coordinate_runs_with_data,
    load_required_coords_for_transform,
    process_frame_worker,
    read_applied_transformations,
    refused_frames,
    require_current_transform_rules,
    restore_original_coordinates,
    save_mat_from_transform,
    simplify_transformations,
    transformed_coords_to_saveable,
)

logger = logging.getLogger(__name__)

# A tree whose coordinates.mat has no vector files beside it: its coordinates turned
# alone would be out of step with vectors written there later.
NO_VECTOR_FILES = (
    "{data_dir} holds no vector files, so its coordinates would be transformed without "
    "the vectors they place: re-run the step that made the run, or transform another "
    "tree"
)


# ===================== PROCESSOR CLASS =====================


class TransformProcessor:
    """
    Production class for applying transformations to PIV data.

    Designed for:
    - GUI integration with progress callbacks
    - Command-line execution via ``pivtools-cli transform``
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

        # Every configured camera is kept, its list simplified: one whose list
        # cancels out is reported by process_camera as left alone, never dropped
        # without a word.
        self.camera_transforms = {
            cam: simplify_transformations(ops) for cam, ops in camera_transforms.items()
        }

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
        held_lists = {
            cam: ops for cam, ops in sorted(self.camera_transforms.items()) if ops
        }
        lists = {tuple(ops) for ops in held_lists.values()}
        if len(lists) > 1:
            held = "; ".join(
                f"camera {cam}: {', '.join(ops)}" for cam, ops in held_lists.items()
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
            Result with success, transforms, transformed_files,
            already_transformed_files (files that already held the list, left
            as they were), total_files, elapsed_time; error (naming the files
            not written) when it fails.

        Raises
        ------
        Exception
            Any fault other than a refusal (``ValueError``: a file refused by
            name or not readable as a .mat file; ``OSError``: a file not read or
            written), raised with its traceback, never reported as a failed tree.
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
            if not vector_files:
                return {
                    "success": False,
                    "error": NO_VECTOR_FILES.format(data_dir=data_dir),
                    "elapsed_time": time.time() - start_time,
                }

            total_files = len(vector_files)
            processed_files = 0
            transformed_files = 0
            already_transformed_files = 0

            # The list is for the data the run was made with. coordinates.mat is
            # read, checked, put back from its backup and transformed in memory
            # first, and every vector file is checked in memory: a refusal stops
            # the tree before anything is written. coordinates.mat is written
            # last, once every vector file is, so a failed write never leaves the
            # coordinates transformed over vectors that are not. A file already
            # transformed with the list is left as it is.
            coords_file, coords_mat = load_required_coords_for_transform(data_dir)
            require_current_transform_rules(coords_mat, coords_file)
            coords_restored = "coordinates_original" in coords_mat
            restore_original_coordinates(coords_mat, coords_file)
            coords_applied = read_applied_transformations(coords_mat, coords_file)
            if configured_list_to_apply(coords_applied, transforms, coords_file):
                coords = coords_mat["coordinates"]
                coord_runs = coordinate_runs_with_data(coords)
                for trans in transforms:
                    for run_idx in coord_runs:
                        apply_transformation_to_coordinates(coords, run_idx + 1, trans)
                compose_into_grid_record(
                    coords_mat, coords_file, coord_runs, transforms
                )
                coords_list, write_coords = transforms, True
            else:
                # Already transformed with the list; a preview put back is written.
                coords_list, write_coords = coords_applied, coords_restored

            refused = refused_frames(
                process_frame_worker,
                [(f, (f, transforms, True)) for f in vector_files],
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
                        process_frame_worker,
                        mat_file,
                        transforms,
                        True,
                    )
                    futures[future] = mat_file

                for future in as_completed(futures):
                    outcome = future.result()
                    if outcome.refused is not None:
                        not_written.append(f"{futures[future]} ({outcome.refused})")
                    else:
                        processed_files += 1
                        if outcome.already_transformed:
                            already_transformed_files += 1
                        else:
                            transformed_files += 1
                    if progress_callback:
                        progress_callback(
                            {
                                "progress": int(processed_files / total_files * 100),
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

            if write_coords:
                save_mat_from_transform(
                    coords_file, transformed_coords_to_saveable(coords_mat, coords_list)
                )

            return {
                "success": True,
                "transforms": transforms,
                "transformed_files": transformed_files,
                "already_transformed_files": already_transformed_files,
                "total_files": total_files,
                "elapsed_time": time.time() - start_time,
            }

        except (OSError, ValueError) as e:
            logger.info(f"Refused transforming {label}: {e}")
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
