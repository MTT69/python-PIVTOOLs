#!/usr/bin/env python3
"""
Vector Transform Processor

Standalone processor for applying geometric transformations to PIV vector fields.
Can be run via CLI or called from GUI with progress callbacks.

Similar pattern to MultiViewCalibrator from planar_calibration_production.py.

Usage (CLI):
    python -m pivtools_gui.transforms.vector_transform_processor \\
        --base-path /data/experiment \\
        --transformations flip_ud rotate_90_cw \\
        --camera 1
"""

import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
from loguru import logger

from pivtools_core.config import Config, get_config
from pivtools_core.config_schema import ConfigRefused
from pivtools_core.paths import get_data_paths
from pivtools_gui.utils.worker_pool import get_max_workers, worker_initializer

from .transform_operations import (
    GRID_PERMUTATION_BACKUP,
    VALID_TRANSFORMATIONS,
    apply_transformation_to_coordinates,
    apply_transformation_to_piv_result,
    backup_original_data,
    compose_into_grid_record,
    coordinate_runs_with_data,
    coords_mat_to_saveable,
    has_original_backup,
    load_mat_for_transform,
    load_required_coords_for_transform,
    mat_dict_to_saveable,
    process_frame_worker,
    read_pending_transformations,
    refused_frames,
    require_current_transform_rules,
    restore_original_data,
    run_has_vectors,
    save_mat_from_transform,
    simplify_transformations,
    stamp_transform_rules,
    transformed_coords_to_saveable,
    validate_transformations,
)


class VectorTransformProcessor:
    """
    Standalone processor for applying geometric transformations to PIV vector fields.

    Supports:
    - Single frame transformation with preview/backup capability
    - Batch transformation across all frames and cameras
    - Progress callbacks for GUI integration
    - CLI mode for batch processing

    Example (programmatic):
        processor = VectorTransformProcessor(
            base_path=Path("/data/experiment"),
            transformations=["flip_ud", "rotate_90_cw"],
            camera=1,
        )
        result = processor.transform_all_frames(
            source_frame=1,
            source_camera=1,
            progress_callback=my_progress_handler,
        )

    Example (CLI):
        python -m pivtools_gui.transforms.vector_transform_processor \\
            --base-path /data/experiment \\
            --transformations flip_ud \\
            --camera 1
    """

    def __init__(
        self,
        base_path: Path,
        transformations: List[str],
        camera: Optional[int] = None,
        type_name: str = "instantaneous",
        use_merged: bool = False,
        config: Optional[Config] = None,
    ):
        """
        Initialize the processor with transformation parameters.

        Args:
            base_path: Base directory containing PIV data
            transformations: List of transformations to apply (in order)
            camera: Camera number (None for all cameras from config)
            type_name: Data type ('instantaneous' or 'ensemble')
            use_merged: Whether to use the Merged tree. It is one tree for all
                cameras, so the batch transform rewrites it once.
            config: Optional config object (loads default if None)

        Only calibrated per-camera and Merged trees are transformed: the
        operations are written for 2C calibrated fields (the routes refuse
        stereo and uncalibrated data).
        """
        self.base_path = Path(base_path)
        self.transformations = transformations
        self.camera = camera
        self.type_name = type_name
        self.use_merged = use_merged
        self.config = config or get_config()

        # Validate transformations on init (allow empty for status/clear operations)
        if transformations:
            is_valid, error = validate_transformations(transformations)
            if not is_valid:
                raise ValueError(error)

        # Validate config has required keys
        if not hasattr(self.config, "vector_format") or not self.config.vector_format:
            raise ValueError("Config missing required 'vector_format'")
        if (
            not hasattr(self.config, "num_frame_pairs")
            or self.config.num_frame_pairs <= 0
        ):
            raise ValueError("Config missing or invalid 'num_frame_pairs'")

    def _get_data_paths(self, camera: int) -> Dict:
        """Get data paths for a specific camera."""
        return get_data_paths(
            base_dir=self.base_path,
            num_frame_pairs=self.config.num_frame_pairs,
            cam=camera,
            type_name=self.type_name,
            use_merged=self.use_merged,
        )

    def _get_mat_file_path(self, data_dir: Path, frame: int) -> Path:
        """
        Get the correct mat file path based on type_name.

        For ensemble data, returns ensemble_result.mat.
        For instantaneous data, returns the frame-numbered file.

        Args:
            data_dir: Directory containing the mat files
            frame: Frame number (ignored for ensemble)

        Returns:
            Path to the mat file
        """
        if self.type_name == "ensemble":
            return data_dir / "ensemble_result.mat"
        else:
            return data_dir / (self.config.vector_format % frame)

    def _get_piv_result_key(self) -> str:
        """Get the key name for piv_result based on type_name."""
        if self.type_name == "ensemble":
            return "ensemble_result"
        else:
            return "piv_result"

    def transform_single_frame(
        self,
        frame: int,
        camera: int,
        transformation: Optional[str] = None,
    ) -> Dict:
        """
        Transform a single frame with backup capability.

        Creates a backup on first transformation, allowing later restoration.
        Subsequent transformations are cumulative.

        The frame's new pending list is saved to config.yaml before any vector
        file is written: :meth:`Config.save` checks the change first, so a list
        the config refuses leaves the frame, its coordinates and config.yaml as
        they were. Should a vector file then fail to write, config.yaml holds the
        list the frame was meant to get; the frame keeps its old list, so a retry
        computes and saves the same list again.

        Args:
            frame: Frame number (1-based)
            camera: Camera number
            transformation: Single transformation to apply (uses first from list if None)

        Returns:
            Dict with keys:
            - success: bool
            - has_original: bool (True if backup exists)
            - pending_transformations: list of applied transformations
            - error: str (if failed)

        Raises:
            ConfigRefused: config.yaml refuses the frame's new pending list
                (``ConfigUpdateRefused``), or is refused on read; no file is
                written.
        """
        trans = transformation or (
            self.transformations[0] if self.transformations else None
        )
        if not trans:
            return {"success": False, "error": "No transformation specified"}

        is_valid, error = validate_transformations([trans])
        if not is_valid:
            return {"success": False, "error": error}

        try:
            paths = self._get_data_paths(camera)
            data_dir = Path(paths["data_dir"])

            # Load the mat file (handles ensemble vs instantaneous)
            mat_file = self._get_mat_file_path(data_dir, frame)
            if not mat_file.exists():
                return {"success": False, "error": f"Data file not found: {mat_file}"}

            mat = load_mat_for_transform(mat_file)
            piv_result_key = self._get_piv_result_key()
            if piv_result_key not in mat:
                return {
                    "success": False,
                    "error": f"'{piv_result_key}' not found in {mat_file.name}",
                }
            piv_result = mat[piv_result_key]
            # Read before anything is changed: an unreadable list, or a transform
            # made by older rules, refuses here.
            require_current_transform_rules(mat, mat_file)
            pending = read_pending_transformations(mat, mat_file)

            coords_file, coords_mat = load_required_coords_for_transform(data_dir)
            require_current_transform_rules(coords_mat, coords_file)
            coords = coords_mat["coordinates"]

            # Create backups on first transformation
            mat, coords_mat = backup_original_data(mat, coords_mat)

            # Simplify the transformation list (e.g., rotate_90_cw + rotate_90_ccw = [])
            mat["pending_transformations"] = simplify_transformations([*pending, trans])

            # Every run holding a vector grid is laid out again, and every run's
            # coordinates, as the batch over the other frames does: the
            # coordinates are shared by every frame, whose runs may hold vectors
            # where this frame's do not.
            if isinstance(piv_result, np.ndarray) and piv_result.dtype == object:
                for pr in piv_result:
                    if run_has_vectors(pr):
                        apply_transformation_to_piv_result(pr, trans)
            else:
                # Single run
                apply_transformation_to_piv_result(piv_result, trans)
            coord_runs = coordinate_runs_with_data(coords)
            for run_idx in coord_runs:
                apply_transformation_to_coordinates(coords, run_idx + 1, trans)
            compose_into_grid_record(coords_mat, coords_file, coord_runs, [trans])

            # config.yaml first (the CLI reads the list from there): save()
            # refuses before writing, so a refused list writes no vector file.
            config = get_config()
            config.set_camera_transforms(camera, mat["pending_transformations"])
            config.save()

            stamp_transform_rules(mat)
            stamp_transform_rules(coords_mat)
            save_mat_from_transform(mat_file, mat_dict_to_saveable(mat))
            save_mat_from_transform(coords_file, coords_mat_to_saveable(coords_mat))

            return {
                "success": True,
                "has_original": True,
                "pending_transformations": mat["pending_transformations"],
            }

        except ConfigRefused:
            raise
        except Exception as e:
            logger.exception(f"Error transforming frame {frame}: {e}")
            return {"success": False, "error": str(e)}

    def clear_transformations(self, frame: int, camera: int) -> Dict:
        """
        Restore original data for a frame (undo all transformations).

        config.yaml's list for the camera is cleared before the restored files
        are written, as :meth:`transform_single_frame` saves its list first.

        Args:
            frame: Frame number (1-based)
            camera: Camera number

        Returns:
            Dict with keys:
            - success: bool
            - has_original: bool (False after clear)
            - error: str (if failed)

        Raises:
            ConfigRefused: config.yaml refuses the cleared list, or is refused on
                read; no file is written.
        """
        try:
            paths = self._get_data_paths(camera)
            data_dir = Path(paths["data_dir"])

            # Load the mat file (handles ensemble vs instantaneous)
            mat_file = self._get_mat_file_path(data_dir, frame)
            if not mat_file.exists():
                return {"success": False, "error": f"Data file not found: {mat_file}"}

            mat = load_mat_for_transform(mat_file)

            if not has_original_backup(mat):
                return {
                    "success": False,
                    "error": "No original backup found for this frame",
                }

            coords_file, coords_mat = load_required_coords_for_transform(data_dir)

            # Restore from backups
            mat, coords_mat = restore_original_data(mat, coords_mat)

            # config.yaml first: save() refuses before writing anything.
            config = get_config()
            config.clear_camera_transforms(camera)
            config.save()

            # Save back (convert structs to proper format)
            save_mat_from_transform(mat_file, mat_dict_to_saveable(mat))
            save_mat_from_transform(coords_file, coords_mat_to_saveable(coords_mat))

            return {"success": True, "has_original": False}

        except ConfigRefused:
            raise
        except Exception as e:
            logger.exception(f"Error clearing transformations: {e}")
            return {"success": False, "error": str(e)}

    def get_transform_status(self, frame: int, camera: int) -> Dict:
        """
        Check transformation status for a frame.

        Args:
            frame: Frame number (1-based)
            camera: Camera number

        Returns:
            Dict with keys:
            - success: bool
            - has_original: bool
            - pending_transformations: list
            - error: str (if failed)
        """
        try:
            paths = self._get_data_paths(camera)
            data_dir = Path(paths["data_dir"])

            # Load the mat file (handles ensemble vs instantaneous)
            mat_file = self._get_mat_file_path(data_dir, frame)
            if not mat_file.exists():
                return {
                    "success": False,
                    "error": f"Data file not found: {mat_file.name}",
                }

            mat = load_mat_for_transform(mat_file)

            return {
                "success": True,
                "has_original": has_original_backup(mat),
                "pending_transformations": read_pending_transformations(mat, mat_file),
            }

        except Exception as e:
            logger.exception(f"Error getting transform status: {e}")
            return {"success": False, "error": str(e)}

    @staticmethod
    def _commit_source_frame(
        source_mat_file: Path, source_mat: Dict, source_data_dir: Path
    ) -> None:
        """Drop the source frame's backups and pending list once the batch is done.

        Called only after every other frame was written: until then the source
        frame's ``*_original`` backups are what clear_transform restores from.
        """
        if "piv_result_original" in source_mat:
            del source_mat["piv_result_original"]
        if "ensemble_result_original" in source_mat:
            del source_mat["ensemble_result_original"]
        source_mat["pending_transformations"] = []
        save_mat_from_transform(source_mat_file, mat_dict_to_saveable(source_mat))

        source_coords_file, coords_mat = load_required_coords_for_transform(
            source_data_dir
        )
        if "coordinates_original" in coords_mat:
            del coords_mat["coordinates_original"]
            coords_mat.pop(GRID_PERMUTATION_BACKUP, None)
            save_mat_from_transform(
                source_coords_file, coords_mat_to_saveable(coords_mat)
            )

    def transform_all_frames(
        self,
        source_frame: int,
        source_camera: int,
        progress_callback: Optional[Callable[[Dict], None]] = None,
        cameras: Optional[List[int]] = None,
    ) -> Dict:
        """
        Apply transformations to all frames across cameras.

        Gets pending transformations from the source frame, then applies them
        to all other frames. Removes backups from source frame after success.

        Args:
            source_frame: Frame that has pending transformations
            source_camera: Camera that has pending transformations
            progress_callback: Optional function called with progress dict:
                - progress: int (0-100)
                - processed_frames: int
                - total_frames: int
                - processed_cameras: int
                - total_cameras: int
                - current_camera: int

        Returns:
            Dict with keys:
            - success: bool
            - total_frames: int
            - total_cameras: int
            - elapsed_time: float
            - error: str (if failed)
        """
        start_time = time.time()
        if self.use_merged and cameras:
            # Refused before any file is touched.
            return {
                "success": False,
                "error": "a camera selection does not apply to the Merged tree, "
                "which is one tree for all cameras",
            }

        try:
            # Load source frame to get pending transformations
            source_paths = self._get_data_paths(source_camera)
            source_data_dir = Path(source_paths["data_dir"])
            source_mat_file = self._get_mat_file_path(source_data_dir, source_frame)

            if not source_mat_file.exists():
                return {
                    "success": False,
                    "error": f"Source data file not found: {source_mat_file}",
                }

            source_mat = load_mat_for_transform(source_mat_file)
            require_current_transform_rules(source_mat, source_mat_file)

            transformations = read_pending_transformations(source_mat, source_mat_file)
            if not transformations:
                return {"success": False, "error": "No transformations to apply"}

            # Validate transformations
            is_valid, error = validate_transformations(transformations)
            if not is_valid:
                return {"success": False, "error": error}

            logger.info(f"Applying transformations: {transformations}")

            # Get cameras to process
            if self.use_merged:
                # The Merged tree is one tree for all cameras: rewrite it once.
                all_cameras = [source_camera]
            elif cameras:
                all_cameras = cameras
            elif self.camera is not None:
                all_cameras = [self.camera]
            else:
                all_cameras = self.config.camera_numbers

            # Calculate total work
            total_frames_to_process = 0
            camera_frame_map = {}

            for cam in all_cameras:
                paths = self._get_data_paths(cam)
                data_dir = Path(paths["data_dir"])

                vector_files = []

                if self.type_name == "ensemble":
                    # Ensemble has a single file - only process other cameras
                    if cam != source_camera:
                        mat_file = self._get_mat_file_path(
                            data_dir, 1
                        )  # frame ignored for ensemble
                        if mat_file.exists():
                            vector_files.append((1, mat_file))
                else:
                    # Instantaneous - process all frames
                    for frame in range(1, self.config.num_frame_pairs + 1):
                        # Skip source frame for source camera (already transformed)
                        if cam == source_camera and frame == source_frame:
                            continue

                        mat_file = self._get_mat_file_path(data_dir, frame)
                        if mat_file.exists():
                            vector_files.append((frame, mat_file))

                # Every camera's coordinates are read before any file is
                # written, so a damaged camera refuses the whole batch. The
                # source tree's were transformed with the source frame
                # (transform_single_frame).
                coords = None
                if vector_files and data_dir != source_data_dir:
                    coords = load_required_coords_for_transform(data_dir)
                    require_current_transform_rules(coords[1], coords[0])
                camera_frame_map[cam] = {
                    "data_dir": data_dir,
                    "vector_files": vector_files,
                    "coords": coords,
                }
                total_frames_to_process += len(vector_files)

            # Include the source frame (already transformed above) in the total
            total_frames_to_process += 1

            if total_frames_to_process <= 1:
                self._commit_source_frame(source_mat_file, source_mat, source_data_dir)
                return {
                    "success": True,
                    "total_frames": 1,
                    "total_cameras": len(all_cameras),
                    "elapsed_time": time.time() - start_time,
                }

            # Every frame of every camera is checked in memory before any file is
            # written, so a frame refused on its own stops the batch with nothing
            # changed beyond the source frame (which keeps its backup).
            refused = refused_frames(
                process_frame_worker,
                [
                    (mat_file, (frame, mat_file, transformations))
                    for cam in all_cameras
                    for frame, mat_file in camera_frame_map[cam]["vector_files"]
                ],
            )
            if refused:
                return {
                    "success": False,
                    "error": f"{len(refused)} frames would be refused, so no frame "
                    f"was transformed: {', '.join(refused)}",
                    "elapsed_time": time.time() - start_time,
                }

            # Frames a worker reports as not written, with why; the job fails
            # naming them.
            not_written: List[str] = []
            # The coordinates left as they were, their camera's frames not all written.
            coords_left: List[str] = []

            # Start at 1 to account for the already-processed source frame
            processed_frames = 1
            processed_cameras = 0

            if progress_callback:
                progress_callback(
                    {
                        "progress": int(
                            (processed_frames / total_frames_to_process) * 100
                        ),
                        "processed_frames": processed_frames,
                        "total_frames": total_frames_to_process,
                        "processed_cameras": 0,
                        "total_cameras": len(all_cameras),
                        "current_camera": all_cameras[0],
                    }
                )

            # Process each camera: its frames, then its coordinates once every
            # frame is written, so a failed write never leaves the coordinates
            # transformed over frames that are not.
            for cam in all_cameras:
                cam_data = camera_frame_map[cam]
                vector_files = cam_data["vector_files"]

                if not vector_files:
                    processed_cameras += 1
                    continue

                cam_not_written: List[str] = []
                num_workers = get_max_workers(len(vector_files))

                with ProcessPoolExecutor(
                    max_workers=num_workers, initializer=worker_initializer
                ) as executor:
                    futures = {
                        executor.submit(
                            process_frame_worker,
                            frame,
                            mat_file,
                            transformations,
                        ): mat_file
                        for frame, mat_file in vector_files
                    }

                    for future in as_completed(futures):
                        # The worker returns why it could not write the frame.
                        reason = future.result()
                        if reason is not None:
                            cam_not_written.append(f"{futures[future]} ({reason})")
                        processed_frames += 1

                        if progress_callback:
                            progress = int(
                                (processed_frames / total_frames_to_process) * 100
                            )
                            progress_callback(
                                {
                                    "progress": progress,
                                    "processed_frames": processed_frames,
                                    "total_frames": total_frames_to_process,
                                    "processed_cameras": processed_cameras,
                                    "total_cameras": len(all_cameras),
                                    "current_camera": cam,
                                }
                            )

                if cam_not_written:
                    not_written.extend(cam_not_written)
                    if cam_data["coords"] is not None:
                        coords_left.append(str(cam_data["coords"][0]))
                elif cam_data["coords"] is not None:
                    logger.info(f"Transforming coordinates for camera {cam}")
                    coords_file, coords_mat = cam_data["coords"]
                    coords = coords_mat["coordinates"]
                    coord_runs = coordinate_runs_with_data(coords)
                    for trans in transformations:
                        for run_idx in coord_runs:
                            apply_transformation_to_coordinates(
                                coords, run_idx + 1, trans
                            )
                    compose_into_grid_record(
                        coords_mat, coords_file, coord_runs, transformations
                    )
                    save_mat_from_transform(
                        coords_file, transformed_coords_to_saveable(coords_mat)
                    )

                processed_cameras += 1
                logger.info(
                    f"Completed camera {cam} ({processed_cameras}/{len(all_cameras)})"
                )

            elapsed_time = time.time() - start_time
            if not_written:
                # The source frame keeps its backup and pending list, so the
                # transformation can still be cleared there.
                names = ", ".join(sorted(not_written))
                return {
                    "success": False,
                    "error": f"{len(not_written)} of {total_frames_to_process} frames "
                    f"were not transformed: {names}"
                    + (
                        f". Left as they were: {', '.join(coords_left)}"
                        if coords_left
                        else ""
                    ),
                    "elapsed_time": elapsed_time,
                }
            self._commit_source_frame(source_mat_file, source_mat, source_data_dir)
            logger.info(
                f"Transformations complete: {total_frames_to_process} frames "
                f"across {len(all_cameras)} cameras in {elapsed_time:.1f}s"
            )

            return {
                "success": True,
                "total_frames": total_frames_to_process,
                "total_cameras": len(all_cameras),
                "elapsed_time": elapsed_time,
            }

        except Exception as e:
            logger.exception(f"Error in transform_all_frames: {e}")
            return {
                "success": False,
                "error": str(e),
                "elapsed_time": time.time() - start_time,
            }


# =============================================================================
# CLI Entry Point
# =============================================================================

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Apply geometric transformations to PIV vector fields"
    )
    parser.add_argument(
        "--base-path",
        type=Path,
        required=True,
        help="Base directory containing PIV data",
    )
    parser.add_argument(
        "--transformations",
        nargs="+",
        required=True,
        choices=VALID_TRANSFORMATIONS,
        help="Transformations to apply (in order)",
    )
    parser.add_argument(
        "--camera",
        type=int,
        help="Camera number (omit to process all cameras)",
    )
    parser.add_argument(
        "--type",
        default="instantaneous",
        choices=["instantaneous", "ensemble"],
        help="Data type to transform",
    )
    parser.add_argument(
        "--merged",
        action="store_true",
        help="Transform merged data",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose output",
    )

    args = parser.parse_args()

    def cli_progress_callback(info: Dict):
        """Print progress to terminal."""
        progress = info.get("progress", 0)
        processed = info.get("processed_frames", 0)
        total = info.get("total_frames", 0)
        camera = info.get("current_camera", "?")
        print(
            f"\rCamera {camera}: {progress}% ({processed}/{total} frames)",
            end="",
            flush=True,
        )

    print("PIVTools Vector Transformation")
    print(f"Base path: {args.base_path}")
    print(f"Transformations: {' -> '.join(args.transformations)}")
    print(f"Camera: {args.camera or 'all'}")
    print(f"Type: {args.type}")
    print()

    processor = VectorTransformProcessor(
        base_path=args.base_path,
        transformations=args.transformations,
        camera=args.camera,
        type_name=args.type,
        use_merged=args.merged,
    )

    # For CLI, we need a "source frame" - use frame 1
    # First apply transformations to frame 1 to set up pending list
    print("Applying to initial frame...")
    for trans in args.transformations:
        result = processor.transform_single_frame(
            frame=1, camera=args.camera or 1, transformation=trans
        )
        if not result["success"]:
            print(f"Error: {result['error']}")
            sys.exit(1)

    print("Applying to all frames...")
    result = processor.transform_all_frames(
        source_frame=1,
        source_camera=args.camera or 1,
        progress_callback=cli_progress_callback,
    )

    print()  # New line after progress

    if result["success"]:
        print(f"Success: {result['total_frames']} frames transformed")
        print(f"Elapsed time: {result['elapsed_time']:.1f}s")
        sys.exit(0)
    else:
        print(f"Error: {result['error']}")
        sys.exit(1)
