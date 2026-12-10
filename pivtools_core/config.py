import copy
import logging
import os
import re
import shutil
import threading
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Tuple

import yaml

from .atomic_write import write_atomically
from .config_schema import (
    ConfigRefused,
    Issue,
    normalised_document,
    refusal_text,
    yaml_syntax_issue,
)
from .config_schema.spec import (
    MASK_RECTANGULAR_SIDES,
    STEREO_CALIBRATION_METHOD,
    VIDEO_FRAME_SIZES,
)
from .image_handling.path_utils import CONTAINER_IMAGE_TYPES
from .transform_rules import (
    OLDER_TRANSFORM_LIST,
    TRANSFORM_RULES_VERSION,
    TRANSFORMS_RULES_VERSION_KEY,
)

if TYPE_CHECKING:
    from .image_handling.readers.pivraw_reader import PivrawAlignment

# ===================== ENDPOINT CONSTRAINTS =====================
# Tool-specific source_endpoint constraints - defines what data sources each tool can use
# source_endpoint values: "regular" (per-camera), "merged" (multi-camera merged), "stereo" (3D stereo PIV)
TOOL_ALLOWED_SOURCE_ENDPOINTS = {
    "video": ["regular", "merged", "stereo"],  # All source endpoints allowed
    "merging": ["regular"],  # Only regular (per-camera) data can be merged
    "statistics": ["regular", "merged", "stereo"],
    "transforms": ["regular", "merged", "stereo"],
}

# Tool-specific type_name constraints - defines what temporal types each tool can use
# type_name values: "instantaneous" (frame-by-frame), "ensemble" (averaged result)
TOOL_ALLOWED_TYPE_NAMES = {
    "video": ["instantaneous"],  # No ensemble (no temporal sequence for animation)
    "merging": ["instantaneous", "ensemble"],  # Both temporal types can be merged
    "statistics": ["instantaneous", "ensemble"],  # Statistics on either type
    "transforms": ["instantaneous", "ensemble"],  # Transforms on either type
}

# Legacy alias for backward compatibility
TOOL_ALLOWED_ENDPOINTS = TOOL_ALLOWED_SOURCE_ENDPOINTS

# The fused_warp.c interp_mode each image-warp kernel runs. The kernel names are
# the schema's ``WARP_KERNELS``; this table is the one map from name to C mode,
# for both correlators.
WARP_KERNEL_MODES = {"cubic": 0, "lanczos3": 1, "lanczos4": 2}

# The iPeakFinder code the C correlator takes for each peak finder the schema's
# ``PEAK_FINDERS`` allows.
PEAK_FINDER_CODES = {"gauss3": 3, "gauss4": 4, "gauss5": 5, "gauss6": 6}

# Environment variable the GUI's PIV runner sets to choose a job's datasets.
ACTIVE_PATHS_ENV = "PIV_ACTIVE_PATHS"

MAX_MISSING_FRACTION = 0.25
"""Largest fraction of a window's pixels that may have no data in either frame.

A window with more missing pixels is not correlated: its vector is dropped with
its own reason code. Below the limit the vector is reported at the window
centre, although its valid pixels' centroid sits off the centre; in a velocity
gradient that leaves a position bias of the gradient times the centroid shift,
and fewer particles add noise. A quarter of the window bounds both. Fixed, not
a setting.
"""

MAX_MISSING_PERCENT = f"{MAX_MISSING_FRACTION * 100:g} %"
"""``MAX_MISSING_FRACTION`` as the percentage the messages and labels quote."""


def _dataset_number(entry: object) -> Optional[int]:
    """``entry`` as a dataset index, or None when it is not a whole number.

    An int, or a string of digits with an optional minus sign (the form an
    override and a quoted YAML entry take). A bool is not a number here, though
    Python counts it as an int, and neither is a float.
    """
    if isinstance(entry, bool):
        return None
    if isinstance(entry, int):
        return entry
    if isinstance(entry, str) and re.fullmatch(r"-?\d+", entry.strip()):
        return int(entry)
    return None


def warp_kernel_mode(name: str) -> int:
    """The fused-warp ``interp_mode`` for warp kernel ``name``.

    Raises
    ------
    ValueError
        If ``name`` is not in ``WARP_KERNEL_MODES``, naming the allowed values, so
        an unmapped name never runs another kernel.
    """
    if name not in WARP_KERNEL_MODES:
        raise ValueError(
            f"No image-warp interp_mode for kernel '{name}'. "
            f"Known kernels: {tuple(WARP_KERNEL_MODES)}."
        )
    return WARP_KERNEL_MODES[name]


# Appended to the unset/blank calibration-source errors so the user knows what the
# folder is for (and that an image-less scale factor still needs it).
_CALIBRATION_SOURCE_PURPOSE = (
    "It is the folder that holds the calibration images and where calibration "
    "models are saved (a scale factor without images needs only the folder)."
)
CALIBRATION_SOURCE_OUT_OF_RANGE = (
    "There is no calibration source at index {index}: config.yaml lists {count} "
    "(calibration.calibration_sources, indexed from 0)"
)


class ConfigSyntaxError(ConfigRefused):
    """config.yaml is not valid YAML, so there is no document to check.

    A refused config like any other (one :class:`Issue`, caught wherever
    :class:`ConfigRefused` is), but its message is the one line naming the file
    and, when the parser reports one, the line and column: the schema's
    per-key text has nothing to say about a file that does not parse.
    """

    def __init__(self, path: Path, error: yaml.YAMLError) -> None:
        super().__init__([yaml_syntax_issue(str(path), error)])
        self.args = (str(self.issues[0]),)

    def __str__(self) -> str:
        return str(self.issues[0])


class ConfigUpdateRefused(ConfigRefused):
    """A change to a valid config that the schema refuses: nothing was written.

    Raised by :meth:`Config.save` and by the GUI's config update route, so a
    change is refused before it reaches config.yaml. Caught wherever
    :class:`ConfigRefused` is; told apart from a refused file because the
    request, not the file, is at fault (the GUI answers 400 for this and 503
    for a refused file). Its message says the change was not saved.
    """

    def __init__(self, issues: List[Issue]) -> None:
        super().__init__(issues)
        self.args = (refusal_text(self.issues, unsaved_change=True),)


class ConfigChangedOnDisk(ConfigUpdateRefused):
    """config.yaml changed on disk after this Config read or last saved it.

    Raised by :meth:`Config.save` instead of writing, so a hand edit (or another
    process's save) landing between a read and its save is never written over.
    A refused change like a schema refusal (the GUI answers it 400 with the
    CONFIG_REFUSED body), but the change is not at fault: reading the file again
    and repeating the change saves it. The one issue names the file; the message
    is one line, since there is no schema problem to list or manual section to
    link.
    """

    def __init__(self, path: Path) -> None:
        super().__init__(
            [
                Issue(
                    str(path),
                    "changed on disk since it was read",
                    "reload and try again",
                )
            ]
        )
        self.args = (
            f"{path} changed on disk since it was read; the change was not saved. "
            "Reload and try again.",
        )


class CalibrationSourceError(ValueError):
    """The calibration source is unset or blank: a configuration error the user fixes.

    The GUI's JSON error handler answers it with HTTP 400 and its plain message.
    """


class PairingStrideError(ValueError):
    """The pairing strides cannot be read from this image type: the user fixes the config.

    Raised by :meth:`Config.get_frame_pair_indices` and the pair counts, naming
    the key and the fix. The GUI treats it as it treats a ``.pivraw`` run the
    reader refuses: the config routes carry it in ``images.pairing_error`` and
    the routes that read pairs answer HTTP 400 with its message.
    """


class ActivePathsError(ValueError):
    """A dataset selection that names no real dataset: the user fixes the selection.

    Raised by :meth:`Config.resolve_active_paths` for an index outside the
    datasets, a non-integer entry or an empty selection, in
    ``paths.active_paths`` or in ``PIV_ACTIVE_PATHS``. The message names the
    bad value and how many datasets the config has. The GUI answers it with
    HTTP 400 and its message; the CLI exits non-zero.
    """


# Image types read by PIVTOOLs' own readers. Every refusal they make is a
# ValueError (PivrawError, SetConfigError and SetPairingError,
# CameraIdentityError, AttrFormatError, a blocked camera, the strict-header
# checks) or an OSError (TokenStreamError, a missing file), and names the file
# and the fix, so shape detection passes those through unchanged.
_OWN_READER_IMAGE_TYPES = frozenset({"lavision_set", "lavision_im7", "pivraw", "cine"})

_CONFIG = None  # singleton cache, see get_config()
_LOGGING_INITIALIZED = False  # Track if logging has been set up

# Serialises Config.save() across threads in this process. Windows fails a replace
# with ERROR_ACCESS_DENIED when another thread is already replacing the same
# destination, so threaded Flask requests collide without it.
_SAVE_REPLACE_LOCK = threading.Lock()


def _file_signature(path) -> tuple[int, int]:
    """``(st_mtime_ns, st_size)`` of ``path``: what :func:`get_config` compares to
    tell whether config.yaml changed since it was read or saved.

    One ``os.stat``, so it is cheap enough to take on every call. A save by this
    process, another process or an editor changes the modification time; the size
    also catches an edit landing within one tick of the file system's clock.
    """
    stat = os.stat(path)
    return stat.st_mtime_ns, stat.st_size


class Config:
    def __init__(self, path=None):
        """Read config.yaml and check the whole file against the schema.

        ``data`` is the schema's normalised document: enumerated names
        case-folded, absent optional keys filled with their one default. Every
        property reads its key from it directly.

        Parameters
        ----------
        path : str or Path, optional
            The file; None reads ``config.yaml`` in the working directory.

        Raises
        ------
        ConfigSyntaxError
            The file is not valid YAML: one line naming the file, line and column.
        ConfigRefused
            The document fails the schema, carrying every issue at once.
        FileNotFoundError
            No config.yaml in the working directory, when ``path`` is None.
        """
        if path is None:
            path = self._get_config_path()
        # Taken before the read: an edit landing during the read then shows as a
        # change, and the next get_config() reads the file again.
        self._file_signature = _file_signature(path)
        with open(path, "r", encoding="utf-8") as f:
            try:
                document = yaml.safe_load(f)
            except yaml.YAMLError as error:
                raise ConfigSyntaxError(Path(path), error) from error
        self.data = normalised_document(document)
        # What config.yaml holds as far as this object knows: the document read
        # here, then each one save() writes. A refused save puts data back to it.
        self._saved_document = copy.deepcopy(self.data)

        # Auto-detected (H, W) per camera number. Cameras on one rig can differ
        # in sensor size or rotation, so there is no single image shape.
        self._detected_image_shapes: dict[int, tuple[int, int]] = {}

        # Cache for auto-computed parameters
        self._auto_compute_cache = None

        # Setup logging only once globally
        self._setup_logging()

        # Store the config path for saving
        self._config_path = path if path is not None else self._get_config_path()

    def save(self):
        """Save current config state to YAML file.

        Written atomically (:func:`pivtools_core.atomic_write.write_atomically`)
        to prevent corruption from interrupted writes or cloud sync (e.g. OneDrive).

        The Flask backend runs threaded, so several /backend/update_config
        requests can be inside this method at once. That produces two distinct
        collisions, and both have to be handled:

        1. On the temp file. With one shared name derived from the config path,
           the first os.replace moves the file away and the second fails with
           FileNotFoundError. Fixed by a unique name per writer (mkstemp in the
           atomic writer); a lock
           would not help, because a concurrent CLI process collides the same way.
        2. On the destination. os.replace is atomic against interruption but not
           against a second concurrent replace of the same target -- Windows
           returns ERROR_ACCESS_DENIED (errno 13) for roughly 13% of replaces
           under 8-way contention. Fixed by _SAVE_REPLACE_LOCK; the writer's
           replace retry cannot carry this alone, because its budget is finite
           while the collision rate is not small.

        The retry is therefore left to do only what it was written for: absorb
        genuine external locks (OneDrive sync, another process), which no
        in-process lock can serialise.

        The document is checked against the schema first, and what is written,
        and held in ``data`` afterwards, is the schema's normalised document
        (as :class:`Config` reads it). A document the schema refuses is not
        written. Nor is any document when config.yaml changed on disk
        since this object read or last saved it (:meth:`changed_on_disk`: its
        modification time or size moved, or the file is gone), checked under the
        replace lock just before the write; a write by another process inside
        that last stat-to-replace gap is not caught, since the file system offers
        no compare-and-swap. On any failure (a refusal, or the write itself failing)
        ``data`` goes back to the document last read or written and the error is
        raised, so a change that did not reach config.yaml never lingers in a
        shared Config (the GUI's routes change ``data`` in place before saving).

        Raises
        ------
        ConfigUpdateRefused
            The schema refuses ``data``, carrying every issue; config.yaml is
            unchanged.
        ConfigChangedOnDisk
            config.yaml changed on disk since it was read or last saved; it keeps
            that change. A ``ConfigUpdateRefused``.
        OSError
            The write failed (``PermissionError`` once the atomic writer's retry
            window for a held file is spent); config.yaml is unchanged.
        """

        def dump(path: Path) -> None:
            with open(path, "w", encoding="utf-8") as f:
                yaml.dump(document, f, default_flow_style=False, sort_keys=False)

        try:
            try:
                document = normalised_document(self.data)
            except ConfigRefused as refused:
                raise ConfigUpdateRefused(refused.issues) from refused
            with _SAVE_REPLACE_LOCK:
                if self.changed_on_disk():
                    raise ConfigChangedOnDisk(Path(self._config_path))
                write_atomically(Path(self._config_path), dump)
                self._file_signature = _file_signature(self._config_path)
        except BaseException:
            # The atomic write leaves config.yaml as it was on any failure, so
            # data goes back to match it: get_config() must never serve a change
            # the file does not hold.
            self.data = copy.deepcopy(self._saved_document)
            raise
        self.data = document
        self._saved_document = copy.deepcopy(document)

    def changed_on_disk(self) -> bool:
        """Whether config.yaml differs from what this object last read or wrote:
        its modification time or size moved, or the file is gone."""
        try:
            return _file_signature(self._config_path) != self._file_signature
        except FileNotFoundError:
            return True

    def save_timestamped_copy(
        self, destination_dir: Path, timestamp: str = None
    ) -> Path:
        """Save a timestamped copy of the config file for traceability.

        Args:
            destination_dir: Directory to save the config copy to
            timestamp: Optional timestamp string. If None, generates current timestamp.
                       Format: YYYY-MM-DD_HH-MM-SS

        Returns:
            Path to the saved config file
        """
        from datetime import datetime

        # Generate timestamp if not provided
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

        # Create destination directory if it doesn't exist
        destination_dir = Path(destination_dir)
        destination_dir.mkdir(parents=True, exist_ok=True)

        # Build filename with timestamp
        dest_path = destination_dir / f"config_{timestamp}.yaml"

        # Copy the original config file (preserves exact formatting and comments)
        if Path(self._config_path).exists():
            shutil.copy2(self._config_path, dest_path)
        else:
            # Fallback: save current state if original file doesn't exist
            with open(dest_path, "w", encoding="utf-8") as f:
                yaml.dump(self.data, f, default_flow_style=False, sort_keys=False)

        return dest_path

    def _get_config_path(self):
        """Path to config.yaml in the current working directory. No fallbacks."""
        cwd_config_path = Path.cwd() / "config.yaml"
        if not cwd_config_path.exists():
            raise FileNotFoundError(
                f"No config.yaml found in {Path.cwd()}. "
                "Run 'pivtools-cli init' to create a workspace config."
            )
        return cwd_config_path

    @property
    def config_path(self):
        """Get the path to the config file."""
        return self._config_path

    @property
    def config_dict(self):
        """Access to raw config dictionary for advanced usage."""
        return self.data

    @property
    def time_resolved(self):
        """Backward-compatible: True when frames are individual (not pre-paired).

        Derives from frame_stride: frame_stride > 0 means individual frames
        that need to be paired across files/entries.
        """
        return self.frame_stride > 0

    # ===================== STRIDE-BASED PAIRING PROPERTIES =====================

    @property
    def start_index(self):
        """Return the starting file/frame index (0 or 1)."""
        return self.data["images"]["start_index"]

    @property
    def frame_stride(self):
        """Gap between frame A and frame B within one pair.

        0 = pre-paired (A/B files or container with A+B in one entry)
        1 = consecutive frames (1+2, or 3+4, etc.)
        N = custom gap (frame 1 paired with frame 1+N)
        """
        return self.data["images"]["frame_stride"]

    @property
    def pair_stride(self):
        """Gap between the start of consecutive pairs.

        1 = overlapping (time-resolved: 1+2, 2+3, 3+4)
        2 = non-overlapping (skip: 1+2, 3+4, 5+6)
        N = custom gap
        """
        return self.data["images"]["pair_stride"]

    @property
    def pairing_preset(self):
        """Return the pairing preset name.

        Values: 'time_resolved', 'skip_frames', 'ab_format', 'pre_paired', 'custom'
        """
        return self.data["images"]["pairing_preset"]

    @property
    def image_format(self) -> Tuple[str, ...]:
        """``images.image_format`` as a tuple, blank entries left out.

        - Single format: ("format",)
        - A/B pair: ("format_A", "format_B")

        Raises
        ------
        ValueError
            Every entry is blank, naming the key.
        """
        raw = self.data["images"]["image_format"]
        formats = tuple(r for r in raw if r)
        # The schema accepts blank entries, so a list of only blanks is refused here.
        if not formats:
            raise ValueError(
                f"images.image_format holds no file-name pattern, only blanks: {raw!r}"
            )
        return formats

    @property
    def image_type(self) -> str:
        """``images.image_type``: 'standard', 'cine', 'pivraw', 'lavision_set' or
        'lavision_im7'."""
        return self.data["images"]["image_type"]

    @property
    def is_container_format(self) -> bool:
        """Return True if format stores multiple frames in single container.

        Container formats (one file holds many timestamps):
        - cine: Single-camera video container (one file per camera)
        - pivraw: PIVTOOLS Acquisition run container (one file per camera)
        - lavision_set: Multi-camera container (all cameras in one file)

        NOT containers (one file per timestamp):
        - lavision_im7 with % pattern: Each IM7 file is one timestamp,
          even though it may contain multiple cameras within that timestamp.
          We count IM7 files to get the number of frame pairs.
        """
        # Only .set, .cine and .pivraw are true multi-timestamp containers
        return self.image_type in CONTAINER_IMAGE_TYPES

    @property
    def is_single_camera_container(self) -> bool:
        """Return True if container has one camera per file (.cine, .pivraw).

        .cine and .pivraw files contain frames from a single camera. Multi-camera
        setups have one file per camera (e.g., Camera1.cine, Camera2.cine).
        """
        return self.image_type in ("cine", "pivraw")

    @property
    def is_multi_camera_container(self) -> bool:
        """Return True if container has all cameras in one file (like .set, .im7).

        .set and .im7 files store data from all cameras in a single file,
        with camera_no parameter used to extract specific camera data.

        For IM7: Returns False if images_use_camera_subfolders is True,
        since each file contains only one camera's data in that case.
        """
        if self.image_type == "lavision_im7" and self.images_use_camera_subfolders:
            return False  # Single-camera files when using subfolders
        return self.image_type in ("lavision_set", "lavision_im7")

    @property
    def images_use_camera_subfolders(self) -> bool:
        """Return True if PIV images use camera subfolders for IM7 files.

        When True, IM7 files are expected in camera subdirectories:
        - source_path/Cam1/B00001.im7
        - source_path/Cam2/B00001.im7

        Each file contains only ONE camera's data (no camera_no parameter needed).

        When False (default), all cameras are in one IM7 file per time instance:
        - source_path/B00001.im7 contains all cameras
        - camera_no parameter is used to extract specific camera data.
        """
        return self.data["images"]["use_camera_subfolders"]

    @property
    def base_paths(self):
        return [Path(p) for p in self.data["paths"]["base_paths"]]

    @property
    def source_paths(self):
        from .image_handling.path_utils import normalise_source_path

        return [
            Path(normalise_source_path(str(s)))
            for s in self.data["paths"]["source_paths"]
        ]

    @property
    def camera_count(self):
        """Return the total number of cameras."""
        return self.data["paths"]["camera_count"]

    @property
    def camera_numbers(self):
        """Return list of camera numbers to process.

        Supports a single-camera override via the PIV_CAMERA environment
        variable. Invalid values fail loudly (no silent fallback): a
        non-integer raises ValueError, and so does a camera outside
        1..camera_count. The schema has checked ``paths.camera_numbers`` at read.

        WARNING: the override is PROCESS-GLOBAL. It must only ever be set in
        short-lived CLI/subprocess contexts (the instantaneous/ensemble CLI
        handlers set it, then the process exits; PIV jobs run as subprocesses).
        Do NOT set PIV_CAMERA in the long-lived GUI Flask process — every
        caller of this property (statistics, video, merging, transforms, ...)
        would silently flip to single-camera mode for the rest of the process.
        """
        env_cam = os.environ.get("PIV_CAMERA")
        if not env_cam:
            return self.data["paths"]["camera_numbers"]
        numbers = [int(env_cam)]  # non-int raises ValueError — intentional
        max_allowed = self.camera_count
        # The environment override never passes the schema, so its range is checked here.
        if any(n > max_allowed or n < 1 for n in numbers):
            raise ValueError(
                f"Camera numbers {numbers} must be between 1 and {max_allowed}"
            )
        return numbers

    # ===================== STEREO PAIR PROPERTIES =====================

    @property
    def stereo_pairs(self) -> List[Tuple[int, int]]:
        """Auto-derive stereo camera pairs from camera_numbers order.

        Cameras are paired sequentially: [1,2,3,4] -> [(1,2), (3,4)]
        This means cameras 1,2 form stereo pair 1, cameras 3,4 form stereo pair 2.

        Returns
        -------
        List[Tuple[int, int]]
            List of (cam1, cam2) tuples for stereo processing
        """
        cameras = self.camera_numbers
        pairs = []
        for i in range(0, len(cameras) - 1, 2):
            if i + 1 < len(cameras):
                pairs.append((cameras[i], cameras[i + 1]))
        return pairs

    @property
    def is_stereo_setup(self) -> bool:
        """Return True if this is a stereo PIV setup.

        Determined by calibration.active being the Stereo tab's method,
        ``STEREO_CALIBRATION_METHOD``, whatever board the calibration used.

        Returns
        -------
        bool
            True if stereo calibration is active
        """
        return self.active_calibration_method == STEREO_CALIBRATION_METHOD

    @property
    def camera_folders(self):
        return [self.get_camera_folder(n) for n in self.camera_numbers]

    @property
    def num_images(self) -> int:
        """Return the number of image files (not pairs)."""
        return self.data["images"]["num_images"]

    @property
    def num_loops(self) -> int:
        """Number of acquisition loops (separate source files/folders).

        When > 1, multiple sources are combined into one larger dataset.
        Works with any image type:
        - lavision_set: separate .set files (e.g., loop=0.set, loop=1.set)
        - cine: separate folders each containing .cine files
          (e.g., experiment_0/, experiment_1/)
        - standard/im7: separate folders each containing image files

        The loop pattern is detected from the last number in the
        source_path name (file or directory).
        """
        return self.data["images"]["num_loops"]

    @property
    def per_loop_frame_pairs(self) -> int:
        """Frame pairs within a single loop.

        This is the number of pairs from one source (file or folder) before
        considering multiple loops. The total across all loops is num_frame_pairs.

        Every image type but ``.pivraw`` counts pairs from ``num_images`` with
        the stride formula. A ``.pivraw`` run pairs its cameras by trigger
        (:meth:`pivraw_alignment`), so its count is the aligned pairs, capped
        by the stride formula on ``num_images``: ``num_images`` keeps its
        meaning of a processing subset (the first aligned pairs, at most as
        many as that many frames of a clean run give). Only the active source
        paths are aligned (:attr:`active_source_paths`): an inactive run is not
        processed, so it cannot block the active ones.

        Raises
        ------
        PairingStrideError
            Every other image type: the strides cannot be read from this image
            type (:meth:`_require_strides_suit_source`).
        PivrawError
            ``.pivraw``: no source path is active, an active run cannot be
            aligned, the pairing does not suit it, or the active runs align
            different numbers of pairs.
        """
        return self._per_loop_pairs(self.active_source_paths)

    def _per_loop_pairs(self, sources: List[Path]) -> int:
        """:attr:`per_loop_frame_pairs` for the datasets ``sources``.

        ``sources`` is used by ``.pivraw`` only, whose runs are each aligned;
        every other type counts from ``num_images`` alone. Raises as
        :attr:`per_loop_frame_pairs` does.
        """
        if self.image_type != "pivraw":
            self._require_strides_suit_source()
            return self._stride_pair_count()
        from .image_handling.readers.pivraw_reader import PivrawError

        if not sources:
            raise PivrawError(
                "No source path is active (paths.active_paths), so no .pivraw "
                "run is aligned and there is no pair count."
            )
        aligned = {
            str(source): len(self.pivraw_alignment(source).pairs) for source in sources
        }
        if len(set(aligned.values())) > 1:
            listed = "; ".join(f"{s}: {n}" for s, n in aligned.items())
            raise PivrawError(
                "Every .pivraw run in one config must hold the same number of "
                f"aligned pairs, since one pair count serves them all ({listed}). "
                "Process the runs in separate configs."
            )
        # align_pivraw_run has refused strides below 1, so the count is defined.
        return min(next(iter(aligned.values())), self._stride_pair_count())

    def _stride_pair_count(self) -> int:
        """Pairs ``num_images`` frames give under the pairing strides.

        Pair n's frame B is ``start_index + (n - 1) * pair_stride +
        frame_stride``, and the last of ``num_images`` frames is ``start_index
        + num_images - 1``, so n runs to ``(num_images - 1 - frame_stride) //
        pair_stride + 1``. ``frame_stride`` 0 (pre-paired) is the same formula:
        every ``pair_stride``-th of ``num_images`` entries.
        """
        span = self.num_images - 1 - self.frame_stride
        return max(0, span // self.pair_stride + 1)

    # Image types whose frames are numbered from 1 by their own reader, with the
    # file extension a refusal names. A .set numbers its entries 1..N as DaVis
    # does (read_set_frame / read_set_pair take 1-based entries), and the .cine
    # reader takes 1-based frames it offsets by the camera's FirstImageNo. A
    # start_index of 0 asks these readers for a frame that does not exist.
    _ONE_BASED_IMAGE_TYPES = {"lavision_set": ".set", "cine": ".cine"}

    def _require_strides_suit_source(self) -> None:
        """Refuse, by name, strides the image type cannot be read with.

        ``.pivraw`` is not checked here: :meth:`pivraw_alignment` decides its
        pairing from the trigger record and refuses its own. The strides' own
        ranges are the schema's; these rules join a stride to the image type,
        which the schema does not.

        Raises
        ------
        PairingStrideError
            ``start_index`` is below 1 on a ``.set`` or ``.cine``, or
            ``frame_stride`` is 0 on a ``.cine`` (a .cine holds one frame per
            image, so there is no A+B entry to read pre-paired).
        """
        fs, si = self.frame_stride, self.start_index
        ext = self._ONE_BASED_IMAGE_TYPES.get(self.image_type)
        if ext is not None and si < 1:
            raise PairingStrideError(
                f"images.start_index is {si}, but a {ext} numbers its frames "
                "from 1, so there is no frame 0. Set start_index to 1 (or to "
                "the first frame to process)."
            )
        if self.image_type == "cine" and fs == 0:
            raise PairingStrideError(
                "images.frame_stride is 0 (pre-paired), but a .cine holds one "
                "frame per image, so there is no A+B entry. Set frame_stride 1 "
                "(pair_stride 1 overlapping, 2 for consecutive pairs)."
            )

    @property
    def active_source_paths(self) -> List[Path]:
        """The source paths of :attr:`active_paths`, in that order."""
        return [self.source_paths[i] for i in self.active_paths]

    def pivraw_alignment(self, source: Optional[Path] = None) -> "PivrawAlignment":
        """The trigger alignment of one ``.pivraw`` run, with this config's pairing.

        The strides are in recorded frames: a double-frame run takes the
        skip_frames preset (A with B of each trigger), a time-resolved run pairs
        trigger t with t + ``frame_stride``, stepped by ``pair_stride``. The
        cameras aligned are the ones selected for processing
        (``paths.camera_numbers``), so a deselected camera cannot block them.

        Parameters
        ----------
        source : Path, optional
            The run folder. None means the first source path.

        Raises
        ------
        PivrawError
            ``start_index`` is not 1 or ``num_loops`` is not 1 (an aligned run
            numbers its own pairs from 1, and each run is aligned on its own),
            or :func:`align_pivraw_run` refuses the run.
        """
        from .image_handling.readers.pivraw_reader import (
            PivrawError,
            align_pivraw_run,
        )

        if self.start_index != 1:
            raise PivrawError(
                f"images.start_index is {self.start_index}; a .pivraw run is "
                "paired by trigger and numbers its pairs from 1, so it must be 1."
            )
        if self.num_loops != 1:
            raise PivrawError(
                f"images.num_loops is {self.num_loops}; each .pivraw run is "
                "aligned by trigger on its own, so loops are not supported. List "
                "the runs as source_paths."
            )
        run_dir = Path(source) if source is not None else self.source_paths[0]
        return align_pivraw_run(
            run_dir, self.frame_stride, self.pair_stride, cameras=self.camera_numbers
        )

    @property
    def num_frame_pairs(self):
        """Total frame pairs across all loops.

        Uses the unified stride formula per loop, multiplied by num_loops:
        (num_images - 1 - frame_stride) // pair_stride + 1 per loop.

        Examples (single loop):
            time_resolved (fs=1, ps=1): 100 images → 99 pairs
            skip_frames   (fs=1, ps=2): 100 images → 50 pairs
            ab_format     (fs=0, ps=1): 100 images → 100 pairs
            pre_paired    (fs=0, ps=1): 100 images → 100 pairs
            every 2nd pre-paired entry (fs=0, ps=2): 100 images → 50 pairs

        With num_loops=3 and 40 per-loop pairs: returns 120.

        Returns
        -------
        int
            Number of frame pairs (always >= 0)
        """
        return self.num_loops * self.per_loop_frame_pairs

    def require_frame_pairs(self, active_paths: Optional[List[int]] = None) -> int:
        """The frame-pair count, for a caller that must refuse an unpairable source first.

        A job start or a calibration check calls it before anything runs, so a
        source the job cannot pair stops there with the same message rather
        than later inside the job.

        Parameters
        ----------
        active_paths : list of int, optional
            The datasets the job will process, already resolved (the GUI's Run
            PIV passes the request's, which never reach ``paths.active_paths``
            in the file). None pairs :attr:`active_paths`, as the job does with
            no override.

        Returns
        -------
        int
            :attr:`num_frame_pairs` over those datasets.

        Raises
        ------
        PivrawError
            ``.pivraw``: the run cannot be aligned or the pairing does not suit
            it (:attr:`per_loop_frame_pairs`).
        PairingStrideError
            Every other image type: strides it cannot be read with.
        """
        if active_paths is None:
            return self.num_frame_pairs
        sources = [self.source_paths[i] for i in active_paths]
        return self.num_loops * self._per_loop_pairs(sources)

    def get_loop_source_path(self, source_path: Path, loop_idx: int) -> Path:
        """Get the source file/directory path for a specific loop index.

        Infers the loop pattern from the LAST number in the source_path name.
        Works with both files (.set) and directories (.cine, standard):
        - source_path=.../loop=0.set, loop_idx=3 -> .../loop=3.set
        - source_path=.../experiment_0, loop_idx=2 -> .../experiment_2
        - source_path=.../30deg_250hz_1000dt_0, loop_idx=1 -> .../30deg_250hz_1000dt_1

        Uses the last number to avoid matching numbers embedded in the
        experiment description (e.g., "30degree" or "250hz").

        Args:
            source_path: Path to the base source (loop 0) — file or directory
            loop_idx: Zero-based loop index

        Returns:
            Path to the source for the given loop

        Raises:
            ValueError: If no number can be detected in the name
        """
        if self.num_loops <= 1:
            return source_path

        source_path = Path(source_path)
        name = source_path.name

        # Find the LAST number in the name (avoids matching "30degree", "250hz", etc.)
        matches = list(re.finditer(r"(\d+)", name))
        if not matches:
            raise ValueError(f"Cannot detect loop number in: {name}")

        match = matches[-1]
        base_number = int(match.group(1))
        new_number = base_number + loop_idx

        # Preserve zero-padding width (e.g., "001" stays 3 digits)
        num_width = match.end(1) - match.start(1)
        if num_width > 1:
            new_number_str = str(new_number).zfill(num_width)
        else:
            new_number_str = str(new_number)

        new_name = name[: match.start(1)] + new_number_str + name[match.end(1) :]
        return source_path.parent / new_name

    def resolve_loop_for_pair(self, global_pair_1based: int) -> tuple:
        """Resolve a global pair number to (loop_idx, local_pair_1based).

        E.g., with 40 per-loop pairs:
          pair 1  -> (0, 1)
          pair 40 -> (0, 40)
          pair 41 -> (1, 1)
          pair 80 -> (1, 40)

        Args:
            global_pair_1based: 1-based global pair number

        Returns:
            Tuple of (loop_idx, local_pair_1based)
        """
        per_loop = self.per_loop_frame_pairs
        loop_idx = (global_pair_1based - 1) // per_loop
        local_pair = (global_pair_1based - 1) % per_loop + 1
        return (loop_idx, local_pair)

    @property
    def pairing_mode(self):
        """Backward-compatible: derives from pairing_preset."""
        preset = self.pairing_preset
        if preset in ("time_resolved", "ab_format", "pre_paired"):
            return "sequential"
        return "skip"

    def get_frame_pair_indices(
        self,
        pair_number: int,
        camera: Optional[int] = None,
        source: Optional[Path] = None,
    ) -> tuple:
        """Get the file/frame indices for a given pair number.

        ``.pivraw`` runs are paired by trigger, and each camera's file frames
        of pair n come from the run's alignment: ``camera`` is required, and
        ``source`` names the run folder (None means the first source path).
        Every other image type ignores both and uses the unified stride formula:
            pair_start = start_index + (pair_number - 1) * pair_stride
            frame_a = pair_start
            frame_b = pair_start + frame_stride  (or pair_start if frame_stride == 0)

        Args:
            pair_number: 1-based pair number (pair 1, pair 2, etc.)

        Returns:
            tuple: (frame_a_idx, frame_b_idx) for the reader to use

        Examples:
            ab_format (si=1, fs=0, ps=1):
                pair 1 → (1, 1), pair 2 → (2, 2)
            time_resolved (si=1, fs=1, ps=1):
                pair 1 → (1, 2), pair 2 → (2, 3)
            skip_frames (si=1, fs=1, ps=2):
                pair 1 → (1, 2), pair 2 → (3, 4)
            pre_paired (si=1, fs=0, ps=1):
                pair 1 → (1, 1), pair 2 → (2, 2)
            zero-based time_resolved (si=0, fs=1, ps=1):
                pair 1 → (0, 1), pair 2 → (1, 2)

        Raises:
            ValueError: ``.pivraw`` without ``camera``.
            PairingStrideError: Strides the image type cannot be read with
                (:meth:`_require_strides_suit_source`).
            PivrawError: ``.pivraw`` whose run cannot be aligned, or a pair or
                camera outside it.
        """
        if self.image_type == "pivraw":
            if camera is None:
                raise ValueError(
                    "A .pivraw run is paired by trigger, and its file frames "
                    "differ per camera: pass the camera."
                )
            return self.pivraw_alignment(source).file_frames(pair_number, camera)

        self._require_strides_suit_source()
        si = self.start_index
        fs = self.frame_stride
        ps = self.pair_stride

        pair_start = si + (pair_number - 1) * ps

        if fs == 0:
            return (pair_start, pair_start)
        else:
            return (pair_start, pair_start + fs)

    def frame_pair_indices_batch(
        self,
        first_pair: int,
        count: int,
        camera: int,
        source: Optional[Path] = None,
    ) -> List[Tuple[int, int]]:
        """:meth:`get_frame_pair_indices` for ``count`` pairs from ``first_pair``.

        A ``.pivraw`` run's alignment is looked up once for the batch: each
        lookup lists the run folder and stats every camera's files, so a
        lookup per pair cost that I/O ``count`` times. The indices are the
        same as pair by pair.

        Raises:
            PivrawError: As :meth:`get_frame_pair_indices`.
        """
        pairs = range(first_pair, first_pair + count)
        if self.image_type != "pivraw":
            return [self.get_frame_pair_indices(n) for n in pairs]
        alignment = self.pivraw_alignment(source)
        return [alignment.file_frames(n, camera) for n in pairs]

    def image_shape_for(self, camera: int) -> tuple[int, int]:
        """
        Return camera ``camera``'s image shape (H, W), auto-detected from its
        first image and cached per camera.

        Each camera keeps its own shape: cameras on one rig can differ in
        sensor size (alk235's five span 3472-3536 rows) or in rotation (a
        90 degree transformer presents (W, H)). Every reader of the shape --
        batch buffers, Dask chunk shapes, window grids, masks -- asks for the
        camera it is working on.

        There is deliberately no config override. Honouring a stored shape
        that has gone stale would silently break every window-grid
        computation downstream. Detection reads metadata or one image and is
        cached, so an override buys nothing.

        Parameters
        ----------
        camera : int
            1-based camera number.

        Returns
        -------
        tuple[int, int]
            (H, W) of this camera's frames as the reader returns them.
        """
        if camera not in self._detected_image_shapes:
            shape = self._detect_image_shape(camera)
            self._detected_image_shapes[camera] = shape
            logging.info("Auto-detected image shape for camera %d: %s", camera, shape)

        return self._detected_image_shapes[camera]

    def _detect_image_shape(self, camera_num: int) -> tuple:
        """
        Detect one camera's image shape by reading its first image (.set uses
        container index metadata only -- no pixel decode).

        Handles all image formats including .set, .im7, .cine, and standard formats.
        For container formats, passes the required camera and image parameters.

        Parameters
        ----------
        camera_num : int
            1-based camera number whose shape is detected.

        Returns
        -------
        tuple
            (H, W) shape of images
        """
        from .image_handling.load_images import read_image

        source_path = self.source_paths[0]
        image_format = self.image_format
        img_type = self.image_type

        logging.debug(
            f"_detect_image_shape: image_format = {image_format}, image_type = {img_type}"
        )
        logging.debug(f"Source path: {source_path}, Camera: {camera_num}")

        format_str = image_format[0]  # Always tuple now

        from .image_handling.path_utils import camera_path_for

        camera_path = camera_path_for(self, source_path, camera_num)

        logging.debug(f"Camera path: {camera_path}")

        # Determine start index
        start_idx = self.start_index

        # Construct file path based on image type
        if img_type == "lavision_set":
            # For .set files, source_path IS the .set file - use directly
            # (don't append format_str as that would create invalid path)
            file_path = camera_path
        elif img_type == "lavision_im7":
            file_path = camera_path / (format_str % start_idx)
        elif img_type in ("cine", "pivraw"):
            # CINE / PIVRAW: format uses %d for camera number
            container_filename = format_str % camera_num
            file_path = camera_path / container_filename
        else:
            # Standard files: frame A's file at start_index (the fixed file
            # when frame A is fixed), named by the reader's own rule.
            from .image_handling.load_images import pair_file_names

            file_path = camera_path / pair_file_names(self, start_idx, start_idx)[0]

        logging.debug(f"Trying to read file: {file_path}")

        if not file_path.exists():
            raise FileNotFoundError(
                f"Image file not found: {file_path}. "
                "Check your source_path and image_format in config.yaml"
            )

        try:
            # Read with appropriate parameters for each format
            if img_type == "lavision_set":
                # Shape comes from the container's index metadata -- no pixel
                # decode needed. Going through the registered pair reader here
                # assumed pre-paired stream math, which crashed on time-resolved
                # containers (any camera whose B-stream index exceeds the stream
                # count) and could return a wrong stream's shape on a
                # mixed-resolution rig (alk235's five cameras span 3472-3536
                # rows, so "any stream's shape" is not this camera's shape).
                from .image_handling.readers.set_reader import (
                    camera_streams,
                    read_set_info,
                )

                info = read_set_info(file_path)
                stream_idx = camera_streams(
                    file_path, camera_num, self.camera_count, pair=False, set_info=info
                )[0]
                # Output shape, after the stream's transformers: a 90 degree
                # rotation reads as (W, H) of the index header.
                shape = info.frames[stream_idx].shape
                logging.debug(f"Detected image shape: {shape}")
                return shape
            elif img_type == "lavision_im7":
                # Shape comes from the .im7 header -- every frame in a buffer
                # shares it, so no pixel decode is needed. Going through the
                # registered pair reader assumed two frames per camera: on a
                # time-resolved multi-camera buffer (one frame per camera) any
                # first camera above size_f/2 asked for a frame past the end
                # and raised, for a correctly configured recording.
                from .image_handling.readers.im7_reader import get_im7_frame_shape

                shape = get_im7_frame_shape(file_path)
                if not self.images_use_camera_subfolders:
                    # Multi-camera buffer: derive the stride the way every read
                    # path does, so a camera_count that does not match the file
                    # fails here by name rather than later.
                    from .image_handling.load_images import (
                        _detect_im7_frames_per_camera,
                    )
                    from .image_handling.readers.im7_reader import (
                        get_im7_frame_count,
                    )

                    fpc = _detect_im7_frames_per_camera(file_path, self.camera_count)
                    size_f = get_im7_frame_count(file_path)
                    if (camera_num - 1) * fpc >= size_f:
                        raise ValueError(
                            f"Camera {camera_num} at {fpc} frame(s) per camera "
                            f"requires frame {(camera_num - 1) * fpc}, but "
                            f"{file_path.name} holds only {size_f}."
                        )
                logging.debug(f"Detected image shape: {shape}")
                return shape
            elif img_type == "pivraw":
                # Shape comes from the sidecar (BayerRG8 halves it) -- no
                # pixel decode, and no pairing assumption.
                from .image_handling.readers.pivraw_reader import (
                    get_pivraw_image_shape,
                )

                shape = get_pivraw_image_shape(file_path)
                logging.debug(f"Detected image shape: {shape}")
                return shape
            elif img_type == "cine":
                # The first frame's shape: one decode, and no pairing
                # assumption (the pair reader needs both frames named).
                from .image_handling.readers.cine_reader import get_cine_image_shape

                shape = get_cine_image_shape(str(file_path))
                logging.debug(f"Detected image shape: {shape}")
                return shape
            else:
                # Regular files don't need extra parameters
                img = read_image(str(file_path))

            # Handle both single images and image pairs
            if img.ndim == 3 and img.shape[0] == 2:
                # Image pair returned (e.g., from .im7 or .set)
                shape = tuple(img.shape[1:])
            else:
                # Single image
                shape = tuple(img.shape)

            logging.debug(f"Detected image shape: {shape}")
            return shape

        except Exception as e:
            own_reader = img_type in _OWN_READER_IMAGE_TYPES
            if own_reader and isinstance(e, (ValueError, OSError)):
                raise
            if own_reader:
                advice = (
                    "PIVTOOLs' reader does not handle what it found in this file: "
                    "report it, with the file."
                )
            else:
                advice = "Check that the file is a valid image of its format."
            raise ValueError(
                f"Could not read the image shape from {file_path} "
                f"({type(e).__name__}: {e}). {advice}"
            ) from e

    @property
    def batch_size(self):
        """
        Batch size for image processing.

        Automatically capped at per_loop_frame_pairs to prevent batches from
        crossing loop boundaries (each batch reads from a single .set file).
        """
        configured_size = self.data["batches"]["size"]
        max_size = self.per_loop_frame_pairs

        # Cap batch size at per-loop frame pairs (batches must not cross loop boundaries)
        actual_size = min(configured_size, max_size)

        if actual_size < configured_size:
            logging.debug(
                f"Batch size capped at {actual_size} (configured: {configured_size}, "
                f"max allowed: {max_size} per-loop frame pairs)"
            )

        return actual_size

    @property
    def filters(self) -> list:
        """The preprocessing filter blocks (``filters``), in the order they run."""
        return self.data["filters"]

    @property
    def gain_normalisation(self) -> bool:
        """Two-pass per-frame laser-gain normalisation (preprocessing.gain_normalisation).

        When True, an eager pre-pass computes ensemble mean images <A>, <B>
        per camera and a per-frame gain by least-squares regression against
        them over unmasked pixels:

            g_i = sum(I_i * ref) / sum(ref**2)

        (gain-only, no offset — the model validated on Cam4 2026-07-27).
        Each frame is then divided by its scalar gain at the head of the
        filter pipeline, before pixel-mask zeroing and all configured
        filters, in both the ensemble and instantaneous pipelines. Removes
        per-frame laser energy drift and A/B pulse-energy imbalance at
        source. Costs two extra full reads of the dataset per camera per
        run.
        """
        return self.data["preprocessing"]["gain_normalisation"]

    @property
    def vector_format(self) -> str:
        """``images.vector_format``'s one entry, a pattern like "%05d.mat"."""
        return self.data["images"]["vector_format"][0]

    # --- Statistics properties ---
    @property
    def statistics(self) -> dict:
        """Return full statistics configuration block."""
        return self.data["statistics"]

    @property
    def statistics_enabled_methods(self) -> dict:
        """Return dictionary of enabled statistics methods.

        Returns
        -------
        dict
            Dictionary with method names as keys and booleans as values.
            Keys match frontend IDs for 1:1 mapping.
            E.g., {'mean_velocity': True, 'mean_stresses': True, ...}
        """
        return self.statistics["enabled_methods"]

    @property
    def statistics_enabled_list(self) -> list:
        """Return list of enabled statistics method names.

        Returns
        -------
        list
            List of method names that are enabled (True).
            E.g., ['mean_velocity', 'mean_stresses', 'mean_tke']
        """
        methods = self.statistics_enabled_methods
        return [name for name, enabled in methods.items() if enabled]

    @property
    def statistics_gamma_radius(self) -> int:
        """Return gamma function radius parameter.

        Used for gamma1 and gamma2 vortex identification.

        Returns
        -------
        int
            Radius in grid points
        """
        return self.statistics["gamma_radius"]

    @property
    def statistics_save_figures(self) -> bool:
        """Return whether to save statistics figures.

        Returns
        -------
        bool
            True to save figures
        """
        return self.statistics["save_figures"]

    @property
    def statistics_type_name(self) -> str:
        """Return statistics type name for folder organization.

        Returns
        -------
        str
            Type name
        """
        return self.statistics["type_name"]

    @property
    def statistics_source_endpoint(self) -> str:
        """Return source endpoint for statistics.

        Determines what data type statistics are computed on:
        - 'instantaneous': Single-frame PIV vectors
        - 'ensemble': Ensemble-averaged vectors
        - 'merged': Multi-camera merged vectors
        - 'stereo': 3D stereo PIV vectors

        Returns
        -------
        str
            Source endpoint
        """
        return self.statistics["source_endpoint"]

    @property
    def statistics_workflow(self) -> str:
        """Return statistics workflow preference.

        Options:
        - 'per_camera': Compute stats for each camera independently
        - 'after_merge': Only compute stats on merged data
        - 'both': Compute per-camera stats then merged stats

        Returns
        -------
        str
            Workflow preference
        """
        return self.statistics["workflow"]

    @property
    def statistics_process_cameras(self) -> bool:
        """Return whether to process individual camera data.

        Returns
        -------
        bool
            True to process individual cameras
        """
        return self.statistics["process_cameras"]

    @property
    def statistics_process_merged(self) -> bool:
        """Return whether to process merged camera data.

        Returns
        -------
        bool
            True to process merged data
        """
        return self.statistics["process_merged"]

    @property
    def statistics_process_uncalibrated(self) -> bool:
        """Return whether to process uncalibrated data (diagnostics only).

        An uncalibrated run computes the correlation-quality diagnostics and
        nothing else — the quality channels (peak_mag, peak_ratio, nan_reason)
        exist only in uncalibrated vector files.

        Returns
        -------
        bool
            True to process uncalibrated data
        """
        return self.statistics["process_uncalibrated"]

    @property
    def instantaneous_runs(self):
        return self.data["instantaneous_piv"]["runs"]

    @property
    def instantaneous_runs_0based(self):
        return [r - 1 for r in self.instantaneous_runs]

    @property
    def instantaneous_window_sizes(self):
        return self.data["instantaneous_piv"]["window_size"]

    @property
    def instantaneous_overlaps(self):
        return self.data["instantaneous_piv"]["overlap"]

    @property
    def plots(self):
        # Return the 'plots' dict from config.yaml
        return self.data["plots"]

    @property
    def plot_save_extension(self):
        return self.plots["save_extension"]

    @property
    def plot_save_pickle(self):
        return self.plots["save_pickle"]

    @property
    def plot_fontsize(self):
        return self.plots["fontsize"]

    @property
    def plot_title_fontsize(self):
        return self.plots["title_fontsize"]

    # --- Video properties (single dict format) ---

    @property
    def video(self) -> dict:
        """Return full video configuration block."""
        return self.data["video"]

    @property
    def video_base_path_idx(self) -> int:
        """Return base path index for video operations."""
        return self.video["base_path_idx"]

    @property
    def video_camera(self) -> int:
        """Return camera number for video (1-based)."""
        return self.video["camera"]

    @property
    def video_data_source(self) -> str:
        """Return data source: 'calibrated', 'uncalibrated', 'merged', 'inst_stats'."""
        return self.video["data_source"]

    @property
    def video_variable(self) -> str:
        """Return variable name for video."""
        return self.video["variable"]

    @property
    def video_run(self) -> int:
        """Return run number (1-based)."""
        return self.video["run"]

    @property
    def video_piv_type(self) -> str:
        """Return PIV type: 'instantaneous' or 'ensemble'."""
        return self.video["piv_type"]

    @property
    def video_cmap(self) -> str:
        """Return colormap name. 'default' means auto-select."""
        return self.video["cmap"]

    @property
    def video_lower_limit(self) -> Optional[float]:
        """``video.lower``, the lower colour limit; '' or null means automatic (None)."""
        val = self.video["lower"]
        if val == "" or val is None:
            return None
        return float(val)

    @property
    def video_upper_limit(self) -> Optional[float]:
        """``video.upper``, the upper colour limit; '' or null means automatic (None)."""
        val = self.video["upper"]
        if val == "" or val is None:
            return None
        return float(val)

    @property
    def video_fps(self) -> int:
        """Return video frame rate."""
        return self.video["fps"]

    @property
    def video_crf(self) -> int:
        """Return video CRF quality (lower = higher quality)."""
        return self.video["crf"]

    @property
    def video_resolution(self) -> Optional[Tuple[int, int]]:
        """``video.resolution`` as (height, width), or None for the native size."""
        res = self.video["resolution"]
        if isinstance(res, str):
            return VIDEO_FRAME_SIZES[res]
        return (res[0], res[1])

    @property
    def video_resolution_str(self) -> str:
        """Return resolution as string: 'native', '1080p', or '4k'."""
        res = self.video["resolution"]
        if isinstance(res, str):
            return res
        elif isinstance(res, (list, tuple)):
            if res[0] >= 2160:
                return "4k"
        return "1080p"

    @property
    def video_source_endpoint(self) -> str:
        """Return source endpoint for video creation.

        Determines what data type to create video from:
        - 'instantaneous': Single-frame PIV vectors (has temporal sequence)
        - 'merged': Multi-camera merged vectors (has temporal sequence)

        Note: 'ensemble' is not allowed (no temporal sequence - just mean field).

        Returns
        -------
        str
            Source endpoint
        """
        return self.video["source_endpoint"]

    # --- Calibration pointer ---
    # The YAML holds only the pointer to calibration data (sources, active
    # method). Image format, board geometry, dt, etc. live in the per-source
    # settings sidecar (pivtools_core.calibration_settings.load_settings).

    @property
    def calibration_sources(self) -> list:
        """Return list of calibration source paths (REQUIRED for calibration).

        These are direct paths to calibration image locations:
        - For container formats (.set, .cine): path to the container file
        - For standard formats (.tiff, etc.): path to directory containing images

        Camera subfolders (Cam1/, Cam2/) are applied relative to these paths
        when use_camera_subfolders is True.
        """
        # normalise_source_path: a pasted path with a stray leading space reaches
        # mkdir as ' C:\...' and Windows rejects it (WinError 123, seen 2026-08-28);
        # surrounding quotes from a shell paste are stripped the same way.
        from .image_handling.path_utils import normalise_source_path

        return [
            Path(normalise_source_path(str(s)))
            for s in self.data["calibration"]["calibration_sources"]
        ]

    def get_calibration_source(self, source_path_idx: int = 0) -> Path:
        """Get calibration source path for the given index.

        Parameters
        ----------
        source_path_idx : int
            Index into calibration_sources list (default: 0)

        Returns
        -------
        Path
            Calibration source path

        Raises
        ------
        CalibrationSourceError
            If calibration_sources is not configured, source_path_idx is not an
            index of it (``CALIBRATION_SOURCE_OUT_OF_RANGE``; a negative index never
            counts from the end), or the entry at source_path_idx is blank (a
            ValueError subclass)
        """
        sources = self.calibration_sources
        if not sources:
            raise CalibrationSourceError(
                f"No calibration source set yet. {_CALIBRATION_SOURCE_PURPOSE} "
                "(calibration.calibration_sources in config.yaml)"
            )
        if not 0 <= source_path_idx < len(sources):
            raise CalibrationSourceError(
                CALIBRATION_SOURCE_OUT_OF_RANGE.format(
                    index=source_path_idx, count=len(sources)
                )
            )
        source = sources[source_path_idx]
        # A blank entry (the GUI saves a cleared source field as '') is Path('') ==
        # Path('.'), the process cwd: a generate route would write its model there
        # and report success.
        if source == Path():
            raise CalibrationSourceError(
                f"Calibration source {source_path_idx + 1} is empty. "
                f"{_CALIBRATION_SOURCE_PURPOSE}"
            )
        return source

    @property
    def calibration(self) -> dict:
        """The calibration block: the pointer keys of config.yaml."""
        return self.data["calibration"]

    @property
    def active_calibration_method(self) -> str:
        """Return ``calibration.active``, the applied calibration method's tab id.

        It decides stereo vs mono for every downstream tool, so the schema
        requires it, one of ``CALIBRATION_ACTIVE_METHODS``.
        """
        return self.calibration["active"]

    # --- Merging properties ---
    @property
    def merging(self) -> dict:
        """Return full merging configuration block."""
        return self.data["merging"]

    @property
    def merging_type_name(self) -> str:
        """Return default vector type for merging.

        Returns
        -------
        str
            Vector type: 'instantaneous', 'ensemble', etc.
        """
        return self.merging["type_name"]

    @property
    def merging_cameras(self) -> list:
        """Return default cameras to merge.

        Falls back to camera_numbers if not explicitly set.

        Returns
        -------
        list
            List of camera numbers to merge (e.g., [1, 2])
        """
        cameras = self.merging["cameras"]
        if cameras:
            return cameras
        return self.camera_numbers

    @property
    def merging_base_path_idx(self) -> int:
        """Return default base path index for merging operations.

        Returns
        -------
        int
            Index into base_paths list
        """
        return self.merging["base_path_idx"]

    @property
    def merging_source_endpoint(self) -> str:
        """Return source endpoint for vector merging.

        Determines what data type to merge:
        - 'instantaneous': Single-frame PIV vectors
        - 'ensemble': Ensemble-averaged vectors

        Note: 'stereo' and 'merged' are not allowed (3D vectors can't merge).

        Returns
        -------
        str
            Source endpoint
        """
        return self.merging["source_endpoint"]

    # --- PIV-specific properties from pypivtools ---
    @property
    def window_sizes(self):
        """Return PIV window sizes from instantaneous_piv configuration."""
        return self.data["instantaneous_piv"]["window_size"]

    @property
    def overlap(self):
        """Return PIV overlap percentages."""
        overlaps = self.data["instantaneous_piv"]["overlap"]
        # Ensure we have as many overlaps as window sizes
        if overlaps and len(overlaps) == 1 and len(self.window_sizes) > 1:
            overlaps = overlaps * len(self.window_sizes)
        return overlaps

    @property
    def num_peaks(self):
        """Return number of peaks to detect in correlation."""
        return self.data["instantaneous_piv"]["num_peaks"]

    @property
    def window_type(self) -> str:
        """Instantaneous correlation window taper, one of ``WINDOW_TYPES``."""
        return self.data["instantaneous_piv"]["window_type"]

    @property
    def backend(self):
        """Return processing backend ('cpu' or 'gpu')."""
        return self.data["processing"]["backend"]

    @property
    def num_passes(self):
        """Return number of PIV passes."""
        return len(self.window_sizes)

    @property
    def debug(self):
        """Return debug flag."""
        return self.data["processing"]["debug"]

    @property
    def auto_compute_params(self):
        """Return True if compute parameters should be auto-detected."""
        return self.data["processing"]["auto_compute_params"]

    def _get_auto_compute_params(self):
        """
        Auto-detect the Dask per-worker memory limit from system resources.
        Results are cached to avoid repeated detection.

        Scope note (2026-07-27): this used to derive ``dask_workers_per_node``
        from ``os.cpu_count()`` and pin ``omp_threads`` to 2. It no longer
        touches either — both now always come from ``processing:`` in the
        config. The thread budget a run spends is ``dask_workers_per_node *
        omp_threads``, and deriving one factor from the core count while the
        other stayed configured made that product unpredictable: on a 20-core
        machine it silently became 20 * 2 = 40 threads. Those two knobs are a
        tuning decision, not something to infer. Memory per worker genuinely
        does depend on the machine, so it stays here.

        Returns
        -------
        dict
            Dictionary with key: dask_memory_limit
        """
        # Return cached result if available
        if self._auto_compute_cache is not None:
            return self._auto_compute_cache

        import psutil

        # Get total system memory in GB
        total_memory_gb = psutil.virtual_memory().total / (1024**3)

        # Divide by the CONFIGURED worker count — these processes are what
        # actually hold memory, and it is no longer cpu_count.
        workers = max(1, int(self.dask_workers_per_node))

        # Dask memory = (total memory - 10%) / workers
        # Reserve 10% for system overhead
        available_memory_gb = total_memory_gb * 0.9
        memory_per_worker_gb = available_memory_gb / workers
        dask_memory_limit = f"{memory_per_worker_gb:.2f}GB"

        logging.warning(
            "auto_compute_params now sizes dask_memory_limit ONLY (changed "
            "2026-07-27). dask_workers_per_node and omp_threads come from "
            "processing: — if this config relied on them being auto-detected, "
            "set them explicitly, or the run uses the defaults (%d worker(s), "
            "%s threads).",
            workers,
            self.omp_threads,
        )
        logging.info("Auto-detected compute parameters:")
        logging.info("  Total memory: %.2f GB", total_memory_gb)
        logging.info("  Workers per node (from config): %d", workers)
        logging.info("  Memory per worker: %s", dask_memory_limit)

        # Cache the result
        self._auto_compute_cache = {
            "dask_memory_limit": dask_memory_limit,
        }

        return self._auto_compute_cache

    @property
    def omp_threads(self):
        """Return number of OMP threads as string.

        Always from ``processing.omp_threads`` — see ``_get_auto_compute_params``
        for why ``auto_compute_params`` no longer overrides this.
        """
        return str(self.data["processing"]["omp_threads"])

    @property
    def dask_workers_per_node(self):
        """Return number of Dask workers per node.

        Always from ``processing.dask_workers_per_node`` — see
        ``_get_auto_compute_params``.
        """
        return self.data["processing"]["dask_workers_per_node"]

    @property
    def dask_memory_limit(self):
        """Return memory limit per Dask worker."""
        if self.auto_compute_params:
            return self._get_auto_compute_params()["dask_memory_limit"]
        return self.data["processing"]["dask_memory_limit"]

    @property
    def dask_max_in_flight_per_worker(self):
        """Max concurrent tasks queued per Dask worker in sliding window.

        Higher values improve pipelining (I/O overlaps with CPU work).
        3 suits a desktop: while one batch correlates (CPU), the next loads (I/O),
        with slack for uneven completion.

        On HPC with fast storage, users can increase to 4-6.
        """
        return self.data["processing"]["dask_max_in_flight_per_worker"]

    @property
    def post_processing_workers(self):
        """Max parallel workers for post-processing (merge, calibrate, statistics, transforms).

        Null: min(cpu_count, 16). Set lower on shared HPC filesystems where
        disk bandwidth saturates before all cores are busy with I/O.
        """
        val = self.data["processing"]["post_processing_workers"]
        if val is not None:
            return int(val)
        return min(os.cpu_count() or 4, 16)

    @property
    def open_dashboard(self):
        """Whether to automatically open the Dask dashboard in a browser tab."""
        return self.data["processing"]["open_dashboard"]

    @property
    def dask_nanny(self):
        """Whether to use nanny processes for Dask workers.

        When True, each worker is managed by a nanny process that monitors
        memory usage and captures exit codes/reasons when workers crash.
        Useful for diagnosing worker failures on HPC clusters.
        """
        return self.data["processing"]["dask_nanny"]

    @property
    def always_batch(self):
        """
        Force batch mode even for spatial filters (unified pipeline).

        When True, ALL processing uses batched pipeline for consistency.

        Returns
        -------
        bool
            Whether to always use batched processing
        """
        return self.data["processing"]["always_batch"]

    @property
    def peak_finder(self):
        """The peak finder (``instantaneous_piv.peak_finder``) as the correlator's
        numeric code, ``PEAK_FINDER_CODES``."""
        return PEAK_FINDER_CODES[self.data["instantaneous_piv"]["peak_finder"]]

    @property
    def peak_fit_impl(self):
        """Peak-fit implementation: 'batch' (default) or 'scalar'.

        'batch' is the lockstep one-window-per-SIMD-lane LM fitter
        (peak_locate_lm_batch.c) for instantaneous gauss4/5/6 fits — 2-3x
        faster per fit, gate-verified against the scalar oracle (bit-identical
        under the libm-exp reference build). Requires a clang/clang-cl build;
        on a build without the batch fitter (plain MSVC cl) correlator init
        raises with instructions to set 'scalar' (no silent fallback). gauss3
        and multi-peak fits always use the scalar path regardless.
        """
        return self.data["instantaneous_piv"]["peak_fit_impl"]

    # --- Ensemble PIV properties ---
    @property
    def ensemble_window_sizes(self):
        """Return ensemble PIV window sizes (``ensemble_piv.window_size``)."""
        return self.data["ensemble_piv"]["window_size"]

    @property
    def ensemble_overlaps(self):
        """Return ensemble PIV overlap percentages (``ensemble_piv.overlap``), one
        per pass: a single overlap is repeated for every pass. The schema refuses
        any other count at read."""
        overlaps = self.data["ensemble_piv"]["overlap"]
        n_passes = len(self.ensemble_window_sizes)
        if len(overlaps) == 1 and n_passes > 1:
            overlaps = overlaps * n_passes
        return overlaps

    @property
    def ensemble_runs(self):
        """Return list of 1-based passes to save for ensemble PIV."""
        return self.data["ensemble_piv"]["runs"]

    @property
    def ensemble_runs_0based(self):
        """Return list of 0-based passes to save for ensemble PIV."""
        return [r - 1 for r in self.ensemble_runs]

    @property
    def ensemble_num_passes(self):
        """Return number of ensemble PIV passes."""
        return len(self.ensemble_window_sizes)

    @property
    def ensemble_window_type(self) -> str:
        """Ensemble correlation window taper, one of ``WINDOW_TYPES``."""
        return self.data["ensemble_piv"]["window_type"]

    @property
    def ensemble_sum_window(self):
        """
        Return sum window size for 'single' ensemble mode.

        Used when ensemble_type is 'single' for a pass, defines the correlation
        summation window size.

        Returns
        -------
        list
            [height, width] of sum window
        """
        sum_window = self.data["ensemble_piv"]["sum_window"]

        # The schema does not compare sum_window with a single pass's window_size.
        ensemble_types = self.ensemble_type
        if "single" in ensemble_types:
            for pass_idx, pass_type in enumerate(ensemble_types):
                if pass_type == "single":
                    win_size = self.ensemble_window_sizes[pass_idx]
                    if sum_window[0] < win_size[0] or sum_window[1] < win_size[1]:
                        raise ValueError(
                            f"Pass {pass_idx}: ensemble_sum_window {sum_window} must be >= "
                            f"window_size {win_size} for single mode"
                        )

        return sum_window

    @property
    def ensemble_sum_fitting_window_enabled(self):
        """
        Return whether sum_fitting_window extraction is enabled.

        Returns
        -------
        bool
            True if extraction is enabled, False otherwise
        """
        return self.data["ensemble_piv"]["sum_fitting_window_enabled"]

    @property
    def ensemble_sum_fitting_window(self):
        """
        Return fitting window size for ensemble correlation planes.

        Only used when sum_fitting_window_enabled is True.
        Correlations are computed on full sum_window but only the central
        sum_fitting_window region is extracted for storage and fitting.

        Returns
        -------
        list or None
            [height, width] of fitting window, or None if disabled.
            Defaults to ensemble_sum_window when unset (no extraction shrink).
        """
        # Check if feature is enabled
        if not self.ensemble_sum_fitting_window_enabled:
            return None

        fit_window = self.data["ensemble_piv"]["sum_fitting_window"]

        if fit_window is None:
            fit_window = self.ensemble_sum_window

        # The schema does not compare sum_fitting_window with sum_window.
        sum_window = self.ensemble_sum_window
        if fit_window[0] > sum_window[0] or fit_window[1] > sum_window[1]:
            raise ValueError(
                f"sum_fitting_window {fit_window} must be <= sum_window {sum_window}"
            )

        return fit_window

    @property
    def ensemble_type(self):
        """
        Return ensemble type for each pass.

        Types:
        - 'std': Standard ensemble averaging of correlation planes
        - 'single': Single-pass mode with sum window

        Returns
        -------
        list
            List of type strings, one per pass, 'standard' read as 'std'
        """
        return [
            "std" if t == "standard" else t for t in self.data["ensemble_piv"]["type"]
        ]

    @property
    def ensemble_store_planes(self):
        """
        Return True if correlation planes should be stored for ensemble PIV.

        When enabled, saves AA, BB, AB correlation planes in 4D format
        to files named 'planes_pass_{pass_number}.mat'.
        """
        return self.data["ensemble_piv"]["store_planes"]

    @property
    def ensemble_save_diagnostics(self):
        """
        Return True if diagnostic images should be saved for ensemble PIV.

        When enabled, saves diagnostic images to a 'filters' subdirectory:
        - First batch, first pair: original images and after each filter applied
        - Each pass: warped images (A_warped, B_warped) for the first image pair

        All images are saved as 8-bit TIFFs for easy visualization.
        """
        return self.data["ensemble_piv"]["save_diagnostics"]

    @property
    def ensemble_resume_from_pass(self) -> int:
        """
        Return the pass index to resume from (1-based).

        When set, ensemble processing will skip passes 1 through (resume_from_pass - 1)
        and load the predictor field from the existing ensemble_result.mat in the
        output directory.

        Returns
        -------
        int
            Pass number to resume from (1-based), or 0 if not resuming
            E.g., 4 means skip passes 1-3 and start processing from pass 4

        Example
        -------
        If you completed passes 1-3 with window sizes [128, 64, 32] and want to add
        pass 4 at window size 16:

        ensemble_piv:
          window_size:
          - [128, 128]
          - [64, 64]
          - [32, 32]
          - [16, 16]   # New pass
          resume_from_pass: 4

        The existing ensemble_result.mat in the output directory must contain
        passes 1-3. Pass 4 will be appended to it.
        """
        return self.data["ensemble_piv"]["resume_from_pass"]

    @property
    def ensemble_fit_method(self) -> str:
        """Return fitting method for ensemble PIV.

        - 'kspace' (default, and the only production method): the batched-LM
          one-stage joint fit of the raw k-space transfer ratio
          (``fit_windows_kspace_lm``: mu, Sigma, gain g, in-model noise floor
          N0; 7 parameters for the default Gaussian shape). ``kspace_shape``
          (see ``ensemble_kspace_shape``) optionally adds per-axis quartic
          kurtosis terms. No other tuning knobs — the former
          ``lm_soft_weighting`` and ``lm_k_max_cap`` ablation knobs guarded
          pathologies of the removed two-stage design.

        A stale ``fit_method: gaussian`` or ``kspace_linear`` is refused when
        the config is read rather than silently falling back — 'kspace_linear'
        (the closed-form fitter in ``kspace_linear_fitting.py``) was retired
        from production selection on 2026-07-21; the module and its unit tests
        remain as a reference implementation. The former ``kspace_kurtosis``
        toggle was removed with the two-stage/GSL designs (kurtosis rejected
        in THOSE implementations; the 2026-07-17 bake-off validated quartic
        terms in the joint LM, now available via ``kspace_shape``). A stale
        knob in an old workspace config is an unknown key, refused at read.
        """
        return self.data["ensemble_piv"]["fit_method"]

    @property
    def ensemble_kspace_shape(self) -> str:
        """Displacement-PDF shape model for the 'kspace' LM ensemble fitter.

        The fitter reads the Reynolds stresses from the Gaussian decay of the
        k-space transfer ratio. When the flow's displacement PDF is
        non-Gaussian (excess kurtosis gamma_2 != 0), ln|T| is curved, not
        parabolic, and forcing a Gaussian through it biases Sigma by
        approximately gamma_2 * band_depth / 6 (measured +15-20 % streamwise
        below y+ 400 on the channel benchmarks). Each quartic term adds one
        free-signed coefficient b4 per axis to the exponent
        (-2 pi^2 k^T Sigma k - b4x*kx^4 - b4y*ky^4), the next cumulant of
        the displacement PDF on that axis (kappa_4 = -24*b4/(2 pi)^4,
        gamma_2 = kappa_4/Sigma^2). The term self-extinguishes (b4 -> 0)
        where the data has no curvature, so no gating is applied; fitted b4
        values are reported in the fit_diagnostics sidecar.

        Options:
        - 'gaussian' (default): the historical 7-parameter model, unchanged.
        - 'kx4': + b4x*kx^4 (streamwise kurtosis), 8 parameters.
        - 'ky4': + b4y*ky^4 (transverse/wall-normal kurtosis), 8 parameters.
        - 'kx4+ky4': both terms, 9 parameters — orientation-agnostic; no
          cross kx^2*ky^2 term (tested and rejected).

        Only meaningful for ``fit_method: kspace``. Selected by a ten-fitter
        comparison on clean and noisy synthetic planes and experimental data.
        """
        return self.data["ensemble_piv"]["kspace_shape"]

    @property
    def ensemble_kspace_floor(self) -> str:
        """Noise-floor model for the 'kspace' LM ensemble fitter.

        White sensor noise does not reach the transfer ratio flat: the
        image-deformation pipeline colours it (warp-kernel fractional-shift
        filtering x per-pair window-mean removal x envelope divide). The
        coloured floor fits att = 1 - N0 * P(k;fx,fy)/F_ref with P the
        ANALYTIC pipeline colour (kspace_floor_psd, no simulation), evaluated
        per window at (fx, fy) = frac(predictor/2); N0 stays the free
        per-window level. The flat assumption inflated noisy vv+ 1.37x and
        centre uu+ 1.77x of DNS (ky ring-1 floor +30-65 % at all f); the
        coloured floor lands both on DNS with the clean control unchanged.

        Options:
        - 'coloured' (default): att = 1 - N0*P(k;fx,fy)/F_ref, N0 in [0, 10],
          tail-seeded. Correct for every background method (the window-mean
          DC hole is included exactly when the bg method contains
          'window_mean') and both correlation chains (std and single).
        - 'flat': the pre-2026-07-24 model att = 1 - N0/F_ref on a
          byte-identical code path — for reproducing older runs only.
        """
        return self.data["ensemble_piv"]["kspace_floor"]

    @property
    def ensemble_image_warp_interpolation(self) -> str:
        """Return interpolation method for image warping in ensemble PIV.

        This controls the fused warp kernel interpolation when warping images
        based on the predictor field from the previous pass. The choice of
        interpolation may affect:
        - Particle image sharpness (PSF)
        - Measured Reynolds stress (peak width)
        - Processing speed

        Options (``WARP_KERNEL_MODES``):
        - 'cubic': Keys a=-0.75 (4x4 stencil, matches cv2.INTER_CUBIC).
        - 'lanczos3': Lanczos-3 (windowed sinc, 6x6 stencil, normalised weights).
        - 'lanczos4': Lanczos-4 (windowed sinc, 8x8 stencil, normalised weights).
          Default.

        The k-space noise floor uses the same kernel's taps.
        """
        return self.data["ensemble_piv"]["image_warp_interpolation"]

    @property
    def ensemble_skip_background_subtraction(self) -> bool:
        """Skip background subtraction in ensemble PIV (debug/testing only).

        When True, skips the single-pass optimization formula:
            R_ensemble = <A⊗B> - <A>⊗<B>

        And instead uses raw correlation planes directly:
            R_ensemble = <A⊗B>

        WARNING: This is for testing/debugging only. Without background
        subtraction, correlation planes will have elevated noise floors
        which may affect fitting quality.
        """
        return self.data["ensemble_piv"]["skip_background_subtraction"]

    @property
    def ensemble_background_subtraction_method(self) -> str:
        """Background subtraction method for ensemble PIV.

        Options:
        - 'correlation': R = <A⊗B> - <A>⊗<B> (current default, single-pass)
          Correlates raw images, then subtracts correlation of mean images.
          More memory efficient (single pass through data).

        - 'image': R = <(A-Ā)⊗(B-B̄)> (two-phase, subtract mean images first)
          Phase A computes the ensemble-mean images over all pairs, phase B
          correlates the mean-subtracted images. Requires two sweeps through
          the data.

        - 'window_mean': each interrogation window has its own weighted mean
          subtracted per image pair inside the C correlator, before weighting
          and FFT (Westerweel's per-window mean2 removal). Removes the pedestal
          at source, per pair — robust to pair-to-pair brightness fluctuation
          that the ensemble-level methods cannot remove. No <A>⊗<B> term is
          subtracted on top (it would over-subtract).

        - 'correlation+window_mean': both — per-pair window-mean removal in
          the C correlator AND subtraction of the mean-image correlation at
          finalize. The mean images get the same window-mean treatment
          (bMeanSubtract=1), so the subtracted term is exactly the stationary
          residual left in the per-pair sums (the window-mean operator is
          linear: mean(A_i − m(A_i)) = Ā − m(Ā)) — not over-subtraction.
          Removes stationary structure (reflections/glare) that survives the
          per-pair window mean, while keeping the per-pair pedestal removal.

        - 'image+window_mean': both, two-sweep — per pair, subtract the mean
          images (kills stationary structure) then window-mean removal in C
          (kills per-pair DC scatter). No finalize-time subtraction.

        - 'correlation+dc_zero' / 'image+dc_zero': the ensemble-level method
          plus a finalize-time DC-zero — after background subtraction, each
          window's correlation-plane mean is subtracted (exactly zeroing the
          plane's DC bin) BEFORE the envelope divide. This neutralises the
          per-pair DC scatter and any flicker residual parked in the DC bin
          without touching per-pair data: for std passes it is equivalent to
          'window_mean' at the fitter (the per-pair window mean only ever
          zeroes the DC bin there), but with no per-pair machinery and, in
          single mode, no A-mask aperture smear. Intended for clean or
          gain-normalised data (2026-07-27 bg-method investigation).

        'correlation' and 'image' are mathematically equivalent for stationary
        brightness but differ under drift; 'window_mean' is the per-pair
        method; the '+window_mean' variants combine an ensemble-level method
        with the per-pair one (both exact); the '+dc_zero' variants combine an
        ensemble-level method with the finalize-time DC-bin zero.
        """
        return self.data["ensemble_piv"]["background_subtraction_method"]

    @property
    def ensemble_window_mean_in_correlator(self) -> bool:
        """True when the per-pair window-mean removal runs in the C correlator.

        Drives the bMeanSubtract flag of bulkxcorr2d_accumulate_triple for the
        per-pair sweeps: 'window_mean' and both '+window_mean' combined modes.
        """
        return self.ensemble_background_subtraction_method in {
            "window_mean",
            "correlation+window_mean",
            "image+window_mean",
        }

    @property
    def ensemble_bg_base_method(self) -> str:
        """Ensemble-level part of the background method: the part before '+'.

        'correlation' / 'image' / 'window_mean'. Drives the sweep-count
        dispatch (two sweeps for base 'image') and the finalize-time
        subtraction branch (mean-image correlation for base 'correlation').
        """
        return self.ensemble_background_subtraction_method.split("+", 1)[0]

    @property
    def ensemble_dc_zero(self) -> bool:
        """True when the finalize-time DC-zero runs ('+dc_zero' variants).

        Drives the per-window plane-mean subtraction applied to the ensemble
        correlation planes after background subtraction and before the
        envelope divide in SinglePassAccumulator.finalize_pass. The ordering
        is load-bearing: the envelope divide spreads any DC-bin anomaly into
        the low-k fit bins, so the DC bin must be zeroed first.
        """
        return "dc_zero" in self.ensemble_background_subtraction_method.split("+")

    @property
    def ensemble_per_pair_normalization(self) -> bool:
        """Normalize each image pair's correlation planes before accumulation.

        When True, the C correlator scales every pair's AA plane by 1/e_AA,
        BB by 1/e_BB and AB by 1/sqrt(e_AA*e_BB), where e = the zero-lag
        weighted window energy of that pair. Every pair then enters the
        ensemble with unit auto peaks — equal weight to the stress regardless
        of brightness, seeding or contrast (correlation-coefficient planes).
        The geometric-mean AB scaling keeps T = F_AB/sqrt(F_AA*F_BB) invariant.

        Requires background_subtraction_method exactly 'window_mean'
        (validated in validate_ensemble_config): the energies must be
        fluctuation energies, and any ensemble-level background term
        ('correlation'/'image', plain or '+window_mean') is built from raw
        full-frame mean images — inconsistent with per-pair-normalized sums.
        """
        return self.data["ensemble_piv"]["per_pair_normalization"]

    @property
    def ensemble_envelope_divide(self) -> bool:
        """Divide the ensemble correlation planes by the pair-count envelope.

        Applies to all three planes (AA, BB, AB) in both 'std' and 'single'
        pass types, at finalize time in SinglePassAccumulator.finalize_pass.
        When False (default) the planes keep the linear pair-count tent
        R(lag)*E(lag) — Westerweel-faithful, no plane-level 1/E division.
        When True the pre-2026-07-27 behaviour is restored: AA/BB divided by
        their auto envelope, AB by its true (possibly asymmetric) envelope.

        The coloured noise floor follows this toggle automatically: when the
        divide is off, build_P_grid receives a unit envelope so the analytic
        floor describes undivided planes (its internal 1/env_auto becomes a
        no-op). The plane sidecar records the state in 'env_divided'.

        Rationale (2026-07-27, clean synthetic): in single mode the divide
        spreads the autos' off-trend DC bin into the low-k fit bins
        (ring-1 T hole), which the LM fit levers into a large stress
        under-read; leaving the planes undivided removes the hole with only
        a small common-mode tent attenuation in T.
        """
        return self.data["ensemble_piv"]["envelope_divide"]

    @property
    def outlier_detection_enabled(self):
        """Return True if outlier detection is enabled."""
        return self.data["outlier_detection"]["enabled"]

    @property
    def outlier_detection_methods(self) -> list:
        """The instantaneous outlier tests, each a block naming its ``type``."""
        return self.data["outlier_detection"]["methods"]

    @property
    def infilling_mid_pass(self) -> dict:
        """A copy of the mid-pass infilling block."""
        return dict(self.data["infilling"]["mid_pass"])

    @property
    def infilling_final_pass(self) -> dict:
        """A copy of the final-pass infilling block."""
        return dict(self.data["infilling"]["final_pass"])

    # --- Ensemble-specific outlier detection and infilling ---
    @property
    def ensemble_outlier_detection_enabled(self) -> bool:
        """Return True if ensemble outlier detection is enabled."""
        return self.data["ensemble_outlier_detection"]["enabled"]

    @property
    def ensemble_outlier_detection_methods(self) -> list:
        """The ensemble outlier tests, each a block naming its ``type``."""
        return self.data["ensemble_outlier_detection"]["methods"]

    @property
    def ensemble_infilling_mid_pass(self) -> dict:
        """A copy of the ensemble mid-pass infilling block."""
        return dict(self.data["ensemble_infilling"]["mid_pass"])

    @property
    def ensemble_infilling_final_pass(self) -> dict:
        """A copy of the ensemble final-pass infilling block."""
        return dict(self.data["ensemble_infilling"]["final_pass"])

    @property
    def ensemble_gradient_correction(self) -> bool:
        """Apply gradient correction to Reynolds stresses.

        When True, applies velocity gradient correction to Reynolds stress estimates:
            UU_corrected = UU_stress - 0.5 * sig_A_x * (dU/dy)²
            VV_corrected = VV_stress - 0.5 * sig_A_y * (dV/dx)²
            UV_corrected = UV_stress - 0.5 * sig_A_x * (dU/dy + dV/dx)

        This correction accounts for velocity gradient bias in the stress estimates,
        which is particularly important in regions with strong velocity gradients
        (e.g., near walls in boundary layer flows).

        The correction requires sig_A_x and sig_A_y fields from Gaussian fitting,
        which are only available in uncalibrated ensemble PIV results.
        """
        return self.data["ensemble_piv"]["gradient_correction"]

    @property
    def ensemble_persist_images(self) -> bool:
        """Persist all filtered images in worker RAM for ensemble multi-pass.

        When True (HPC with lots of RAM):
        - After filtering, all images are persisted in worker memory
        - Each pass reads from RAM instead of re-loading from disk
        - Avoids redundant I/O + filter computation per pass

        When False (default, desktop / memory-constrained):
        - Sliding window re-computes filters on demand per pass
        - Memory bounded to max_in_flight batches at a time
        """
        return self.data["ensemble_piv"]["persist_images"]

    @property
    def ensemble_predictor_smoothing(self) -> bool:
        """Enable Gaussian smoothing of the predictor field between passes.

        When True (default), the predictor field is Gaussian-smoothed before
        upscaling to the next pass grid. This reduces noise in instantaneous
        pair processing but destroys real velocity gradients near walls.

        For ensemble PIV (converged over many pairs), noise is not a concern
        and smoothing only destroys signal. Set to False for ensemble.
        """
        return self.data["ensemble_piv"]["predictor_smoothing"]

    @property
    def ensemble_predictor_rounding(self) -> bool:
        """Round the predictor field to the nearest EVEN integer (nearest 2 px).

        The symmetric warp splits the predictor half per frame (A sampled at
        -d/2, B at +d/2), so an even-integer predictor makes both half-shifts
        integer: no sub-pixel interpolation, no interpolation attenuation, and
        the fitter's noise PSD is exactly flat (P_noise = 1, frac(pred/2) = 0).
        The dense per-pixel half-shifts inside the C warp kernel are rounded
        too, so transition bands between predictor grid nodes stay integer.

        Cost: the warp no longer removes sub-pixel shear inside windows —
        worst case adds (2 px)^2/12 to the measured AB width near strong
        gradients (gradient correction becomes first-order there).
        """
        return self.data["ensemble_piv"]["predictor_rounding"]

    @property
    def instantaneous_predictor_smoothing(self) -> bool:
        """Enable Gaussian smoothing of the predictor field between passes.

        When True (default), the predictor field is Gaussian-smoothed before
        upscaling to the next pass grid. Recommended for instantaneous PIV
        where per-pair noise is significant.
        """
        return self.data["instantaneous_piv"]["predictor_smoothing"]

    @property
    def instantaneous_image_warp_interpolation(self) -> str:
        """Return interpolation method for image warping in instantaneous PIV.

        This controls the fused warp kernel interpolation when warping images
        based on the predictor field from the previous pass.

        Options (``WARP_KERNEL_MODES``):
        - 'cubic': Keys a=-0.75 (4x4 stencil, matches cv2.INTER_CUBIC).
        - 'lanczos3': Lanczos-3 (windowed sinc, 6x6 stencil, normalised weights).
        - 'lanczos4': Lanczos-4 (windowed sinc, 8x8 stencil, normalised weights).
          Default.
        """
        return self.data["instantaneous_piv"]["image_warp_interpolation"]

    @property
    def instantaneous_save_mode(self) -> str:
        """Return save mode for instantaneous PIV results.

        Options:
        - 'full': Save all 11 fields per pass.
        - 'minimal': Save only ux, uy, b_mask — the 3 fields read downstream.
        """
        return self.data["instantaneous_piv"]["save_mode"]

    @property
    def instantaneous_save_compression(self) -> bool:
        """Return whether to use zlib compression when saving instantaneous .mat files.

        When True, scipy.io.savemat uses zlib compression — smaller files, slower writes.
        When False (default), saves uncompressed — faster writes, larger files.
        """
        return self.data["instantaneous_piv"]["save_compression"]

    @property
    def secondary_peak(self):
        """Return True if secondary peak detection is enabled."""
        return self.data["instantaneous_piv"]["secondary_peak"]

    @property
    def dump_correlation_planes(self) -> bool:
        """Return True if instantaneous correlation planes are dumped for debugging.

        Debug-only (CPU backend). Dumps the weighted correlation planes of EVERY
        image pair to <output>/debug_corr_planes/*_corrplanes.npz — roughly
        N_pairs x n_windows x win_h x win_w x 4 bytes per pass, so run it on a
        dataset restricted to the pair(s) of interest.
        """
        return self.data["instantaneous_piv"]["dump_correlation_planes"]

    # --- Logging properties ---
    @property
    def log_file(self) -> str:
        """Return log file path."""
        return self.data["logging"]["file"]

    @property
    def log_level(self) -> str:
        """Return log level as string."""
        return self.data["logging"]["level"]

    @property
    def log_console(self) -> bool:
        """Return True if console logging is enabled."""
        return self.data["logging"]["console"]

    def _setup_logging(self):
        """Setup logging based on configuration. Only runs once globally."""
        global _LOGGING_INITIALIZED

        if _LOGGING_INITIALIZED:
            return

        _LOGGING_INITIALIZED = True

        log_level = getattr(logging, self.log_level)

        # Get root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(log_level)

        # Clear any existing handlers to avoid duplicates
        root_logger.handlers.clear()

        # Suppress harmless CancelledError noise from Bokeh/Tornado WebSocket cleanup.
        # These fire when a browser tab closes while Bokeh is mid-write.
        # asyncio passes the traceback via exc_info=, not in the message string,
        # so we must check record.exc_info for the exception type.
        class _CancelledErrorFilter(logging.Filter):
            def filter(self, record):
                if record.exc_info and record.exc_info[0] is not None:
                    import asyncio

                    if issubclass(record.exc_info[0], asyncio.CancelledError):
                        return False
                return True

        root_logger.addFilter(_CancelledErrorFilter())

        # Add file handler
        file_handler = logging.FileHandler(self.log_file)
        file_handler.setLevel(log_level)
        file_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        file_handler.setFormatter(file_formatter)
        root_logger.addHandler(file_handler)

        # Add console handler if requested
        if self.log_console:
            console_handler = logging.StreamHandler()
            console_handler.setLevel(log_level)
            console_formatter = logging.Formatter(
                "%(asctime)s [%(levelname)s] %(message)s"
            )
            console_handler.setFormatter(console_formatter)
            root_logger.addHandler(console_handler)

        logging.debug(
            "Logging initialized. Level: %s, File: %s", self.log_level, self.log_file
        )

    # --- Masking properties ---
    @property
    def masking_enabled(self):
        """Return whether masking is enabled."""
        return self.data["masking"]["enabled"]

    @property
    def mask_file_pattern(self):
        """Return mask filename pattern, e.g. 'mask_Cam%d.mat'."""
        return self.data["masking"]["mask_file_pattern"]

    @property
    def mask_mode(self):
        """
        Return masking mode: 'file' or 'rectangular'.

        Returns
        -------
        str
            'file' to load mask from .mat file, 'rectangular' for edge masking
        """
        return self.data["masking"]["mode"]

    @property
    def mask_rectangular_settings(self) -> dict:
        """The rectangular mask's margins: pixels masked inward from each edge.

        ``masking.rectangular`` maps ``top``, ``bottom``, ``left`` and ``right``
        to whole numbers of pixels, 0 or more (0 masks nothing at that edge),
        as the schema requires. Whether the margins leave a pixel unmasked
        depends on each camera's image size, so
        ``load_images.create_rectangular_mask`` checks that.

        Returns
        -------
        dict
            ``{"top": int, "bottom": int, "left": int, "right": int}``, a copy.
        """
        raw = self.data["masking"]["rectangular"]
        return {side: raw[side] for side in MASK_RECTANGULAR_SIDES}

    @property
    def masking_predictor_fill(self) -> str:
        """Fill applied to masked vector windows before they build the predictor.

        Masked windows are stored as 0. Used directly in the multi-pass
        predictor, those zeros act as a fake step that padding, smoothing and
        the bicubic warp spread into the valid windows next to the mask (biasing
        them and inflating outlier rejection). Options (both pipelines):

        - 'harmonic': harmonic least-squares fill in physical spacing (robust
          to noise, bounded at open edges). Default.
        - 'nearest': nearest valid window in physical distance.
        - 'none': keep the zeros (old behaviour).

        Saved outputs keep masked windows at 0 regardless of this setting.
        """
        return self.data["masking"]["predictor_fill"]

    def get_mask_path(self, camera_num: int, source_path_idx: int = 0):
        """
        Get the full path to the mask file for a given camera.

        For .set files, masks are stored in a dedicated storage directory
        (e.g., /path/to/file_data/) with the set filename in the mask name.
        E.g., source_path="/data/experiment.set" -> "/data/experiment_data/mask_experiment_Cam1.mat"

        Parameters
        ----------
        camera_num : int
            Camera number (e.g., 1 for Cam1)
        source_path_idx : int, optional
            Index into source_paths list, defaults to 0

        Returns
        -------
        Path
            Full path to the mask .mat file
        """
        base_pattern = self.mask_file_pattern % camera_num
        storage_dir = self.get_storage_directory(source_path_idx)

        # For .set files, include the set filename to disambiguate
        if self.image_type == "lavision_set":
            # source_path IS the .set file, so get stem from it directly
            set_stem = self.source_paths[source_path_idx].stem  # e.g., "experiment"
            # Insert set name: "mask_Cam1.mat" -> "mask_experiment_Cam1.mat"
            mask_filename = base_pattern.replace("mask_", f"mask_{set_stem}_")
        else:
            mask_filename = base_pattern

        return storage_dir / mask_filename

    @property
    def camera_subfolders(self):
        return self.data["paths"]["camera_subfolders"]

    @property
    def active_paths(self) -> list:
        """Return list of active path indices to process.

        Supports GUI override via PIV_ACTIVE_PATHS environment variable.
        Defaults to all paths if not specified.

        Returns
        -------
        list[int]
            List of 0-indexed path indices to process
        """
        return self.resolve_active_paths(os.environ.get(ACTIVE_PATHS_ENV))

    def resolve_active_paths(
        self,
        override: Optional[object] = None,
        label: Optional[str] = None,
    ) -> list:
        """Active path indices given the ``PIV_ACTIVE_PATHS`` value ``override``.

        The one resolution a PIV job's datasets come from. ``active_paths``
        passes the job's environment; the GUI's Run PIV preflight passes the
        value the runner is about to set, so it checks the datasets the job
        will process.

        Datasets are the entries of ``paths.source_paths``, numbered from 0
        (``validate_config`` refuses a ``base_paths`` of another length).

        Parameters
        ----------
        override : str, list or None
            The selection: a comma-separated string (blank entries are
            skipped), a list of entries as a request sent them, or None for the
            config file's ``paths.active_paths`` (every dataset when that is
            unset). A list and its ``",".join(map(str, ...))`` string, which is
            what the job receives, are accepted or refused alike.
        label : str, optional
            What the user touched, named in every refusal: "the Run PIV dataset
            selection [5]", "--active-paths '0,9'". None names the
            ``PIV_ACTIVE_PATHS`` value, the job's own environment, which a
            route check has already passed unless it was bypassed.

        Returns
        -------
        list[int]
            0-indexed dataset indices, as selected.

        Raises
        ------
        ActivePathsError
            An index outside the datasets, a non-integer entry, or a selection
            that names no dataset. Nothing is dropped or replaced.
        """
        n = len(self.source_paths)
        if n == 0:
            datasets = "this config has no datasets (paths.source_paths is empty)"
        else:
            numbered = "0" if n == 1 else f"0 to {n - 1}"
            plural = "dataset" if n == 1 else "datasets"
            datasets = f"this config has {n} {plural} (paths.source_paths), numbered {numbered}"

        if override is not None:
            if label is None:
                where = f"{ACTIVE_PATHS_ENV} '{override}'"
                note = (
                    f" {ACTIVE_PATHS_ENV} holds the datasets chosen in Run PIV or "
                    "with --active-paths."
                )
            else:
                where, note = label, ""
            if isinstance(override, str):
                entries: list = [e.strip() for e in override.split(",") if e.strip()]
            elif isinstance(override, (list, tuple)):
                entries = list(override)
            else:
                raise ActivePathsError(
                    f"{where} is {override!r}, not a list of dataset numbers: "
                    f"{datasets}.{note}"
                )
        else:
            where = "paths.active_paths"
            note = ""
            entries = self.data["paths"]["active_paths"]
            if entries is None:
                # Unset: every dataset (none at all is refused below).
                entries = list(range(n))

        indices = []
        for entry in entries:
            index = _dataset_number(entry)
            if index is None:
                raise ActivePathsError(
                    f"Dataset {entry!r} in {where} is not a dataset number: "
                    f"{datasets}.{note}"
                )
            if not 0 <= index < n:
                raise ActivePathsError(
                    f"Dataset {index} in {where} is out of range: {datasets}.{note}"
                )
            indices.append(index)
        if not indices:
            raise ActivePathsError(
                f"{where} selects no dataset: {datasets}. Select at least one.{note}"
            )
        return indices

    # --- .set file path helpers ---

    def get_storage_directory(self, source_path_idx: int = 0) -> Path:
        """Get storage directory for masks (per-.set-file storage).

        For .set files: derives storage from filename (e.g., /path/to/file_data/)
        For other formats: returns source_path itself

        Parameters
        ----------
        source_path_idx : int, optional
            Index into source_paths list, defaults to 0

        Returns
        -------
        Path
            Directory for storing masks and other per-dataset files
        """
        source_path = self.source_paths[source_path_idx]
        if self.image_type == "lavision_set":
            # .set files: storage is sibling directory named {stem}_data
            return source_path.parent / f"{source_path.stem}_data"
        return source_path

    def get_source_directory(self, source_path_idx: int = 0) -> Path:
        """Get source directory (parent for .set, same for directories).

        Use this for calibration images and other assets relative to source.
        For .set files: returns parent directory (e.g., /path/to/)
        For other formats: returns source_path itself

        Parameters
        ----------
        source_path_idx : int, optional
            Index into source_paths list, defaults to 0

        Returns
        -------
        Path
            Base directory for calibration images and related assets
        """
        source_path = self.source_paths[source_path_idx]
        if self.image_type == "lavision_set":
            return source_path.parent
        return source_path

    def get_set_file_path(self, source_path_idx: int = 0) -> Path:
        """Get the .set file path. For lavision_set, source_path IS the file.

        Parameters
        ----------
        source_path_idx : int, optional
            Index into source_paths list, defaults to 0

        Returns
        -------
        Path
            Full path to the .set file

        Raises
        ------
        ValueError
            If image_type is not lavision_set
        """
        if self.image_type != "lavision_set":
            raise ValueError(
                "get_set_file_path() only valid for lavision_set image_type"
            )
        return self.source_paths[source_path_idx]

    # --- Transform properties ---

    @property
    def transforms(self) -> dict:
        """Return full transforms configuration block."""
        return self.data["transforms"]

    def _stale_transform_lists(self) -> List[Issue]:
        """One issue per camera list saved under other transform rules than the
        current ones (:data:`TRANSFORM_RULES_VERSION`): the block records an older
        version, a newer one, or none (a config.yaml an older PIVTOOLs wrote). An
        empty list is never stale: it means the same under any rules."""
        recorded = self.transforms.get(TRANSFORMS_RULES_VERSION_KEY)
        if recorded == TRANSFORM_RULES_VERSION:
            return []
        if recorded is not None and recorded > TRANSFORM_RULES_VERSION:
            message = (
                f"this transform list was saved by a newer PIVTOOLs (transform rules "
                f"{recorded}, this one follows {TRANSFORM_RULES_VERSION}): update "
                "PIVTOOLs to apply it"
            )
        else:
            message = OLDER_TRANSFORM_LIST
        return [
            Issue(f"transforms.cameras.{camera}.operations", message)
            for camera, entry in self.transforms["cameras"].items()
            if entry["operations"]
        ]

    @property
    def transforms_cameras(self) -> dict:
        """Return per-camera transform operations.

        Returns
        -------
        dict
            Dictionary with camera numbers (int) as keys and operation lists as values.
            E.g., {1: ['flip_ud', 'rotate_90_cw'], 2: ['flip_lr']}

        Raises
        ------
        ConfigRefused
            A non-empty list was saved under other transform rules
            (:meth:`_stale_transform_lists`): the same names would now transform
            differently.
        """
        stale = self._stale_transform_lists()
        if stale:
            raise ConfigRefused(stale)
        return {
            camera: entry["operations"]
            for camera, entry in self.transforms["cameras"].items()
        }

    def get_camera_transforms(self, camera: int) -> list:
        """Get transform operations for a specific camera.

        Parameters
        ----------
        camera : int
            Camera number (1-based)

        Returns
        -------
        list
            List of transformation operation names (already simplified)

        Raises
        ------
        ConfigRefused
            As :attr:`transforms_cameras`.
        """
        cameras = self.transforms_cameras
        return cameras.get(camera, [])

    def set_camera_transforms(self, camera: int, operations: list):
        """Set transform operations for a specific camera, recording that the
        lists are saved under the current transform rules.

        Parameters
        ----------
        camera : int
            Camera number (1-based)
        operations : list
            List of transformation operation names

        Raises
        ------
        ConfigRefused
            Another list, or this camera's, was saved under other transform rules
            (:meth:`_stale_transform_lists`); recording the current rules beside it
            would give it their meaning. Nothing is changed.
        """
        stale = self._stale_transform_lists()
        if stale:
            raise ConfigRefused(stale)
        # Use integer key - YAML handles this correctly
        self.transforms["cameras"][camera] = {"operations": operations}
        self.transforms[TRANSFORMS_RULES_VERSION_KEY] = TRANSFORM_RULES_VERSION

    def clear_camera_transforms(self, camera: int):
        """Clear all transforms for a specific camera. Once no list saved under
        other transform rules is left, the block records the current rules.

        Parameters
        ----------
        camera : int
            Camera number (1-based)
        """
        cameras = self.transforms["cameras"]
        if camera in cameras:
            cameras[camera]["operations"] = []
        if not self._stale_transform_lists():
            self.transforms[TRANSFORMS_RULES_VERSION_KEY] = TRANSFORM_RULES_VERSION

    @property
    def transforms_base_path_idx(self) -> int:
        """Return base path index for transform operations.

        Returns
        -------
        int
            Index into base_paths list
        """
        return self.transforms["base_path_idx"]

    @property
    def transforms_type_name(self) -> str:
        """Return data type name for transform operations.

        Returns
        -------
        str
            Either 'instantaneous' or 'ensemble'
        """
        return self.transforms["type_name"]

    @property
    def transforms_source_endpoint(self) -> str:
        """Return source endpoint for transform operations.

        Determines what data type to transform:
        - 'instantaneous': Single-frame PIV vectors
        - 'ensemble': Ensemble-averaged vectors
        - 'merged': Multi-camera merged vectors
        - 'stereo': 3D stereo PIV vectors

        All endpoints are allowed for transforms.

        Returns
        -------
        str
            Source endpoint
        """
        return self.transforms["source_endpoint"]

    def get_camera_folder(self, camera_num: int) -> str:
        """Get the subfolder name for a specific camera's PIV images.

        Delegates to ``path_utils.camera_subfolder_name``, the one rule shared
        with calibration images (``path_utils.calibration_camera_folder``):
        containers (.set, .cine, .pivraw) never use a subfolder, IM7 uses one only when
        ``images.use_camera_subfolders`` is True, a single-camera setup always
        resolves at the source root, and otherwise an explicit
        ``paths.camera_subfolders`` entry wins, else ``Cam{N}``.
        """
        from .image_handling.path_utils import camera_subfolder_name

        return camera_subfolder_name(
            self.image_type,
            camera_num,
            self.camera_count,
            use_camera_subfolders=self.images_use_camera_subfolders,
            camera_subfolders=self.camera_subfolders,
        )

    # ===================== ENDPOINT VALIDATION =====================

    def get_allowed_endpoints(self, tool: str) -> List[str]:
        """Get allowed source endpoints for a specific tool.

        Parameters
        ----------
        tool : str
            Tool name: 'video', 'merging', 'statistics', 'transforms'

        Returns
        -------
        List[str]
            List of allowed source endpoint names: 'regular', 'merged', 'stereo'
        """
        return TOOL_ALLOWED_SOURCE_ENDPOINTS.get(tool, [])

    def get_allowed_type_names(self, tool: str) -> List[str]:
        """Get allowed type names for a specific tool.

        Parameters
        ----------
        tool : str
            Tool name: 'video', 'merging', 'statistics', 'transforms'

        Returns
        -------
        List[str]
            List of allowed type names: 'instantaneous', 'ensemble'
        """
        return TOOL_ALLOWED_TYPE_NAMES.get(tool, [])

    def validate_endpoint_for_tool(self, tool: str, endpoint: str) -> Tuple[bool, str]:
        """Validate that a source endpoint is allowed for a tool.

        Parameters
        ----------
        tool : str
            Tool name: 'video', 'merging', 'statistics', 'transforms'
        endpoint : str
            Source endpoint to validate: 'regular', 'merged', 'stereo'

        Returns
        -------
        Tuple[bool, str]
            (is_valid, error_message)
            If valid, error_message is empty string.
        """
        allowed = self.get_allowed_endpoints(tool)
        if endpoint not in allowed:
            return (
                False,
                f"Source endpoint '{endpoint}' not allowed for {tool}. Allowed: {allowed}",
            )
        return True, ""

    def validate_type_name_for_tool(
        self, tool: str, type_name: str
    ) -> Tuple[bool, str]:
        """Validate that a type name is allowed for a tool.

        Parameters
        ----------
        tool : str
            Tool name: 'video', 'merging', 'statistics', 'transforms'
        type_name : str
            Type name to validate: 'instantaneous', 'ensemble'

        Returns
        -------
        Tuple[bool, str]
            (is_valid, error_message)
            If valid, error_message is empty string.
        """
        allowed = self.get_allowed_type_names(tool)
        if type_name not in allowed:
            return (
                False,
                f"Type name '{type_name}' not allowed for {tool}. Allowed: {allowed}",
            )
        return True, ""

    @property
    def cluster_type(self):
        """``processing.cluster_type``: 'local' or 'slurm'."""
        return self.data["processing"]["cluster_type"]

    @property
    def n_nodes(self) -> Optional[int]:
        """``processing.slurm.nnodes`` under a Slurm cluster, None on a local one.

        The schema refuses a Slurm cluster without a node count at read.
        """
        if self.cluster_type != "slurm":
            return None
        return self.data["processing"]["slurm"]["nnodes"]

    def _slurm_setting(self, key: str):
        """``processing.slurm.<key>`` under a Slurm cluster, None on a local one."""
        if self.cluster_type != "slurm":
            return None
        return self.data["processing"]["slurm"][key]

    @property
    def slurm_walltime(self):
        """``processing.slurm.walltime`` under Slurm, None on a local cluster."""
        return self._slurm_setting("walltime")

    @property
    def slurm_memory_limit(self):
        """``processing.slurm.memory_limit`` under Slurm, None on a local cluster."""
        return self._slurm_setting("memory_limit")

    @property
    def slurm_partition(self):
        """``processing.slurm.partition`` under Slurm, None on a local cluster."""
        return self._slurm_setting("partition")

    @property
    def slurm_interface(self):
        """``processing.slurm.interface`` under Slurm, None on a local cluster."""
        return self._slurm_setting("interface")

    @property
    def slurm_job_extra(self):
        """``processing.slurm.job_extra`` under Slurm, None on a local cluster."""
        return self._slurm_setting("job_extra")

    @property
    def slurm_job_prologue(self):
        """``processing.slurm.prologue`` under Slurm, None on a local cluster."""
        return self._slurm_setting("prologue")


def get_config(refresh: bool = False) -> Config:
    """The shared Config, read again whenever config.yaml changed on disk.

    The cached Config is returned while it is the working directory's
    config.yaml and that file's modification time and size are what it read or
    last saved (:meth:`Config.changed_on_disk`); otherwise, or with
    ``refresh``, the file is read again. A hand edit made while the GUI
    is open is therefore served by the next call, and the next save merges into
    it rather than writing the old document over it.

    The cache is cleared before the read, so a refused file leaves nothing
    cached and every call raises until the file is fixed.

    Raises
    ------
    ConfigSyntaxError, ConfigRefused, FileNotFoundError
        As :class:`Config` does, on every call until config.yaml reads cleanly.
    """
    global _CONFIG
    cached = _CONFIG
    if (
        refresh
        or cached is None
        or Path(cached.config_path) != Path.cwd() / "config.yaml"
        or cached.changed_on_disk()
    ):
        _CONFIG = None
        cached = Config()
        _CONFIG = cached
    return cached


def reload_config() -> Config:
    """Explicit convenience to force reload."""
    return get_config(refresh=True)
