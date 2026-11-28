import logging
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import dask
import dask.array as da
import numpy as np

from ..config import Config
from ..config_schema.spec import (
    IMAGE_TYPE_CINE,
    IMAGE_TYPE_LAVISION_IM7,
    IMAGE_TYPE_LAVISION_SET,
    IMAGE_TYPE_PIVRAW,
    IMAGE_TYPE_STANDARD,
)
from ..run_errors import BlankPairError
from ..vector_loading import read_mask_from_mat
from ..window_utils import compute_window_centers, compute_window_centers_single_mode
from .path_utils import (
    CONTAINER_IMAGE_TYPES,
    camera_path_for,
    is_fixed_pattern,
    numbered_pattern,
)

# Import all readers to register them
from .readers import get_reader
from .readers.out_buffer import check_out

# Module-level thread pool for concurrent A+B reading.
# Two threads is optimal: one per file in a pair.
# Created once, reused across all read_pair calls (avoids per-pair thread creation overhead).
_read_pool = ThreadPoolExecutor(max_workers=2)


def read_image(file_path: str, **kwargs) -> np.ndarray:
    """Read an image file using appropriate reader based on file extension.

    Args:
        file_path (str): Path to the image file
        **kwargs: Additional arguments passed to the specific reader

    Returns:
        np.ndarray: The image data
    """
    reader_func = get_reader(file_path)
    return reader_func(file_path, **kwargs)


def read_single_frame(
    file_path: Path,
    camera: int,
    frame_idx: int,
    image_type: str,
    frames_per_camera: int = 1,
    num_cameras: Optional[int] = None,
) -> np.ndarray:
    """Read a single frame from any supported image format.

    This is the core reader that handles all format-specific logic for reading
    ONE frame. Both PIV pair reading and calibration image reading use this
    function, eliminating duplicated format handling.

    Supported formats:
    - lavision_set: All cameras/frames in one .set container
    - lavision_im7: Per-frame .im7 files (or multi-frame)
    - cine: Phantom .cine video containers
    - pivraw: PIVTOOLS Acquisition run containers (one .pivraw per camera)
    - standard: Individual image files (.tif, .png, .jpg, etc.)

    Every container dispatches to that format's genuine single-frame reader
    (``read_set_frame`` / ``read_cine_single`` / ``read_pivraw_single`` /
    ``read_lavision_im7`` with ``frames=1``). Asking a *pair* reader for one
    frame via a keyword used to be the mechanism here, and it silently failed in
    two different ways: the .cine pair reader accepted ``frames=1`` and ignored
    it (returning a (2,H,W) pair
    that later hit cv2.cvtColor as if it were a colour image), while the .set
    pair reader demanded an ``im_no_b`` no caller supplied and raised. There is
    consequently no shape-guessing left in this function — each branch returns
    (H, W) by construction.

    Args:
        file_path: Path to the image file or container
        camera: Camera number (1-based)
        frame_idx: Frame index within the file/container (1-based)
        image_type: One of "lavision_set", "lavision_im7", "cine", "pivraw",
            "standard"
        frames_per_camera: How many frames each camera occupies in a
                      multi-camera .im7 buffer, used to locate this camera's
                      slice as ``(camera-1) * frames_per_camera`` (2 for
                      pre-paired A/B, 1 for time-resolved). Callers pass the
                      value from ``_detect_im7_frames_per_camera``. Unused for
                      .set, which resolves streams by shape.
        num_cameras: Configured camera count. Required for ``lavision_set``,
                      where it drives the shape-based stream split.
    Returns:
        np.ndarray: Single frame of shape (H, W)

    Raises:
        FileNotFoundError: If the file does not exist
        ValueError: If the image cannot be read or format is unsupported
    """
    # Container formats need an existence check upfront (one file, many frames).
    # Per-frame formats (standard rasters, .im7) skip it: their readers raise the
    # same FileNotFoundError on a missing file.
    if image_type in CONTAINER_IMAGE_TYPES:
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Image file not found: {file_path}")

    if image_type == IMAGE_TYPE_LAVISION_SET:
        # .set container: every camera's frame streams live in one container.
        # Which streams a camera owns comes from the shape-based split
        # (camera_streams), not from a positional stride; a single frame is the
        # camera's first stream. Entries are the time axis.
        # ``frame_idx`` is the 1-based ENTRY number. Containers have no filenames
        # to number, so ``zero_based_indexing`` does not apply here -- a source
        # configured with start_index 0 asks for entry 0 and fails loudly.
        from .readers.set_reader import camera_streams, read_set_frame

        if num_cameras is None:
            raise ValueError(
                "read_single_frame needs num_cameras to read a .set container"
            )
        stream_idx = camera_streams(file_path, camera, num_cameras, pair=False)[0]
        return read_set_frame(file_path, entry_no=frame_idx, frame_idx=stream_idx)

    elif image_type == IMAGE_TYPE_LAVISION_IM7:
        # .im7 file: may contain single frame or A+B pair
        img = read_image(
            str(file_path),
            camera_no=camera,
            frames=1,
            frames_per_camera=frames_per_camera,
        )
        # read_lavision_im7 returns (frames, H, W) for single frame
        if img.ndim == 3:
            img = img[0]
        return img

    elif image_type == IMAGE_TYPE_CINE:
        # .cine video container: frames extracted by index. ``frame_idx`` is the
        # 1-based user-facing frame number and the reader translates it through
        # FirstImageNo; as with .set there are no filenames, so
        # ``zero_based_indexing`` does not apply.
        from .readers.cine_reader import read_cine_single

        return read_cine_single(str(file_path), idx=frame_idx)

    elif image_type == IMAGE_TYPE_PIVRAW:
        # .pivraw run container: ``frame_idx`` is the 1-based frame number in
        # the file (A and B frames of a double-frame run counted separately).
        from .readers.pivraw_reader import read_pivraw_single

        return read_pivraw_single(file_path, idx=frame_idx)

    else:
        # Standard formats (.tif, .png, .jpg, etc.)
        return read_image(str(file_path))


def create_piv_frame_reader(
    camera_path: Path, camera_num: int, config: Config
) -> Callable[[int], np.ndarray]:
    """Build a reader closure for validate_images_generic.

    Returns a function that takes a 1-based frame index
    and returns a single (H, W) image array.
    """

    def read_frame(idx: int) -> np.ndarray:
        pair = read_pair(idx, camera_path, camera_num, config)
        return pair[0]

    return read_frame


def _detect_im7_frames_per_camera(im7_path: Path, num_cameras: int) -> int:
    """Derive how many frames each camera occupies in a multi-camera .im7 buffer.

    A multi-camera .im7 stores every camera's frames in one buffer; a camera's
    slice is located positionally as ``(camera-1) * frames_per_camera``. Rather
    than hard-code that stride, read the buffer's frame count (size_f) and divide
    by the configured camera count. Fails loudly unless the result is exactly 1
    (single-frame) or 2 (double-frame A/B) — anything else means the camera
    count doesn't match the file, not a silent best guess.

    Args:
        im7_path: Path to the .im7 file (header is read, no pixel decode).
        num_cameras: Configured number of physical cameras in the buffer.

    Returns:
        int: frames per camera (2 for double-frame PIV, 1 for single-frame —
        the only two layouts a .im7 buffer can hold).

    Raises:
        ValueError: If num_cameras < 1, or if the derived frames-per-camera is
            not 1 or 2. Divisibility alone is NOT sufficient: 8 frames with
            camera_count 2 divides to 4, and locating camera slices at stride 4
            silently returns another camera's pixels. Only the two physically
            meaningful strides are accepted.
    """
    from .readers.im7_reader import get_im7_frame_count

    size_f = get_im7_frame_count(im7_path)
    if num_cameras < 1:
        raise ValueError(f"Invalid camera count {num_cameras} for {im7_path.name}")
    if size_f % num_cameras == 0 and size_f // num_cameras in (1, 2):
        return size_f // num_cameras
    if size_f % 2 == 0:
        expected = f"{size_f // 2} cameras (double-frame) or {size_f} (single-frame)"
    else:
        expected = f"{size_f} cameras (single-frame)"
    raise ValueError(
        f"{im7_path.name} holds {size_f} frames, which is not 1 or 2 frames per "
        f"camera for the configured {num_cameras} cameras. Expected {expected}."
    )


def _written(ret: np.ndarray, out: Optional[np.ndarray]) -> np.ndarray:
    """Enforce the ``out=`` contract at a return site.

    A reader handed a destination must return that very object. A reader that
    accepted the keyword and allocated anyway (a ``**kwargs`` wrapper that drops
    it, say) would leave the caller's batch slot as uninitialised memory with no
    error -- silent wrong pixels -- so identity is checked, not shared memory.
    """
    if out is not None and ret is not out:
        raise RuntimeError(
            "reader did not write into the supplied out buffer; the batch slot "
            "would hold uninitialised memory."
        )
    return ret


def is_colour_pair(pair: np.ndarray) -> bool:
    """True when a ``read_pair`` result carries colour channels.

    ``read_pair`` returns a ``(2, H, W)`` grayscale stack; a colour source
    arrives as ``(2, H, W, C)`` with ``C`` of 3 or 4. The old test
    ``ndim > 2 and shape[-1] > 1`` matched every grayscale stack (its last axis
    is the image width), so the Setup tab announced a colour conversion on
    single-channel data.
    """
    return pair.ndim == 4 and pair.shape[-1] in (3, 4)


class ImageFormatError(ValueError):
    """An ``images.image_format`` the per-frame naming rule cannot name files with.

    The message names the key, the patterns and what to change.
    """


# The two frames of a pair, in the order of an A/B ``images.image_format``.
_FRAME_ROLES = ("A", "B")


def _numbered_name(pattern: str, index: int) -> str:
    """``pattern`` filled with frame ``index``; refused unless it holds one field."""
    try:
        return pattern % index
    except (TypeError, ValueError) as e:
        # Python %-formatting refuses no field, two fields or a malformed one.
        raise ImageFormatError(
            f"images.image_format pattern {pattern!r} must hold exactly one "
            f"frame-number field such as %05d to name the frame files ({e})."
        ) from e


def _standard_name(pattern: str, index: int) -> str:
    """A standard raster's frame name: the fixed file itself, or ``pattern`` filled."""
    return pattern if is_fixed_pattern(pattern) else _numbered_name(pattern, index)


def _require_a_pair_to_form(formats: Tuple[str, ...]) -> None:
    """Refuse standard patterns whose every pair would read one image twice or two fixed images."""
    if len(formats) == 2 and all(is_fixed_pattern(p) for p in formats):
        raise ImageFormatError(
            f"images.image_format {list(formats)}: both frames name one fixed "
            "file: every pair would be the same image. Give frame A or frame B "
            "a frame-number field such as %05d."
        )
    if len(formats) == 1 and is_fixed_pattern(formats[0]):
        raise ImageFormatError(
            f"images.image_format {list(formats)} names one fixed file for both "
            "frames, so there is no pair to form. Add a frame-number field such "
            "as %05d, or give frame A and frame B a pattern each to hold one of "
            "them fixed."
        )


def fixed_frame_files(config: Config) -> Tuple[Tuple[str, str], ...]:
    """The fixed frames of a standard A/B config: ``(frame, file name)`` per fixed pattern.

    A pattern with no ``%`` field names one file read as that frame (``"A"`` or
    ``"B"``) of every pair, such as the reference image of background-oriented
    schlieren. Empty for every other image type and for numbered patterns.

    Raises:
        ImageFormatError: Both patterns fixed, or a single pattern with no
            field (:func:`pair_file_names` refuses the same).
    """
    if config.image_type != IMAGE_TYPE_STANDARD:
        return ()
    formats = config.image_format
    _require_a_pair_to_form(formats)
    if len(formats) != 2:
        return ()
    return tuple(
        (role, pattern)
        for role, pattern in zip(_FRAME_ROLES, formats, strict=True)
        if is_fixed_pattern(pattern)
    )


def missing_fixed_frame_files(
    config: Config, camera_path: Path
) -> Tuple[Tuple[str, str], ...]:
    """The fixed frames (:func:`fixed_frame_files`) whose file is not in ``camera_path``.

    Every pair reads a fixed frame's file, so while one is missing no pair of
    that folder can be read. Looked up with ``Path.is_file``, which follows the
    filesystem's own case rule, as opening the file does.

    Raises:
        ImageFormatError: As :func:`fixed_frame_files`.
    """
    return tuple(
        (frame, name)
        for frame, name in fixed_frame_files(config)
        if not (camera_path / name).is_file()
    )


def checked_numbered_pattern(config: Config) -> str:
    """The config's numbered pattern (``path_utils.numbered_pattern``), once it can form a pair.

    Standard patterns are first refused, as :func:`pair_file_names` refuses
    them, when both frames are fixed or a single pattern is fixed: neither has
    a numbered pattern to count the images with.

    Raises:
        ImageFormatError: Both patterns fixed, or a single pattern with no
            field.
    """
    if config.image_type == IMAGE_TYPE_STANDARD:
        _require_a_pair_to_form(config.image_format)
    return numbered_pattern(config.image_type, config.image_format)


def pair_file_names(
    config: Config, frame_a_idx: int, frame_b_idx: int
) -> Tuple[str, ...]:
    """The file names :func:`read_pair` opens for one pair, relative to its camera path.

    The one naming rule for per-frame files: ``read_pair`` builds its paths
    from it, and ``validation.validate_pair_files`` checks the same names exist
    before a run starts, so the two cannot disagree.

    - Standard rasters with two patterns (A/B): frame A's name from the A
      pattern, frame B's from the B pattern. A pattern with no ``%`` field is
      a fixed file, read as that frame of every pair (one of the two at most).
    - Standard rasters with one pattern: both frames from it.
    - ``.im7`` with ``frame_stride`` > 0: one file per frame, both named.
    - ``.im7`` pre-paired: one file holding A and B, named once.

    Every numbered pattern holds exactly one frame-number field.

    Args:
        config: Configuration object (``image_type``, ``image_format``,
            ``frame_stride``).
        frame_a_idx: Frame A's file index (``Config.get_frame_pair_indices``).
        frame_b_idx: Frame B's file index.

    Returns:
        The names, frame A's first; one name for a pre-paired ``.im7``.

    Raises:
        ValueError: For a container image type (``.set``, ``.cine``,
            ``.pivraw``), which has no per-frame files.
        ImageFormatError: A numbered pattern without exactly one field, both
            standard patterns fixed, or a single standard pattern fixed.
    """
    image_type = config.image_type
    formats = config.image_format
    if image_type in CONTAINER_IMAGE_TYPES:
        raise ValueError(
            f"image type {image_type!r} is read from a container, not from "
            "per-frame files, so a pair has no file names."
        )
    if image_type == IMAGE_TYPE_LAVISION_IM7:
        name_a = _numbered_name(formats[0], frame_a_idx)
        if config.time_resolved:
            return (name_a, _numbered_name(formats[0], frame_b_idx))
        return (name_a,)
    _require_a_pair_to_form(formats)
    pattern_b = formats[1] if len(formats) == 2 else formats[0]
    return (
        _standard_name(formats[0], frame_a_idx),
        _standard_name(pattern_b, frame_b_idx),
    )


def read_pair(
    idx: int,
    camera_path: Path,
    camera: int,
    config: Config,
    *,
    out: Optional[np.ndarray] = None,
    frame_indices: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Read a pair of images (A and B frames).

    This function handles four main file organization strategies:

    1. Multi-camera container files (.set):
       - All cameras stored in ONE file for all time instances
       - Organized as: source_dir/xxx.set contains all cameras and all time instances
       - No camera subdirectories (Cam1/, Cam2/, etc.)

    2. Multi-camera per-file container (.im7):
       - All cameras stored in ONE file per time instance
       - Organized as: source_dir/B00001.im7 contains all cameras for time instance 1
       - No camera subdirectories

    3. Single-camera video containers (.cine, .pivraw):
       - One video file per camera in source directory
       - Organized as: source_dir/Camera1.cine, source_dir/Camera2.cine
       - Pattern uses %d for camera number (not frame index)

    4. Camera-specific directories with standard formats (.tif, .png, .jpg):
       - Organized as: source_dir/Cam1/00001.tif, source_dir/Cam2/00001.tif
       - Each camera has its own subdirectory

    Frame Pairing:
        The idx parameter is ALWAYS 1-based internally (idx=1 means first pair).
        The actual file indices to read are determined by config.get_frame_pair_indices(),
        which handles:
        - Zero-based vs 1-based file indexing
        - Sequential vs skip pairing modes
        - Non-time-resolved A/B pairs vs time-resolved sequences

    Args:
        idx (int): Pair number (1-based, where 1 = first pair)
        camera_path (Path): Path to camera directory or source directory (for containers)
        camera (int): Camera number (1-based)
        config (Config): Configuration object
        out (np.ndarray, optional): Destination (2, H, W) float32 C-contiguous
            buffer, typically one slot of a batch. Every branch validates it,
            decodes straight into it and returns it, so the batch loop pays no
            per-pair copy (measured 47 ms of a 298 ms .set pair, 31 ms of an
            .im7 pair). Undefined after an exception. Readers are called
            directly rather than through the extension registry when ``out``
            is in play: a ``**kwargs`` wrapper that dropped it would leave the
            slot as uninitialised memory with no error.
        frame_indices (tuple, optional): Pair ``idx``'s (frame A, frame B)
            file indices when the caller resolved them for a whole batch
            (``Config.frame_pair_indices_batch``); None resolves them here.

    Returns:
        np.ndarray: Stacked array of shape (2, H, W) containing frame A and B;
        ``out`` itself when given.
    """
    format_str = config.image_format[0]
    image_type = config.image_type
    # A .pivraw run is paired by trigger, per camera, and camera_path is its run
    # folder; every other type pairs by the stride formula alone.
    frame_a_idx, frame_b_idx = (
        frame_indices
        if frame_indices is not None
        else config.get_frame_pair_indices(idx, camera=camera, source=camera_path)
    )

    # Handle container formats (single file contains multiple frames/cameras)
    if image_type == IMAGE_TYPE_LAVISION_SET:
        # For .set files, camera_path IS the .set file itself
        # (source_path is the full path to the .set file)
        set_file_path = camera_path

        if config.time_resolved:
            # Time-resolved: this camera's first stream, read at two entries.
            from .readers.set_reader import (
                camera_streams,
                read_set_frame,
                read_set_info,
            )

            info = read_set_info(set_file_path)
            stream_idx = camera_streams(
                set_file_path, camera, config.camera_count, pair=False, set_info=info
            )[0]

            # Decode both frames straight into one pair buffer. Routing through
            # read_single_frame would allocate each frame via astype and then copy
            # both again in np.stack -- two full-frame passes where one does. Same
            # pattern read_set_pair already uses for the pre-paired case.
            shape = info.frames[stream_idx].shape  # after the transformers
            if out is None:
                result = np.empty((2, *shape), dtype=np.float32)
            else:
                result = check_out(
                    out,
                    (2, *shape),
                    f"read_pair camera {camera} of {Path(set_file_path).name}",
                )
            read_set_frame(
                set_file_path, frame_a_idx, stream_idx, set_info=info, out=result[0]
            )
            read_set_frame(
                set_file_path, frame_b_idx, stream_idx, set_info=info, out=result[1]
            )
            return result
        else:
            # Pre-paired: A and B are two streams of one entry, the entry the
            # strides name (frame_stride 0 makes frame A and frame B equal).
            from .readers.set_reader import camera_streams, read_set_pair

            streams = camera_streams(
                set_file_path, camera, config.camera_count, pair=True
            )
            return _written(
                read_set_pair(set_file_path, streams, frame_a_idx, out=out), out
            )

    elif image_type == IMAGE_TYPE_LAVISION_IM7:
        from .readers.im7_reader import read_im7_camera

        # Check if single-camera or multi-camera IM7 files
        single_camera_im7 = config.images_use_camera_subfolders

        if config.time_resolved:
            # Time-resolved: each file has one frame, read two files. A single-
            # camera file is "camera 1 of 1 at one frame per camera"; a multi-
            # camera file's stride is detected (it resolves to 1 for time-
            # resolved buffers). Each frame lands in its own slot of the pair.
            name_a, name_b = pair_file_names(config, frame_a_idx, frame_b_idx)
            im7_file_a = camera_path / name_a
            im7_file_b = camera_path / name_b
            if single_camera_im7:
                cam_no, fpc = 1, 1
            else:
                cam_no = camera
                fpc = _detect_im7_frames_per_camera(im7_file_a, config.camera_count)

            if out is None:
                frame_a = read_im7_camera(im7_file_a, cam_no, fpc, frames=1)[0]
                frame_b = read_im7_camera(im7_file_b, cam_no, fpc, frames=1)[0]
                return np.stack([frame_a, frame_b], axis=0)

            slot_a, slot_b = out[0:1], out[1:2]
            _written(
                read_im7_camera(im7_file_a, cam_no, fpc, frames=1, out=slot_a), slot_a
            )
            _written(
                read_im7_camera(im7_file_b, cam_no, fpc, frames=1, out=slot_b), slot_b
            )
            return out
        else:
            # Non-time-resolved: each file contains A+B pair
            (name,) = pair_file_names(config, frame_a_idx, frame_b_idx)
            im7_file_path = camera_path / name
            if single_camera_im7:
                # Single-camera file: camera 1 of 1, two frames per camera. (A
                # single-frame file clamps to one frame, which a (2, H, W) out
                # refuses by name -- it is not a PIV pair.)
                return _written(read_im7_camera(im7_file_path, 1, 2, out=out), out)
            else:
                # Multi-camera file: detect frames/camera from the buffer
                # (pre-paired double-frame resolves to 2), then return this
                # camera's A+B slice.
                fpc = _detect_im7_frames_per_camera(im7_file_path, config.camera_count)
                return _written(
                    read_im7_camera(im7_file_path, camera, fpc, frames=fpc, out=out),
                    out,
                )

    elif image_type == IMAGE_TYPE_CINE:
        from .readers.cine_reader import read_cine_pair

        # .cine: one video file per camera, frames A and B as the strides ask.
        cine_filename = format_str % camera
        cine_path = camera_path / cine_filename
        return _written(
            read_cine_pair(
                str(cine_path), frame_a_idx, frame_b_idx=frame_b_idx, out=out
            ),
            out,
        )

    elif image_type == IMAGE_TYPE_PIVRAW:
        from .readers.pivraw_reader import read_pivraw_pair

        # .pivraw: one run container per camera. The pair's file frames on this
        # camera come from the run's trigger alignment (above), so with unequal
        # drops pair n is the same trigger on every camera. Both are passed: the
        # reader honours frame B rather than assuming A + 1.
        pivraw_path = camera_path / (format_str % camera)
        return _written(
            read_pivraw_pair(
                pivraw_path, idx=frame_a_idx, frame_b_idx=frame_b_idx, out=out
            ),
            out,
        )

    else:
        # Standard formats: separate files per frame, A and B patterns or one
        name_a, name_b = pair_file_names(config, frame_a_idx, frame_b_idx)
        file_a = camera_path / name_a
        file_b = camera_path / name_b

        # Read A and B concurrently — tifffile releases the GIL during I/O,
        # so two threads can decode different files in parallel.
        # Uses module-level pool to avoid per-pair thread creation overhead.
        future_a = _read_pool.submit(
            read_single_frame, file_a, camera, frame_a_idx, image_type
        )
        future_b = _read_pool.submit(
            read_single_frame, file_b, camera, frame_b_idx, image_type
        )
        frame_a = future_a.result()
        frame_b = future_b.result()

        # Named before np.stack (whose message names no file) and np.copyto
        # (which broadcasts silently). A fixed frame cropped unlike the
        # recording fails here.
        what = f"read_pair camera {camera} pair {idx} ({file_a.name}, {file_b.name})"
        if frame_b.shape != frame_a.shape:
            raise ValueError(
                f"{what}: frames A and B have different shapes {frame_a.shape} "
                f"and {frame_b.shape}."
            )
        if out is None:
            return np.stack([frame_a, frame_b], axis=0)
        check_out(out, (2,) + tuple(frame_a.shape), what)
        np.copyto(out[0], frame_a)
        np.copyto(out[1], frame_b)
        return out


# Stride of the cheap first look in _frame_is_constant. A frame with particles
# almost always varies within this subsample (1/64 of the pixels), so the exact
# full-frame test runs only for frames that are constant or nearly so.
CONSTANT_PROBE_STRIDE = 8


def _frame_is_constant(frame: np.ndarray) -> bool:
    """True when ``frame`` has no finite pixel or one value in all of them (exact)."""
    probe = frame[::CONSTANT_PROBE_STRIDE, ::CONSTANT_PROBE_STRIDE]
    low, high = probe.min(), probe.max()
    if np.isfinite(low) and np.isfinite(high) and low != high:
        return False
    finite = frame[np.isfinite(frame)]
    return finite.size == 0 or finite.min() == finite.max()


def _constant_value(frame: np.ndarray) -> float:
    """The one finite value of a constant frame, NaN when it has none."""
    finite = frame[np.isfinite(frame)]
    return float(finite.flat[0]) if finite.size else math.nan


def _frame_location(
    config: Config,
    camera_path: Path,
    camera: int,
    frame_indices: Tuple[int, int],
    frame: str,
) -> str:
    """Where :func:`read_pair` read one frame from, for a message a user can act on.

    Per-frame files give the file's full path (from :func:`pair_file_names`,
    the names ``read_pair`` opens); a pre-paired ``.im7`` gives its one file and
    the frame; a container gives the container and the frame index read.
    """
    index = frame_indices[0] if frame == "A" else frame_indices[1]
    image_type = config.image_type
    if image_type == IMAGE_TYPE_LAVISION_SET:
        return f"{camera_path} entry {index}"
    if image_type in CONTAINER_IMAGE_TYPES:
        return f"{camera_path / (config.image_format[0] % camera)} frame {index}"
    names = pair_file_names(config, *frame_indices)
    if len(names) == 1:
        return f"{camera_path / names[0]} frame {frame}"
    return str(camera_path / (names[0] if frame == "A" else names[1]))


def _refuse_constant_frames(
    pair: np.ndarray,
    run_pair: int,
    camera_path: Path,
    camera: int,
    config: Config,
    frame_indices: Tuple[int, int],
) -> None:
    """Raise BlankPairError when frame A or B of a just-read pair is constant."""
    for frame_name, frame in zip(("A", "B"), pair, strict=True):
        if _frame_is_constant(frame):
            raise BlankPairError(
                pair=run_pair,
                camera=camera,
                frame=frame_name,
                value=_constant_value(frame),
                location=_frame_location(
                    config, camera_path, camera, frame_indices, frame_name
                ),
            )


def _read_batch(
    start_idx: int,
    count: int,
    camera_path: Path,
    camera: int,
    config: Config,
    run_pair_offset: int = 0,
) -> np.ndarray:
    """Read a batch of image pairs from disk straight into one pre-allocated array.

    One (count, 2, H, W) float32 buffer, sized from
    ``config.image_shape_for(camera)`` -- the same shape ``load_images``
    promises Dask for this camera -- and every pair is decoded
    into its slot through ``read_pair(out=)``. There is no per-pair temporary
    and no copy: earlier versions collected pairs in a list and np.stack-ed them
    (batch held twice, 3 GB peak per task at batch_size 10 on 5312x3528), then
    copied each pair into a pre-allocated batch (one full-frame pass per pair,
    47 ms of a 298 ms .set pair). The batch is np.empty, not np.zeros -- every
    slot is overwritten, so a zero fill would be a wasted pass.

    A pair whose real shape disagrees with the camera's detected shape fails
    here by name. It used to produce a batch whose shape disagreed with what
    Dask was told and what the PIV window grid assumes -- wrong vectors, not a
    working run. The shape is detected per camera, because cameras on one rig
    can differ (alk235's five span 3472-3536 rows, and a 90 degree rotated
    camera presents (W, H)). Production loops every selected camera in one
    process, so a shape shared across cameras would size the second camera's
    buffer from the first camera's frames.

    Args:
        start_idx: 1-based index of the first pair in the batch, within its
            source (its loop, for a multi-loop run)
        count: Number of pairs to read in this batch
        camera_path: Path to camera directory or set file
        camera: Camera number (1-based)
        config: Configuration object
        run_pair_offset: Pairs of the run that come before this source (the
            earlier loops' pairs); 0 for a single-loop run. ``start_idx`` plus
            this is the pair's number in the run and in its output file name.

    Raises:
        BlankPairError: A frame of a pair is constant (no finite pixel, or one
            value in all of them), naming the run's pair number and the file.

    Returns:
        np.ndarray of shape (count, 2, H, W)
    """
    height, width = config.image_shape_for(camera)
    batch = np.empty((count, 2, height, width), dtype=np.float32)
    indices = config.frame_pair_indices_batch(
        start_idx, count, camera, source=camera_path
    )
    for i in range(count):
        try:
            read_pair(
                start_idx + i,
                camera_path,
                camera,
                config,
                out=batch[i],
                frame_indices=indices[i],
            )
        except ValueError as exc:
            if "out has" not in str(exc):
                raise
            raise ValueError(
                f"Pair {start_idx + i} of camera {camera} does not fit the batch "
                f"buffer: camera {camera}'s shape {(height, width)} was detected "
                f"from its first image, and this pair's frames differ. {exc}"
            ) from exc
        _refuse_constant_frames(
            batch[i],
            run_pair_offset + start_idx + i,
            camera_path,
            camera,
            config,
            indices[i],
        )
    return batch


def load_images(
    camera: int, config: Config, source: Path = None, batch_size: int = 1
) -> da.Array:
    """Load images for a specific camera using lazy batch loading.

    Creates one delayed task per batch of image pairs. Each task is
    completely independent — no cross-dependencies between batches.

    When batch_size=1 (default): one delayed task per pair, backward compatible.
    When batch_size>1: one delayed task per batch, chunks already sized correctly.
    This eliminates the need for a separate rechunk step, avoiding the
    cross-dependency problem that caused Dask worker underutilization.

    Multi-loop support: When config.num_loops > 1, creates batches per loop and
    concatenates them. Each batch reads from a single source (file or directory)
    using LOCAL pair indices. Works with all image types (.set, .cine, .pivraw,
    standard).
    The result is a single dask array spanning all loops.

    Args:
        camera: The camera number.
        config: The configuration object.
        source: The root directory for camera folders.
            If None, uses first source_path from config.
        batch_size: Number of image pairs per batch/chunk.
            Default 1 for backward compatibility.

    Every chunk refuses a constant frame when it is computed (BlankPairError
    from ``_read_batch``, naming the run's pair number and the file). Both
    pipelines, and the ensemble workers' own reload, read pairs through here.

    Returns:
        da.Array: A Dask array of shape (num_frame_pairs, 2, H, W).
            Chunks: (batch_size, 2, H, W) — already sized for processing.
            Each chunk is an independent delayed task (no cross-dependencies).
    """
    if source is None:
        source = config.source_paths[0]

    num_loops = config.num_loops
    image_shape = config.image_shape_for(camera)

    # Multi-loop: create batches per loop, concatenate
    if num_loops > 1:
        per_loop = config.per_loop_frame_pairs
        dask_batches = []

        for loop_idx in range(num_loops):
            loop_source = config.get_loop_source_path(source, loop_idx)
            camera_path = camera_path_for(config, loop_source, camera)

            num_batches = math.ceil(per_loop / batch_size)
            for batch_idx in range(num_batches):
                start_idx = batch_idx * batch_size + 1  # 1-based, LOCAL to this loop
                actual_size = min(batch_size, per_loop - batch_idx * batch_size)

                delayed_batch = dask.delayed(_read_batch)(
                    start_idx,
                    actual_size,
                    camera_path,
                    camera,
                    config,
                    run_pair_offset=loop_idx * per_loop,
                )
                dask_batch = da.from_delayed(
                    delayed_batch,
                    shape=(actual_size, 2, *image_shape),
                    dtype=np.float32,  # every reader returns float32; see _read_batch
                )
                dask_batches.append(dask_batch)

        images = da.concatenate(dask_batches, axis=0)
        total_pairs = config.num_frame_pairs
        total_batches = len(dask_batches)
        logging.info(
            f"Multi-loop loading: {num_loops} loops x {per_loop} pairs = {total_pairs} total, "
            f"{total_batches} delayed tasks (batch_size={batch_size})"
        )
        return images

    # --- Single-loop logic ---
    camera_path = camera_path_for(config, source, camera)

    num_pairs = config.num_frame_pairs
    num_batches = math.ceil(num_pairs / batch_size)

    # Create one delayed task per batch
    dask_batches = []
    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size + 1  # 1-based
        actual_size = min(batch_size, num_pairs - batch_idx * batch_size)

        delayed_batch = dask.delayed(_read_batch)(
            start_idx, actual_size, camera_path, camera, config
        )
        dask_batch = da.from_delayed(
            delayed_batch,
            shape=(actual_size, 2, *image_shape),
            dtype=np.float32,  # every reader returns float32; see _read_batch
        )
        dask_batches.append(dask_batch)

    # Concatenate all batches — still lazy, no computation yet
    images = da.concatenate(dask_batches, axis=0)

    logging.debug(
        f"Batch loading complete: {num_batches} independent delayed tasks "
        f"(batch_size={batch_size}, {num_pairs} pairs, ~{num_batches} KB footprint)"
    )

    return images


class MaskError(ValueError):
    """A pixel mask that cannot be used for a camera's images.

    Raised instead of running unmasked or stretching the mask: a wrong-size
    mask, a missing or unreadable mask file while masking is on, or an
    unknown masking mode. The message names the camera and what to do.
    """


def require_mask_fits_camera(
    mask: np.ndarray, config: Config, camera: int, origin: str
) -> None:
    """Refuse a pixel mask whose shape is not ``camera``'s image shape.

    A mask is never resampled onto a camera's pixels: a mask drawn for another
    camera, or before this camera was rotated, would land on the wrong pixels.

    Parameters
    ----------
    mask : np.ndarray
        Boolean pixel mask, True = masked.
    config : Config
        Supplies ``image_shape_for(camera)``.
    camera : int
        1-based camera number.
    origin : str
        Where the mask came from (its file path), named in the refusal.

    Raises
    ------
    MaskError
        If ``mask.shape`` differs from the camera's (H, W).
    """
    image_shape = tuple(config.image_shape_for(camera))
    if mask.shape == image_shape:
        return
    H, W = image_shape
    shape_text = " x ".join(str(n) for n in mask.shape)
    message = (
        f"Camera {camera}'s mask {origin} is {shape_text} pixels (height x width), "
        f"but camera {camera}'s images are {H} x {W}. A mask is never stretched "
        f"to fit. Redraw the mask on this camera's images in the Masking tab."
    )
    if mask.shape == (W, H):
        message += (
            " Its height and width are swapped, which is what a mask drawn before "
            "this camera was rotated looks like: the camera's images are now "
            "turned a quarter turn."
        )
    raise MaskError(message)


def create_rectangular_mask(config: Config, camera: int) -> np.ndarray:
    """
    Create a rectangular edge mask based on config settings.

    Parameters
    ----------
    config : Config
        Configuration object holding the rectangular mask settings
    camera : int
        1-based camera number; the mask takes this camera's image shape

    Returns
    -------
    np.ndarray
        Boolean mask array of shape (H, W) where True = masked region

    Raises
    ------
    MaskError
        The margins leave no pixel of this camera's images unmasked: top +
        bottom must be at most H - 1 and left + right at most W - 1.
    """
    H, W = config.image_shape_for(camera)
    mask = np.zeros((H, W), dtype=bool)

    rect_settings = config.mask_rectangular_settings
    top = rect_settings["top"]
    bottom = rect_settings["bottom"]
    left = rect_settings["left"]
    right = rect_settings["right"]

    # Margins that meet would mask every vector of the run.
    for sides, total, extent, axis in (
        ("top + bottom", top + bottom, H, "rows"),
        ("left + right", left + right, W, "columns"),
    ):
        if total >= extent:
            raise MaskError(
                f"masking.rectangular {sides} is {total} px, but camera {camera}'s "
                f"images are {H} x {W}, so all {extent} {axis} would be masked. "
                f"{sides} must be at most {extent - 1} px to leave a pixel unmasked."
            )

    # Apply edge masks
    if top > 0:
        mask[:top, :] = True
    if bottom > 0:
        mask[-bottom:, :] = True
    if left > 0:
        mask[:, :left] = True
    if right > 0:
        mask[:, -right:] = True

    logging.debug(
        "Created rectangular mask for Cam%s: top=%s, bottom=%s, left=%s, right=%s "
        "(%d/%d pixels = %.1f%%)",
        camera,
        top,
        bottom,
        left,
        right,
        int(mask.sum()),
        mask.size,
        100.0 * mask.mean(),
    )

    return mask


def load_mask_for_camera(
    camera_num: int, config: Config, source_path_idx: int = 0
) -> Optional[np.ndarray]:
    """
    Load or create a mask for a specific camera.

    The mask is a boolean array of shape (H, W) where True indicates
    regions to mask out (invalid regions).

    Supports two modes:
    - 'file': Load mask from .mat file (created by Flask masking endpoint)
    - 'rectangular': Create mask from edge pixel specifications

    Parameters
    ----------
    camera_num : int
        Camera number (e.g., 1 for Cam1)
    config : Config
        Configuration object
    source_path_idx : int, optional
        Index into source_paths list, defaults to 0

    Returns
    -------
    Optional[np.ndarray]
        Boolean mask of the camera's image shape (H, W), True = masked
        region, or None when masking is disabled.

    Raises
    ------
    MaskError
        With masking on: the camera's mask file is missing or unreadable, its
        shape is not the camera's image shape, the masking mode is unknown, or
        (rectangular mode) the margins leave no pixel of the camera's images
        unmasked. A camera is never run unmasked and a mask is never resampled.
    """
    if not config.masking_enabled:
        logging.debug("Masking is disabled in config")
        return None

    mask_mode = config.mask_mode

    # Rectangular mode: create mask from edge specifications
    if mask_mode == "rectangular":
        logging.debug("Using rectangular edge masking")
        return create_rectangular_mask(config, camera_num)

    # File mode: load from .mat file
    elif mask_mode == "file":
        mask_path = config.get_mask_path(camera_num, source_path_idx)

        if not mask_path.is_file():
            raise MaskError(
                f"Camera {camera_num} has no mask file at {mask_path}, and masking "
                f"is on (masking.enabled: true, mode: file). Draw and save a mask "
                f"on this camera's images in the Masking tab, or turn masking off."
            )

        logging.debug("Loading mask for Cam%s from %s", camera_num, mask_path)
        try:
            mask, _polygons = read_mask_from_mat(str(mask_path))
        except Exception as e:  # scipy.io raises several types for a bad file
            raise MaskError(
                f"Camera {camera_num}'s mask file {mask_path} could not be read "
                f"({type(e).__name__}: {e}). Redraw and save the mask on this "
                f"camera's images in the Masking tab, or turn masking off."
            ) from e
        mask = np.asarray(mask, dtype=bool)
        require_mask_fits_camera(mask, config, camera_num, str(mask_path))
        logging.debug(
            "Mask loaded for Cam%s: %d/%d pixels masked (%.1f%%)",
            camera_num,
            int(mask.sum()),
            mask.size,
            100.0 * mask.mean(),
        )
        return mask

    raise MaskError(
        f"masking.mode '{mask_mode}' is not a masking mode. Masking is on, so "
        f"camera {camera_num} cannot run unmasked. Use one of 'file', "
        f"'rectangular' (set it in the Masking tab), or turn masking off."
    )


def compute_vector_mask(
    pixel_mask: np.ndarray,
    config: Config,
    camera: int,
    ensemble: bool = None,
) -> List[np.ndarray]:
    """
    Masked vectors of each PIV pass: those whose window centre lies under the mask.

    Every other window is correlated; its masked pixels are no data, left out of
    the correlation, and a window with too many of them is dropped by the
    correlator with its own reason code. The centre is placed on a pixel with the
    correlator's window rounding, pixel floor(c + 0.5), so a half-integer centre
    takes the pixel after it.

    Uses centralized window_utils for consistency with PIV processing.
    Supports both standard and single mode ensemble PIV; single-mode centres are
    taken in image coordinates (without the sum-window padding).

    Parameters
    ----------
    pixel_mask : np.ndarray
        Boolean pixel mask of shape (H, W) where True indicates masked regions
    config : Config
        Configuration object containing window sizes and overlap
    camera : int
        1-based camera number. Its image shape sets the window grid, so the
        vector masks match the grid that camera's correlator produces.
    ensemble : bool, optional
        If True, use ensemble config (ensemble_window_sizes, etc.).
        If False, use instantaneous config (window_sizes, etc.).
        If None (default), auto-detect from config.ensemble_piv flag.

    Returns
    -------
    List[np.ndarray]
        List of binary masks, one per pass. Each mask has shape (n_win_y, n_win_x)
        where True indicates this vector should be masked (set to 0/NaN)

    Raises
    ------
    MaskError
        If ``pixel_mask`` is not the camera's image shape. It is never resized.
    """
    if pixel_mask is None:
        return []

    # Use the camera's image shape for the window grid, so the vector mask grid
    # matches the correlator's.
    H, W = config.image_shape_for(camera)
    require_mask_fits_camera(
        pixel_mask, config, camera, "(the pixel mask given for the vector grid)"
    )
    pixel_mask = np.asarray(pixel_mask, dtype=bool)

    is_ensemble = (
        ensemble
        if ensemble is not None
        else bool(getattr(config, "ensemble_piv", False))
    )
    num_passes = len(config.ensemble_window_sizes) if is_ensemble else config.num_passes

    vector_masks = []
    for pass_idx in range(num_passes):
        if is_ensemble:
            win_y, win_x = config.ensemble_window_sizes[pass_idx]
            overlap = config.ensemble_overlaps[pass_idx]
            runtype = config.ensemble_type[pass_idx]
        else:
            win_y, win_x = config.window_sizes[pass_idx]
            overlap = config.overlap[pass_idx]
            runtype = "std"

        if runtype == "single":
            result = compute_window_centers_single_mode(
                image_shape=(H, W),
                window_size=(win_y, win_x),
                sum_window=tuple(config.ensemble_sum_window),
                overlap=overlap,
                validate=True,
            )
            pad_top, _, pad_left, _ = result.padding
            ctrs_y = np.asarray(result.win_ctrs_y, np.float64) - pad_top
            ctrs_x = np.asarray(result.win_ctrs_x, np.float64) - pad_left
        else:
            result = compute_window_centers(
                image_shape=(H, W),
                window_size=(win_y, win_x),
                overlap=overlap,
                validate=True,
            )
            ctrs_y = np.asarray(result.win_ctrs_y, np.float64)
            ctrs_x = np.asarray(result.win_ctrs_x, np.float64)

        rows = np.floor(ctrs_y + 0.5).astype(np.intp)
        cols = np.floor(ctrs_x + 0.5).astype(np.intp)
        if rows.min() < 0 or rows.max() >= H or cols.min() < 0 or cols.max() >= W:
            raise ValueError(
                f"pass {pass_idx + 1}: window centres fall outside the {H} x {W} px "
                f"frame (rows {rows.min()}..{rows.max()}, columns "
                f"{cols.min()}..{cols.max()})"
            )
        b_mask_pass = np.ascontiguousarray(pixel_mask[np.ix_(rows, cols)])
        vector_masks.append(b_mask_pass)

        logging.debug(
            "Pass %d: %d/%d vectors masked (centre under the mask), window (%d, %d)",
            pass_idx + 1,
            int(b_mask_pass.sum()),
            b_mask_pass.size,
            win_y,
            win_x,
        )

    return vector_masks
