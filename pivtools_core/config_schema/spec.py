"""The PIVTOOLs config.yaml schema: every key, its type, its allowed values.

Each template key carries the value a fresh config writes (``template``) and the
comment the template writes with it (``doc``), in template order. Each key inside
an outlier, infill or filter entry carries the value a new entry is pre-filled
with. Keys a fresh config does not write carry the one default an absent key
takes, or stay out of the document when nothing reads them.

The vocabularies here are the single source of truth for the names a config may
hold; the readers that dispatch on them (the correlators, the infill and outlier
dispatchers, the filter pipeline) use the same names.
"""

from __future__ import annotations

import math
from typing import Any, List, Mapping, Optional, Tuple

from ..features import acquisition_runs_offered
from ..transform_rules import TRANSFORM_RULES_VERSION, TRANSFORMS_RULES_VERSION_KEY
from .engine import (
    UNFILLED,
    Block,
    BlockCheck,
    Field,
    FittedTemplate,
    Issue,
    Spec,
    Tagged,
    odd_size_problem,
)

# ---------------------------------------------------------------- vocabularies

# One constant per images.image_type name, for code that compares or writes one.
IMAGE_TYPE_STANDARD = "standard"
IMAGE_TYPE_CINE = "cine"
IMAGE_TYPE_LAVISION_SET = "lavision_set"
IMAGE_TYPE_LAVISION_IM7 = "lavision_im7"
IMAGE_TYPE_PIVRAW = "pivraw"
IMAGE_TYPES = (
    IMAGE_TYPE_STANDARD,
    IMAGE_TYPE_CINE,
    IMAGE_TYPE_LAVISION_SET,
    IMAGE_TYPE_LAVISION_IM7,
    IMAGE_TYPE_PIVRAW,
)
# Accepted everywhere, but named in messages only where the install offers
# acquisition runs (PIVTOOLS_ACQUISITION=1): the .pivraw type is unadvertised.
UNADVERTISED_IMAGE_TYPES = (IMAGE_TYPE_PIVRAW,)
# The acquisition recorder names camera k's run file Camera<k>.pivraw, so a
# .pivraw config's images.image_format is always this one pattern.
PIVRAW_IMAGE_FORMAT = "Camera%d.pivraw"


def _advertised_image_types() -> Tuple[str, ...]:
    """The image types a message names: every one where acquisition runs are
    offered, else all but ``UNADVERTISED_IMAGE_TYPES``."""
    if acquisition_runs_offered():
        return IMAGE_TYPES
    return tuple(t for t in IMAGE_TYPES if t not in UNADVERTISED_IMAGE_TYPES)


# One constant per images.pairing_preset name.
PAIRING_AB_FORMAT = "ab_format"
PAIRING_SKIP_FRAMES = "skip_frames"
PAIRING_TIME_RESOLVED = "time_resolved"
PAIRING_PRE_PAIRED = "pre_paired"
PAIRING_CUSTOM = "custom"
PAIRING_PRESETS = (
    PAIRING_AB_FORMAT,
    PAIRING_SKIP_FRAMES,
    PAIRING_TIME_RESOLVED,
    PAIRING_PRE_PAIRED,
    PAIRING_CUSTOM,
)

# Correlation window tapers a user may set. 'bsingle' and 'singlepix' are the
# single-mode masks the ensemble correlator builds itself, never a setting.
WINDOW_TYPES = ("square", "gaussian")
WINDOW_TYPES_REMOVED = {
    "blackman": "removed: it moved vectors by about 0.03 px under an image pedestal; use square or gaussian",
    "gaussiantop": "removed: it returned no valid vector on clean images; use square or gaussian",
    "bsingle": "the ensemble correlator builds this single-mode mask itself; it is not a setting",
    "singlepix": "the ensemble correlator builds this single-mode mask itself; it is not a setting",
}

# Image-warp kernels between passes. Lanczos-4 is the default: it cuts the
# final-pass warp bias of 2-5 px particles to <= 0.003 px, against 0.04-0.07 px
# for Keys cubic.
WARP_KERNELS = ("cubic", "lanczos3", "lanczos4")
WARP_KERNEL_DEFAULT = "lanczos4"
WARP_KERNELS_REMOVED = {"lanczos": "renamed 'lanczos3'; 'lanczos4' is the default"}

PEAK_FINDERS = ("gauss3", "gauss4", "gauss5", "gauss6")
PEAK_FIT_IMPLS = ("scalar", "batch")
SAVE_MODES = ("full", "minimal")

ENSEMBLE_FIT_METHODS = ("kspace",)
ENSEMBLE_FIT_METHODS_REMOVED = {
    name: "removed from production selection; 'kspace' is the only ensemble fitter"
    for name in ("gaussian", "kspace_linear")
}
KSPACE_SHAPES = ("gaussian", "kx4", "ky4", "kx4+ky4")
KSPACE_FLOORS = ("coloured", "flat")
BACKGROUND_METHODS = (
    "correlation",
    "image",
    "window_mean",
    "correlation+window_mean",
    "image+window_mean",
    "correlation+dc_zero",
    "image+dc_zero",
)
# 'standard' is the long spelling of 'std'.
ENSEMBLE_PASS_TYPES = ("std", "standard", "single")
ENSEMBLE_PASS_TYPES_TEMPLATE = ["std", "std", "std"]

BACKENDS = ("cpu",)
BACKENDS_REMOVED = {"gpu": "the GPU backend was removed; use 'cpu'"}
CLUSTER_TYPES = ("local", "slurm")

# The names the standard library ``logging`` module defines a level for.
LOG_LEVELS = (
    "DEBUG",
    "INFO",
    "WARNING",
    "WARN",
    "ERROR",
    "CRITICAL",
    "FATAL",
    "NOTSET",
)

OUTLIER_METHODS = ("peak_mag", "median_2d", "sigma", "div_vort")

# Infill methods for invalid vectors.
INFILL_METHODS = ("nearest", "harmonic", "knn", "griddata_linear", "rbf_local")
INFILL_METHODS_REMOVED = {
    "biharmonic": (
        "removed: it amplified donor noise and its unbounded fill gave negative "
        "Reynolds stresses in the ensemble final pass; 'harmonic' is the final-pass default"
    ),
    "local_median": "removed; use 'nearest'",
}
KNN_WEIGHTS = ("uniform", "distance")  # sklearn KNeighborsRegressor weights
KNN_ALGORITHMS = ("auto", "ball_tree", "kd_tree", "brute")  # sklearn neighbour search
GRIDDATA_METHODS = ("linear", "nearest", "cubic")  # scipy.interpolate.griddata
RBF_KERNELS = (  # scipy.interpolate.RBFInterpolator
    "linear",
    "thin_plate_spline",
    "cubic",
    "quintic",
    "multiquadric",
    "inverse_multiquadric",
    "inverse_quadratic",
    "gaussian",
)
# The kernels SciPy's RBFInterpolator refuses without a shape parameter (epsilon):
# every kernel outside its scale-invariant set (linear, thin_plate_spline, cubic,
# quintic), for which a missing epsilon is 1 and only rescales the smoothing.
RBF_KERNELS_NEEDING_EPSILON = (
    "multiquadric",
    "inverse_multiquadric",
    "inverse_quadratic",
    "gaussian",
)

# Preprocessing filters. Temporal filters work across the frames of a batch;
# spatial filters work frame by frame.
TEMPORAL_FILTER_TYPES = ("time", "pod")
SPATIAL_FILTER_TYPES = (
    "gaussian",
    "median",
    "norm",
    "maxnorm",
    "norm2",
    "ssmin",
    "meannorm",
    "lmax",
    "invert",
    "clahe",
)
FILTER_TYPES = TEMPORAL_FILTER_TYPES + SPATIAL_FILTER_TYPES

# Fill for masked vector windows before they seed the next pass's predictor.
PREDICTOR_FILL_METHODS = ("harmonic", "nearest", "none")
MASK_MODES = ("file", "rectangular")
MASK_RECTANGULAR_SIDES = ("top", "bottom", "left", "right")

# Every calibration.active id: the GUI calibration tab ids its "Set as Active"
# buttons write. The board (and so the model folder) comes from the calibration
# source's settings.yaml, not from this id.
PLANAR_CALIBRATION_METHOD = "planar"
STEREO_CALIBRATION_METHOD = "stereo"
SCALE_FACTOR_CALIBRATION_METHOD = "scale_factor"
CALIBRATION_ACTIVE_METHODS = (
    PLANAR_CALIBRATION_METHOD,
    STEREO_CALIBRATION_METHOD,
    SCALE_FACTOR_CALIBRATION_METHOD,
)


def _old_active_hint(method: str) -> str:
    return (
        f"use '{method}': the active id now names the method only, and the board "
        "is set in the calibration source's settings.yaml"
    )


OLD_CALIBRATION_ACTIVE_IDS = {
    "charuco": _old_active_hint(PLANAR_CALIBRATION_METHOD),
    "dotboard": _old_active_hint(PLANAR_CALIBRATION_METHOD),
    "stereo_charuco": _old_active_hint(STEREO_CALIBRATION_METHOD),
    "stereo_dotboard": _old_active_hint(STEREO_CALIBRATION_METHOD),
    "stereo_stepped": _old_active_hint(STEREO_CALIBRATION_METHOD),
}
"""The ids calibration.active held before the board moved to the settings sidecar,
each with the hint naming its replacement."""

SOURCE_ENDPOINTS = ("regular", "merged", "stereo")
MERGING_SOURCE_ENDPOINTS = ("regular",)  # only per-camera data can be merged
TYPE_NAMES = ("instantaneous", "ensemble")
STATISTICS_WORKFLOWS = ("per_camera", "after_merge", "both", "stereo")
VIDEO_DATA_SOURCES = ("calibrated", "uncalibrated", "merged", "stereo", "inst_stats")
# Frame size (height, width) of each named video.resolution; None keeps the data's
# own size. The names a config may write are this table's keys.
VIDEO_FRAME_SIZES = {"native": None, "1080p": (1080, 1920), "4k": (2160, 3840)}
VIDEO_RESOLUTIONS = tuple(VIDEO_FRAME_SIZES)
# H.264 constant rate factor: 0 is lossless, 51 the coarsest ffmpeg accepts.
VIDEO_CRF_MAX = 51

STATISTICS_METHODS = (
    "mean_velocity",
    "mean_stresses",
    "mean_tke",
    "mean_vorticity",
    "mean_divergence",
    "correlation_quality",
    "inst_velocity",
    "inst_stresses",
    "inst_vorticity",
    "inst_divergence",
    "inst_gamma",
)
STATISTICS_METHODS_REMOVED = {
    "reynolds_stress": "renamed 'mean_stresses'",
    "normal_stress": "merged into 'mean_stresses'",
    "inst_fluctuations": "renamed 'inst_stresses'",
}

# Vector transform operations; the parametric ones carry a factor, 'scale_velocity:1000'.
TRANSFORM_OPERATIONS = (
    "flip_ud",
    "flip_lr",
    "rotate_90_cw",
    "rotate_90_ccw",
    "rotate_180",
    "swap_ux_uy",
    "invert_ux_uy",
    "invert_ux",
    "invert_uy",
)
PARAMETRIC_TRANSFORM_OPERATIONS = ("scale_velocity", "scale_coords")

# A printf integer field, which every numbered file name needs ('%05d', '%d').
PRINTF_INT = r"%[0-9]*d"

# A byte size in the forms dask.utils.parse_bytes reads: a number, an optional
# exponent and an optional unit (k, M, G, T, P with optional i and B), spaces allowed.
BYTE_SIZE = (
    r"^\s*(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?\s*([kKmMgGtTpP][iI]?[bB]?|[bB])?\s*$"
)

# ---------------------------------------------------------------- removed keys

PAIRING_KEYS_REMOVED = {
    key: (
        "the old pairing model, no longer read: delete it and set start_index, "
        "frame_stride and pair_stride (time-resolved: frame_stride 1, pair_stride 1; "
        "skip-frames: frame_stride 1, pair_stride 2; pre-paired or A/B: frame_stride 0, "
        "pair_stride 1)"
    )
    for key in ("time_resolved", "pairing_mode")
}
MASK_THRESHOLD_REMOVED = {
    "mask_threshold": (
        "a vector is masked only when its window centre lies under the mask, and a "
        "window with too many pixels masked or outside the frame is dropped with NaN "
        "reason 7; delete the key"
    )
}
CALIBRATION_UNKNOWN_HINT = (
    "calibration settings live in the per-source settings sidecar, "
    "<source>/calibration/settings.yaml; config.yaml holds only calibration_sources, "
    "source_idx and active, so delete this key"
)

# ---------------------------------------------------------------- leaf helpers


def _pair(template=None, lo: int = 1, **kw) -> Field:
    """[height, width] of whole numbers, each at least ``lo``."""
    return Field("list", template=template, item=Field("int", lo=lo), length=2, **kw)


def _name(choices, template=None, removed=None, **kw) -> Field:
    """An enumerated name, accepted in any case and stored lower-case."""
    return Field(
        "str",
        template=template,
        choices=choices,
        fold="lower",
        removed=removed or {},
        **kw,
    )


def _is_number(value) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


def _colour_limit(value) -> Optional[str]:
    """A video colour limit: '' (automatic) or a number, written bare or as text."""
    if value == "" or _is_number(value):
        return None
    if isinstance(value, str):
        try:
            if math.isfinite(float(value)):
                return None
        except ValueError:
            pass
    return f"must be '' (automatic) or a number, got {value!r}"


def _video_resolution(value) -> Optional[str]:
    """A video size: one of the named sizes, or [height, width] in pixels."""
    if value in VIDEO_RESOLUTIONS:
        return None
    if (
        isinstance(value, list)
        and len(value) == 2
        and all(
            isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in value
        )
    ):
        return None
    return f"must be one of {', '.join(VIDEO_RESOLUTIONS)} or [height, width], got {value!r}"


def _whole_pixels(value) -> bool:
    """One whole number, or a pair of them (1 or more each)."""

    def whole(v) -> bool:
        return isinstance(v, int) and not isinstance(v, bool) and v >= 1

    return whole(value) or (
        isinstance(value, list) and len(value) == 2 and all(whole(v) for v in value)
    )


def _kernel_size(value) -> Optional[str]:
    """A filter kernel size: [height, width], or one whole number for both, each
    odd so the kernel has a centre pixel (the engine's one odd-size rule,
    ``odd_size_problem``)."""
    if not _whole_pixels(value):
        return f"must be [height, width] or one whole number of pixels (1 or more), got {value!r}"
    return odd_size_problem(value)


def _tile_grid_size(value) -> Optional[str]:
    """A CLAHE tile grid: [rows, columns] of tiles, or one whole number for both.

    Read like every size here, height first; the filter swaps the pair into
    OpenCV's (columns, rows) order. Any whole count is legal: a tile has no centre
    pixel, so unlike a kernel it need not be odd."""
    if _whole_pixels(value):
        return None
    return (
        "must be [rows, columns] of tiles or one whole number of tiles for both "
        f"(1 or more), got {value!r}"
    )


def _transform_operation(value: str) -> Optional[str]:
    """A transform operation: a plain name, or a parametric name with ':factor'."""
    if value in TRANSFORM_OPERATIONS:
        return None
    name, sep, factor = value.partition(":")
    if name in PARAMETRIC_TRANSFORM_OPERATIONS:
        if not sep:
            return f"{value!r} needs a factor, e.g. '{name}:1000'"
        try:
            if math.isfinite(float(factor)):
                return None
        except ValueError:
            pass
        return f"{value!r} has a factor that is not a number"
    names = ", ".join(
        TRANSFORM_OPERATIONS
        + tuple(f"{n}:<factor>" for n in PARAMETRIC_TRANSFORM_OPERATIONS)
    )
    return f"{value!r} is not a transform operation (one of: {names})"


# ---------------------------------------------------------------- cross-key rules


def _per_pass(block: dict, path: str) -> List[Issue]:
    """Per-pass lists agree with window_size: one overlap per pass or one for all,
    one ensemble type per pass, and pass numbers in runs that exist. An empty runs
    list saves nothing, so it is refused rather than read as the last pass."""
    sizes = block.get("window_size")
    if not isinstance(sizes, list):
        return []
    n = len(sizes)
    issues: List[Issue] = []
    if block.get("runs") == []:
        issues.append(
            Issue(
                f"{path}.runs",
                "no passes to save",
                f"list the pass numbers, e.g. [{n}] for the last pass",
            )
        )
    overlap = block.get("overlap")
    if isinstance(overlap, list) and len(overlap) not in (1, n):
        issues.append(
            Issue(
                f"{path}.overlap",
                f"has {len(overlap)} entries for {n} passes",
                "give one overlap per pass, or a single overlap for every pass",
            )
        )
    types = block.get("type")
    if isinstance(types, list) and len(types) != n:
        issues.append(
            Issue(
                f"{path}.type",
                f"has {len(types)} entries for {n} passes",
                "give one type per pass",
            )
        )
    runs = block.get("runs")
    for i, run in enumerate(runs if isinstance(runs, list) else ()):
        if isinstance(run, int) and not isinstance(run, bool) and not 1 <= run <= n:
            issues.append(
                Issue(
                    f"{path}.runs[{i}]",
                    f"pass {run} does not exist",
                    f"window_size gives passes 1 to {n}",
                )
            )
    return issues


def _slurm_needs_nnodes(block: dict, path: str) -> List[Issue]:
    """A Slurm cluster needs its node count; it has no default."""
    if block.get("cluster_type") != "slurm":
        return []
    slurm = block.get("slurm")
    if isinstance(slurm, dict) and "nnodes" in slurm:
        return []
    return [
        Issue(
            f"{path}.slurm.nnodes",
            "required when cluster_type is slurm",
            "set processing.slurm.nnodes to the number of nodes; it has no default",
        )
    ]


def _null_without_datasets(block: Mapping[str, Any]) -> Optional[Tuple[Any, str]]:
    """Missing active_paths' hint: null when source_paths lists no dataset, since
    every index would name a dataset that does not exist."""
    sources = block.get("source_paths")
    if isinstance(sources, list) and not sources:
        return None, "source_paths lists no dataset yet"
    return None


def _paths_agree(block: dict, path: str) -> List[Issue]:
    """active_paths names existing datasets; camera_numbers lie within camera_count."""
    issues: List[Issue] = []
    sources, active = block.get("source_paths"), block.get("active_paths")
    if isinstance(sources, list) and isinstance(active, list):
        n = len(sources)
        for i, index in enumerate(active):
            if (
                isinstance(index, int)
                and not isinstance(index, bool)
                and not 0 <= index < n
            ):
                issues.append(
                    Issue(
                        f"{path}.active_paths[{i}]",
                        f"dataset {index} does not exist",
                        f"source_paths has {n} dataset(s), numbered from 0; null selects them all",
                    )
                )
    count, numbers = block.get("camera_count"), block.get("camera_numbers")
    if isinstance(count, int) and isinstance(numbers, list):
        for i, number in enumerate(numbers):
            if (
                isinstance(number, int)
                and not isinstance(number, bool)
                and number > count
            ):
                issues.append(
                    Issue(
                        f"{path}.camera_numbers[{i}]",
                        f"camera {number} is above camera_count {count}",
                        f"cameras are numbered 1 to {count}",
                    )
                )
    return issues


def _pivraw_pattern_fixed(block: dict, path: str) -> List[Issue]:
    """A .pivraw run's image_format is PIVRAW_IMAGE_FORMAT, the recorder's file names.

    The reader finds a run's cameras from its Camera<k>.pivraw files, so no other
    pattern names them; a literal name such as Camera1.pivraw is refused too.
    """
    formats = block.get("image_format")
    if block.get("image_type") != IMAGE_TYPE_PIVRAW or formats == [PIVRAW_IMAGE_FORMAT]:
        return []
    return [
        Issue(
            f"{path}.image_format",
            f"an acquisition run (.pivraw) is read as {[PIVRAW_IMAGE_FORMAT]}, "
            f"not {formats!r}",
            f"set it to {[PIVRAW_IMAGE_FORMAT]}: the recorder names camera k's file "
            "Camera<k>.pivraw, and %d stands for the camera number",
        )
    ]


# ---------------------------------------------------------------- list entries

POSITIVE = dict(lo=0.0, lo_open=True)

OUTLIER_ENTRY = Tagged(
    "type",
    {
        "peak_mag": Block({"threshold": Field("float", template=0.2, lo=0.0)}),
        "median_2d": Block(
            {
                "epsilon": Field("float", template=0.1, **POSITIVE),
                "threshold": Field("float", template=2.0, **POSITIVE),
                "size": Field("int", template=5, lo=3, odd=True),
            }
        ),
        "sigma": Block({"sigma_threshold": Field("float", template=2.0, **POSITIVE)}),
        "div_vort": Block(
            {
                "div_thresh": Field("float", template=None, nullable=True, **POSITIVE),
                "vort_thresh": Field("float", template=None, nullable=True, **POSITIVE),
            }
        ),
    },
)


def _rbf_epsilon_given(block: dict, path: str) -> List[Issue]:
    """An rbf_local kernel that is not scale invariant needs its shape parameter.

    SciPy raises for such a kernel without epsilon only when the fill runs,
    possibly hours into a run, so the config is refused at read instead.
    """
    kernel = block.get("kernel")
    if kernel not in RBF_KERNELS_NEEDING_EPSILON or block.get("epsilon") is not None:
        return []
    return [
        Issue(
            f"{path}.epsilon",
            f"must be set for kernel {kernel!r}",
            f"kernels {', '.join(RBF_KERNELS_NEEDING_EPSILON)} need a shape "
            f"parameter, in 1/pixel since it scales the donor distance in pixels; "
            f"set one, or use a kernel that needs none: "
            f"{', '.join(k for k in RBF_KERNELS if k not in RBF_KERNELS_NEEDING_EPSILON)}",
        )
    ]


def _infill_variants() -> dict:
    def params(*checks: BlockCheck, **fields: Spec) -> Block:
        return Block({"parameters": Block(fields, checks=checks)})

    def no_params(method: str) -> Block:
        hint = f"'{method}' takes no parameters; delete it"
        return Block({"parameters": Block({}, unknown_hint=hint)})

    return {
        "nearest": no_params("nearest"),
        "harmonic": no_params("harmonic"),
        "knn": params(
            n_neighbors=Field("int", template=32, lo=1),
            weights=Field("str", template="distance", choices=KNN_WEIGHTS),
            algorithm=Field("str", template="kd_tree", choices=KNN_ALGORITHMS),
        ),
        "griddata_linear": params(
            method=Field("str", template="linear", choices=GRIDDATA_METHODS)
        ),
        "rbf_local": params(
            _rbf_epsilon_given,
            neighbors=Field("int", template=64, lo=1),
            kernel=Field("str", template="thin_plate_spline", choices=RBF_KERNELS),
            epsilon=Field("float", template=None, nullable=True, **POSITIVE),
            smoothing=Field("float", template=0.0, lo=0.0),
        ),
    }


INFILL_VARIANTS = _infill_variants()


def infill_pass(method: str, final: bool) -> Tagged:
    """An infill pass block: its method, that method's parameters, and for the final
    pass whether it runs."""
    common = {"enabled": Field("bool", template=True)} if final else {}
    template = {"enabled": True} if final else {}
    template.update(method=method, parameters={})
    return Tagged(
        "method",
        INFILL_VARIANTS,
        common=common,
        removed=INFILL_METHODS_REMOVED,
        template=template,
    )


def _kernel(template) -> Field:
    return Field("any", template=template, check=_kernel_size)


def _tile_grid(template) -> Field:
    return Field("any", template=template, check=_tile_grid_size)


def _max_gain() -> Field:
    return Field("float", template=1.0, **POSITIVE)


FILTER_ENTRY = Tagged(
    "type",
    {
        "time": Block(),
        "pod": Block(
            {
                "eps_auto_psi": Field("float", template=0.01, **POSITIVE),
                "eps_auto_sigma": Field("float", template=0.01, **POSITIVE),
            }
        ),
        "gaussian": Block(
            {"size": _kernel([7, 7]), "sigma": Field("float", template=1.0, **POSITIVE)}
        ),
        "median": Block({"size": _kernel([5, 5])}),
        "norm": Block({"size": _kernel([7, 7]), "max_gain": _max_gain()}),
        "maxnorm": Block({"size": _kernel([7, 7]), "max_gain": _max_gain()}),
        "norm2": Block({"size": _kernel([7, 7]), "max_gain": _max_gain()}),
        "ssmin": Block({"size": _kernel([7, 7])}),
        "meannorm": Block(),
        "lmax": Block({"size": _kernel([7, 7])}),
        "invert": Block(),
        "clahe": Block(
            {
                "clip_limit": Field("float", template=2.0, **POSITIVE),
                "tile_grid_size": _tile_grid([8, 8]),
            }
        ),
    },
)

# ---------------------------------------------------------------- PIV passes


def _passes(block: Mapping[str, Any]) -> Optional[int]:
    """The number of passes ``block`` (as written) gives, or None when its
    window_size is not a non-empty list (that key is refused on its own)."""
    sizes = block.get("window_size")
    return len(sizes) if isinstance(sizes, list) and sizes else None


def _one_per_pass(template: list) -> FittedTemplate:
    """A missing per-pass list's hint: the template's first entry once per pass,
    when the template's length differs from this config's passes."""

    def fit(block: Mapping[str, Any]) -> Optional[Tuple[Any, str]]:
        n = _passes(block)
        if n is None or len(template) == n:
            return None
        return [template[0]] * n, "one entry per pass of window_size"

    return fit


def _last_pass_unless_fits(template: list) -> FittedTemplate:
    """Missing runs' hint: this config's last pass, when the template names a pass
    this config does not have."""

    def fit(block: Mapping[str, Any]) -> Optional[Tuple[Any, str]]:
        n = _passes(block)
        if n is None or all(run <= n for run in template):
            return None
        return [n], f"the last of window_size's {n} passes"

    return fit


def _sizes_per_pass(template: list) -> FittedTemplate:
    """A missing window_size's hint: the template's sizes, cut or with its last
    size repeated, to the pass count the other per-pass lists give (a single
    overlap, for every pass, gives none), when that differs from the template's."""

    def fit(block: Mapping[str, Any]) -> Optional[Tuple[Any, str]]:
        counts = {}
        overlap = block.get("overlap")
        if isinstance(overlap, list) and len(overlap) > 1:
            counts["overlap"] = len(overlap)
        types = block.get("type")
        if isinstance(types, list) and types:
            counts["type"] = len(types)
        if len(set(counts.values())) != 1:
            return None
        key, n = next(iter(counts.items()))
        if n == len(template):
            return None
        # A new list per repeated size: one object repeated reads back as a YAML
        # anchor in the hint.
        extra = [list(template[-1]) for _ in range(n - len(template))]
        return template[:n] + extra, f"one size per entry of {key}"

    return fit


def _window_sizes(template, doc: str = "") -> Field:
    return Field(
        "list",
        template=template,
        min_len=1,
        item=_pair(),
        fitted_template=_sizes_per_pass(template),
        doc=doc,
    )


# The overlap ceiling of both PIV pipelines, in percent. Near 100 % neighbouring
# windows hold almost the same pixels, so vectors multiply without new
# information; the ensemble pipeline always refused above this, and the
# instantaneous one shares it.
OVERLAP_MAX_PCT = 95


def _overlap_ceiling(value) -> Optional[str]:
    """A pass overlap above ``OVERLAP_MAX_PCT``."""
    if value > OVERLAP_MAX_PCT:
        return f"overlap {value:g}% out of range (0-{OVERLAP_MAX_PCT}%)"
    return None


def _overlaps(template) -> Field:
    """One overlap per pass, or one for every pass, each 0 to ``OVERLAP_MAX_PCT``."""
    return Field(
        "list",
        template=template,
        min_len=1,
        item=Field("float", lo=0.0, check=_overlap_ceiling),
        fitted_template=_one_per_pass(template),
    )


def _runs(template) -> Field:
    return Field(
        "list",
        template=template,
        item=Field("int", lo=1),
        fitted_template=_last_pass_unless_fits(template),
    )


def _warp(doc: str) -> Field:
    return _name(WARP_KERNELS, WARP_KERNEL_DEFAULT, WARP_KERNELS_REMOVED, doc=doc)


def _window_type(template: str) -> Field:
    return _name(WINDOW_TYPES, template, WINDOW_TYPES_REMOVED)


INSTANTANEOUS_PIV = Block(
    {
        "window_size": _window_sizes([[128, 128], [64, 64], [32, 32], [16, 16]]),
        "overlap": _overlaps([50, 50, 50, 50]),
        "runs": _runs([3, 4]),
        "window_type": _window_type("gaussian"),
        "num_peaks": Field("int", template=1, lo=1),
        "peak_finder": _name(PEAK_FINDERS, "gauss6"),
        "peak_fit_impl": _name(
            PEAK_FIT_IMPLS,
            "batch",
            doc=(
                "batch = SIMD multi-width LM fitter (needs a clang build); scalar = portable\n"
                "fallback. A non-clang build raises on `batch` and names `scalar` in the error."
            ),
        ),
        "secondary_peak": Field("bool", template=False),
        "predictor_smoothing": Field("bool", template=True),
        "image_warp_interpolation": _warp(
            "cubic | lanczos3 | lanczos4 (image warp kernel between passes)"
        ),
        "save_mode": _name(SAVE_MODES, "minimal"),
        "save_compression": Field("bool", template=False),
        "dump_correlation_planes": Field("bool", template=False),
    },
    checks=(_per_pass,),
)

ENSEMBLE_PIV = Block(
    {
        "fit_method": _name(
            ENSEMBLE_FIT_METHODS,
            "kspace",
            ENSEMBLE_FIT_METHODS_REMOVED,
            doc="kspace (batched-LM joint fit) — the only production fitter",
        ),
        "kspace_shape": _name(
            KSPACE_SHAPES,
            "gaussian",
            doc="gaussian | kx4 | ky4 | kx4+ky4 — quartic kurtosis terms",
        ),
        "kspace_floor": _name(
            KSPACE_FLOORS,
            "coloured",
            doc="coloured (analytic N0*P(k;f) pipeline floor) | flat (the constant floor of earlier versions)",
        ),
        "envelope_divide": Field(
            "bool",
            template=False,
            doc="divide AA/BB/AB by the pair-count envelope",
        ),
        "skip_background_subtraction": Field("bool", template=False),
        "image_warp_interpolation": _warp(
            "cubic | lanczos3 | lanczos4 (image warp kernel; the noise floor uses the same taps)"
        ),
        "background_subtraction_method": _name(
            BACKGROUND_METHODS,
            "correlation",
            doc=(
                "correlation | image | window_mean | correlation+window_mean | image+window_mean\n"
                "| correlation+dc_zero | image+dc_zero (finalize DC-bin zero, no per-pair mean)"
            ),
        ),
        "per_pair_normalization": Field(
            "bool",
            template=False,
            doc="per_pair_normalization requires background_subtraction_method: window_mean (exactly)",
        ),
        "predictor_rounding": Field("bool", template=False),
        "gradient_correction": Field("bool", template=False),
        "window_size": _window_sizes(
            [[128, 128], [64, 64], [32, 32]],
            doc=(
                "std passes: FFT sizes only (8, 12, 16, 24, 32, 48, 64, 96, 128).\n"
                "single passes: also 4 and 6 - window_size is the Frame-A mask support\n"
                "inside sum_window, not an FFT length. Grid spacing follows it, so plane\n"
                "memory grows as 1/spacing^2: a 4 px A window costs 16x a 16 px one."
            ),
        ),
        "overlap": _overlaps([50, 50, 50]),
        "type": Field(
            "list",
            template=ENSEMBLE_PASS_TYPES_TEMPLATE,
            min_len=1,
            item=_name(ENSEMBLE_PASS_TYPES),
            fitted_template=_one_per_pass(ENSEMBLE_PASS_TYPES_TEMPLATE),
        ),
        "runs": _runs([1, 2, 3]),
        "store_planes": Field("bool", template=False),
        "save_diagnostics": Field("bool", template=False),
        "sum_window": _pair(
            [32, 32],
            doc=(
                "single-mode correlation size, and a genuine FFT size: built sizes ONLY\n"
                "(the small Frame-A sizes above are not legal here). Must be >= window_size."
            ),
        ),
        "sum_fitting_window_enabled": Field("bool", template=True),
        # null fits the whole sum_window.
        "sum_fitting_window": _pair([32, 32], nullable=True),
        "resume_from_pass": Field("int", template=0, lo=0),
        "predictor_smoothing": Field("bool", template=False),
        "persist_images": Field("bool", template=False),
        "window_type": _window_type("square"),
    },
    checks=(_per_pass,),
)

# ---------------------------------------------------------------- the document

OUTLIER_TEMPLATE_PEAK_MAG = {"threshold": 0.2, "type": "peak_mag"}
OUTLIER_TEMPLATE_MEDIAN = {
    "epsilon": 0.1,
    "threshold": 2,
    "size": 5,
    "type": "median_2d",
}

SCHEMA = Block(
    {
        "paths": Block(
            {
                "base_paths": Field("list", template=["/setme"], item=Field("str")),
                "source_paths": Field("list", template=["/setme"], item=Field("str")),
                # null selects every dataset.
                "active_paths": Field(
                    "list",
                    template=[0],
                    nullable=True,
                    min_len=1,
                    item=Field("int", lo=0),
                    fitted_template=_null_without_datasets,
                ),
                "camera_numbers": Field(
                    "list", template=[1], min_len=1, item=Field("int", lo=1)
                ),
                "camera_count": Field("int", template=1, lo=1),
                "camera_subfolders": Field("list", template=[], item=Field("str")),
            },
            checks=(_paths_agree,),
        ),
        "images": Block(
            {
                "num_images": Field("int", template=100, lo=1),
                "image_format": Field(
                    "list",
                    template=["B%05d_A.tif", "B%05d_B.tif"],
                    min_len=1,
                    item=Field("str"),
                ),
                "vector_format": Field(
                    "list",
                    template=["%05d.mat"],
                    length=1,
                    item=Field("str", pattern=PRINTF_INT),
                ),
                "start_index": Field("int", template=1, lo=0),
                "frame_stride": Field("int", template=0, lo=0),
                "pair_stride": Field("int", template=1, lo=1),
                "pairing_preset": Field(
                    "str", template=PAIRING_AB_FORMAT, choices=PAIRING_PRESETS
                ),
                "image_type": _name(
                    IMAGE_TYPES,
                    IMAGE_TYPE_STANDARD,
                    advertised=_advertised_image_types,
                ),
                "use_camera_subfolders": Field(
                    "bool",
                    template=False,
                    doc="IM7 only: one single-camera .im7 per Cam{N} folder",
                    inline=True,
                ),
                "num_loops": Field("int", default=1, in_template=False, lo=1),
            },
            removed=PAIRING_KEYS_REMOVED,
            checks=(_pivraw_pattern_fixed,),
        ),
        "batches": Block({"size": Field("int", template=10, lo=1)}),
        "logging": Block(
            {
                "file": Field("str", template="pypiv.log"),
                "level": Field(
                    "str", template="INFO", choices=LOG_LEVELS, fold="upper"
                ),
                "console": Field("bool", template=True),
            }
        ),
        "processing": Block(
            {
                "backend": _name(BACKENDS, "cpu", BACKENDS_REMOVED),
                "debug": Field("bool", template=False),
                "auto_compute_params": Field("bool", template=False),
                "omp_threads": Field("int", template=4, lo=1),
                "dask_workers_per_node": Field("int", template=1, lo=1),
                "dask_memory_limit": Field("str", template="12GB", pattern=BYTE_SIZE),
                "dask_max_in_flight_per_worker": Field("int", template=3, lo=1),
                "cluster_type": _name(CLUSTER_TYPES, "local"),
                "slurm": Block(
                    {
                        "nnodes": Field("int", template=4, default=UNFILLED, lo=1),
                        "walltime": Field(
                            "str", template="01:00:00", default="01:00:00"
                        ),
                        "memory_limit": Field(
                            "str", template="100GB", default="100GB", pattern=BYTE_SIZE
                        ),
                        "partition": Field("str", template="normal", default="normal"),
                        "interface": Field("str", template="ib0", default="ib0"),
                        "job_extra": Field(
                            "list", template=[], default=[], item=Field("str")
                        ),
                        "prologue": Field(
                            "list", template=[], default=[], item=Field("str")
                        ),
                    },
                    doc=(
                        "Required when cluster_type is slurm - nnodes has no default and raises if\n"
                        "unset. Uncomment and set before switching cluster_type."
                    ),
                    in_template=False,
                    optional=True,
                    commented_example=True,
                ),
                "open_dashboard": Field("bool", template=False),
                "dask_nanny": Field("bool", template=False),
                # null: min(CPU count, 16) workers.
                "post_processing_workers": Field(
                    "int", template=None, nullable=True, lo=1
                ),
                "always_batch": Field("bool", template=True),
                "instantaneous": Field("bool", template=True),
                "ensemble": Field("bool", template=False),
            },
            checks=(_slurm_needs_nnodes,),
        ),
        "outlier_detection": Block(
            {
                "enabled": Field("bool", template=True),
                "methods": Field(
                    "list",
                    template=[OUTLIER_TEMPLATE_PEAK_MAG, OUTLIER_TEMPLATE_MEDIAN],
                    item=OUTLIER_ENTRY,
                ),
            }
        ),
        "infilling": Block(
            {
                "mid_pass": infill_pass("nearest", final=False),
                "final_pass": infill_pass("harmonic", final=True),
            }
        ),
        "ensemble_outlier_detection": Block(
            {
                "enabled": Field("bool", template=True),
                "methods": Field(
                    "list", template=[OUTLIER_TEMPLATE_MEDIAN], item=OUTLIER_ENTRY
                ),
            }
        ),
        "ensemble_infilling": Block(
            {
                "mid_pass": infill_pass("nearest", final=False),
                "final_pass": infill_pass("harmonic", final=True),
            }
        ),
        "plots": Block(
            {
                "save_extension": Field("str", template=".png"),
                "save_pickle": Field("bool", template=True),
                "fontsize": Field("int", template=14, lo=1),
                "title_fontsize": Field("int", template=16, lo=1),
            }
        ),
        "video": Block(
            {
                "base_path_idx": Field("int", template=0, lo=0),
                "camera": Field("int", template=1, lo=1),
                "data_source": Field(
                    "str", template="calibrated", choices=VIDEO_DATA_SOURCES
                ),
                "variable": Field("str", template="ux"),
                "run": Field("int", template=1, lo=1),
                "piv_type": Field("str", template="instantaneous", choices=TYPE_NAMES),
                "cmap": Field("str", template="viridis"),
                "source_endpoint": Field(
                    "str", template="regular", choices=SOURCE_ENDPOINTS
                ),
                "lower": Field("any", template="", nullable=True, check=_colour_limit),
                "upper": Field("any", template="", nullable=True, check=_colour_limit),
                "fps": Field("int", template=30, lo=1),
                "crf": Field("int", template=15, lo=0, hi=VIDEO_CRF_MAX),
                "resolution": Field("any", template="1080p", check=_video_resolution),
            }
        ),
        "statistics": Block(
            {
                "enabled_methods": Block(
                    {
                        m: Field("bool", template=(m != "correlation_quality"))
                        for m in STATISTICS_METHODS
                    },
                    removed=STATISTICS_METHODS_REMOVED,
                ),
                "gamma_radius": Field("int", template=5, lo=1),
                "save_figures": Field("bool", template=True),
                "type_name": Field("str", template="instantaneous", choices=TYPE_NAMES),
                "source_endpoint": Field(
                    "str", template="regular", choices=SOURCE_ENDPOINTS
                ),
                "process_uncalibrated": Field(
                    "bool",
                    template=False,
                    doc=(
                        "Run the diagnostic statistics (correlation_quality) against uncalibrated\n"
                        "vectors, writing to statistics/uncalibrated/. A calibrated camera run with\n"
                        "enabled_methods.correlation_quality computes them too; merged/stereo cannot."
                    ),
                ),
                "workflow": Field(
                    "str",
                    default="per_camera",
                    in_template=False,
                    choices=STATISTICS_WORKFLOWS,
                ),
                "process_cameras": Field("bool", default=True, in_template=False),
                "process_merged": Field("bool", default=False, in_template=False),
            }
        ),
        "instantaneous_piv": INSTANTANEOUS_PIV,
        "ensemble_piv": ENSEMBLE_PIV,
        "calibration": Block(
            {
                "calibration_sources": Field("list", template=[], item=Field("str")),
                "source_idx": Field(
                    "int",
                    template=0,
                    lo=0,
                    doc="which calibration_sources entry the calibration commands use",
                    inline=True,
                ),
                "active": _name(
                    CALIBRATION_ACTIVE_METHODS,
                    PLANAR_CALIBRATION_METHOD,
                    removed=OLD_CALIBRATION_ACTIVE_IDS,
                    doc=(
                        "Which saved model downstream code should use, by GUI calibration tab:\n"
                        "planar | stereo | scale_factor. stereo makes Config.is_stereo_setup true.\n"
                        "The board comes from the calibration source's settings.yaml.\n"
                        "Required: a missing or blank value raises."
                    ),
                ),
                "source": Field(
                    "str", default=UNFILLED, in_template=False, nullable=True
                ),
            },
            doc=(
                "Pointer only. Everything else (image format, board geometry, dt, global\n"
                "coordinates) lives in the per-source settings sidecar at\n"
                "<source>/calibration/settings.yaml — seed one with\n"
                "`pivtools-cli init-settings` or via the GUI calibration tab."
            ),
            unknown_hint=CALIBRATION_UNKNOWN_HINT,
        ),
        "filters": Field("list", template=[], item=FILTER_ENTRY),
        "preprocessing": Block(
            {
                "gain_normalisation": Field(
                    "bool",
                    template=False,
                    doc=(
                        "gain_normalisation: per-frame laser-gain divide (two-pass regression against\n"
                        "the ensemble mean image over unmasked pixels) before all filters"
                    ),
                )
            }
        ),
        "masking": Block(
            {
                "enabled": Field("bool", template=False),
                "mask_file_pattern": Field(
                    "str", template="mask_Cam%d.mat", pattern=PRINTF_INT
                ),
                "mode": _name(MASK_MODES, "file"),
                "rectangular": Block(
                    {
                        side: Field("int", template=0, lo=0)
                        for side in MASK_RECTANGULAR_SIDES
                    }
                ),
                "predictor_fill": _name(
                    PREDICTOR_FILL_METHODS,
                    "harmonic",
                    doc=(
                        "Fill for masked vector windows before they seed the next pass's predictor:\n"
                        "harmonic | nearest | none ('none' = masked windows stay 0, old behaviour).\n"
                        "Saved outputs keep masked windows at 0 regardless."
                    ),
                ),
            },
            removed=MASK_THRESHOLD_REMOVED,
        ),
        "merging": Block(
            {
                "type_name": Field("str", template="instantaneous", choices=TYPE_NAMES),
                "base_path_idx": Field("int", template=0, lo=0),
                # null merges every camera in paths.camera_numbers.
                "cameras": Field(
                    "list",
                    default=None,
                    in_template=False,
                    nullable=True,
                    item=Field("int", lo=1),
                ),
                "source_endpoint": Field(
                    "str",
                    default="regular",
                    in_template=False,
                    choices=MERGING_SOURCE_ENDPOINTS,
                ),
            }
        ),
        "transforms": Block(
            {
                "base_path_idx": Field("int", template=0, lo=0),
                "type_name": Field("str", template="instantaneous", choices=TYPE_NAMES),
                # Absent in a config.yaml an older PIVTOOLs wrote; a camera list
                # saved without it, or under an older version, is refused where it
                # is read (Config.transforms_cameras).
                TRANSFORMS_RULES_VERSION_KEY: Field(
                    "int",
                    template=TRANSFORM_RULES_VERSION,
                    default=UNFILLED,
                    lo=1,
                    doc=(
                        "The rules the camera lists were saved under; PIVTOOLs writes it\n"
                        "with each list."
                    ),
                ),
                "cameras": Block(
                    keys=Field("int", lo=1),
                    values=Block(
                        {
                            "operations": Field(
                                "list", item=Field("str", check=_transform_operation)
                            )
                        }
                    ),
                ),
                "source_endpoint": Field(
                    "str", template="regular", choices=SOURCE_ENDPOINTS
                ),
            },
            doc=(
                "Flips and rotations turn or mirror the whole calibrated field about the\n"
                "coordinate origin: positions, velocities and Reynolds stresses together,\n"
                "so a rotation keeps the vorticity and a flip reverses its sign.\n"
                "flip_ud (x,y)->(x,-y); flip_lr (x,y)->(-x,y); rotate_90_cw (x,y)->(y,-x);\n"
                "rotate_90_ccw (x,y)->(-y,x); rotate_180 (x,y)->(-x,-y) = flip_ud + flip_lr.\n"
                "swap_ux_uy, invert_ux_uy, invert_ux, invert_uy act on velocities only;\n"
                "scale_velocity:<k> and scale_coords:<k> scale. A run an older PIVTOOLs\n"
                "left mid-transform (a pending list or backups) is refused until it is\n"
                "cleared; one it transformed whole records nothing to tell it by and is\n"
                "taken as it is. Camera lists saved by an older PIVTOOLs (no rules_version)\n"
                "are refused: clear them and set the transforms again."
            ),
        ),
        # Optional top-level lists the GUI keeps; no processing step reads them.
        "post_processing": Field(
            "list", default=UNFILLED, in_template=False, item=Field("any")
        ),
        "statistics_extraction": Field(
            "list",
            default=UNFILLED,
            in_template=False,
            nullable=True,
            item=Field("any"),
        ),
        "videos": Field("any", default=UNFILLED, in_template=False, nullable=True),
    }
)
"""The whole config.yaml, in template order."""

# The list entries the GUI adds one at a time, by the kind ``defaults_for`` takes.
ENTRY_KINDS = {
    "outlier": OUTLIER_ENTRY,
    "infill": infill_pass("nearest", final=False),
    "filter": FILTER_ENTRY,
}
