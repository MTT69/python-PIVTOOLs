"""
Shared utilities for plotting views.

Contains common functions used across plotting and interactive endpoints.
"""

import base64
import math
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from loguru import logger
from scipy.io import loadmat

from pivtools_core.config import get_config
from pivtools_core.coordinate_utils import extract_coordinates
from pivtools_core.paths import get_data_paths
from pivtools_core.run_manifest import require_finished_run
from pivtools_core.vector_loading import (
    PEAK_STACK_INDEX_VAR,
    PEAK_STACK_VAR,
    ResultFileError,
    find_non_empty_run,
    load_result_mat,
)
from pivtools_gui.request_fields import RequestFieldRefused

from ...utils import camera_number
from ..plot_maker import make_scalar_settings

# Unit mapping for different PIV variables
# Used to automatically select correct units when plotting
VARIABLE_UNITS = {
    # Velocities, in m/s
    "ux": "m/s",
    "uy": "m/s",
    "uz": "m/s",
    "mean_ux": "m/s",
    "mean_uy": "m/s",
    "mean_uz": "m/s",
    # Fluctuations, in m/s
    "u_prime": "m/s",
    "v_prime": "m/s",
    "w_prime": "m/s",
    # Mean stresses (m^2/s^2)
    "uu": "m^2/s^2",
    "vv": "m^2/s^2",
    "ww": "m^2/s^2",
    "uv": "m^2/s^2",
    "uw": "m^2/s^2",
    "vw": "m^2/s^2",
    # Instantaneous stresses (m^2/s^2)
    "uu_inst": "m^2/s^2",
    "vv_inst": "m^2/s^2",
    "ww_inst": "m^2/s^2",
    "uv_inst": "m^2/s^2",
    "uw_inst": "m^2/s^2",
    "vw_inst": "m^2/s^2",
    # Turbulent kinetic energy (m^2/s^2)
    "tke": "m^2/s^2",
    # Vorticity and divergence, in 1/s
    "vorticity": "1/s",
    "divergence": "1/s",
    # Gamma vortex criteria (dimensionless)
    "gamma1": "-",
    "gamma2": "-",
    # Peak height (dimensionless)
    "peak_mag": "-",
    # Peak detectability peak1/peak2 (dimensionless, PIVware SNR type 2)
    "peak_ratio": "-",
    "peakheight": "-",
    # Correlation-quality maps (correlation_quality statistic)
    "nan_pct": "%",
    "peak_ratio_median": "-",
    "peak_mag_mean": "-",
    # Ensemble diagnostics
    "nan_reason": "-",
    "b_mask": "-",
    "c_a": "-",
    "c_b": "-",
    "c_ab": "-",
    "window_size": "px",
    "sig_ab_x": "px",
    "sig_ab_y": "px",
    "sig_ab_xy": "px",
    "sig_a_x": "px",
    "sig_a_y": "px",
    "sig_a_xy": "px",
    "win_ctrs_x": "px",
    "win_ctrs_y": "px",
    "pred_x": "px",
    "pred_y": "px",
}

# Ensemble/statistics variable names carry these suffixes on top of the base
# stress/velocity names (e.g. UU_stress_uncorrected -> uu). Stripped repeatedly
# until the name is stable, so units are defined once per base variable.
_VAR_SUFFIXES = (
    "_uncorrected",
    "_window_correction",
    "_particle_correction",
    "_correction",
    "_stress",
    "_inst",
)


# Source prefixes the Results-tab variable dropdown puts on a name ("mean:uu"), as
# parsed by parseVarType in gui/src/hooks/useVectorViewer.ts. An unprefixed name is
# an instantaneous frame-file variable there too.
VAR_SOURCES = ("inst", "inst_stat", "mean", "ens", "corrq")


def split_var_source(var: str) -> Tuple[str, str]:
    """
    Split a dropdown variable name into (source, bare name).

    ``"mean:uu"`` gives ``("mean", "uu")``; ``"ux"`` gives ``("inst", "ux")``.

    Raises:
        ValueError: The prefix is not one of :data:`VAR_SOURCES`.
    """
    if ":" not in var:
        return "inst", var
    source, name = var.split(":", 1)
    if source not in VAR_SOURCES:
        raise ValueError(
            f"Unknown variable source '{source}' in '{var}'; "
            f"expected one of {', '.join(VAR_SOURCES)}"
        )
    return source, name


def normalize_var_name(var: str) -> str:
    """'ens:UU_stress_uncorrected' -> 'uu': strip source prefix, lowercase,
    strip ensemble suffixes until stable."""
    v = split_var_source(var)[1].strip().lower()
    changed = True
    while changed:
        changed = False
        for suf in _VAR_SUFFIXES:
            if v.endswith(suf) and len(v) > len(suf):
                v = v[: -len(suf)]
                changed = True
    return v


# Uncalibrated data is pixel displacement per frame pair, so units derive
# mechanically from the calibrated ones.
_UNCALIBRATED_UNITS = {"m/s": "px", "m^2/s^2": "px^2", "1/s": "1/frame"}


def units_for_var(var: str, uncalibrated: bool = False) -> str:
    """Canonical colorbar units for any plottable variable. All plot routes
    must use this rather than hardcoding units."""
    cal = VARIABLE_UNITS.get(normalize_var_name(var), "-")
    return _UNCALIBRATED_UNITS.get(cal, cal) if uncalibrated else cal


def length_units_for(uncalibrated: bool) -> str:
    """Axis (coordinate) units: px for uncalibrated data, mm for calibrated."""
    return "px" if uncalibrated else "mm"


# --- Wall-units (viscous scaling) view -------------------------------------
# View-only normalisation by friction velocity: u+ = u/u_tau, stresses/u_tau^2,
# y+ = (y_mm/1000)*u_tau/nu. Only velocity and stress variables scale; anything
# else (vorticity, peak heights, diagnostics) is left untouched.
_WALL_VELOCITY = {
    "ux",
    "uy",
    "uz",
    "mean_ux",
    "mean_uy",
    "mean_uz",
    "u_prime",
    "v_prime",
    "w_prime",
}
_WALL_STRESS = {"uu", "vv", "ww", "uv", "uw", "vw", "tke"}


def wall_scale_divisor(var: str, u_tau: float) -> Optional[float]:
    """Divisor to convert a variable to wall units, or None if the variable
    does not scale (left in physical units)."""
    base = normalize_var_name(var)
    if base in _WALL_VELOCITY:
        return u_tau
    if base in _WALL_STRESS:
        return u_tau**2
    return None


def apply_wall_units(var_arr, cy, var: str, plot_kwargs: Dict[str, Any]):
    """Apply view-only wall-unit scaling ahead of rendering.

    Returns (var_arr, cy, extra) where extra holds make_scalar_settings
    overrides: variable, variable_units, ylabel, y_units, lower_limit,
    upper_limit. No-op (empty extra) unless plot_kwargs['wall_units'].
    Colour limits arrive in raw units from the client and are divided here so
    the frontend never needs to know the scaling.
    """
    if not plot_kwargs.get("wall_units"):
        return var_arr, cy, {}
    u_tau = plot_kwargs["u_tau"]
    nu = plot_kwargs["nu"]
    extra: Dict[str, Any] = {}
    div = wall_scale_divisor(var, u_tau)
    if div:
        var_arr = np.asarray(var_arr, dtype=float) / div
        extra["variable"] = f"{var}+"
        extra["variable_units"] = ""
        if plot_kwargs.get("lower_limit") is not None:
            extra["lower_limit"] = plot_kwargs["lower_limit"] / div
        if plot_kwargs.get("upper_limit") is not None:
            extra["upper_limit"] = plot_kwargs["upper_limit"] / div
    if cy is not None:
        cy = np.asarray(cy, dtype=float) / 1000.0 * u_tau / nu  # mm -> m -> y+
        extra["ylabel"] = "y+"
        extra["y_units"] = ""
        # x stays mm while y is y+: equal aspect would collapse the plot
        extra["aspect"] = "auto"
    return var_arr, cy, extra


def load_piv_result(mat_path: Path) -> Any:
    """
    Load a .mat file and return its piv_result.

    Args:
        mat_path: Path to the .mat file

    Returns:
        piv_result array/struct from the mat file

    Raises:
        FileNotFoundError: If file does not exist
        ValueError: If piv_result not found in mat file
    """
    if not mat_path.exists():
        raise FileNotFoundError(f"PIV result file not found: {mat_path}")
    try:
        mat = loadmat(str(mat_path), struct_as_record=False, squeeze_me=True)
    except Exception as e:
        # Truncated/corrupted .mat files (e.g. still being written) raise
        # various errors from scipy.io.  Surface them as FileNotFoundError
        # so callers that already handle 404 will skip gracefully.
        logger.warning(f"Failed to read {mat_path} (possibly truncated): {e}")
        raise FileNotFoundError(f"PIV result file unreadable: {mat_path}") from e
    if "piv_result" not in mat:
        raise ValueError(f"Variable 'piv_result' not found in mat: {mat_path}")
    return mat["piv_result"]


# dtype kinds a stored b_mask may have: bool, or 0/1 as int, uint or float
# (merging writes uint8, the PIV writer bool). NumPy casts strings and objects to
# bool without complaint, so the kind is checked rather than relying on astype.
B_MASK_DTYPE_KINDS = "biuf"


def b_mask_for(pr: Any, var_arr: np.ndarray, mat_path: Path) -> np.ndarray:
    """
    The boolean ``b_mask`` of one result pass element, checked against its data.

    Every writer of a plotted result emits a ``b_mask`` field on every pass element
    (PIV ``save_results`` instantaneous and ensemble, calibration apply and stereo
    reconstruction in ``calibration/runio.py``, ``vector_merger``, mean and
    per-frame statistics). The field can still be empty on a populated pass: the
    calibration apply writer (``runio._vectors_struct``) writes an empty array when
    the source frame's pass had a zero-size ``b_mask``, and the ensemble writer
    (``save_results._create_ensemble_struct_all_passes``) leaves its empty
    placeholder when the pass result has no mask, which happens when a resumed run
    reloads an earlier pass whose stored ``b_mask`` was empty. Fresh PIV always
    computes a mask. A ``b_mask`` that is missing, not numeric/boolean, empty or not
    the shape of the plotted field is a stale or broken file, to be regenerated.

    Args:
        pr: A ``piv_result`` or ``ensemble_result`` element (``loadmat`` with
            ``struct_as_record=False``)
        var_arr: The field being plotted from the same element
        mat_path: The file the element came from, for the error message

    Returns:
        ``b_mask`` as a bool array of ``var_arr``'s shape

    Raises:
        ValueError: ``b_mask`` is missing, of a non-mask dtype, empty or of another
            shape. The message names the file.
    """
    if not hasattr(pr, "b_mask"):
        raise ValueError(f"{mat_path}: result element has no b_mask field")
    stored = np.asarray(pr.b_mask)
    if stored.dtype.kind not in B_MASK_DTYPE_KINDS:
        raise ValueError(
            f"{mat_path}: b_mask has dtype {stored.dtype}, not a boolean mask"
        )
    if stored.shape != var_arr.shape:
        held = "an empty b_mask" if stored.size == 0 else f"b_mask shape {stored.shape}"
        raise ValueError(
            f"{mat_path}: the file holds {held}, which does not match the field's "
            f"shape {var_arr.shape}; regenerate this result (re-run the step that "
            "wrote it)"
        )
    return stored.astype(bool)


def extract_var_and_mask(
    pr: Any, var: str, mat_path: Path
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract variable and mask arrays from a piv_result element.

    Args:
        pr: piv_result struct with attributes
        var: Variable name to extract
        mat_path: The file ``pr`` came from, for error messages

    Returns:
        Tuple of (variable_array, mask_array)

    Raises:
        ValueError: If the variable is not found, or ``b_mask`` is unusable
            (see :func:`b_mask_for`)
    """
    if not hasattr(pr, var):
        raise ValueError(f"{mat_path}: '{var}' not found in piv_result element")
    var_arr = np.asarray(getattr(pr, var))
    return var_arr, b_mask_for(pr, var_arr, mat_path)


def create_and_return_plot(
    var_arr: np.ndarray,
    mask_arr: np.ndarray,
    settings,
    raw: bool = False,
) -> Tuple[str, int, int, Dict]:
    """
    Create a plot and return base64 encoded PNG with metadata.

    Args:
        var_arr: Variable array to plot (H, W)
        mask_arr: Boolean mask array (H, W)
        settings: Plot settings object from make_scalar_settings
        raw: If True, create marginless image (pixel grid == data grid)

    Returns:
        Tuple of (base64_image, width, height, metadata_dict)
    """
    from ..plot_maker import plot_scalar_field

    H, W = int(var_arr.shape[0]), int(var_arr.shape[1])

    if raw:
        dpi = 100
        fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)
        ax = fig.add_axes([0, 0, 1, 1])
        arr = np.asarray(var_arr).squeeze()

        vmin = (
            getattr(settings, "lower_limit", None)
            if hasattr(settings, "lower_limit")
            else None
        )
        vmax = (
            getattr(settings, "upper_limit", None)
            if hasattr(settings, "upper_limit")
            else None
        )

        # Handle NaN/Inf in automatic limit calculation
        if vmin is None or vmax is None:
            valid_data = arr[~(np.isnan(arr) | np.isinf(arr))]
            if len(valid_data) > 0:
                if vmin is None:
                    vmin = float(np.min(valid_data))
                if vmax is None:
                    vmax = float(np.max(valid_data))
            else:
                if vmin is None:
                    vmin = 0.0
                if vmax is None:
                    vmax = 1.0

        cmap_name = getattr(settings, "cmap", None) or "bwr"
        cmap = plt.cm.get_cmap(cmap_name)
        cmap.set_bad(color="gray")
        masked = np.ma.masked_invalid(arr)
        ax.imshow(
            masked, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", origin="upper"
        )
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis("off")

        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=dpi)
        buf.seek(0)
        b64_img = base64.b64encode(buf.read()).decode("utf-8")
        plt.close(fig)

        # For raw mode, axes_bbox covers the entire image
        # Include data limits for cursor position mapping (raw mode uses pixel indices)
        # Normalize ylim to [0, H] for consistent cursor mapping
        axes_bbox = {
            "left": 0,
            "top": 0,
            "width": W,
            "height": H,
            "png_width": W,
            "png_height": H,
            "xlim": [0, W],
            "ylim": [0, H],
        }
        return (
            b64_img,
            W,
            H,
            {"axes_bbox": axes_bbox, "raw": True, "grid_dims": {"nx": W, "ny": H}},
        )

    # Full plot with decorations
    # plot_scalar_field applies settings.xlim/ylim itself, in the data's order.
    fig, ax, cf = plot_scalar_field(var_arr, mask_arr, settings)

    # Capture visible axis limits for cursor position mapping
    # Use matplotlib's actual axis limits which reflect user-set xlim/ylim or auto-scaling
    actual_xlim = ax.get_xlim()
    actual_ylim = ax.get_ylim()

    # Compute axes bounding box in PNG pixel coordinates
    # Draw canvas first to finalize layout before getting accurate pixel bounds
    fig.canvas.draw()

    dpi = fig.dpi
    fig_width, fig_height = fig.get_size_inches()
    png_width = int(fig_width * dpi)
    png_height = int(fig_height * dpi)

    # Use get_window_extent for accurate pixel coordinates after layout
    renderer = fig.canvas.get_renderer()
    ax_bbox_display = ax.get_window_extent(renderer=renderer)

    # Convert from display coords (origin bottom-left) to PNG coords (origin top-left)
    axes_left = int(round(ax_bbox_display.x0))
    axes_top = int(round(png_height - ax_bbox_display.y1))
    axes_width = int(round(ax_bbox_display.width))
    axes_height = int(round(ax_bbox_display.height))

    def clamp(v, lo, hi):
        return max(lo, min(v, hi))

    axes_left = clamp(axes_left, 0, png_width)
    axes_top = clamp(axes_top, 0, png_height)
    axes_width = clamp(axes_width, 0, png_width - axes_left)
    axes_height = clamp(axes_height, 0, png_height - axes_top)

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    buf.seek(0)
    b64_img = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)

    # Normalize limits for consistent cursor mapping (always min, max order)
    xlim_normalized = (min(actual_xlim), max(actual_xlim))
    ylim_normalized = (min(actual_ylim), max(actual_ylim))

    axes_bbox = {
        "left": axes_left,
        "top": axes_top,
        "width": axes_width,
        "height": axes_height,
        "png_width": png_width,
        "png_height": png_height,
        "xlim": [float(xlim_normalized[0]), float(xlim_normalized[1])],
        "ylim": [float(ylim_normalized[0]), float(ylim_normalized[1])],
    }
    return b64_img, W, H, {"axes_bbox": axes_bbox}


def base_path_at(cfg: Any, base_idx: int) -> str:
    """The config's base path at 0-based ``base_idx``: the folder a request names by
    position when it sends no ``base_path``.

    Raises:
        RequestFieldRefused: ``base_idx`` names no base path of the config (a negative
            index included, never read from the end of the list); the message gives
            the index and how many base paths the config lists.
    """
    count = len(cfg.base_paths)
    if not 0 <= base_idx < count:
        raise RequestFieldRefused(
            f"base_path_idx {base_idx} is out of range: the config lists {count} "
            "base path(s)"
        )
    return cfg.base_paths[base_idx]


# Spellings of a query flag. Anything else is refused, never read as false.
FLAG_TRUE = ("1", "true", "True", "TRUE")
FLAG_FALSE = ("0", "false", "False", "FALSE")

# Kinematic viscosity (m^2/s) of the wall-units view when the request sends u_tau but
# no nu: air at about 15 C, the wind-tunnel case the view was written for.
DEFAULT_KINEMATIC_VISCOSITY = 1.5e-5


def query_whole_number(
    req, name: str, default: Optional[int], minimum: Optional[int] = None
) -> Optional[int]:
    """Query field ``name`` as a whole number, or ``default`` when the request has none.

    Werkzeug's ``args.get(name, type=int)`` returns the default when the value does
    not convert, so a garbled frame would be read as frame 1; this refuses it instead.

    Raises:
        RequestFieldRefused: The value is not a whole number, or is below ``minimum``;
            the message names the field and quotes the value.
    """
    raw = req.args.get(name)
    if raw is None:
        return default
    floor = "" if minimum is None else f" from {minimum}"
    refused = RequestFieldRefused(
        f"'{name}' must be a whole number{floor} (got {raw!r})"
    )
    try:
        value = int(raw)
    except ValueError:
        raise refused from None
    if minimum is not None and value < minimum:
        raise refused
    return value


def query_finite_number(
    req, name: str, default: Optional[float], positive: bool = False
) -> Optional[float]:
    """Query field ``name`` as a finite number (above 0 when ``positive``), or
    ``default`` when the request has none.

    Raises:
        RequestFieldRefused: The value is not a finite number, or not above 0 when it
            must be; the message names the field and quotes the value.
    """
    raw = req.args.get(name)
    if raw is None:
        return default
    kind = "a finite number above 0" if positive else "a finite number"
    refused = RequestFieldRefused(f"'{name}' must be {kind} (got {raw!r})")
    try:
        value = float(raw)
    except ValueError:
        raise refused from None
    if not math.isfinite(value) or (positive and value <= 0):
        raise refused
    return value


def query_flag(req, name: str) -> bool:
    """Query flag ``name``: one of :data:`FLAG_TRUE` or :data:`FLAG_FALSE`, false when
    the request has none.

    Raises:
        RequestFieldRefused: Any other spelling; the message names the field and
            quotes the value.
    """
    raw = req.args.get(name)
    if raw is None or raw in FLAG_FALSE:
        return False
    if raw in FLAG_TRUE:
        return True
    raise RequestFieldRefused(f"'{name}' must be 1 or 0, true or false (got {raw!r})")


def query_camera(req) -> int:
    """Query field ``camera`` as a camera number (``2`` or ``Cam2``), 1 when absent.

    Raises:
        RequestFieldRefused: It names no camera; the message quotes the value.
    """
    raw = req.args.get("camera", default="1")
    try:
        return camera_number(raw)
    except ValueError:
        raise RequestFieldRefused(
            f"'camera' must be a camera number (got {raw!r})"
        ) from None


def query_camera_pair(req, name: str) -> Tuple[int, int]:
    """Required query field ``name`` as a camera pair sent as ``"cam1,cam2"``.

    Raises:
        RequestFieldRefused: It is absent, or not two whole numbers; the message names
            the field and quotes the value.
    """
    raw = req.args.get(name)
    try:
        first, second = (int(p) for p in (raw or "").split(","))
    except ValueError:
        raise RequestFieldRefused(
            f"'{name}' must be two camera numbers 'cam1,cam2' (got {raw!r})"
        ) from None
    return first, second


def query_choice(req, name: str, choices: Tuple[str, ...]) -> str:
    """Query field ``name`` as one of ``choices``; the first when the request has none.

    Raises:
        RequestFieldRefused: Any other value; the message names the field, quotes the
            value and lists the choices.
    """
    raw = req.args.get(name)
    if raw is None:
        return choices[0]
    if raw not in choices:
        raise RequestFieldRefused(f"'{name}' must be one of {choices} (got {raw!r})")
    return raw


def parse_plot_params(req) -> Dict:
    """
    Parse plot parameters from request.

    Every numeric field and flag is parsed explicitly: a value that does not parse is
    refused by name, never read as the field's default. An absent field takes its
    default (camera 1, frame 1, pass 1, flags false, no colour or axis limits,
    :data:`DEFAULT_KINEMATIC_VISCOSITY`).

    Args:
        req: Flask request object

    Returns:
        Dict with normalized parameter fields

    Raises:
        RequestFieldRefused: A field does not parse or is out of its range (frame and
            run from 1, limits finite, u_tau and nu above 0, base_path_idx naming a
            base path, camera_pair two camera numbers on stereo data).
        ValueError: The frame is outside the config's frame pairs (calibrated
            per-camera data).
    """
    base_path = req.args.get("base_path", default=None, type=str)
    base_idx = query_whole_number(req, "base_path_idx", 0)
    cfg = get_config()

    if not base_path:
        base_path = base_path_at(cfg, base_idx)

    camera = query_camera(req)
    use_merged = query_flag(req, "merged")
    use_uncalibrated = query_flag(req, "is_uncalibrated")
    use_stereo = query_flag(req, "is_stereo")
    # Stereo data names its camera pair; without one get_data_paths refuses the request.
    stereo_camera_pair = None
    if use_stereo and req.args.get("camera_pair") is not None:
        stereo_camera_pair = query_camera_pair(req, "camera_pair")
    type_name = req.args.get("type_name", default="instantaneous", type=str)
    frame = query_whole_number(req, "frame", 1, minimum=1)
    run = query_whole_number(req, "run", 1, minimum=1)
    endpoint = req.args.get("endpoint", default="", type=str)
    var = req.args.get("var", default="ux", type=str)
    lower_limit = query_finite_number(req, "lower_limit", None)
    upper_limit = query_finite_number(req, "upper_limit", None)
    cmap = req.args.get("cmap", default=None, type=str)

    if cmap and (cmap.strip() == "" or cmap.lower() == "default"):
        cmap = None

    raw_mode = query_flag(req, "raw")

    # Parse axis limits (optional)
    xlim_min = query_finite_number(req, "xlim_min", None)
    xlim_max = query_finite_number(req, "xlim_max", None)
    ylim_min = query_finite_number(req, "ylim_min", None)
    ylim_max = query_finite_number(req, "ylim_max", None)

    xlim = (
        (xlim_min, xlim_max) if xlim_min is not None and xlim_max is not None else None
    )
    ylim = (
        (ylim_min, ylim_max) if ylim_min is not None and ylim_max is not None else None
    )

    # Parse custom title
    custom_title = req.args.get("title", default=None, type=str)
    if custom_title and custom_title.strip() == "":
        custom_title = None

    # Wall-units (viscous scaling) view: active when u_tau is supplied and the data
    # is calibrated (uncalibrated px data cannot scale).
    u_tau = query_finite_number(req, "u_tau", None, positive=True)
    nu = query_finite_number(req, "nu", DEFAULT_KINEMATIC_VISCOSITY, positive=True)
    wall_units = u_tau is not None and not use_uncalibrated

    # Validate frame number for calibrated data
    if not use_uncalibrated and not use_merged and not use_stereo:
        if frame > cfg.num_frame_pairs:
            raise ValueError(
                f"Frame {frame} out of range. Valid: 1-{cfg.num_frame_pairs}"
            )

    return {
        "base_path": base_path,
        "camera": camera,
        "frame": frame,
        "run": run,
        "endpoint": endpoint,
        "var": var,
        "use_merged": use_merged,
        "use_uncalibrated": use_uncalibrated,
        "use_stereo": use_stereo,
        "stereo_camera_pair": stereo_camera_pair,
        "lower_limit": lower_limit,
        "upper_limit": upper_limit,
        "cmap": cmap,
        "type_name": type_name,
        "raw": raw_mode,
        "xlim": xlim,
        "ylim": ylim,
        "custom_title": custom_title,
        "u_tau": u_tau,
        "nu": nu,
        "wall_units": wall_units,
    }


def validate_and_get_paths(
    params: Dict, live_run_preview: bool = False
) -> Dict[str, Path]:
    """
    Validate parameters and resolve data paths.

    The viewer's one path resolution, so it is also where the viewer refuses a
    PIV output folder whose run is running or failed (``require_finished_run``).

    Args:
        params: Dict from parse_plot_params
        live_run_preview: True only for the Run PIV tab's preview of the run in
            progress, which reads the folder while its run is running. A failed
            run is refused even then.

    Returns:
        Dict of resolved paths

    Raises:
        ValueError: The parameters name no folder (``get_data_paths``' refusal, e.g.
            stereo data without a camera pair).
        UnfinishedRunError: The folder's run manifest says running or failed
            (a ValueError).
        ConfigRefused: config.yaml is refused when it is read here; raised as it
            is, for the app to answer.
    """
    paths = get_data_paths(
        base_dir=params["base_path"],
        num_frame_pairs=get_config().num_frame_pairs,
        cam=params["camera"],
        type_name=params["type_name"],
        endpoint=params["endpoint"],
        use_merged=params["use_merged"],
        use_uncalibrated=params["use_uncalibrated"],
        use_stereo=params.get("use_stereo", False),
        stereo_camera_pair=params.get("stereo_camera_pair"),
    )
    require_finished_run(paths["data_dir"], allow_running=live_run_preview)
    return paths


def peak_mag_as_drawn(pr: Any) -> np.ndarray:
    """The ``peak_mag`` field the viewer draws: each vector's chosen peak.

    A multi-peak ``peak_mag`` is stored ``(n_peaks, H, W)`` with ``peak_choice``
    ``(H, W)``, which is 1-based and 0 for an invalid vector, as
    ``cpu_instantaneous`` writes it (``peak_choice = np.ones(...)``, then
    ``idx = peak_choice - 1`` and ``peak_choice[nan_mask] = 0``). Each vector takes
    plane ``peak_choice - 1``; an invalid vector is NaN. A 2-D ``peak_mag`` is
    returned as stored. Shared by the image route (:func:`load_and_plot_data`) and
    Auto-Calculate (``check_limits``), so the colour range is taken over exactly
    the values on screen.

    Raises:
        ValueError: The element has no ``peak_mag`` or no ``peak_choice``.
    """
    try:
        peak_mag = np.asarray(getattr(pr, PEAK_STACK_VAR))
        peak_choice = np.asarray(getattr(pr, PEAK_STACK_INDEX_VAR))
    except AttributeError as err:
        raise ValueError(
            f"{PEAK_STACK_VAR} or {PEAK_STACK_INDEX_VAR} not found in piv_result "
            "element"
        ) from err

    if peak_mag.ndim != 3:
        return peak_mag
    invalid = peak_choice == 0
    plane = np.where(invalid, 0, peak_choice - 1).astype(np.intp)
    h, w = peak_choice.shape
    drawn = peak_mag[plane, np.arange(h)[:, None], np.arange(w)[None, :]]
    drawn = drawn.astype(np.result_type(drawn.dtype, np.float32))
    drawn[invalid] = np.nan
    return drawn


def run_coordinates(
    coords_path: Path, run: int, shape: Tuple[int, ...]
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """The (x, y) grids of pass ``run`` (1-based) in ``coords_path``, a
    ``coordinates.mat``, for a field of ``shape``.

    The one reader of a run's coordinates for the image and its cursor, so both place
    the field on the same grid.

    Returns:
        None when the file is absent: a run written without one, drawn and read on
        array indices.

    Raises:
        ResultFileError: The file exists but cannot be used: it cannot be read, holds
            no ``coordinates`` struct, its struct lacks ``x`` or ``y``, it holds no pass
            ``run``, or the pass's grids are not of ``shape``. The message names the
            file. Never answered with other coordinates in its place.
    """
    if not coords_path.exists():
        return None
    coords = load_result_mat(coords_path, "coordinates")
    first = coords.flat[0] if isinstance(coords, np.ndarray) and coords.size else coords
    for axis in ("x", "y"):
        if axis not in getattr(first, "_fieldnames", ()):
            raise ResultFileError(
                f"{coords_path}: the 'coordinates' struct has no '{axis}' field"
            )
    try:
        cx, cy = extract_coordinates(coords, run)
    except ValueError as err:  # the run is not in the file: its message says so
        raise ResultFileError(f"{coords_path}: {err}") from err
    if cx.shape != tuple(shape) or cy.shape != tuple(shape):
        raise ResultFileError(
            f"{coords_path}: pass {run} has x {cx.shape} and y {cy.shape} grids, but "
            f"the field is {tuple(shape)}"
        )
    return cx, cy


def load_and_plot_data(
    mat_path: Path,
    coords_path: Optional[Path],
    var: str,
    run: int,
    save_basepath: Path,
    **plot_kwargs,
) -> Tuple[str, int, int, Dict, int]:
    """
    Load data from mat_path, find non-empty run, extract var/mask, and create plot.

    Args:
        mat_path: Path to piv_result .mat file
        coords_path: Optional path to coordinates.mat
        var: Variable name to plot
        run: 1-based run number to start search from
        save_basepath: Base path for save operations
        **plot_kwargs: Additional plot settings (lower_limit, upper_limit, cmap, etc.)

    Returns:
        Tuple of (base64_image, width, height, extra_metadata, effective_run)
    """
    piv_result = load_piv_result(mat_path)
    pr, effective_run = find_non_empty_run(piv_result, var, run)
    if pr is None:
        raise ValueError(f"No non-empty run found for variable {var}")

    if var == PEAK_STACK_VAR:
        var_arr = peak_mag_as_drawn(pr)
        mask_arr = np.zeros_like(var_arr, dtype=bool)
    else:
        var_arr, mask_arr = extract_var_and_mask(pr, var, mat_path)

    cx = cy = None
    if coords_path is not None:
        coords = run_coordinates(coords_path, effective_run, var_arr.shape)
        if coords is not None:
            cx, cy = coords

    var_arr, cy, wall_extra = apply_wall_units(var_arr, cy, var, plot_kwargs)

    is_uncalibrated = plot_kwargs.get("is_uncalibrated", False)

    # Plot the data exactly as stored — no coordinate reflection, no sign negation.
    # The renderer orients the y-axis to the array's row order (row 0 at top), so the
    # stored coordinates alone decide whether 0 is at the top (y-down) or bottom (y-up).
    settings = make_scalar_settings(
        get_config(),
        variable=wall_extra.get("variable", var),
        run_label=effective_run,
        save_basepath=save_basepath,
        variable_units=wall_extra.get(
            "variable_units",
            plot_kwargs.get("variable_units", units_for_var(var, is_uncalibrated)),
        ),
        length_units=plot_kwargs.get("length_units", length_units_for(is_uncalibrated)),
        ylabel=wall_extra.get("ylabel"),
        y_units=wall_extra.get("y_units"),
        aspect=wall_extra.get("aspect", "equal"),
        coords_x=cx,
        coords_y=cy,
        lower_limit=wall_extra.get("lower_limit", plot_kwargs.get("lower_limit")),
        upper_limit=wall_extra.get("upper_limit", plot_kwargs.get("upper_limit")),
        cmap=plot_kwargs.get("cmap"),
        xlim=plot_kwargs.get("xlim"),
        ylim=plot_kwargs.get("ylim"),
        custom_title=plot_kwargs.get("custom_title"),
    )

    b64_img, W, H, extra = create_and_return_plot(
        var_arr, mask_arr, settings, raw=plot_kwargs.get("raw", False)
    )
    if plot_kwargs.get("wall_units"):
        extra = dict(extra or {})
        extra.update(
            {
                "wall_units": True,
                "u_tau": plot_kwargs["u_tau"],
                "nu": plot_kwargs["nu"],
            }
        )
    return b64_img, W, H, extra, effective_run


def build_response_meta(
    effective_run: int,
    var: str,
    width: int,
    height: int,
    extra: Optional[Dict] = None,
) -> Dict:
    """
    Build standardized metadata for plot responses.

    Args:
        effective_run: The run number used
        var: Variable name
        width: Image width
        height: Image height
        extra: Additional metadata to include

    Returns:
        Dict of metadata
    """
    meta = {"run": effective_run, "var": var, "width": width, "height": height}
    if extra:
        meta.update(extra)
    return meta
