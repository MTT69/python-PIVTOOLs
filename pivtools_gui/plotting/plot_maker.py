from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.ticker import FixedFormatter, FixedLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable

from pivtools_core.config import Config

mpl.use("Agg")
mpl.rcParams["xtick.direction"] = "in"
mpl.rcParams["ytick.direction"] = "in"
mpl.rcParams["xtick.major.size"] = 5
mpl.rcParams["ytick.major.size"] = 5
mpl.rcParams["xtick.minor.size"] = 3
mpl.rcParams["ytick.minor.size"] = 3
mpl.rcParams["xtick.minor.visible"] = True
mpl.rcParams["ytick.minor.visible"] = True
mpl.rcParams["xtick.major.pad"] = 6
mpl.rcParams["ytick.major.pad"] = 6

# The axis labels of a field drawn on array indices (no coordinates): x is the column
# number, and y counts rows up from the last, so row 0 is drawn on top (field_grid).
# Neither has a length unit.
INDEX_X_LABEL = "column"
INDEX_Y_LABEL = "row from the bottom"
# The Settings fields that name a coordinate axis's label or units.
AXIS_LABEL_FIELDS = ("xlabel", "x_units", "ylabel", "y_units")


# Settings object to drive plot_scalar_field conveniently from Config
@dataclass
class Settings:
    variableName: str
    variableUnits: str = ""
    length_units: str = "mm"
    title: str = ""
    levels: int | list = 500
    cmap: str | None = None
    lower_limit: float | None = None
    upper_limit: float | None = None
    _xlabel: str = "x"
    _ylabel: str = "y"
    _fontsize: int = 12
    _title_fontsize: int = 14
    save_name: str | None = None
    save_extension: str = ".png"
    save_pickle: bool = False
    # New: optional coordinates and symmetric scaling control
    coords_x: np.ndarray | None = None
    coords_y: np.ndarray | None = None
    symmetric_around_zero: bool = True
    # New: axis limits and custom title
    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None
    custom_title: str | None = None
    # Per-axis label/unit overrides (wall-units view). None -> fall back to
    # _xlabel/_ylabel and length_units; empty-string units -> no parentheses. A field
    # without coordinates is drawn on indices and takes none (axis_labels).
    xlabel: str | None = None
    ylabel: str | None = None
    x_units: str | None = None
    y_units: str | None = None
    # 'equal' keeps physical geometry; wall-units plots mix units across the
    # two axes so they render with 'auto' instead.
    aspect: str = "equal"


def make_scalar_settings(
    config: Config,
    *,
    variable: str,
    run_label: int,
    save_basepath: Path,
    title: str | None = None,
    variable_units: str = "",
    length_units: str = "mm",
    cmap: str | None = None,
    levels: int | list = 100,
    lower_limit: float | None = None,
    upper_limit: float | None = None,
    coords_x: np.ndarray | None = None,
    coords_y: np.ndarray | None = None,
    symmetric_around_zero: bool = True,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    custom_title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    x_units: str | None = None,
    y_units: str | None = None,
    aspect: str = "equal",
) -> Settings:
    return Settings(
        variableName=variable,
        variableUnits=variable_units,
        length_units=length_units,
        title=title or f"{variable} pass {run_label}",
        levels=levels,
        cmap=cmap,
        lower_limit=lower_limit,
        upper_limit=upper_limit,
        _xlabel="x",
        _ylabel="y",
        _fontsize=config.plot_fontsize,
        _title_fontsize=config.plot_title_fontsize,
        save_name=str(save_basepath),
        save_extension=config.plot_save_extension,
        save_pickle=config.plot_save_pickle,
        coords_x=coords_x,
        coords_y=coords_y,
        symmetric_around_zero=symmetric_around_zero,
        xlim=xlim,
        ylim=ylim,
        custom_title=custom_title,
        xlabel=xlabel,
        ylabel=ylabel,
        x_units=x_units,
        y_units=y_units,
        aspect=aspect,
    )


def _median_step(values: np.ndarray, axis: int, what: str) -> float:
    """The median step of ``values`` along ``axis`` over neighbouring finite nodes.

    Returns 0.0 for an axis with a single node (it has no direction to read).

    Raises:
        ValueError: the axis has two or more nodes but no two neighbours are both
            finite, so the plot cannot tell which way it runs.
    """
    if values.shape[axis] < 2:
        return 0.0
    steps = np.diff(values, axis=axis)
    steps = steps[np.isfinite(steps)]
    if steps.size == 0:
        raise ValueError(
            f"the plotted grid has no two neighbouring finite nodes {what}, "
            "so the plot cannot tell which way that axis runs"
        )
    return float(np.median(steps))


def field_axis_order(X: np.ndarray, Y: np.ndarray) -> tuple[bool, bool]:
    """Which way each plotted axis runs, read from a grid laid out like the array.

    The plot puts column 0 at the left and row 0 at the top. ``x`` falls left to right
    when x falls along the columns, and ``y`` rises from the top when y rises down the
    rows. The median step over neighbouring finite nodes decides, so a turned or
    distorted calibrated grid, or a few non-finite nodes (rays that miss the sheet, even
    at a corner), do not.

    Args:
        X: 2-D x coordinates, row 0 drawn at the top and column 0 at the left.
        Y: 2-D y coordinates, the same shape.

    Returns:
        ``(x_falls, y_rises_down)``: x decreases along the columns; y increases down
        the rows.

    Raises:
        ValueError: an axis with two or more nodes has no two neighbouring finite nodes.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    x_falls = _median_step(X, 1, "along a row") < 0.0
    y_rises_down = _median_step(Y, 0, "down a column") > 0.0
    return x_falls, y_rises_down


def _finite_extent(values: np.ndarray, name: str) -> tuple[float, float]:
    """``(min, max)`` over the finite entries of ``values``.

    Raises:
        ValueError: no entry is finite, so the field has no extent to draw.
    """
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise ValueError(f"the plotted grid has no finite {name} coordinate to draw")
    return float(finite.min()), float(finite.max())


def field_axis_limits(
    X: np.ndarray, Y: np.ndarray
) -> tuple[tuple[float, float], tuple[float, float]]:
    """The drawn ``(xlim, ylim)`` of a field laid out like the array.

    The extent covers every finite node, so a turned or distorted grid is not clipped to
    its corners. The order puts column 0 at the left and row 0 at the top
    (:func:`field_axis_order`), so the plot keeps the frame's handedness.

    Returns:
        ``((left, right), (bottom, top))``, as ``set_xlim``/``set_ylim`` take them.
    """
    x_falls, y_rises_down = field_axis_order(X, Y)
    return (
        _in_data_order(_finite_extent(X, "x"), x_falls),
        _in_data_order(_finite_extent(Y, "y"), y_rises_down),
    )


def _in_data_order(lim, descending: bool) -> tuple[float, float]:
    """A window ``lim`` (either order) as ``(start, end)``, high first if ``descending``.

    The window chooses what is shown, never which way an axis runs: the data's own order
    decides that, so a window cannot mirror the field. For x the start is the left edge;
    for y it is the bottom edge, so y is descending when it rises down the rows.
    """
    lo, hi = sorted(float(v) for v in lim)
    return (hi, lo) if descending else (lo, hi)


def field_grid(
    coords_x: np.ndarray | None, coords_y: np.ndarray | None, shape: tuple
) -> tuple[np.ndarray, np.ndarray]:
    """The 2-D ``(X, Y)`` grids a field of ``shape`` is drawn on.

    From its coordinates: 2-D grids of the field's shape, or 1-D axes of its column and
    row counts. With neither, the array indices: x is the column number and y counts
    rows up from the last, so row 0 is drawn on top. The plot and its cursor both take
    the grid from here, so the cursor reports the coordinates the axes show.

    Raises:
        ValueError: Only one of the two is given, or they fit neither layout; the
            message gives their shapes and the field's. Never drawn on array indices
            in their place: the plot would place the field on a grid it does not have.
    """
    if coords_x is None and coords_y is None:
        ny, nx = shape
        return tuple(np.meshgrid(np.arange(nx), np.arange(ny - 1, -1, -1)))
    if coords_x is None or coords_y is None:
        given, missing = ("x", "y") if coords_y is None else ("y", "x")
        raise ValueError(
            f"the field {tuple(shape)} was given {given} coordinates but no {missing} "
            "coordinates"
        )
    cx, cy = np.asarray(coords_x), np.asarray(coords_y)
    if cx.ndim == 2 and cx.shape == tuple(shape) and cy.shape == tuple(shape):
        return cx, cy
    ny, nx = shape
    if cx.ndim == 1 and cy.ndim == 1 and cx.size == nx and cy.size == ny:
        return tuple(np.meshgrid(cx, cy))
    raise ValueError(
        f"x coordinates {cx.shape} and y coordinates {cy.shape} do not fit the field "
        f"{tuple(shape)}: 2-D grids of its shape or 1-D axes of {nx} columns and "
        f"{ny} rows"
    )


def drawn_values(
    variable: np.ndarray, mask: np.ndarray | None, name: str
) -> np.ndarray:
    """The values of a field that are drawn: those not masked and finite.

    ``contourf`` leaves NaN and infinite values undrawn, as it does masked ones, so the
    colour range is taken over these and nothing else.

    Raises:
        ValueError: No value is drawn; the message names the field and says whether
            every value is NaN or every value is masked or not finite. Never drawn as
            an empty field under an invented colour range.
    """
    values = np.ma.array(variable, mask=mask).compressed()
    values = values[np.isfinite(values)]
    if values.size == 0:
        if np.all(np.isnan(variable)):
            reason = "is NaN"
        else:
            reason = "is masked or not finite (NaN or infinite)"
        raise ValueError(
            f"every value of {name} {reason}, so the field has nothing to draw"
        )
    return values


def colour_limits(
    drawn: np.ndarray, lower: float | None, upper: float | None, name: str
) -> tuple[float, float]:
    """The ``(vmin, vmax)`` colour range of a field: each limit as given, the one not
    given from the values drawn (:func:`drawn_values`).

    Raises:
        ValueError: The lower end is above the upper end; the message names the field,
            gives both ends and says which was given and which came from the data.
            Never swapped or replaced: the colour bar would not say what was asked.
    """
    vmin, vmin_from = (
        (float(drawn.min()), "the smallest value drawn")
        if lower is None
        else (float(lower), "given")
    )
    vmax, vmax_from = (
        (float(drawn.max()), "the largest value drawn")
        if upper is None
        else (float(upper), "given")
    )
    if vmin > vmax:
        raise ValueError(
            f"the colour range of {name} is upside down: its lower limit {vmin} "
            f"({vmin_from}) is above its upper limit {vmax} ({vmax_from})"
        )
    return vmin, vmax


def axis_labels(settings: Settings) -> tuple[tuple[str, str], tuple[str, str]]:
    """``((x label, x units), (y label, y units))`` of the axes a field is drawn on.

    With coordinates: ``xlabel``/``ylabel`` else ``x``/``y``, and ``x_units``/
    ``y_units`` else ``length_units`` (an empty string draws no units). Without, the
    field is drawn on array indices (:func:`field_grid`), labelled
    :data:`INDEX_X_LABEL` and :data:`INDEX_Y_LABEL` with no units. The plot and its
    response both take the labels from here, so the viewer's cursor readout names the
    axes the plot draws.

    Raises:
        ValueError: A field without coordinates is given an axis label or units
            (:data:`AXIS_LABEL_FIELDS`); the message names them. Never replaced in
            silence: they name a coordinate axis the field is not drawn on.
    """
    if settings.coords_x is None and settings.coords_y is None:
        given = [f for f in AXIS_LABEL_FIELDS if getattr(settings, f) is not None]
        if given:
            raise ValueError(
                f"{settings.variableName} has no coordinates, so its axes are array "
                f"indices ({INDEX_X_LABEL!r}, {INDEX_Y_LABEL!r}); it was given "
                f"{', '.join(given)}, which name a coordinate axis"
            )
        return (INDEX_X_LABEL, ""), (INDEX_Y_LABEL, "")
    return (
        (
            settings.xlabel or settings._xlabel,
            settings.x_units if settings.x_units is not None else settings.length_units,
        ),
        (
            settings.ylabel or settings._ylabel,
            settings.y_units if settings.y_units is not None else settings.length_units,
        ),
    )


def _axis_title(label: str, units: str) -> str:
    """An axis title: the label, with its units in brackets when it has any."""
    return label + (f" ({units})" if units else "")


# Function to plot a scalar field with masking and customizable settings
def plot_scalar_field(variable, mask, settings):  # efe
    # Extract plot settings
    plt.rcParams.update({"font.size": settings._fontsize})
    plt.rcParams["axes.titlesize"] = settings._title_fontsize

    cm_label = settings.variableName + (
        f" ({settings.variableUnits})" if settings.variableUnits else ""
    )

    # Mask the variable array where mask is True
    masked_var = np.ma.array(variable, mask=mask)

    # The given coords_x/coords_y, which must fit the field; with none, array indices.
    X, Y = field_grid(settings.coords_x, settings.coords_y, np.shape(variable))
    # Refused before any figure is made, so a refusal leaves no figure open.
    drawn = drawn_values(variable, mask, settings.variableName)
    x_axis, y_axis = axis_labels(settings)
    # Colour limits: each as given, the one not given from the values drawn.
    vmin, vmax = colour_limits(
        drawn, settings.lower_limit, settings.upper_limit, settings.variableName
    )

    # Create the plot (object-oriented API)
    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set_facecolor("gray")  # <-- gray shows through masked holes
    ax.set_aspect(settings.aspect)

    # Enforce symmetric scale around zero if data spans negative and positive
    use_two_slope = False
    actual_min = vmin
    actual_max = vmax
    if settings.symmetric_around_zero and vmin < 0 and vmax > 0:
        vabs = max(abs(vmin), abs(vmax))
        vmin, vmax = -vabs, vabs
        use_two_slope = True

    # Select colormap & norm
    if settings.cmap is not None:
        cmap = plt.get_cmap(settings.cmap)
        norm = (
            TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
            if use_two_slope
            else Normalize(vmin=vmin, vmax=vmax)
        )
    else:
        if use_two_slope:
            cmap = plt.get_cmap("bwr")
            norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
        else:
            bwr = plt.get_cmap("bwr")
            if vmax <= 0:
                colors = bwr(np.linspace(0.0, 0.5, 256))
                cmap = mpl.colors.LinearSegmentedColormap.from_list("bwr_lower", colors)
                norm = Normalize(vmin=vmin, vmax=vmax)
            else:
                colors = bwr(np.linspace(0.5, 1.0, 256))
                cmap = mpl.colors.LinearSegmentedColormap.from_list("bwr_upper", colors)
                norm = Normalize(vmin=vmin, vmax=vmax)

    # Use ax.contourf (object-oriented).
    # When levels is an int, pin the contour boundaries to the chosen [vmin, vmax]
    # range. Otherwise contourf places them across the raw data range, so outliers
    # spread the bands and the in-range flow gets only a few levels (visible banding).
    # An explicit level array keeps the full colour resolution inside the display
    # window. extend="both" then paints out-of-window data with the colormap end
    # colours (saturation) rather than leaving it unfilled — matching the clamp the
    # image viewers apply. A caller-supplied level list is respected as-is.
    if isinstance(settings.levels, int) and vmax > vmin:
        levels = np.linspace(vmin, vmax, settings.levels)
        im = ax.contourf(
            X, Y, masked_var, levels=levels, cmap=cmap, norm=norm, extend="both"
        )
    else:
        im = ax.contourf(X, Y, masked_var, levels=settings.levels, cmap=cmap, norm=norm)

    # Force axis limits to match coordinate data extent.
    # Matplotlib's contourf doesn't update ax.dataLim, so autoscaling fails
    # and matplotlib falls back to default limits. This is essential for
    # stereo data where coordinates are in world space (mm).
    # Lay the field out like the array, which is camera 1's image order: column 0 at the
    # LEFT, row 0 at the TOP. Each axis runs the way the stored coordinates run along it
    # (a +Y image-down frame has +X image-left, so x falls left to right), so the plot
    # keeps the frame's handedness, and spans every finite node.
    x_falls, y_rises_down = field_axis_order(X, Y)
    full_xlim, full_ylim = field_axis_limits(X, Y)
    ax.set_xlim(full_xlim)
    ax.set_ylim(full_ylim)

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])  # required for some Matplotlib versions

    # Use make_axes_locatable for colorbar that matches plot height
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.1)
    cbar = fig.colorbar(sm, cax=cax, label=cm_label)

    if isinstance(settings.levels, np.ndarray):
        if isinstance(norm, TwoSlopeNorm):
            ticks = [norm.vmin, 0.0, norm.vmax]
        else:
            ticks = np.linspace(norm.vmin, norm.vmax, 7)
    else:
        ticks = np.linspace(norm.vmin, norm.vmax, 7)

    # Optional: nice fixed tick count
    ticks = np.linspace(actual_min, actual_max, 7)
    labels = [f"{t:.2f}" for t in ticks]
    cbar.set_ticks(ticks)
    cbar.set_ticklabels(labels)
    cbar.ax.set_ylim(actual_min, actual_max)
    cbar.ax.yaxis.set_major_locator(FixedLocator(ticks))
    cbar.ax.yaxis.set_major_formatter(FixedFormatter(labels))

    # Use custom_title if provided, otherwise use auto-generated title
    plot_title = settings.custom_title if settings.custom_title else settings.title
    ax.set_title(f"{plot_title}")
    ax.set_xlabel(_axis_title(*x_axis))
    ax.set_ylabel(_axis_title(*y_axis))

    # A user window, in the data's order (column 0 left, row 0 on top).
    if settings.xlim is not None:
        ax.set_xlim(_in_data_order(settings.xlim, x_falls))
    if settings.ylim is not None:
        ax.set_ylim(_in_data_order(settings.ylim, y_rises_down))

    return fig, ax, im
