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


# Settings object to drive plot_scalar_field conveniently from Config
@dataclass
class Settings:
    variableName: str
    variableUnits: str = ""
    length_units: str = "mm"
    title: str = ""
    levels: int | list = 500
    cmap: str | None = None
    corners: tuple | None = None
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
    # _xlabel/_ylabel and length_units; empty-string units -> no parentheses.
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
    corners: tuple | None = None,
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
        corners=corners,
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


def _in_data_order(lim, first: float, last: float) -> tuple[float, float]:
    """A user window ``lim`` (either order) set to run from ``first`` to ``last``'s side.

    The window chooses what is shown, never which way an axis runs: the data's own order
    decides that, so a window cannot mirror the field.
    """
    lo, hi = sorted(float(v) for v in lim)
    return (hi, lo) if first > last else (lo, hi)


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

    # Generate coordinate arrays: prefer provided coords_x/coords_y, else corners, else indices
    X = Y = None
    if settings.coords_x is not None and settings.coords_y is not None:
        cx, cy = np.asarray(settings.coords_x), np.asarray(settings.coords_y)
        # 2D grid case matching variable shape
        if (
            cx.ndim == 2
            and cy.ndim == 2
            and cx.shape == variable.shape
            and cy.shape == variable.shape
        ):
            X, Y = cx, cy
        # 1D axes case
        elif cx.ndim == 1 and cy.ndim == 1:
            ny, nx = variable.shape
            if cx.size == nx and cy.size == ny:
                X, Y = np.meshgrid(cx, cy)
    if X is None or Y is None:
        if settings.corners is not None and all(
            c is not None for c in settings.corners
        ):
            x0, y0, x1, y1 = settings.corners
            ny, nx = variable.shape
            x = np.linspace(x0, x1, nx)
            y = np.linspace(y0, y1, ny)
        else:
            ny, nx = variable.shape
            x = np.arange(nx)
            y = np.arange(ny - 1, -1, -1)
        X, Y = np.meshgrid(x, y)

    # Create the plot (object-oriented API)
    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set_facecolor("gray")  # <-- gray shows through masked holes
    ax.set_aspect(settings.aspect)

    # Determine limits
    if settings.lower_limit is not None and settings.upper_limit is not None:
        vmin, vmax = settings.lower_limit, settings.upper_limit
    else:
        # Use nanmin/nanmax to handle NaN values properly
        valid_data = masked_var.compressed()  # Get unmasked data
        if len(valid_data) > 0:
            vmin = float(np.nanmin(valid_data))
            vmax = float(np.nanmax(valid_data))
            # Check if min/max are still NaN (all valid data is NaN)
            if np.isnan(vmin) or np.isnan(vmax) or np.isinf(vmin) or np.isinf(vmax):
                # Fallback to sensible defaults
                vmin, vmax = 0.0, 1.0
        else:
            # No valid data at all - use defaults
            vmin, vmax = 0.0, 1.0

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
    # keeps the frame's handedness. No detection, no per-source branch.
    ax.set_xlim(float(X[0, 0]), float(X[0, -1]))
    ax.set_ylim(float(Y[-1, 0]), float(Y[0, 0]))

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
    xl = settings.xlabel or settings._xlabel
    yl = settings.ylabel or settings._ylabel
    xu = settings.x_units if settings.x_units is not None else settings.length_units
    yu = settings.y_units if settings.y_units is not None else settings.length_units
    ax.set_xlabel(xl + (f" ({xu})" if xu else ""))
    ax.set_ylabel(yl + (f" ({yu})" if yu else ""))

    # A user window, in the data's order (column 0 left, row 0 on top).
    if settings.xlim is not None:
        ax.set_xlim(_in_data_order(settings.xlim, X[0, 0], X[0, -1]))
    if settings.ylim is not None:
        ax.set_ylim(_in_data_order(settings.ylim, Y[-1, 0], Y[0, 0]))

    return fig, ax, im
