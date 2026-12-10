"""How the scalar plot reads its colour limits and labels an axis it draws on indices.

A colour limit sent alone (a lower without an upper) was dropped and both were taken
from the data. One sent alone is honoured, the other taken from the values drawn; a
range whose lower end is above its upper end is refused by name.

A field without coordinates is drawn on array indices, but its axes were labelled in
px or mm. They are labelled as the indices they are.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.io
from fixtures.backend_app import backend_client

import pivtools_gui.plotting.app.plotting_views as PV
import pivtools_gui.plotting.app.shared_utils as SU
from pivtools_core.paths import get_data_paths
from pivtools_gui.plotting.plot_maker import (
    INDEX_X_LABEL,
    INDEX_Y_LABEL,
    Settings,
    plot_scalar_field,
)

ROWS, COLS = 3, 4
# Values 10..21, all positive, so no symmetric range is imposed.
FIELD = np.arange(ROWS * COLS, dtype=float).reshape(ROWS, COLS) + 10.0
NOTHING_MASKED = np.zeros((ROWS, COLS), bool)


def _norm_range(**limits) -> tuple[float, float]:
    settings = Settings(variableName="ux", symmetric_around_zero=False, **limits)
    fig, _, im = plot_scalar_field(FIELD, NOTHING_MASKED, settings)
    plt.close(fig)
    return im.norm.vmin, im.norm.vmax


@pytest.mark.parametrize(
    ("limits", "expected"),
    [
        ({"lower_limit": 12.0}, (12.0, 21.0)),
        ({"upper_limit": 15.0}, (10.0, 15.0)),
        ({"lower_limit": 12.0, "upper_limit": 15.0}, (12.0, 15.0)),
        ({}, (10.0, 21.0)),
    ],
    ids=["lower alone", "upper alone", "both", "neither"],
)
def test_a_limit_sent_alone_is_honoured_and_the_other_comes_from_the_data(
    limits, expected
):
    assert _norm_range(**limits) == expected


@pytest.mark.parametrize(
    ("limits", "words"),
    [
        (
            {"lower_limit": 25.0},
            "lower limit 25.0 (given) is above its upper limit 21.0",
        ),
        ({"upper_limit": 5.0}, "lower limit 10.0 (the smallest value drawn) is above"),
        ({"lower_limit": 2.0, "upper_limit": 1.0}, "lower limit 2.0 (given)"),
    ],
    ids=["lower above the data", "upper below the data", "both inverted"],
)
def test_a_colour_range_turned_upside_down_is_refused_by_name(limits, words):
    open_before = plt.get_fignums()

    with pytest.raises(ValueError, match="ux") as caught:
        _norm_range(**limits)

    assert words in str(caught.value)
    assert plt.get_fignums() == open_before


# --- An axis drawn on array indices is labelled as one -------------------------------

GRID_X, GRID_Y = np.meshgrid(np.arange(COLS, dtype=float), np.arange(ROWS, dtype=float))


def _labels(**settings) -> tuple[str, str]:
    fig, ax, _ = plot_scalar_field(
        FIELD, NOTHING_MASKED, Settings(variableName="ux", **settings)
    )
    labels = ax.get_xlabel(), ax.get_ylabel()
    plt.close(fig)
    return labels


@pytest.mark.parametrize("length_units", ["px", "mm"])
def test_a_field_without_coordinates_has_its_axes_labelled_as_indices(length_units):
    """x is the column number; y counts rows up from the last, so row 0 is on top."""
    assert _labels(length_units=length_units) == (INDEX_X_LABEL, INDEX_Y_LABEL)
    assert (INDEX_X_LABEL, INDEX_Y_LABEL) == ("column", "row from the bottom")


def test_a_field_with_coordinates_has_its_axes_labelled_in_its_length_units():
    assert _labels(coords_x=GRID_X, coords_y=GRID_Y, length_units="px") == (
        "x (px)",
        "y (px)",
    )


@pytest.mark.parametrize(
    "override",
    [{"ylabel": "y+"}, {"y_units": ""}, {"xlabel": "x"}, {"x_units": "m"}],
    ids=lambda o: next(iter(o)),
)
def test_an_axis_label_given_for_a_field_without_coordinates_is_refused(override):
    """The axes are array indices, so a label naming a coordinate would be false."""
    open_before = plt.get_fignums()

    with pytest.raises(ValueError, match="array indices") as caught:
        _labels(**override)

    assert next(iter(override)) in str(caught.value)
    assert plt.get_fignums() == open_before


# --- The plot route tells the viewer what its axes are -------------------------------


class _FakeConfig:
    """Every config attribute the plot route reads, one camera."""

    def __init__(self, base: Path) -> None:
        self.base_paths = [str(base)]
        self.num_frame_pairs = 1
        self.vector_format = "%05d.mat"
        self.camera_numbers = [1]
        self.is_stereo_setup = False
        self.stereo_pairs = []
        self.plot_fontsize = 12
        self.plot_title_fontsize = 14
        self.plot_save_extension = ".png"
        self.plot_save_pickle = False


def _write_run(base: Path, uncalibrated: bool, with_coordinates: bool) -> None:
    folder = Path(
        get_data_paths(
            base_dir=base,
            num_frame_pairs=1,
            cam=1,
            type_name="instantaneous",
            use_uncalibrated=uncalibrated,
        )["data_dir"]
    )
    folder.mkdir(parents=True, exist_ok=True)
    struct = np.empty((1,), dtype=[("ux", object), ("uy", object), ("b_mask", object)])
    struct["ux"][0] = FIELD
    struct["uy"][0] = FIELD
    struct["b_mask"][0] = np.zeros((ROWS, COLS))
    scipy.io.savemat(str(folder / "00001.mat"), {"piv_result": struct})
    if with_coordinates:
        coords = np.empty((1,), dtype=[("x", object), ("y", object)])
        coords["x"][0], coords["y"][0] = GRID_X, GRID_Y
        scipy.io.savemat(str(folder / "coordinates.mat"), {"coordinates": coords})


def _index_axes() -> dict:
    return {
        "x": {"label": INDEX_X_LABEL, "units": ""},
        "y": {"label": INDEX_Y_LABEL, "units": ""},
    }


def _length_axes(units: str) -> dict:
    return {"x": {"label": "x", "units": units}, "y": {"label": "y", "units": units}}


@pytest.mark.parametrize(
    ("uncalibrated", "with_coordinates", "axes"),
    [
        (True, False, _index_axes()),
        (False, False, _index_axes()),
        (True, True, _length_axes("px")),
        (False, True, _length_axes("mm")),
    ],
    ids=[
        "uncalibrated, no coordinates.mat",
        "calibrated, no coordinates.mat",
        "uncalibrated",
        "calibrated",
    ],
)
def test_the_plot_response_names_its_axes(
    tmp_path, monkeypatch, uncalibrated, with_coordinates, axes
):
    """The cursor readout labels its x and y from these, as the plot's axes do."""
    monkeypatch.setattr(PV, "get_config", lambda: _FakeConfig(tmp_path))
    monkeypatch.setattr(SU, "get_config", lambda: _FakeConfig(tmp_path))
    client = backend_client(PV.vector_plot_bp)
    _write_run(tmp_path, uncalibrated, with_coordinates)

    res = client.get(
        "/plot_vector",
        query_string={
            "base_path": str(tmp_path),
            "is_uncalibrated": "1" if uncalibrated else "0",
            "var": "ux",
        },
    )

    assert res.status_code == 200, res.get_data(as_text=True)
    assert res.get_json()["meta"]["axes"] == axes
