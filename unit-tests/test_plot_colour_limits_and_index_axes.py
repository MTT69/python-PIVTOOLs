"""How the scalar plot reads its colour limits and labels an axis it draws on indices.

A colour limit sent alone (a lower without an upper) was dropped and both were taken
from the data. One sent alone is honoured, the other taken from the values drawn; a
range whose lower end is above its upper end is refused by name.

A field without coordinates is drawn on array indices, but its axes were labelled in
px or mm. They are labelled as the indices they are.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

from pivtools_gui.plotting.plot_maker import Settings, plot_scalar_field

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
