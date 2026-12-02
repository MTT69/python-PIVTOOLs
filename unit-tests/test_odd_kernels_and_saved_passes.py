"""Two settings refused when config.yaml is read instead of being changed silently.

An even filter kernel has no centre pixel. The filters used to bump it to the
next odd size without saying so, so a config asking for [4, 4] ran [5, 5]. The
schema now refuses it, naming the odd sizes either side, and the filter code
refuses it too rather than running a kernel nobody wrote.

An empty ``runs`` list used to save the last pass without saying so. A run that
saves nothing is not a run, so ``runs: []`` is refused, naming the last pass.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

import numpy as np
import pytest
from fixtures.configs import make_refused_test_config

from pivtools_cli.processing.dask_pipeline import _apply_spatial_filters_numpy
from pivtools_core.config import Config
from pivtools_core.config_schema import ConfigRefused, template_document, validate

# Every filter type with a kernel ``size``, each with its other parameters.
KERNEL_FILTERS = {
    "gaussian": {"sigma": 1.0},
    "median": {},
    "norm": {"max_gain": 1.0},
    "maxnorm": {"max_gain": 1.0},
    "norm2": {"max_gain": 1.0},
    "ssmin": {},
    "lmax": {},
}

PIV_BLOCKS = ("instantaneous_piv", "ensemble_piv")


@pytest.fixture(autouse=True)
def _log_in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run in ``tmp_path`` so the template's relative log file lands there."""
    monkeypatch.chdir(tmp_path)


def _filter_lines(filters: List[dict]) -> List[str]:
    """Every refusal line of a fresh config with ``filters`` set."""
    doc = template_document()
    doc["filters"] = filters
    return [str(issue) for issue in validate(doc)]


def _runs_lines(block: str, runs: Any) -> List[str]:
    """Every refusal line of a fresh config with ``block.runs`` set."""
    doc = template_document()
    doc[block]["runs"] = runs
    return [str(issue) for issue in validate(doc)]


# --------------------------------------------------------------------- kernel sizes


@pytest.mark.parametrize("filter_type", sorted(KERNEL_FILTERS))
def test_an_even_kernel_is_refused_naming_the_odd_sizes_either_side(filter_type):
    entry = {"type": filter_type, "size": [4, 4], **KERNEL_FILTERS[filter_type]}

    assert _filter_lines([entry]) == [
        "filters[0].size: [4, 4] must be odd: use [3, 3] or [5, 5]"
    ]


def test_only_the_even_side_of_a_kernel_moves_in_the_suggestion():
    assert _filter_lines([{"type": "median", "size": [5, 8]}]) == [
        "filters[0].size: [5, 8] must be odd: use [5, 7] or [5, 9]"
    ]


def test_an_even_kernel_written_as_one_number_is_refused():
    assert _filter_lines([{"type": "lmax", "size": 6}]) == [
        "filters[0].size: 6 must be odd: use 5 or 7"
    ]


@pytest.mark.parametrize("size", [[3, 3], [5, 7], [21, 21], 1, 9])
def test_an_odd_kernel_is_accepted(size):
    assert _filter_lines([{"type": "median", "size": size}]) == []


def test_an_even_kernel_stops_the_config_read(tmp_path: Path):
    path = make_refused_test_config(
        tmp_path, None, {"filters": [{"type": "median", "size": [4, 6]}]}
    )

    with pytest.raises(ConfigRefused) as caught:
        Config(str(path))

    assert [str(i) for i in caught.value.issues] == [
        "filters[0].size: [4, 6] must be odd: use [3, 5] or [5, 7]"
    ]


@pytest.mark.parametrize(
    "size, text",
    [
        ([4, 4], "[4, 4] must be odd: use [3, 3] or [5, 5]"),
        ([5, 6], "[5, 6] must be odd: use [5, 5] or [5, 7]"),
        (4, "[4, 4] must be odd: use [3, 3] or [5, 5]"),
    ],
)
def test_the_filter_code_refuses_an_even_kernel_instead_of_bumping_it(size, text):
    """Handed in around the schema, an even kernel is refused with the schema's
    words, naming the odd sizes either side."""
    block = np.ones((1, 2, 16, 16), dtype=np.float32)

    with pytest.raises(ValueError) as caught:
        _apply_spatial_filters_numpy(block, [{"type": "median", "size": size}])
    assert str(caught.value) == f"filter kernel size {text}"


def _outlier_lines(size: Any) -> List[str]:
    """Every refusal line of a fresh config whose only outlier method is a
    median test of window ``size``."""
    doc = template_document()
    doc["outlier_detection"]["methods"] = [
        {"type": "median_2d", "epsilon": 0.1, "threshold": 2.0, "size": size}
    ]
    return [str(issue) for issue in validate(doc)]


def test_an_even_median_outlier_window_is_refused_like_a_kernel():
    """The median outlier window and the filter kernels follow one odd-size rule
    and say it in the same words."""
    assert _outlier_lines(4) == [
        "outlier_detection.methods[0].size: 4 must be odd: use 3 or 5"
    ]


def test_a_median_outlier_window_below_its_least_size_names_only_that():
    """Size 2 is under the least window (3): refused for that alone, so the odd
    rule never offers 1, which the least size refuses."""
    assert _outlier_lines(2) == [
        "outlier_detection.methods[0].size: must be >= 3, got 2"
    ]


@pytest.mark.parametrize(
    "bounds",
    [dict(lo=4), dict(hi=8), dict(lo=3, lo_open=True), dict(hi=9, hi_open=True)],
)
def test_an_odd_field_with_a_bound_the_odd_rule_could_cross_is_a_schema_bug(bounds):
    """The odd rule names the odd values either side of an even one. An even or
    open bound would let it name a value the bound refuses, so such a field is
    refused when the schema is built."""
    from pivtools_core.config_schema.engine import Field

    with pytest.raises(ValueError, match="schema bug"):
        Field("int", odd=True, **bounds)


# --------------------------------------------------------------------- saved passes


@pytest.mark.parametrize("block, last", [("instantaneous_piv", 4), ("ensemble_piv", 3)])
def test_an_empty_runs_list_is_refused_naming_the_last_pass(block, last):
    """The template has four instantaneous passes and three ensemble passes."""
    assert _runs_lines(block, []) == [
        f"{block}.runs: no passes to save "
        f"(list the pass numbers, e.g. [{last}] for the last pass)"
    ]


@pytest.mark.parametrize("block", PIV_BLOCKS)
def test_the_last_pass_named_follows_this_configs_passes(block):
    doc = template_document()
    doc[block]["window_size"] = [[64, 64], [32, 32]]
    doc[block]["overlap"] = [50, 50]
    if "type" in doc[block]:
        doc[block]["type"] = ["std", "std"]
    doc[block]["runs"] = []

    assert [str(issue) for issue in validate(doc)] == [
        f"{block}.runs: no passes to save "
        "(list the pass numbers, e.g. [2] for the last pass)"
    ]


@pytest.mark.parametrize("block", PIV_BLOCKS)
def test_an_empty_runs_list_stops_the_config_read(tmp_path: Path, block):
    path = make_refused_test_config(tmp_path, None, {block: {"runs": []}})

    with pytest.raises(ConfigRefused) as caught:
        Config(str(path))

    assert [i.path for i in caught.value.issues] == [f"{block}.runs"]
