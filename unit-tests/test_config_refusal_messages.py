"""The exact lines a refused config.yaml shows, one per kind of problem.

A user repairs config.yaml by hand from these lines, so each says what to do:
which key to delete, which value to write, which values are allowed. The tests pin
the whole line (``str(issue)``), the text the refusal prints.
"""

from __future__ import annotations

import re
from typing import Callable, List

import pytest
import yaml

from pivtools_core.config_schema import spec, template_document, validate
from pivtools_core.config_schema.engine import Block, run
from pivtools_core.features import ACQUISITION_ENV_VAR

# The image types every refusal names. The .pivraw acquisition-run type is named
# too only where the install offers acquisition runs (PIVTOOLS_ACQUISITION=1).
ADVERTISED_IMAGE_TYPES = "standard, cine, lavision_set, lavision_im7"


@pytest.fixture
def acquisition_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ACQUISITION_ENV_VAR, raising=False)


@pytest.fixture
def acquisition_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ACQUISITION_ENV_VAR, "1")


def mutated(mutate: Callable[[dict], None]) -> dict:
    """A fresh config with ``mutate`` applied."""
    doc = template_document()
    mutate(doc)
    return doc


def lines(mutate: Callable[[dict], None]) -> List[str]:
    """Every refusal line of a fresh config with ``mutate`` applied."""
    return [str(issue) for issue in validate(mutated(mutate))]


def test_a_parameter_under_a_method_that_takes_none_says_to_delete_it():
    def mutate(doc: dict) -> None:
        doc["infilling"]["mid_pass"] = {
            "method": "nearest",
            "parameters": {"n_neighbors": 8},
        }

    assert lines(mutate) == [
        "infilling.mid_pass.parameters.n_neighbors: unknown key "
        "('nearest' takes no parameters; delete it)"
    ]


@pytest.mark.parametrize("filter_type", ["invert", "meannorm", "time"])
def test_a_parameter_on_a_filter_that_takes_none_says_to_delete_it(filter_type):
    def mutate(doc: dict) -> None:
        doc["filters"] = [{"type": filter_type, "size": [3, 3]}]

    assert lines(mutate) == [
        f"filters[0].size: unknown key ('{filter_type}' takes no parameters; delete it)"
    ]


def test_a_parameter_on_a_filter_that_takes_some_lists_them():
    def mutate(doc: dict) -> None:
        doc["filters"] = [{"type": "median", "size": [3, 3], "sigma": 1.0}]

    assert lines(mutate) == ["filters[0].sigma: unknown key (allowed here: type, size)"]


def test_an_unknown_key_in_a_mapping_that_allows_none_never_lists_nothing():
    schema = Block({"section": Block({})})
    _, issues = run(schema, {"section": {"stray": 1}})
    assert [str(i) for i in issues] == [
        "section.stray: unknown key (nothing belongs here; delete it)"
    ]


def test_a_null_section_names_null_once():
    def mutate(doc: dict) -> None:
        doc["calibration"] = None

    assert lines(mutate) == ["calibration: must be a mapping, got null"]


def test_a_non_null_value_of_the_wrong_type_names_its_type_and_value():
    def mutate(doc: dict) -> None:
        doc["calibration"] = "camera1"

    assert lines(mutate) == ["calibration: must be a mapping, got str 'camera1'"]


def _without_image_type(doc: dict) -> None:
    """A .cine container config whose image_type was deleted."""
    doc["images"]["image_format"] = ["run.cine"]
    del doc["images"]["image_type"]


def test_a_missing_enumerated_key_lists_its_values_before_the_fresh_config_one(
    acquisition_off: None,
):
    """A container config missing image_type is not told 'standard' is right for it."""
    assert lines(_without_image_type) == [
        "images.image_type: required key is missing (add image_type set to one of "
        f"{ADVERTISED_IMAGE_TYPES}; a fresh config has 'image_type: standard')"
    ]


def test_a_missing_image_type_names_pivraw_where_acquisition_runs_are_offered(
    acquisition_on: None,
):
    assert lines(_without_image_type) == [
        "images.image_type: required key is missing (add image_type set to one of "
        f"{ADVERTISED_IMAGE_TYPES}, pivraw; a fresh config has 'image_type: standard')"
    ]


def _image_type(name: str) -> Callable[[dict], None]:
    def mutate(doc: dict) -> None:
        doc["images"]["image_type"] = name

    return mutate


def test_an_unknown_image_type_lists_the_advertised_types(acquisition_off: None):
    assert lines(_image_type("tiff")) == [
        f"images.image_type: 'tiff' is not one of {ADVERTISED_IMAGE_TYPES}"
    ]


def test_an_unknown_image_type_names_pivraw_where_acquisition_runs_are_offered(
    acquisition_on: None,
):
    assert lines(_image_type("tiff")) == [
        f"images.image_type: 'tiff' is not one of {ADVERTISED_IMAGE_TYPES}, pivraw"
    ]


def test_a_near_miss_of_pivraw_is_not_told_of_it(acquisition_off: None):
    assert lines(_image_type("pivraww")) == [
        f"images.image_type: 'pivraww' is not one of {ADVERTISED_IMAGE_TYPES}"
    ]


def test_a_near_miss_of_pivraw_is_told_of_it_where_acquisition_runs_are_offered(
    acquisition_on: None,
):
    assert lines(_image_type("pivraww")) == [
        f"images.image_type: 'pivraww' is not one of {ADVERTISED_IMAGE_TYPES}, "
        "pivraw (did you mean 'pivraw'?)"
    ]


def test_pivraw_is_accepted_where_acquisition_runs_are_not_offered(
    acquisition_off: None,
):
    def pivraw_run(doc: dict) -> None:
        doc["images"]["image_type"] = "pivraw"
        doc["images"]["image_format"] = [spec.PIVRAW_IMAGE_FORMAT]

    assert lines(pivraw_run) == []


def test_a_missing_key_names_the_fresh_config_value_without_calling_it_a_default():
    def mutate(doc: dict) -> None:
        del doc["instantaneous_piv"]["num_peaks"]

    assert lines(mutate) == [
        "instantaneous_piv.num_peaks: required key is missing "
        "(add 'num_peaks: 1', the value a fresh config has)"
    ]


def two_passes(section: str, *missing: str) -> Callable[[dict], None]:
    """A two-pass ``section`` with ``missing`` keys deleted."""

    def mutate(doc: dict) -> None:
        block = doc[section]
        block["window_size"] = [[64, 64], [32, 32]]
        block["overlap"] = [50, 50]
        block["runs"] = [2]
        if "type" in block:
            block["type"] = ["std", "std"]
        for key in missing:
            del block[key]

    return mutate


def test_a_missing_overlap_is_hinted_with_one_entry_per_pass_of_this_config():
    assert lines(two_passes("instantaneous_piv", "overlap")) == [
        "instantaneous_piv.overlap: required key is missing "
        "(add 'overlap: [50, 50]', one entry per pass of window_size)"
    ]


def test_a_missing_ensemble_type_is_hinted_with_one_entry_per_pass_of_this_config():
    assert lines(two_passes("ensemble_piv", "type")) == [
        "ensemble_piv.type: required key is missing "
        "(add 'type: [std, std]', one entry per pass of window_size)"
    ]


def test_missing_runs_are_hinted_with_a_pass_this_config_has():
    assert lines(two_passes("instantaneous_piv", "runs")) == [
        "instantaneous_piv.runs: required key is missing "
        "(add 'runs: [2]', the last of window_size's 2 passes)"
    ]


def test_a_missing_window_size_is_hinted_with_one_size_per_entry_of_overlap():
    assert lines(two_passes("instantaneous_piv", "window_size")) == [
        "instantaneous_piv.window_size: required key is missing "
        "(add 'window_size: [[128, 128], [64, 64]]', one size per entry of overlap)"
    ]


def test_a_missing_ensemble_window_size_is_hinted_with_one_size_per_pass_type():
    def mutate(doc: dict) -> None:
        two_passes("ensemble_piv", "window_size")(doc)
        doc["ensemble_piv"]["overlap"] = [50]

    assert lines(mutate) == [
        "ensemble_piv.window_size: required key is missing "
        "(add 'window_size: [[128, 128], [64, 64]]', one size per entry of type)"
    ]


def test_a_missing_window_size_beyond_the_template_repeats_its_last_size():
    """Each repeated size is written out, never as a YAML anchor and alias."""

    def mutate(doc: dict) -> None:
        block = doc["instantaneous_piv"]
        block["overlap"] = [50] * 5
        block["runs"] = [5]
        del block["window_size"]

    assert lines(mutate) == [
        "instantaneous_piv.window_size: required key is missing "
        "(add 'window_size: [[128, 128], [64, 64], [32, 32], [16, 16], [16, 16]]', "
        "one size per entry of overlap)"
    ]


def test_missing_active_paths_with_no_datasets_are_hinted_with_null():
    def mutate(doc: dict) -> None:
        doc["paths"]["source_paths"] = []
        doc["paths"]["base_paths"] = []
        del doc["paths"]["active_paths"]

    assert lines(mutate) == [
        "paths.active_paths: required key is missing "
        "(add 'active_paths: null', source_paths lists no dataset yet)"
    ]


def test_missing_active_paths_with_a_dataset_are_hinted_with_the_template():
    def mutate(doc: dict) -> None:
        del doc["paths"]["active_paths"]

    assert lines(mutate) == [
        "paths.active_paths: required key is missing "
        "(add 'active_paths: [0]', the value a fresh config has)"
    ]


def test_a_per_pass_key_whose_template_fits_is_hinted_with_the_template():
    def mutate(doc: dict) -> None:
        del doc["instantaneous_piv"]["overlap"]

    assert lines(mutate) == [
        "instantaneous_piv.overlap: required key is missing "
        "(add 'overlap: [50, 50, 50, 50]', the value a fresh config has)"
    ]


# The YAML line a missing key's hint tells the user to add.
HINTED_LINE = re.compile(r"^add '([^']+)'")


@pytest.mark.parametrize("passes", [1, 2, 3, 4, 5])
@pytest.mark.parametrize(
    "section, key",
    [
        ("instantaneous_piv", "window_size"),
        ("instantaneous_piv", "overlap"),
        ("instantaneous_piv", "runs"),
        ("ensemble_piv", "window_size"),
        ("ensemble_piv", "overlap"),
        ("ensemble_piv", "type"),
        ("ensemble_piv", "runs"),
    ],
)
def test_the_value_a_per_pass_hint_suggests_is_accepted(section, key, passes):
    """Pasting the hinted line into the config leaves nothing to refuse."""
    doc = template_document()
    block = doc[section]
    block["window_size"] = [[32, 32]] * passes
    block["overlap"] = [50] * passes
    block["runs"] = [passes]
    if "type" in block:
        block["type"] = ["std"] * passes
    del block[key]
    (issue,) = validate(doc)
    block.update(yaml.safe_load(HINTED_LINE.search(issue.hint).group(1)))
    assert validate(doc) == []


WINDOW_TYPES_LINE = "'GaussianTop' is not one of square, gaussian"
INFILL_METHODS_LINE = (
    "'BiHarmonic' is not one of nearest, harmonic, knn, griddata_linear, rbf_local"
)


def test_a_refused_name_is_echoed_as_written_in_a_field_and_in_an_entry():
    def mutate(doc: dict) -> None:
        doc["instantaneous_piv"]["window_type"] = "GaussianTop"
        doc["infilling"]["mid_pass"] = {"method": "BiHarmonic", "parameters": {}}

    messages = {i.path: i.message for i in validate(mutated(mutate))}
    assert messages["instantaneous_piv.window_type"] == WINDOW_TYPES_LINE
    assert messages["infilling.mid_pass.method"] == INFILL_METHODS_LINE


def test_a_misspelt_name_in_capitals_is_matched_in_a_field_and_in_an_entry():
    def mutate(doc: dict) -> None:
        doc["instantaneous_piv"]["peak_finder"] = "GAUSS6X"
        doc["infilling"]["mid_pass"] = {"method": "HARMONIX", "parameters": {}}

    assert lines(mutate) == [
        "infilling.mid_pass.method: 'HARMONIX' is not one of nearest, harmonic, knn, "
        "griddata_linear, rbf_local (did you mean 'harmonic'?)",
        "instantaneous_piv.peak_finder: 'GAUSS6X' is not one of "
        + ", ".join(spec.PEAK_FINDERS)
        + " (did you mean 'gauss6'?)",
    ]
