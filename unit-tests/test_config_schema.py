"""The config schema: every key name and type of config.yaml checked in one pass.

The schema refuses a document naming every problem at once (key path, message and
hint, the nearest valid name for a misspelt key), accepts today's template and the
values the readers accept, and returns the normalised document Config holds.
"""

from __future__ import annotations

import copy
import importlib
from typing import Any, Callable, List, Optional

import pytest
import yaml

from pivtools_cli.cli import create_default_config
from pivtools_core import config as config_module
from pivtools_core.config_schema import (
    MANUAL_URL,
    MANY_CONFIG_ISSUES,
    ConfigRefused,
    Issue,
    defaults_for,
    normalised_document,
    refusal_text,
    spec,
    template_document,
    validate,
)


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> dict:
    """The document a fresh ``pivtools-cli init`` writes."""
    path = tmp_path_factory.mktemp("template") / "config.yaml"
    create_default_config(path)
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def changed(template: dict, mutate: Callable[[dict], None]) -> dict:
    """A deep copy of ``template`` with ``mutate`` applied."""
    doc = copy.deepcopy(template)
    mutate(doc)
    return doc


def node_at(doc: dict, path: List[Any]) -> Any:
    for part in path:
        doc = doc[part]
    return doc


def set_at(path: List[Any], value: Any) -> Callable[[dict], None]:
    def mutate(doc: dict) -> None:
        node_at(doc, path[:-1])[path[-1]] = value

    return mutate


def rename_at(path: List[Any], old: str, new: str) -> Callable[[dict], None]:
    def mutate(doc: dict) -> None:
        parent = node_at(doc, path)
        parent[new] = parent.pop(old)

    return mutate


def delete_at(path: List[Any]) -> Callable[[dict], None]:
    def mutate(doc: dict) -> None:
        del node_at(doc, path[:-1])[path[-1]]

    return mutate


def issue_at(issues: List[Issue], path: str) -> Optional[Issue]:
    """The first issue naming ``path`` exactly."""
    return next((i for i in issues if i.path == path), None)


# --------------------------------------------------------------------------- template


def test_the_fresh_template_validates_clean(template):
    assert validate(template) == []


def test_the_schema_carries_the_template_value_of_every_template_key(template):
    assert template_document() == template


def test_template_document_returns_a_fresh_copy_each_call():
    first = template_document()
    first["batches"]["size"] = 999
    assert template_document()["batches"]["size"] == 10


# --------------------------------------------------------------------------- bad inputs

# (name, mutation, path the issue must name, nearest name the hint must suggest or None)
BAD_INPUTS = [
    (
        "peak_mag threshold misspelt 'treshold'",
        rename_at(["outlier_detection", "methods", 0], "threshold", "treshold"),
        "outlier_detection.methods[0].treshold",
        "threshold",
    ),
    (
        "knn parameter misspelt 'n_neighbours'",
        set_at(
            ["infilling", "final_pass"],
            {"enabled": True, "method": "knn", "parameters": {"n_neighbours": 4}},
        ),
        "infilling.final_pass.parameters.n_neighbours",
        "n_neighbors",
    ),
    (
        "quoted 'false' boolean",
        set_at(["instantaneous_piv", "secondary_peak"], "false"),
        "instantaneous_piv.secondary_peak",
        None,
    ),
    (
        "outlier type 'median'",
        set_at(["outlier_detection", "methods"], [{"type": "median"}]),
        "outlier_detection.methods[0].type",
        "median_2d",
    ),
    (
        "infill method 'cubic'",
        set_at(["infilling", "final_pass", "method"], "cubic"),
        "infilling.final_pass.method",
        None,
    ),
    (
        "misspelt section 'pre_procesing'",
        set_at(["pre_procesing"], {"filter_type": None}),
        "pre_procesing",
        "preprocessing",
    ),
    (
        "filter type 'gausian'",
        set_at(["filters"], [{"type": "gausian", "sigma": 1.0}]),
        "filters[0].type",
        "gaussian",
    ),
    (
        "threshold written as the string '0.2'",
        set_at(["outlier_detection", "methods", 0, "threshold"], "0.2"),
        "outlier_detection.methods[0].threshold",
        None,
    ),
    (
        "median_2d size 4 (even)",
        set_at(["outlier_detection", "methods", 1, "size"], 4),
        "outlier_detection.methods[1].size",
        None,
    ),
    (
        "overlap 100",
        set_at(["instantaneous_piv", "overlap"], [50, 50, 50, 100]),
        "instantaneous_piv.overlap[3]",
        None,
    ),
    (
        "image_format as a bare string",
        set_at(["images", "image_format"], "B%05d_A.tif"),
        "images.image_format",
        None,
    ),
    (
        "final_pass.method missing",
        delete_at(["infilling", "final_pass", "method"]),
        "infilling.final_pass.method",
        None,
    ),
    (
        "outlier_detection.enabled missing",
        delete_at(["outlier_detection", "enabled"]),
        "outlier_detection.enabled",
        None,
    ),
    (
        "window_size and overlap lengths differ",
        set_at(["instantaneous_piv", "overlap"], [50, 50, 50]),
        "instantaneous_piv.overlap",
        None,
    ),
]


@pytest.mark.parametrize(
    "mutate, path, suggestion",
    [case[1:] for case in BAD_INPUTS],
    ids=[case[0] for case in BAD_INPUTS],
)
def test_a_bad_input_is_refused_naming_its_path_and_hint(
    template, mutate, path, suggestion
):
    issues = validate(changed(template, mutate))
    hit = issue_at(issues, path)
    assert hit is not None, [str(i) for i in issues]
    assert hit.message
    if suggestion is not None:
        assert f"'{suggestion}'" in hit.hint


# --------------------------------------------------------------------------- controls

CONTROLS = [
    ("fresh template unchanged", lambda doc: None),
    (
        "fractional overlap 62.5",
        set_at(["instantaneous_piv", "overlap"], [62.5, 50, 50, 50]),
    ),
    (
        "an integer where a number is expected",
        set_at(["outlier_detection", "methods", 0, "threshold"], 2),
    ),
    (
        "knn with every parameter",
        set_at(
            ["infilling", "final_pass"],
            {
                "enabled": True,
                "method": "knn",
                "parameters": {
                    "n_neighbors": 8,
                    "weights": "distance",
                    "algorithm": "kd_tree",
                },
            },
        ),
    ),
    ("one overlap for every pass", set_at(["instantaneous_piv", "overlap"], [50])),
    (
        "a slurm block naming its nodes",
        set_at(["processing", "slurm"], {"nnodes": 2, "walltime": "02:00:00"}),
    ),
    (
        "a camera transform",
        set_at(["transforms", "cameras"], {1: {"operations": ["flip_ud"]}}),
    ),
]


@pytest.mark.parametrize(
    "mutate", [c[1] for c in CONTROLS], ids=[c[0] for c in CONTROLS]
)
def test_a_legal_input_is_accepted(template, mutate):
    assert validate(changed(template, mutate)) == []


# --------------------------------------------------------------------------- the spec, up to date


@pytest.mark.parametrize("section", ["instantaneous_piv", "ensemble_piv"])
@pytest.mark.parametrize("kernel", ["cubic", "lanczos3", "lanczos4"])
def test_each_warp_kernel_is_accepted(template, section, kernel):
    doc = changed(template, set_at([section, "image_warp_interpolation"], kernel))
    assert validate(doc) == []


@pytest.mark.parametrize("section", ["instantaneous_piv", "ensemble_piv"])
def test_the_template_warp_kernel_is_lanczos4(section):
    assert template_document()[section]["image_warp_interpolation"] == "lanczos4"


@pytest.mark.parametrize("section", ["instantaneous_piv", "ensemble_piv"])
def test_the_bare_lanczos_kernel_is_refused_naming_lanczos3(template, section):
    doc = changed(template, set_at([section, "image_warp_interpolation"], "lanczos"))
    hit = issue_at(validate(doc), f"{section}.image_warp_interpolation")
    assert hit is not None and "lanczos3" in hit.hint


@pytest.mark.parametrize("section", ["instantaneous_piv", "ensemble_piv"])
@pytest.mark.parametrize("window", ["square", "gaussian"])
def test_each_window_type_is_accepted(template, section, window):
    assert validate(changed(template, set_at([section, "window_type"], window))) == []


@pytest.mark.parametrize("section", ["instantaneous_piv", "ensemble_piv"])
@pytest.mark.parametrize("window", ["blackman", "gaussiantop", "bsingle", "singlepix"])
def test_a_removed_or_internal_window_type_is_refused(template, section, window):
    doc = changed(template, set_at([section, "window_type"], window))
    hit = issue_at(validate(doc), f"{section}.window_type")
    assert hit is not None and hit.hint


@pytest.mark.parametrize("section", ["infilling", "ensemble_infilling"])
@pytest.mark.parametrize("stage", ["mid_pass", "final_pass"])
def test_biharmonic_infill_is_refused_naming_its_replacement(template, section, stage):
    doc = changed(template, set_at([section, stage, "method"], "biharmonic"))
    hit = issue_at(validate(doc), f"{section}.{stage}.method")
    assert hit is not None and "harmonic" in hit.hint and "removed" in hit.hint


@pytest.mark.parametrize("section", ["infilling", "ensemble_infilling"])
def test_the_template_final_pass_infill_is_harmonic(section):
    assert template_document()[section]["final_pass"]["method"] == "harmonic"


@pytest.mark.parametrize("section", ["instantaneous_piv", "ensemble_piv"])
def test_predictor_boundary_conditions_is_an_unknown_key(template, section):
    doc = changed(template, set_at([section, "predictor_boundary_conditions"], []))
    hit = issue_at(validate(doc), f"{section}.predictor_boundary_conditions")
    assert hit is not None and hit.message == "unknown key"


def test_mask_threshold_is_refused_with_the_reason_it_went(template):
    doc = changed(template, set_at(["masking", "mask_threshold"], 0.01))
    hit = issue_at(validate(doc), "masking.mask_threshold")
    assert hit is not None and "removed" in hit.message


@pytest.mark.parametrize("key, value", [("num_peaks", 1), ("peak_finder", "gauss6")])
def test_ensemble_num_peaks_and_peak_finder_are_unknown_keys(template, key, value):
    doc = changed(template, set_at(["ensemble_piv", key], value))
    hit = issue_at(validate(doc), f"ensemble_piv.{key}")
    assert hit is not None and hit.message == "unknown key"


@pytest.mark.parametrize(
    "image_type", ["standard", "cine", "lavision_set", "lavision_im7", "pivraw"]
)
def test_each_image_type_is_accepted(template, image_type):
    doc = changed(template, set_at(["images", "image_type"], image_type))
    if image_type == "pivraw":  # a run is read with its one fixed pattern
        doc["images"]["image_format"] = [spec.PIVRAW_IMAGE_FORMAT]
    assert validate(doc) == []


def test_a_pivraw_run_with_another_pattern_is_refused(template):
    doc = changed(template, set_at(["images", "image_type"], "pivraw"))
    doc["images"]["image_format"] = ["Camera1.pivraw"]
    (issue,) = validate(doc)
    assert issue.path == "images.image_format"
    assert issue.hint.startswith(f"set it to {[spec.PIVRAW_IMAGE_FORMAT]}")


@pytest.mark.parametrize(
    "rectangular, path",
    [
        ({"top": 0, "bottom": 0, "left": 0}, "masking.rectangular.right"),
        (
            {"top": 0, "bottom": 0, "left": 0, "right": 0, "middle": 0},
            "masking.rectangular.middle",
        ),
        ({"top": -1, "bottom": 0, "left": 0, "right": 0}, "masking.rectangular.top"),
        ({"top": 2.5, "bottom": 0, "left": 0, "right": 0}, "masking.rectangular.top"),
        ({"top": True, "bottom": 0, "left": 0, "right": 0}, "masking.rectangular.top"),
        ({"top": "8", "bottom": 0, "left": 0, "right": 0}, "masking.rectangular.top"),
    ],
    ids=["side missing", "extra side", "negative", "fractional", "boolean", "quoted"],
)
def test_the_rectangular_mask_is_exactly_four_whole_margins(
    template, rectangular, path
):
    doc = changed(template, set_at(["masking", "rectangular"], rectangular))
    assert issue_at(validate(doc), path) is not None


def test_rectangular_margins_of_whole_pixels_are_accepted(template):
    margins = {"top": 64, "bottom": 0, "left": 3, "right": 0}
    assert (
        validate(changed(template, set_at(["masking", "rectangular"], margins))) == []
    )


_THRESHOLD_PATH = "outlier_detection.methods[0].threshold"


def _peak_mag_threshold(value: Any) -> Callable[[dict], None]:
    return set_at(
        ["outlier_detection", "methods"], [{"type": "peak_mag", "threshold": value}]
    )


@pytest.mark.parametrize(
    "typed, spelt",
    [
        ("1e-5", "1.0e-5"),
        ("1E5", "1.0E+5"),
        ("1.5e5", "1.5e+5"),
        ("+2e-1", "+2.0e-1"),
        (".5e3", "0.5e+3"),
        ("5.e2", "5.e+2"),
        ("+.5", "0.5"),
    ],
)
def test_a_number_yaml_reads_as_text_is_refused_naming_how_to_write_it(
    template, typed, spelt
):
    """YAML 1.1 reads e-notation as a number only with a decimal point in the
    mantissa and a sign on the exponent, so a hand-typed ``1e-5`` is text. It stays
    refused, with the spelling YAML reads as the same number."""
    issue = issue_at(
        validate(changed(template, _peak_mag_threshold(typed))), _THRESHOLD_PATH
    )
    assert str(issue) == (
        f"{_THRESHOLD_PATH}: must be a finite number, got str {typed!r} "
        f"(YAML reads it as text: write {spelt})"
    )
    assert yaml.safe_load(spelt) == float(typed)
    assert validate(changed(template, _peak_mag_threshold(yaml.safe_load(spelt)))) == []


@pytest.mark.parametrize("typed", ["inf", "nan", "about 0.2"])
def test_text_that_is_no_finite_number_gets_no_spelling_hint(template, typed):
    issue = issue_at(
        validate(changed(template, _peak_mag_threshold(typed))), _THRESHOLD_PATH
    )
    assert issue.hint == ""


@pytest.mark.parametrize(
    "path, typed, listed, read",
    [
        (["instantaneous_piv", "overlap"], "5e1", "[5.0e+1]", [50.0]),
        (["instantaneous_piv", "overlap"], "50", "[50]", [50]),
        (["paths", "active_paths"], "0", "[0]", [0]),
    ],
    ids=["e-notation number", "quoted number", "quoted whole number"],
)
def test_the_list_hint_writes_its_item_so_yaml_reads_the_item_kind(
    template, path, typed, listed, read
):
    """A bare value where a list of numbers belongs: the hint's list holds the
    number as YAML reads it, so the one edit it names is the whole fix."""
    dotted = ".".join(path)
    issues = validate(changed(template, set_at(path, typed)))
    assert str(issue_at(issues, dotted)) == (
        f"{dotted}: must be a list, got str {typed!r} (write it as a list: {listed})"
    )
    assert yaml.safe_load(listed) == read
    fixed = validate(changed(template, set_at(path, yaml.safe_load(listed))))
    assert issue_at(fixed, f"{dotted}[0]") is None


def test_the_list_hint_keeps_text_for_a_list_of_names(template):
    issues = validate(changed(template, set_at(["paths", "source_paths"], 7)))
    assert issue_at(issues, "paths.source_paths").hint == "write it as a list: [7]"


def test_the_list_hint_of_a_fixed_length_list_asks_for_every_entry(template):
    """A bare number where [height, width] belongs: the hint names a list of the
    two entries the field needs, not a one-entry list refused for its length, and
    does not guess the second value."""
    issues = validate(changed(template, set_at(["ensemble_piv", "sum_window"], 32)))
    assert str(issue_at(issues, "ensemble_piv.sum_window")) == (
        "ensemble_piv.sum_window: must be a list, got int 32 "
        "(write it as a list of exactly 2 entries: [value, value])"
    )
    fixed = changed(template, set_at(["ensemble_piv", "sum_window"], [32, 32]))
    assert issue_at(validate(fixed), "ensemble_piv.sum_window") is None


def test_active_paths_null_means_every_dataset(template):
    assert validate(changed(template, set_at(["paths", "active_paths"], None))) == []


def test_active_paths_naming_existing_datasets_is_accepted(template):
    def two_datasets(doc):
        doc["paths"]["source_paths"] = ["/a", "/b"]
        doc["paths"]["base_paths"] = ["/out_a", "/out_b"]
        doc["paths"]["active_paths"] = [1, 0]

    assert validate(changed(template, two_datasets)) == []


@pytest.mark.parametrize(
    "active, path",
    [
        ([], "paths.active_paths"),
        ([1], "paths.active_paths[0]"),
        ([-1], "paths.active_paths[0]"),
        (["0"], "paths.active_paths[0]"),
    ],
    ids=["empty", "out of range", "negative", "quoted"],
)
def test_active_paths_must_name_existing_datasets(template, active, path):
    doc = changed(template, set_at(["paths", "active_paths"], active))
    assert issue_at(validate(doc), path) is not None


# --------------------------------------------------------------------------- refused settings


def test_the_gpu_backend_is_refused(template):
    doc = changed(template, set_at(["processing", "backend"], "gpu"))
    hit = issue_at(validate(doc), "processing.backend")
    assert hit is not None and "cpu" in hit.hint


def test_slurm_without_nnodes_is_refused(template):
    doc = changed(template, set_at(["processing", "cluster_type"], "slurm"))
    assert issue_at(validate(doc), "processing.slurm.nnodes") is not None


def test_slurm_with_nnodes_is_accepted(template):
    def slurm(doc):
        doc["processing"]["cluster_type"] = "slurm"
        doc["processing"]["slurm"] = {"nnodes": 4}

    assert validate(changed(template, slurm)) == []


def test_a_slurm_block_naming_no_nodes_is_refused_once_under_slurm(template):
    def slurm(doc):
        doc["processing"]["cluster_type"] = "slurm"
        doc["processing"]["slurm"] = {"walltime": "01:00:00"}

    issues = [
        i
        for i in validate(changed(template, slurm))
        if i.path == "processing.slurm.nnodes"
    ]
    assert len(issues) == 1


def test_a_slurm_block_naming_no_nodes_is_accepted_on_a_local_cluster(template):
    doc = changed(template, set_at(["processing", "slurm"], {"walltime": "01:00:00"}))
    assert validate(doc) == []


@pytest.mark.parametrize(
    "old, new",
    [
        ("reynolds_stress", "mean_stresses"),
        ("normal_stress", "mean_stresses"),
        ("inst_fluctuations", "inst_stresses"),
    ],
)
def test_an_old_statistics_name_is_refused_naming_the_current_one(template, old, new):
    doc = changed(template, set_at(["statistics", "enabled_methods", old], True))
    hit = issue_at(validate(doc), f"statistics.enabled_methods.{old}")
    assert hit is not None and new in hit.hint


def test_a_stale_calibration_key_is_refused_pointing_at_the_sidecar(template):
    doc = changed(template, set_at(["calibration", "dt"], 0.001))
    hit = issue_at(validate(doc), "calibration.dt")
    assert hit is not None and "settings.yaml" in hit.hint


@pytest.mark.parametrize("key", ["time_resolved", "pairing_mode"])
def test_an_old_pairing_key_is_refused_naming_the_stride_keys(template, key):
    doc = changed(template, set_at(["images", key], True))
    hit = issue_at(validate(doc), f"images.{key}")
    assert hit is not None and "frame_stride" in hit.hint


@pytest.mark.parametrize(
    "key", ["num_frame_pairs", "per_loop_frame_pairs", "pairing_error", "image_shape"]
)
def test_a_computed_image_value_is_not_a_config_key(template, key):
    doc = changed(template, set_at(["images", key], 10))
    assert issue_at(validate(doc), f"images.{key}") is not None


def test_an_infill_parameter_of_another_method_is_refused(template):
    doc = changed(
        template,
        set_at(["infilling", "final_pass", "parameters"], {"n_neighbors": 32}),
    )
    hit = issue_at(validate(doc), "infilling.final_pass.parameters.n_neighbors")
    assert hit is not None and hit.message == "unknown key"


def test_every_parameter_of_a_method_is_required_inside_its_entry(template):
    doc = changed(
        template, set_at(["outlier_detection", "methods"], [{"type": "median_2d"}])
    )
    issues = validate(doc)
    for key in ("epsilon", "threshold", "size"):
        assert issue_at(issues, f"outlier_detection.methods[0].{key}") is not None


def test_the_ensemble_type_list_must_match_the_passes(template):
    doc = changed(template, set_at(["ensemble_piv", "type"], ["std", "std"]))
    assert issue_at(validate(doc), "ensemble_piv.type") is not None


def test_a_pass_number_outside_the_passes_is_refused(template):
    doc = changed(template, set_at(["instantaneous_piv", "runs"], [5]))
    assert issue_at(validate(doc), "instantaneous_piv.runs[0]") is not None


def test_a_camera_number_above_the_camera_count_is_refused(template):
    doc = changed(template, set_at(["paths", "camera_numbers"], [1, 2]))
    assert issue_at(validate(doc), "paths.camera_numbers[1]") is not None


def test_a_vector_format_without_an_integer_field_is_refused(template):
    doc = changed(template, set_at(["images", "vector_format"], [""]))
    assert issue_at(validate(doc), "images.vector_format[0]") is not None


@pytest.mark.parametrize(
    "operation", ["flip_lr", "rotate_180", "scale_velocity:1000", "scale_coords:0.001"]
)
def test_each_transform_operation_is_accepted(template, operation):
    doc = changed(
        template, set_at(["transforms", "cameras"], {2: {"operations": [operation]}})
    )
    assert validate(doc) == []


@pytest.mark.parametrize("operation", ["flip", "scale_velocity", "scale_coords:fast"])
def test_an_unknown_transform_operation_is_refused(template, operation):
    doc = changed(
        template, set_at(["transforms", "cameras"], {1: {"operations": [operation]}})
    )
    assert issue_at(validate(doc), "transforms.cameras.1.operations[0]") is not None


def test_the_video_can_be_made_from_instantaneous_statistics(template):
    assert (
        validate(changed(template, set_at(["video", "data_source"], "inst_stats")))
        == []
    )


@pytest.mark.parametrize("limit", ["", "0.5", -2, 1.5])
def test_a_video_colour_limit_is_blank_or_a_number(template, limit):
    assert validate(changed(template, set_at(["video", "lower"], limit))) == []


def test_a_video_colour_limit_that_is_not_a_number_is_refused(template):
    doc = changed(template, set_at(["video", "upper"], "auto"))
    assert issue_at(validate(doc), "video.upper") is not None


@pytest.mark.parametrize("resolution", ["native", "1080p", "4k", [720, 1280]])
def test_each_video_resolution_is_accepted(template, resolution):
    assert (
        validate(changed(template, set_at(["video", "resolution"], resolution))) == []
    )


def test_an_unknown_video_resolution_is_refused(template):
    doc = changed(template, set_at(["video", "resolution"], "720p"))
    assert issue_at(validate(doc), "video.resolution") is not None


@pytest.mark.parametrize("memory", ["12GB", "512 MB", "4GiB", "100M", "1e9"])
def test_a_dask_memory_limit_in_dask_byte_form_is_accepted(template, memory):
    doc = changed(template, set_at(["processing", "dask_memory_limit"], memory))
    assert validate(doc) == []


def test_a_dask_memory_limit_dask_cannot_read_is_refused(template):
    doc = changed(template, set_at(["processing", "dask_memory_limit"], "lots"))
    assert issue_at(validate(doc), "processing.dask_memory_limit") is not None


# --------------------------------------------------------------------------- whole document


def test_every_issue_is_reported_at_once(template):
    def three_faults(doc):
        doc["batches"]["size"] = "10"
        doc["masking"]["mode"] = "rect"
        doc["logging"]["levle"] = "INFO"

    paths = {i.path for i in validate(changed(template, three_faults))}
    assert {"batches.size", "masking.mode", "logging.levle"} <= paths


@pytest.mark.parametrize(
    "path, written, quoted",
    [
        (["video", "fps"], "30", True),
        (["video", "fps"], "thirty", False),
        (["processing", "debug"], "false", True),
        (["processing", "debug"], "nope", False),
        (["outlier_detection", "methods", 0, "threshold"], "0.2", True),
    ],
)
def test_the_quoting_hint_appears_only_for_a_quoted_value(
    template, path, written, quoted
):
    hit = issue_at(
        validate(changed(template, set_at(path, written))),
        ".".join(f"{p}" if isinstance(p, str) else f"[{p}]" for p in path).replace(
            ".[", "["
        ),
    )
    assert hit is not None and ("quoted in YAML" in hit.hint) is quoted


def test_sections_the_run_does_not_use_are_checked_too(template):
    doc = changed(template, set_at(["video", "fps"], "thirty"))
    assert issue_at(validate(doc), "video.fps") is not None


def test_a_missing_section_is_one_issue(template):
    issues = validate(changed(template, delete_at(["ensemble_piv"])))
    assert [i.path for i in issues] == ["ensemble_piv"]


def test_a_missing_key_hint_gives_the_value_a_fresh_config_has(template):
    hit = issue_at(
        validate(changed(template, delete_at(["batches", "size"]))), "batches.size"
    )
    assert hit is not None and "10" in hit.hint


@pytest.mark.parametrize("doc", [None, [], "text"], ids=["empty file", "list", "text"])
def test_a_document_that_is_not_a_mapping_is_one_issue(doc):
    issues = validate(doc)
    assert len(issues) == 1 and issues[0].path == "<root>"


# --------------------------------------------------------------------------- normalised document


def test_normalised_document_of_the_template_equals_the_template(template):
    assert normalised_document(template) == {
        **template,
        "images": {**template["images"], "num_loops": 1},
        "statistics": {
            **template["statistics"],
            "workflow": "per_camera",
            "process_cameras": True,
            "process_merged": False,
        },
        "merging": {
            **template["merging"],
            "cameras": None,
            "source_endpoint": "regular",
        },
    }


def test_normalised_document_raises_with_every_issue(template):
    def two_faults(doc):
        doc["batches"]["size"] = 0
        doc["plots"]["fontsize"] = "14"

    with pytest.raises(ConfigRefused) as refused:
        normalised_document(changed(template, two_faults))
    assert {i.path for i in refused.value.issues} == {"batches.size", "plots.fontsize"}
    assert "batches.size" in str(refused.value)


def test_normalised_document_does_not_change_its_input(template):
    doc = changed(template, set_at(["instantaneous_piv", "window_type"], "Gaussian"))
    before = copy.deepcopy(doc)
    normalised_document(doc)
    assert doc == before


@pytest.mark.parametrize(
    "path, written, read",
    [
        (["instantaneous_piv", "window_type"], "Gaussian", "gaussian"),
        (
            ["ensemble_piv", "background_subtraction_method"],
            "Window_Mean",
            "window_mean",
        ),
        (["images", "image_type"], "LaVision_Set", "lavision_set"),
        (["masking", "predictor_fill"], "NEAREST", "nearest"),
        (["calibration", "active"], "Stereo", "stereo"),
        (["infilling", "final_pass", "method"], "Nearest", "nearest"),
        (["ensemble_piv", "type"], ["STD", "Single", "std"], ["std", "single", "std"]),
        (["logging", "level"], "debug", "DEBUG"),
    ],
)
def test_an_enumerated_option_is_accepted_in_any_case_and_folded(
    template, path, written, read
):
    doc = normalised_document(changed(template, set_at(path, written)))
    assert node_at(doc, path) == read


@pytest.mark.parametrize(
    "path, written, read",
    [
        (["outlier_detection", "methods", 0, "type"], "PEAK_MAG", "peak_mag"),
        (
            ["ensemble_outlier_detection", "methods", 0, "type"],
            "Median_2D",
            "median_2d",
        ),
    ],
)
def test_a_post_processing_name_is_accepted_in_any_case(template, path, written, read):
    doc = normalised_document(changed(template, set_at(path, written)))
    assert node_at(doc, path) == read


def test_a_filter_type_is_accepted_in_any_case(template):
    filters = [{"type": "CLAHE", "clip_limit": 2.0, "tile_grid_size": [8, 8]}]
    doc = normalised_document(changed(template, set_at(["filters"], filters)))
    assert doc["filters"][0]["type"] == "clahe"


@pytest.mark.parametrize("grid", [[8, 0], [8], "8x8", 0])
def test_a_clahe_tile_grid_that_is_not_tile_counts_asks_for_rows_then_columns(
    template, grid
):
    """The tile grid is read height first like every size in config.yaml."""
    filters = [{"type": "clahe", "clip_limit": 2.0, "tile_grid_size": grid}]
    hit = issue_at(
        validate(changed(template, set_at(["filters"], filters))),
        "filters[0].tile_grid_size",
    )
    assert hit.message == (
        "must be [rows, columns] of tiles or one whole number of tiles for both "
        f"(1 or more), got {grid!r}"
    )


def test_free_text_keeps_its_case(template):
    doc = normalised_document(changed(template, set_at(["video", "cmap"], "RdBu")))
    assert doc["video"]["cmap"] == "RdBu"


def test_lists_stay_lists_so_the_document_saves_as_plain_yaml(template):
    doc = normalised_document(template)
    assert type(doc["images"]["image_format"]) is list
    assert (
        yaml.safe_load(yaml.dump(doc, default_flow_style=False, sort_keys=False)) == doc
    )


def test_numbers_keep_the_type_they_were_written_with(template):
    doc = normalised_document(template)
    assert doc["outlier_detection"]["methods"][1]["threshold"] == 2
    assert type(doc["outlier_detection"]["methods"][1]["threshold"]) is int


def test_transform_camera_keys_are_read_as_camera_numbers(template):
    cameras = {"2": {"operations": ["flip_ud"]}, 1: {"operations": []}}
    doc = normalised_document(
        changed(template, set_at(["transforms", "cameras"], cameras))
    )
    assert doc["transforms"]["cameras"] == {
        2: {"operations": ["flip_ud"]},
        1: {"operations": []},
    }


def test_an_optional_key_absent_from_the_file_takes_its_one_default(template):
    doc = normalised_document(template)
    assert doc["images"]["num_loops"] == 1
    assert "slurm" not in doc["processing"]
    assert "source" not in doc["calibration"]


def test_slurm_settings_left_out_take_their_defaults(template):
    doc = normalised_document(
        changed(template, set_at(["processing", "slurm"], {"nnodes": 2}))
    )
    assert doc["processing"]["slurm"] == {
        "nnodes": 2,
        "walltime": "01:00:00",
        "memory_limit": "100GB",
        "partition": "normal",
        "interface": "ib0",
        "job_extra": [],
        "prologue": [],
    }


# --------------------------------------------------------------------------- refusal text


def test_refusal_text_for_one_issue_names_it_and_the_manual():
    text = refusal_text([Issue("batches.size", "must be an integer", "got str '10'")])
    lines = text.splitlines()
    assert any(
        "batches.size" in line and "must be an integer" in line for line in lines
    )
    assert MANUAL_URL in text
    assert "clean default config" not in text


def test_refusal_text_above_many_issues_says_start_from_a_clean_default():
    issues = [
        Issue(f"video.k{n}", "unknown key", "") for n in range(MANY_CONFIG_ISSUES + 1)
    ]
    text = refusal_text(issues)
    for issue in issues:
        assert sum(issue.path in line for line in text.splitlines()) == 1
    assert MANUAL_URL in text
    assert "clean default config" in text
    assert "pivtools-cli init" in text
    assert "config.yaml aside" in text


def test_refusal_text_at_exactly_many_issues_has_no_clean_default_line():
    issues = [
        Issue(f"video.k{n}", "unknown key", "") for n in range(MANY_CONFIG_ISSUES)
    ]
    assert "clean default config" not in refusal_text(issues)


def test_config_refused_carries_the_refusal_text():
    issues = [Issue("batches.size", "must be an integer", "")]
    refused = ConfigRefused(issues)
    assert refused.issues == issues
    assert str(refused) == refusal_text(issues)


def test_config_refused_needs_at_least_one_issue():
    with pytest.raises(ValueError):
        ConfigRefused([])


# --------------------------------------------------------------------------- defaults for new entries

ENTRY_METHODS = [
    ("outlier", spec.OUTLIER_METHODS),
    ("infill", spec.INFILL_METHODS),
    ("filter", spec.FILTER_TYPES),
]


@pytest.mark.parametrize(
    "kind, method",
    [(kind, method) for kind, methods in ENTRY_METHODS for method in methods],
)
def test_a_new_entry_prefilled_from_its_defaults_validates(template, kind, method):
    entry = defaults_for(kind, method)
    if kind == "outlier":
        mutate = set_at(["outlier_detection", "methods"], [entry])
    elif kind == "infill":
        mutate = set_at(
            ["ensemble_infilling", "final_pass"], {"enabled": True, **entry}
        )
    else:
        mutate = set_at(["filters"], [entry])
    assert validate(changed(template, mutate)) == []


@pytest.mark.parametrize(
    "kind, method, expected",
    [
        ("outlier", "peak_mag", {"type": "peak_mag", "threshold": 0.2}),
        ("outlier", "sigma", {"type": "sigma", "sigma_threshold": 2.0}),
        (
            "outlier",
            "median_2d",
            {"type": "median_2d", "epsilon": 0.1, "threshold": 2.0, "size": 5},
        ),
        (
            "outlier",
            "div_vort",
            {"type": "div_vort", "div_thresh": None, "vort_thresh": None},
        ),
        ("infill", "nearest", {"method": "nearest", "parameters": {}}),
        ("infill", "harmonic", {"method": "harmonic", "parameters": {}}),
        (
            "infill",
            "knn",
            {
                "method": "knn",
                "parameters": {
                    "n_neighbors": 32,
                    "weights": "distance",
                    "algorithm": "kd_tree",
                },
            },
        ),
        (
            "infill",
            "griddata_linear",
            {"method": "griddata_linear", "parameters": {"method": "linear"}},
        ),
        (
            "infill",
            "rbf_local",
            {
                "method": "rbf_local",
                "parameters": {
                    "neighbors": 64,
                    "kernel": "thin_plate_spline",
                    "epsilon": None,
                    "smoothing": 0.0,
                },
            },
        ),
        ("filter", "time", {"type": "time"}),
        (
            "filter",
            "pod",
            {"type": "pod", "eps_auto_psi": 0.01, "eps_auto_sigma": 0.01},
        ),
        ("filter", "gaussian", {"type": "gaussian", "size": [7, 7], "sigma": 1.0}),
        ("filter", "median", {"type": "median", "size": [5, 5]}),
        ("filter", "norm", {"type": "norm", "size": [7, 7], "max_gain": 1.0}),
        ("filter", "maxnorm", {"type": "maxnorm", "size": [7, 7], "max_gain": 1.0}),
        ("filter", "norm2", {"type": "norm2", "size": [7, 7], "max_gain": 1.0}),
        ("filter", "ssmin", {"type": "ssmin", "size": [7, 7]}),
        ("filter", "meannorm", {"type": "meannorm"}),
        ("filter", "lmax", {"type": "lmax", "size": [7, 7]}),
        ("filter", "invert", {"type": "invert"}),
        (
            "filter",
            "clahe",
            {"type": "clahe", "clip_limit": 2.0, "tile_grid_size": [8, 8]},
        ),
    ],
)
def test_defaults_for_gives_the_dispatch_values(kind, method, expected):
    assert defaults_for(kind, method) == expected


def test_defaults_for_accepts_a_method_in_any_case():
    assert defaults_for("outlier", "Peak_Mag") == {"type": "peak_mag", "threshold": 0.2}


def test_defaults_for_returns_a_fresh_copy():
    first = defaults_for("filter", "gaussian")
    first["size"][0] = 99
    assert defaults_for("filter", "gaussian")["size"] == [7, 7]


@pytest.mark.parametrize(
    "kind, method, named",
    [("outlier", "median", "median_2d"), ("smoothing", "gaussian", "filter")],
)
def test_defaults_for_an_unknown_kind_or_method_names_the_allowed(kind, method, named):
    with pytest.raises(ValueError, match=named):
        defaults_for(kind, method)


# --------------------------------------------------------------------------- one vocabulary


@pytest.mark.parametrize(
    "module, name",
    [
        ("pivtools_core.config", "MASK_RECTANGULAR_SIDES"),
        ("pivtools_core.config", "VIDEO_FRAME_SIZES"),
        ("pivtools_cli.piv.piv_backend.infilling", "INFILL_METHODS"),
        ("pivtools_cli.piv.piv_backend.infilling", "PREDICTOR_FILL_METHODS"),
        ("pivtools_cli.piv.piv_backend.outlier_detection", "OUTLIER_METHODS"),
        ("pivtools_gui.calibration.runio", "CALIBRATION_ACTIVE_METHODS"),
    ],
)
def test_each_reader_uses_the_schema_vocabulary_itself(module, name):
    assert getattr(importlib.import_module(module), name) is getattr(spec, name)


def test_the_warp_kernel_modes_have_one_entry_per_schema_kernel():
    assert tuple(config_module.WARP_KERNEL_MODES) == spec.WARP_KERNELS


def test_the_peak_finder_codes_have_one_entry_per_schema_peak_finder():
    assert tuple(config_module.PEAK_FINDER_CODES) == spec.PEAK_FINDERS


def test_the_transform_vocabulary_matches_the_transform_reader():
    from pivtools_gui.transforms.transform_operations import (
        PARAMETRIC_TRANSFORMS,
        VALID_TRANSFORMATIONS,
    )

    assert set(spec.TRANSFORM_OPERATIONS) | set(
        spec.PARAMETRIC_TRANSFORM_OPERATIONS
    ) == set(VALID_TRANSFORMATIONS)
    assert set(spec.PARAMETRIC_TRANSFORM_OPERATIONS) == set(PARAMETRIC_TRANSFORMS)


# --------------------------------------------------------------------------- rbf shape parameter


def rbf_pass(stage: str, kernel: str, epsilon: Any) -> dict:
    """An rbf_local infill pass with ``kernel`` and ``epsilon``, else its defaults."""
    entry = defaults_for("infill", "rbf_local")
    entry["parameters"].update(kernel=kernel, epsilon=epsilon)
    return {"enabled": True, **entry} if stage == "final_pass" else entry


@pytest.mark.parametrize("section", ["infilling", "ensemble_infilling"])
@pytest.mark.parametrize("stage", ["mid_pass", "final_pass"])
@pytest.mark.parametrize("kernel", spec.RBF_KERNELS_NEEDING_EPSILON)
def test_an_rbf_kernel_needing_a_shape_parameter_is_refused_without_epsilon(
    template, section, stage, kernel
):
    doc = changed(template, set_at([section, stage], rbf_pass(stage, kernel, None)))
    issues = validate(doc)
    hit = issue_at(issues, f"{section}.{stage}.parameters.epsilon")
    assert hit is not None and kernel in hit.message
    assert all(k in hit.hint for k in spec.RBF_KERNELS_NEEDING_EPSILON)
    assert len(issues) == 1


@pytest.mark.parametrize("kernel", spec.RBF_KERNELS_NEEDING_EPSILON)
def test_an_rbf_kernel_needing_a_shape_parameter_is_accepted_with_epsilon(
    template, kernel
):
    stage = "final_pass"
    doc = changed(template, set_at(["infilling", stage], rbf_pass(stage, kernel, 0.5)))
    assert validate(doc) == []


@pytest.mark.parametrize(
    "kernel",
    [k for k in spec.RBF_KERNELS if k not in spec.RBF_KERNELS_NEEDING_EPSILON],
)
def test_a_scale_invariant_rbf_kernel_is_accepted_without_epsilon(template, kernel):
    stage = "mid_pass"
    doc = changed(template, set_at(["infilling", stage], rbf_pass(stage, kernel, None)))
    assert validate(doc) == []


def test_a_validator_takes_its_missing_key_hints_from_the_hook():
    """A schema other than config.yaml's names its own fix for a missing key."""
    from pivtools_core.config_schema.engine import (
        Block,
        Field,
        Validator,
        config_missing_hint,
    )

    schema = Block({"section": Block({"key": Field("int")}), "other": Block({})})
    seen = []

    def hint(spec, path, key, block):
        seen.append((type(spec).__name__, path, key))
        return f"hint for {path}"

    validator = Validator(missing_hint=hint)
    validator.node(schema, {"section": {}}, "")
    assert [(i.path, i.message, i.hint) for i in validator.issues] == [
        ("section.key", "required key is missing", "hint for section.key"),
        ("other", "required section is missing", "hint for other"),
    ]
    assert seen == [("Field", "section.key", "key"), ("Block", "other", "other")]
    plain = Validator()
    plain.node(schema, {"section": {}}, "")
    assert [i.hint for i in plain.issues] == [
        config_missing_hint(
            schema.fields["section"].fields["key"], "section.key", "key", {}
        ),
        config_missing_hint(schema.fields["other"], "other", "other", {}),
    ]
