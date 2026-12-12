"""Enumerated option names are accepted in any capitalisation.

A hand-edited config may write ``Gaussian`` or ``LANCZOS4``. Each enumerated value
is lower-cased once, when the config file is read, so every check and dispatch
downstream sees the lower-case name. A removed name is refused whatever its case.
"""

from pathlib import Path

import pytest
from fixtures.configs import make_refused_test_config, make_test_config
from fixtures.refusals import issues_at_read

from pivtools_core.config import Config
from pivtools_core.config_schema import Issue, defaults_for
from pivtools_core.config_schema.spec import PIVRAW_IMAGE_FORMAT


def _entry(kind: str, name: str) -> dict:
    """A complete new outlier, infill or filter entry whose name is written ``name``."""
    entry = defaults_for(kind, name)
    entry["method" if kind == "infill" else "type"] = name
    return entry


# Every enumerated option, written in mixed case, with the value its Config
# property returns once read.
MIXED_CASE_CONFIG = {
    "instantaneous_piv": {
        "window_type": "Gaussian",
        "image_warp_interpolation": "LANCZOS4",
        "peak_finder": "Gauss5",
        "peak_fit_impl": "Scalar",
        "save_mode": "Full",
    },
    "ensemble_piv": {
        "window_size": [[32, 32], [16, 16]],
        "overlap": [50],
        "runs": [1, 2],
        "window_type": "Square",
        "image_warp_interpolation": "Cubic",
        "background_subtraction_method": "Correlation+Window_Mean",
        "fit_method": "KSpace",
        "kspace_shape": "KX4+KY4",
        "kspace_floor": "Flat",
        "type": ["Std", "SINGLE"],
    },
    "processing": {"cluster_type": "Local", "backend": "CPU"},
    "masking": {"mode": "Rectangular", "predictor_fill": "Nearest"},
    "calibration": {"active": "Stereo"},
    "infilling": {
        "mid_pass": {"method": "Nearest"},
        "final_pass": {"method": "Harmonic"},
    },
    "ensemble_infilling": {
        "mid_pass": _entry("infill", "KNN"),
        "final_pass": _entry("infill", "Griddata_Linear"),
    },
    "filters": [_entry("filter", "Gaussian"), _entry("filter", "POD")],
    "outlier_detection": {"methods": [_entry("outlier", "Median_2D")]},
    "ensemble_outlier_detection": {"methods": [_entry("outlier", "Sigma")]},
}

EXPECTED = {
    "window_type": "gaussian",
    "instantaneous_image_warp_interpolation": "lanczos4",
    "peak_finder": 5,
    "peak_fit_impl": "scalar",
    "instantaneous_save_mode": "full",
    "ensemble_window_type": "square",
    "ensemble_image_warp_interpolation": "cubic",
    "ensemble_background_subtraction_method": "correlation+window_mean",
    "ensemble_fit_method": "kspace",
    "ensemble_kspace_shape": "kx4+ky4",
    "ensemble_kspace_floor": "flat",
    "ensemble_type": ["std", "single"],
    "cluster_type": "local",
    "backend": "cpu",
    "mask_mode": "rectangular",
    "masking_predictor_fill": "nearest",
    "active_calibration_method": "stereo",
}


def _write(tmp_path: Path, overrides: dict) -> Config:
    """The template config with ``overrides``, read back."""
    return Config(str(make_test_config(tmp_path, overrides)))


def _refused_at_read(tmp_path: Path, keys: tuple, value: str) -> Issue:
    """The one issue of the template config with ``value`` at ``keys``, read."""
    refused: dict = {keys[-1]: value}
    for key in reversed(keys[:-1]):
        refused = {key: refused}
    issues = issues_at_read(make_refused_test_config(tmp_path, None, refused))
    assert [issue.path for issue in issues] == [".".join(keys)]
    return issues[0]


@pytest.fixture
def mixed(tmp_path: Path) -> Config:
    return _write(tmp_path, MIXED_CASE_CONFIG)


@pytest.mark.parametrize(("prop", "expected"), sorted(EXPECTED.items()))
def test_mixed_case_option_reads_as_lower_case(mixed, prop, expected):
    assert getattr(mixed, prop) == expected


def test_mixed_case_infill_methods_are_accepted(mixed):
    assert mixed.infilling_mid_pass["method"] == "nearest"
    assert mixed.infilling_final_pass["method"] == "harmonic"
    assert mixed.ensemble_infilling_mid_pass["method"] == "knn"
    assert mixed.ensemble_infilling_final_pass["method"] == "griddata_linear"


def test_mixed_case_filter_and_outlier_types_are_accepted(mixed):
    assert [f["type"] for f in mixed.filters] == ["gaussian", "pod"]
    assert [m["type"] for m in mixed.outlier_detection_methods] == ["median_2d"]
    assert [m["type"] for m in mixed.ensemble_outlier_detection_methods] == ["sigma"]


def test_free_text_values_keep_their_case(tmp_path):
    """Only enumerated names are folded: paths and colour maps are case-sensitive."""
    cfg = _write(
        tmp_path,
        {
            "paths": {"source_paths": ["D:/Data/RunA"], "base_paths": ["D:/Out/B"]},
            "video": {"cmap": "RdBu_r"},
        },
    )
    assert cfg.data["paths"]["source_paths"] == ["D:/Data/RunA"]
    assert cfg.video_cmap == "RdBu_r"


# The hint is the removal's own reason, so a match proves the mixed-case value was
# recognised as the removed name rather than refused as an unknown word.
@pytest.mark.parametrize(
    ("section", "key", "value", "hint"),
    [
        ("instantaneous_piv", "window_type", "Blackman", "removed:"),
        ("ensemble_piv", "window_type", "GaussianTop", "removed:"),
        ("instantaneous_piv", "image_warp_interpolation", "Lanczos", "'lanczos3'"),
    ],
)
def test_removed_name_is_refused_in_any_case(tmp_path, section, key, value, hint):
    issue = _refused_at_read(tmp_path, (section, key), value)
    assert hint in issue.hint


def test_removed_infill_name_is_refused_in_any_case(tmp_path):
    issue = _refused_at_read(
        tmp_path, ("infilling", "final_pass", "method"), "BiHarmonic"
    )
    assert "removed:" in issue.hint and "'harmonic'" in issue.hint


@pytest.mark.parametrize(
    ("written", "read", "container", "pattern"),
    [
        ("Cine", "cine", True, "B%05d.x"),
        ("LaVision_Set", "lavision_set", True, "B%05d.x"),
        ("PIVRAW", "pivraw", True, PIVRAW_IMAGE_FORMAT),
        ("Standard", "standard", False, "B%05d.x"),
        ("LaVision_IM7", "lavision_im7", False, "B%05d.x"),
    ],
)
def test_image_type_reads_as_lower_case(tmp_path, written, read, container, pattern):
    """The image type alone decides a container. An .im7 is one file per
    timestamp, so not a container, whether or not its pattern holds a ``%``.
    A .pivraw run is read only with its fixed pattern."""
    cfg = _write(
        tmp_path, {"images": {"image_type": written, "image_format": [pattern]}}
    )
    assert cfg.image_type == read
    assert cfg.is_container_format is container
