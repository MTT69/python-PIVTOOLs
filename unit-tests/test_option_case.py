"""Enumerated option names are accepted in any capitalisation.

A hand-edited config may write ``Gaussian`` or ``LANCZOS4``. Each enumerated value
is lower-cased once, when the config file is read, so every check and dispatch
downstream sees the lower-case name. A removed name is refused whatever its case.
"""

from pathlib import Path

import pytest
import yaml

from pivtools_core.config import Config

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
    "calibration": {"active": "Stereo_Dotboard"},
    "infilling": {
        "mid_pass": {"method": "Nearest"},
        "final_pass": {"method": "Harmonic"},
    },
    "ensemble_infilling": {
        "mid_pass": {"method": "KNN"},
        "final_pass": {"method": "Griddata_Linear"},
    },
    "filters": [{"type": "Gaussian", "size": [7, 7]}, {"type": "POD"}],
    "outlier_detection": {"methods": [{"type": "Median_2D", "threshold": 2}]},
    "ensemble_outlier_detection": {"methods": [{"type": "Sigma"}]},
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
    "active_calibration_method": "stereo_dotboard",
}


def _write(tmp_path: Path, data: dict) -> Config:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return Config(str(path))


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


@pytest.mark.parametrize(
    ("section", "key", "value", "prop"),
    [
        ("instantaneous_piv", "window_type", "Blackman", "window_type"),
        ("ensemble_piv", "window_type", "GaussianTop", "ensemble_window_type"),
        (
            "instantaneous_piv",
            "image_warp_interpolation",
            "Lanczos",
            "instantaneous_image_warp_interpolation",
        ),
    ],
)
def test_removed_name_is_refused_in_any_case(tmp_path, section, key, value, prop):
    data = {section: {key: value}}
    if section == "ensemble_piv":
        data[section].update(window_size=[[32, 32]], overlap=[50])
    cfg = _write(tmp_path, data)
    with pytest.raises(ValueError, match=f"{section}.{key} '{value.lower()}'"):
        getattr(cfg, prop)


def test_removed_infill_name_is_refused_in_any_case(tmp_path):
    cfg = _write(tmp_path, {"infilling": {"final_pass": {"method": "BiHarmonic"}}})
    with pytest.raises(ValueError, match="infilling.final_pass.method 'biharmonic'"):
        cfg.infilling_final_pass


@pytest.mark.parametrize(
    ("written", "read", "container"),
    [
        ("Cine", "cine", True),
        ("LaVision_Set", "lavision_set", True),
        ("PIVRAW", "pivraw", True),
        ("Standard", "standard", False),
    ],
)
def test_image_type_reads_as_lower_case(tmp_path, written, read, container):
    cfg = _write(
        tmp_path, {"images": {"image_type": written, "image_format": ["run.x"]}}
    )
    assert cfg.image_type == read
    assert cfg.is_container_format is container
