"""``Config()`` checks the whole file against the schema when it reads it.

A refused file raises :class:`ConfigRefused` carrying every problem at once, so
a value the code used to read silently (a misspelt parameter, a quoted
``"false"``, a parameter another infill method takes) stops the read instead of
running. A YAML syntax error raises one line naming the file, line and column.
``Config.data`` is the schema's normalised document of the file.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml
from fixtures.configs import config_document

from pivtools_core.config import Config, ConfigSyntaxError
from pivtools_core.config_schema import ConfigRefused, normalised_document


@pytest.fixture(autouse=True)
def _log_in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run in ``tmp_path`` so the template's relative log file lands there."""
    monkeypatch.chdir(tmp_path)


def _write(tmp_path: Path, doc: Any) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return path


def _set(doc: dict, dotted: str, value: Any) -> dict:
    out = copy.deepcopy(doc)
    node = out
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node[part]
    node[parts[-1]] = value
    return out


def _refusal(path: Path) -> ConfigRefused:
    with pytest.raises(ConfigRefused) as caught:
        Config(str(path))
    return caught.value


def _under(issue_path: str, prefix: str) -> bool:
    return issue_path == prefix or issue_path.startswith((prefix + ".", prefix + "["))


# --------------------------------------------------------------------------- every issue


def test_a_refused_file_lists_every_issue_at_once(tmp_path: Path) -> None:
    doc = config_document()
    doc["outlier_detection"]["methods"] = [{"type": "peak_mag", "treshold": 0.2}]
    doc["masking"]["enabled"] = "false"
    doc["instantaneous_piv"]["window_type"] = "blackman"

    refusal = _refusal(_write(tmp_path, doc))

    paths = [issue.path for issue in refusal.issues]
    assert any(_under(p, "outlier_detection.methods[0]") for p in paths)
    assert "masking.enabled" in paths
    assert "instantaneous_piv.window_type" in paths
    for path in paths:
        assert path in str(refusal)


def test_an_empty_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("", encoding="utf-8")

    assert _refusal(path).issues


# --------------------------------------------------------------------------- silent values

# Booleans a quoted "false" (a YAML string, truthy in Python) used to switch on.
QUOTED_BOOL_KEYS = [
    "masking.enabled",
    "outlier_detection.enabled",
    "ensemble_outlier_detection.enabled",
    "ensemble_piv.gradient_correction",
    "ensemble_piv.envelope_divide",
    "ensemble_piv.predictor_smoothing",
    "instantaneous_piv.predictor_smoothing",
    "instantaneous_piv.secondary_peak",
    "preprocessing.gain_normalisation",
    "processing.dask_nanny",
]


@pytest.mark.parametrize("key", QUOTED_BOOL_KEYS)
def test_a_quoted_false_is_refused_at_read(tmp_path: Path, key: str) -> None:
    refusal = _refusal(_write(tmp_path, _set(config_document(), key, "false")))

    assert [issue.path for issue in refusal.issues] == [key]


def test_an_infill_pass_without_a_method_is_refused_at_read(tmp_path: Path) -> None:
    doc = config_document()
    del doc["infilling"]["final_pass"]["method"]

    refusal = _refusal(_write(tmp_path, doc))

    assert all(_under(i.path, "infilling.final_pass") for i in refusal.issues)


BAD_OUTLIER_METHODS = [
    pytest.param([{"type": "median"}], id="unknown-type"),
    pytest.param([{"threshold": 2.0}], id="missing-type"),
    pytest.param([{"type": "peak_mag", "treshold": 0.2}], id="misspelt-parameter"),
    pytest.param([{"type": "peak_mag", "threshold": "0.2"}], id="string-threshold"),
    pytest.param(
        [{"type": "median_2d", "epsilon": 0.1, "threshold": -1, "size": 5}],
        id="negative-threshold",
    ),
    pytest.param(
        [{"type": "median_2d", "epsilon": 0.1, "threshold": 2.0, "size": 4}],
        id="even-size",
    ),
]


@pytest.mark.parametrize("methods", BAD_OUTLIER_METHODS)
def test_a_bad_outlier_test_is_refused_at_read(tmp_path: Path, methods: list) -> None:
    doc = _set(config_document(), "outlier_detection.methods", methods)

    refusal = _refusal(_write(tmp_path, doc))

    assert all(_under(i.path, "outlier_detection.methods") for i in refusal.issues)


BAD_INFILL_BLOCKS = [
    pytest.param(
        {"enabled": True, "method": "cubic", "parameters": {}}, id="unknown-method"
    ),
    pytest.param(
        {
            "enabled": True,
            "method": "knn",
            "parameters": {
                "n_neighbors": -3,
                "weights": "distance",
                "algorithm": "kd_tree",
            },
        },
        id="negative-neighbours",
    ),
    pytest.param(
        {
            "enabled": True,
            "method": "knn",
            "parameters": {
                "n_neighbours": 32,
                "weights": "distance",
                "algorithm": "kd_tree",
            },
        },
        id="misspelt-parameter",
    ),
    pytest.param(
        {"enabled": True, "method": "harmonic", "parameters": {"n_neighbors": 32}},
        id="leftover-parameter-of-another-method",
    ),
]


@pytest.mark.parametrize("block", BAD_INFILL_BLOCKS)
def test_a_bad_infill_pass_is_refused_at_read(tmp_path: Path, block: dict) -> None:
    doc = _set(config_document(), "infilling.final_pass", block)

    refusal = _refusal(_write(tmp_path, doc))

    assert all(_under(i.path, "infilling.final_pass") for i in refusal.issues)


# --------------------------------------------------------------------------- YAML syntax

BROKEN_LINE = 3
BROKEN_COLUMN = 10  # the ':' after 'a', 1-based


def test_a_yaml_syntax_error_is_one_line_naming_file_line_and_column(
    tmp_path: Path,
) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("paths:\n  camera_count: 1\nimages: a: b\n", encoding="utf-8")

    with pytest.raises(ConfigSyntaxError) as caught:
        Config(str(path))

    message = str(caught.value)
    assert "\n" not in message
    assert str(path) in message
    assert f"line {BROKEN_LINE}, column {BROKEN_COLUMN}" in message


def test_a_yaml_syntax_error_is_a_refused_config(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("images: [unclosed\n", encoding="utf-8")

    refusal = _refusal(path)

    assert len(refusal.issues) == 1


# --------------------------------------------------------------------------- data


def test_config_data_is_the_normalised_document_of_the_file(tmp_path: Path) -> None:
    doc = config_document()
    doc["instantaneous_piv"]["window_type"] = "Gaussian"
    doc["infilling"]["mid_pass"]["method"] = "NEAREST"
    doc["logging"]["level"] = "info"
    path = _write(tmp_path, doc)

    cfg = Config(str(path))

    on_disk = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert cfg.data == normalised_document(on_disk)
    assert cfg.data["instantaneous_piv"]["window_type"] == "gaussian"
    assert cfg.data["infilling"]["mid_pass"]["method"] == "nearest"
    assert cfg.data["logging"]["level"] == "INFO"
    assert cfg.data["images"]["num_loops"] == 1


def test_a_hand_typed_e_notation_number_is_refused_naming_how_to_write_it(
    tmp_path: Path,
) -> None:
    """``threshold: 2e-1`` typed in config.yaml is text to YAML 1.1 (it needs a
    decimal point and a signed exponent): refused, with the spelling it reads."""
    marker = 0.123456789
    doc = config_document()
    doc["outlier_detection"]["methods"] = [{"type": "peak_mag", "threshold": marker}]
    path = _write(tmp_path, doc)
    text = path.read_text(encoding="utf-8")
    assert text.count(repr(marker)) == 1
    path.write_text(text.replace(repr(marker), "2e-1"), encoding="utf-8")

    refusal = _refusal(path)

    assert [str(issue) for issue in refusal.issues] == [
        "outlier_detection.methods[0].threshold: must be a finite number, "
        "got str '2e-1' (YAML reads it as text: write 2.0e-1)"
    ]
