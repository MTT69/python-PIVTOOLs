"""The test-config helper: a config.yaml built from the template plus overrides.

Tests build their configs through ``fixtures.configs`` so every config the suite
writes passes the schema: the template supplies every required key, a test names
only what it changes, and a misspelt override fails at the helper with the
schema's hint instead of running on a silent default.
"""

from pathlib import Path

import pytest
import yaml
from fixtures.configs import (
    Whole,
    config_document,
    make_refused_test_config,
    make_test_config,
    refused_config_document,
)

from pivtools_core.config import Config
from pivtools_core.config_schema import ConfigRefused, template_document, validate


def _read(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_no_overrides_writes_the_template(tmp_path: Path) -> None:
    """With no overrides the file is the template itself, and it validates clean."""
    path = make_test_config(tmp_path)

    assert path == tmp_path / "config.yaml"
    doc = _read(path)
    assert doc == template_document()
    assert validate(doc) == []


def test_nested_override_changes_only_that_key(tmp_path: Path) -> None:
    """A nested override sets its key; every sibling keeps the template value."""
    path = make_test_config(
        tmp_path,
        {"instantaneous_piv": {"window_type": "square"}, "batches": {"size": 3}},
    )

    doc = _read(path)
    expected = template_document()
    expected["instantaneous_piv"]["window_type"] = "square"
    expected["batches"]["size"] = 3
    assert doc == expected


def test_list_override_replaces_the_whole_list(tmp_path: Path) -> None:
    """A list is replaced, not merged element-wise, as the GUI's update merge does."""
    methods = [{"type": "peak_mag", "threshold": 0.4}]
    doc = config_document({"outlier_detection": {"methods": methods}})

    assert doc["outlier_detection"]["methods"] == methods


def test_misspelt_override_is_refused_with_the_schema_hint(tmp_path: Path) -> None:
    """An override key the schema does not know fails at the helper, naming the path."""
    with pytest.raises(ConfigRefused) as info:
        make_test_config(tmp_path, {"instantaneous_piv": {"window_typ": "square"}})

    paths = [issue.path for issue in info.value.issues]
    assert paths == ["instantaneous_piv.window_typ"]
    assert "window_type" in str(info.value)
    assert not (tmp_path / "config.yaml").exists()


def test_refused_value_is_refused(tmp_path: Path) -> None:
    """A value the schema refuses fails at the helper too, not only an unknown key."""
    with pytest.raises(ConfigRefused) as info:
        config_document({"instantaneous_piv": {"window_type": "hann"}})

    assert [issue.path for issue in info.value.issues] == [
        "instantaneous_piv.window_type"
    ]


def test_optional_key_outside_the_template_is_accepted() -> None:
    """A key the schema allows but the template leaves out can be set."""
    doc = config_document(
        {"statistics": {"workflow": "per_camera"}, "merging": {"cameras": [1]}}
    )

    assert doc["statistics"]["workflow"] == "per_camera"
    assert doc["merging"]["cameras"] == [1]
    assert validate(doc) == []


def test_keyed_entries_are_accepted() -> None:
    """Entry keys of a keyed block (transform cameras) are not template keys."""
    doc = config_document({"transforms": {"cameras": {1: {"operations": ["flip_ud"]}}}})

    assert doc["transforms"]["cameras"] == {1: {"operations": ["flip_ud"]}}


def test_overrides_are_copied_not_aliased() -> None:
    """Mutating the returned document leaves the caller's overrides untouched."""
    overrides = {"instantaneous_piv": {"runs": [4]}}
    doc = config_document(overrides)
    doc["instantaneous_piv"]["runs"].append(3)

    assert overrides == {"instantaneous_piv": {"runs": [4]}}


def test_config_loads_the_written_file(tmp_path: Path) -> None:
    """Config reads the helper's file with the overridden values."""
    source = tmp_path / "source"
    base = tmp_path / "base"
    path = make_test_config(
        tmp_path,
        {"paths": {"source_paths": [str(source)], "base_paths": [str(base)]}},
    )

    cfg = Config(path=str(path))

    assert [Path(p) for p in cfg.source_paths] == [source]
    assert [Path(p) for p in cfg.base_paths] == [base]


def test_refused_values_are_the_only_issues(tmp_path: Path) -> None:
    """A refusal test's config: the template, valid overrides, then one bad value."""
    path = make_refused_test_config(
        tmp_path,
        {"masking": {"enabled": True, "mode": "rectangular"}},
        {"masking": {"rectangular": {"top": -4}}},
    )

    doc = _read(path)
    assert doc["masking"]["enabled"] is True
    assert doc["masking"]["rectangular"]["top"] == -4
    assert [issue.path for issue in validate(doc)] == ["masking.rectangular.top"]


def test_a_refused_value_may_replace_a_whole_block() -> None:
    """A non-mapping refused value replaces the block; its issue sits at the block."""
    doc = refused_config_document(None, {"masking": {"rectangular": None}})

    assert [issue.path for issue in validate(doc)] == ["masking.rectangular"]


def test_a_whole_refused_mapping_is_set_as_written_not_merged() -> None:
    """A partial block marked whole loses the template keys it leaves out; every
    issue lies under the marked key."""
    doc = refused_config_document(
        None, {"masking": {"rectangular": Whole({"top": 16})}}
    )

    assert doc["masking"]["rectangular"] == {"top": 16}
    assert sorted(issue.path for issue in validate(doc)) == [
        "masking.rectangular.bottom",
        "masking.rectangular.left",
        "masking.rectangular.right",
    ]


def test_a_whole_mapping_under_an_unknown_key_is_one_issue_at_that_key() -> None:
    """A stale key whose value is a mapping is refused as the key, not its contents."""
    doc = refused_config_document(
        None, {"calibration": {"dotboard": Whole({"dot_spacing_mm": 15.0})}}
    )

    assert [issue.path for issue in validate(doc)] == ["calibration.dotboard"]


def test_a_whole_value_is_copied_not_aliased() -> None:
    rect = {"top": 16}
    doc = refused_config_document(None, {"masking": {"rectangular": Whole(rect)}})
    doc["masking"]["rectangular"]["top"] = 1

    assert rect == {"top": 16}


def test_a_refused_value_the_schema_accepts_is_an_error() -> None:
    """A refusal test whose value passes the schema would test nothing."""
    with pytest.raises(ValueError, match="pass the config schema"):
        refused_config_document(None, {"masking": {"rectangular": {"top": 4}}})


def test_an_issue_outside_the_refused_keys_is_an_error() -> None:
    """Infill method knn without its parameters: the issues sit beside the key set."""
    with pytest.raises(ValueError, match="outside the refused keys") as info:
        refused_config_document(None, {"infilling": {"mid_pass": {"method": "knn"}}})

    assert "infilling.mid_pass.parameters.n_neighbors" in str(info.value)


def test_invalid_overrides_of_a_refused_config_are_refused(tmp_path: Path) -> None:
    """The valid part is checked before the refused values go on, and nothing is written."""
    with pytest.raises(ConfigRefused) as info:
        make_refused_test_config(
            tmp_path,
            {"masking": {"mod": "rectangular"}},
            {"masking": {"rectangular": {"top": -4}}},
        )

    assert [issue.path for issue in info.value.issues] == ["masking.mod"]
    assert not (tmp_path / "config.yaml").exists()
