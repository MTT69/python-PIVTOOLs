"""An unknown preprocessing filter type refuses the run when the config is read.

A misspelt ``filters`` entry used to be skipped with a log warning, so the run
went ahead on unfiltered images. The schema refuses it when config.yaml is read,
naming the entry and the allowed types, as it does a misspelt outlier test. The
filter pipeline itself refuses one it is handed directly (the GUI preview
routes), rather than skipping it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixtures.configs import make_refused_test_config
from fixtures.refusals import issues_at_read
from test_mask_refusals import _make_config

from pivtools_cli.processing.dask_pipeline import apply_all_filters_slim
from pivtools_core.config import ACTIVE_PATHS_ENV
from pivtools_core.config_schema import defaults_for
from pivtools_core.config_schema.spec import FILTER_TYPES, OUTLIER_METHODS

NO_MASKING = {"enabled": False, "mode": "file"}


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.delenv(ACTIVE_PATHS_ENV, raising=False)
    return _make_config(tmp_path, NO_MASKING)


def test_every_known_filter_type_is_accepted(rig):
    rig.data["filters"] = [defaults_for("filter", t) for t in FILTER_TYPES]
    assert [f["type"] for f in rig.filters] == list(FILTER_TYPES)


def _refused_at_read(tmp_path, refused: dict) -> list:
    """The issues of the template config with ``refused`` merged in, read."""
    return issues_at_read(make_refused_test_config(tmp_path, None, refused))


def test_an_unknown_filter_type_is_refused_naming_the_entry(tmp_path):
    filters = [defaults_for("filter", "gaussian"), {"type": "blur"}]
    [issue] = _refused_at_read(tmp_path, {"filters": filters})
    assert issue.path == "filters[1].type"
    assert "'blur'" in issue.message
    assert "gaussian" in issue.message and "pod" in issue.message


def test_a_filter_with_no_type_is_refused(tmp_path):
    [issue] = _refused_at_read(tmp_path, {"filters": [{"size": [5, 5]}]})
    assert issue.path == "filters[0].type"


def test_the_filter_pipeline_refuses_an_unknown_type_it_is_handed():
    block = np.ones((1, 2, 8, 8), dtype=np.float32)
    with pytest.raises(ValueError, match="'blur'"):
        apply_all_filters_slim(block, filter_specs=[{"type": "blur"}])


def test_the_filter_pipeline_refuses_a_block_that_is_not_four_dimensional():
    """Returned unfiltered and unmasked, it would be correlated as if filtered."""
    with pytest.raises(ValueError, match="3-D"):
        apply_all_filters_slim(
            np.ones((2, 8, 8), dtype=np.float32), filter_specs=[{"type": "gaussian"}]
        )


@pytest.mark.parametrize("section", ["outlier_detection", "ensemble_outlier_detection"])
def test_an_unknown_outlier_method_is_refused_at_read(tmp_path, section):
    methods = [defaults_for("outlier", "median_2d"), {"type": "median2d"}]
    [issue] = _refused_at_read(tmp_path, {section: {"methods": methods}})
    assert issue.path == f"{section}.methods[1].type"
    assert "'median2d'" in issue.message and "median_2d" in issue.message


def test_a_known_outlier_method_list_reads_back(rig):
    rig.data["outlier_detection"]["methods"] = [
        defaults_for("outlier", t) for t in OUTLIER_METHODS
    ]
    assert [m["type"] for m in rig.outlier_detection_methods] == list(OUTLIER_METHODS)
