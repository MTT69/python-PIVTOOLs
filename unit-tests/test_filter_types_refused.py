"""An unknown preprocessing filter type refuses the run when the config is read.

A misspelt ``filters`` entry used to be skipped with a log warning, so the run
went ahead on unfiltered images. The ``Config.filters`` read refuses it, naming
the entry and the allowed types, and validation reports it for either pipeline
before any output folder is touched. The filter pipeline itself refuses one it
is handed directly (the GUI preview routes), rather than skipping it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_mask_refusals import _make_config

from pivtools_cli.processing.dask_pipeline import apply_all_filters_slim
from pivtools_core.config import ACTIVE_PATHS_ENV, FILTER_TYPES, OUTLIER_METHODS
from pivtools_core.validation import validate_config

NO_MASKING = {"enabled": False, "mode": "file"}


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.delenv(ACTIVE_PATHS_ENV, raising=False)
    cfg = _make_config(tmp_path, NO_MASKING)
    cfg.data["ensemble_piv"] = {"window_size": [[32, 32]], "overlap": [50]}
    return cfg


def test_every_known_filter_type_is_accepted(rig):
    rig.data["filters"] = [{"type": t} for t in FILTER_TYPES]
    assert [f["type"] for f in rig.filters] == list(FILTER_TYPES)


def test_an_unknown_filter_type_is_refused_naming_the_entry(rig):
    rig.data["filters"] = [{"type": "gaussian"}, {"type": "blur"}]
    with pytest.raises(ValueError, match=r"filters\[1\]\.type 'blur'") as info:
        rig.filters  # noqa: B018 read for its refusal
    assert "gaussian" in str(info.value) and "pod" in str(info.value)


def test_a_filter_with_no_type_is_refused(rig):
    rig.data["filters"] = [{"size": [5, 5]}]
    with pytest.raises(ValueError, match=r"filters\[0\]"):
        rig.filters  # noqa: B018 read for its refusal


@pytest.mark.parametrize("mode", ["instantaneous", "ensemble"])
def test_validation_refuses_an_unknown_filter_for_either_pipeline(rig, mode):
    assert validate_config(rig, (mode,))[0], "the rig must validate before the edit"
    rig.data["filters"] = [{"type": "blur"}]
    valid, message, _ = validate_config(rig, (mode,))
    assert not valid
    assert "filters[0].type 'blur'" in message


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


@pytest.mark.parametrize(
    ("mode", "section"),
    [
        ("instantaneous", "outlier_detection"),
        ("ensemble", "ensemble_outlier_detection"),
    ],
)
def test_an_unknown_outlier_method_is_refused_by_validation(rig, mode, section):
    assert validate_config(rig, (mode,))[0], "the rig must validate before the edit"
    rig.data[section] = {"methods": [{"type": "median_2d"}, {"type": "median2d"}]}
    valid, message, _ = validate_config(rig, (mode,))
    assert not valid
    assert f"{section}.methods[1].type 'median2d'" in message
    assert "median_2d" in message


def test_a_known_outlier_method_list_reads_back(rig):
    rig.data["outlier_detection"] = {"methods": [{"type": t} for t in OUTLIER_METHODS]}
    assert [m["type"] for m in rig.outlier_detection_methods] == list(OUTLIER_METHODS)
