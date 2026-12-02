"""Names and keys an older config.yaml carried are refused when ``Config`` reads it.

Nothing renames or strips them on the way in or out: an old statistics name, a
calibration key from before the per-source settings sidecar, or an overlap list
whose length matches no pass count stops the read with the key and the fix.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from fixtures.configs import make_test_config, refused_config_document

from pivtools_core.config import Config
from pivtools_core.config_schema import ConfigRefused
from pivtools_core.config_schema.spec import STATISTICS_METHODS
from pivtools_gui.vector_statistics.instantaneous_statistics import (
    VectorStatisticsProcessor,
)


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run in ``tmp_path`` so the template's relative log file lands there."""
    monkeypatch.chdir(tmp_path)


def _write(tmp_path: Path, doc: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return path


def _refusal(path: Path) -> ConfigRefused:
    with pytest.raises(ConfigRefused) as caught:
        Config(str(path))
    return caught.value


# ------------------------------------------------------------------ statistics names

OLD_STATISTICS_NAMES = [
    ("reynolds_stress", "mean_stresses"),
    ("normal_stress", "mean_stresses"),
    ("inst_fluctuations", "inst_stresses"),
]


@pytest.mark.parametrize(("old", "new"), OLD_STATISTICS_NAMES)
def test_an_old_statistics_name_is_refused_naming_its_replacement(
    tmp_path: Path, old: str, new: str
) -> None:
    doc = refused_config_document(
        None, {"statistics": {"enabled_methods": {old: True}}}
    )

    refusal = _refusal(_write(tmp_path, doc))

    assert [issue.path for issue in refusal.issues] == [
        f"statistics.enabled_methods.{old}"
    ]
    assert new in str(refusal)


def test_the_statistics_selection_reads_back_exactly_as_written(
    tmp_path: Path,
) -> None:
    """No name is added, removed or merged when the statistics block is read."""
    methods = {name: index % 2 == 0 for index, name in enumerate(STATISTICS_METHODS)}
    path = make_test_config(tmp_path, {"statistics": {"enabled_methods": methods}})

    cfg = Config(str(path))

    assert cfg.statistics_enabled_methods == methods
    assert cfg.statistics_enabled_list == [n for n, on in methods.items() if on]


def test_the_processor_knows_exactly_the_config_statistics_names() -> None:
    """The statistics route saves every name the processor knows into
    ``statistics.enabled_methods``, so the two must be the same names: an extra
    one would make the saved config refused at its next read."""
    assert set(VectorStatisticsProcessor.VALID_STATISTICS) == set(STATISTICS_METHODS)


# ------------------------------------------------------------------ calibration keys

# Keys the calibration block held before calibration state moved to each source's
# settings sidecar.
STALE_CALIBRATION_KEYS = {
    "image_format": "calib%05d.tif",
    "dt": 0.004,
    "num_images": 10,
}


@pytest.mark.parametrize("key", sorted(STALE_CALIBRATION_KEYS))
def test_a_stale_calibration_key_is_refused_at_read(tmp_path: Path, key: str) -> None:
    doc = refused_config_document(
        None, {"calibration": {key: STALE_CALIBRATION_KEYS[key]}}
    )

    refusal = _refusal(_write(tmp_path, doc))

    assert [issue.path for issue in refusal.issues] == [f"calibration.{key}"]


# ------------------------------------------------------------------ overlap per pass


@pytest.mark.parametrize(
    "overlap",
    [[50, 50, 50, 50], [75], [62.5, 50, 25, 0]],
    ids=["one-per-pass", "one-for-all", "decimal-per-pass"],
)
def test_an_instantaneous_overlap_per_pass_or_for_all_is_accepted(
    tmp_path: Path, overlap: list
) -> None:
    path = make_test_config(tmp_path, {"instantaneous_piv": {"overlap": overlap}})

    cfg = Config(str(path))

    assert cfg.overlap == (overlap * 4 if len(overlap) == 1 else overlap)


@pytest.mark.parametrize("overlap", [[50, 50], [50, 50, 50], [50] * 5])
def test_an_instantaneous_overlap_of_another_length_is_refused(
    tmp_path: Path, overlap: list
) -> None:
    """The template has four passes: two, three or five overlaps fit none of them."""
    doc = refused_config_document(None, {"instantaneous_piv": {"overlap": overlap}})

    refusal = _refusal(_write(tmp_path, doc))

    assert [issue.path for issue in refusal.issues] == ["instantaneous_piv.overlap"]
    assert f"{len(overlap)} entries for 4 passes" in str(refusal)
