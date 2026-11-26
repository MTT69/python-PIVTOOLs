"""Ensemble PIV reads its own window settings, never the instantaneous ones.

An ensemble config without ``ensemble_piv.window_size`` or ``ensemble_piv.overlap``
raises naming the key. Taking the instantaneous values in their place would also
leave the ensemble run manifest's config hash blind to the keys that decided the
run, since the ensemble hash covers ``ensemble_piv`` and not ``instantaneous_piv``.
"""

from __future__ import annotations

import pytest
import yaml

from pivtools_core.config import Config

INSTANTANEOUS = {"window_size": [[64, 64], [32, 32]], "overlap": [50, 50]}


def _config(tmp_path, ensemble_piv: dict) -> Config:
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {"instantaneous_piv": INSTANTANEOUS, "ensemble_piv": ensemble_piv}
        )
    )
    return Config(path=str(path))


def test_a_missing_ensemble_window_size_is_named(tmp_path):
    cfg = _config(tmp_path, {"overlap": [50]})
    with pytest.raises(ValueError, match=r"ensemble_piv\.window_size is not set"):
        _ = cfg.ensemble_window_sizes


def test_a_missing_ensemble_overlap_is_named(tmp_path):
    # Two passes, as many as instantaneous_piv.overlap has entries, so only the
    # missing key can be the error.
    cfg = _config(tmp_path, {"window_size": [[32, 32], [16, 16]]})
    with pytest.raises(ValueError, match=r"ensemble_piv\.overlap is not set"):
        _ = cfg.ensemble_overlaps


def test_the_ensemble_keys_are_used_as_given(tmp_path):
    cfg = _config(tmp_path, {"window_size": [[48, 48]], "overlap": [75]})
    assert cfg.ensemble_window_sizes == [[48, 48]]
    assert cfg.ensemble_overlaps == [75]
    assert cfg.ensemble_num_passes == 1
