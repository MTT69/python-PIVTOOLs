"""Ensemble PIV reads its own window settings, never the instantaneous ones.

A config without ``ensemble_piv.window_size`` or ``ensemble_piv.overlap`` is refused
when it is read, naming the key. Taking the instantaneous values in their place would also
leave the ensemble run manifest's config hash blind to the keys that decided the
run, since the ensemble hash covers ``ensemble_piv`` and not ``instantaneous_piv``.
"""

from __future__ import annotations

from fixtures.configs import make_test_config
from fixtures.refusals import issues_at_read, write_without

from pivtools_core.config import Config

INSTANTANEOUS = {
    "window_size": [[64, 64], [32, 32]],
    "overlap": [50, 50],
    "runs": [1, 2],
}


def _settings(ensemble_piv: dict) -> dict:
    """Config overrides: these ensemble window settings beside ``INSTANTANEOUS``."""
    return {"instantaneous_piv": INSTANTANEOUS, "ensemble_piv": ensemble_piv}


def _missing_key_issue_paths(tmp_path, ensemble_piv: dict, missing: str) -> list:
    """Issue paths of the refusal at read of the config less ``ensemble_piv.<missing>``."""
    path = write_without(tmp_path, ("ensemble_piv", missing), _settings(ensemble_piv))
    return [issue.path for issue in issues_at_read(path)]


def test_a_missing_ensemble_window_size_is_named(tmp_path):
    assert _missing_key_issue_paths(tmp_path, {}, "window_size") == [
        "ensemble_piv.window_size"
    ]


def test_a_missing_ensemble_overlap_is_named(tmp_path):
    # Two passes, as many as instantaneous_piv.overlap has entries, so only the
    # missing key can be the error. The overlap given is the one then removed.
    two_passes = {
        "window_size": [[32, 32], [16, 16]],
        "overlap": [50, 50],
        "type": ["std", "std"],
        "runs": [1, 2],
    }
    assert _missing_key_issue_paths(tmp_path, two_passes, "overlap") == [
        "ensemble_piv.overlap"
    ]


def test_the_ensemble_keys_are_used_as_given(tmp_path):
    one_pass = {
        "window_size": [[48, 48]],
        "overlap": [75],
        "type": ["std"],
        "runs": [1],
    }
    cfg = Config(path=str(make_test_config(tmp_path, _settings(one_pass))))
    assert cfg.ensemble_window_sizes == [[48, 48]]
    assert cfg.ensemble_overlaps == [75]
    assert cfg.ensemble_num_passes == 1
