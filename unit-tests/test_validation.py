#!/usr/bin/env python3
"""
test_validation.py

Tests for pivtools_core/validation.py.

Verifies all error paths in validate_ensemble_config() and
edge cases in validate_batch_size_for_pod().

Usage:
    pytest unit-tests/test_validation.py -v
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, PropertyMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pivtools_core.config_schema import template_document
from pivtools_core.fft_sizes import (
    BUILT_FFT_SIZES,
    SINGLE_MODE_A_SIZES,
    SINGLE_MODE_WINDOW_SIZES,
)
from pivtools_core.validation import (
    _check_built_sizes,
    validate_batch_size_for_pod,
    validate_ensemble_config,
    validate_window_sizes,
)

# ---------------------------------------------------------------------------
# Helper: build a mock Config with controllable properties
# ---------------------------------------------------------------------------


def _make_config(
    ensemble_type=None,
    window_sizes=None,
    overlaps=None,
    sum_window=None,
    sum_fitting_window_enabled=False,
    sum_fitting_window=None,
    background_subtraction_method="correlation",
    per_pair_normalization=False,
    resume_from_pass=0,
    num_passes=None,
    filters=None,
    sum_window_raise=None,
    sum_fitting_window_raise=None,
):
    """Create a mock Config object with the specified ensemble properties."""
    cfg = MagicMock()

    type(cfg).ensemble_type = PropertyMock(return_value=ensemble_type or ["std"])
    type(cfg).ensemble_window_sizes = PropertyMock(
        return_value=window_sizes or [[64, 64]]
    )

    # overlaps
    type(cfg).ensemble_overlaps = PropertyMock(return_value=overlaps or [50])

    # sum_window
    if sum_window_raise:
        type(cfg).ensemble_sum_window = PropertyMock(side_effect=sum_window_raise)
    else:
        type(cfg).ensemble_sum_window = PropertyMock(
            return_value=sum_window or [128, 128]
        )

    # sum_fitting_window
    type(cfg).ensemble_sum_fitting_window_enabled = PropertyMock(
        return_value=sum_fitting_window_enabled
    )
    if sum_fitting_window_raise:
        type(cfg).ensemble_sum_fitting_window = PropertyMock(
            side_effect=sum_fitting_window_raise
        )
    else:
        type(cfg).ensemble_sum_fitting_window = PropertyMock(
            return_value=sum_fitting_window or [64, 64]
        )

    # background subtraction / per-pair normalization consistency
    type(cfg).ensemble_background_subtraction_method = PropertyMock(
        return_value=background_subtraction_method
    )
    type(cfg).ensemble_per_pair_normalization = PropertyMock(
        return_value=per_pair_normalization
    )

    # resume / num_passes
    type(cfg).ensemble_resume_from_pass = PropertyMock(return_value=resume_from_pass)
    if num_passes is None:
        # Default: length of window_sizes or 1
        num_passes = len(window_sizes) if window_sizes else 1
    type(cfg).ensemble_num_passes = PropertyMock(return_value=num_passes)

    # filters (for POD test)
    type(cfg).filters = PropertyMock(return_value=filters or [])

    return cfg


# ===========================================================================
# Tests for validate_ensemble_config
# ===========================================================================


class TestValidateEnsembleConfig:
    """Test each error path in validate_ensemble_config()."""

    def test_valid_config_passes(self):
        """A well-formed config should return is_valid=True with no errors."""
        cfg = _make_config(
            ensemble_type=["std", "std"],
            window_sizes=[[64, 64], [32, 32]],
            overlaps=[50, 50],
        )
        valid, errors, warnings = validate_ensemble_config(cfg)
        assert valid
        assert len(errors) == 0

    def test_increasing_window_size_warns(self):
        """Window sizes that increase across passes produce a warning."""
        cfg = _make_config(
            window_sizes=[[32, 32], [64, 64]],
            overlaps=[50, 50],
            ensemble_type=["std", "std"],
        )
        valid, errors, warnings = validate_ensemble_config(cfg)
        assert valid  # warning, not error
        assert any("larger" in w for w in warnings)

    def test_single_mode_invalid_sum_window(self):
        """Single mode with invalid sum_window produces error."""
        cfg = _make_config(
            ensemble_type=["single"],
            sum_window_raise=ValueError("bad sum window"),
        )
        valid, errors, warnings = validate_ensemble_config(cfg)
        assert not valid
        assert any("sum window" in e.lower() for e in errors)

    def test_sum_fitting_window_invalid(self):
        """Enabled sum_fitting_window that raises ValueError produces error."""
        cfg = _make_config(
            sum_fitting_window_enabled=True,
            sum_fitting_window_raise=ValueError("bad fitting window"),
        )
        valid, errors, warnings = validate_ensemble_config(cfg)
        assert not valid
        assert any("sum fitting window" in e.lower() for e in errors)

    def test_resume_from_pass_out_of_range(self):
        """resume_from_pass beyond num_passes should produce error."""
        cfg = _make_config(
            window_sizes=[[64, 64], [32, 32]],
            overlaps=[50, 50],
            resume_from_pass=5,
            num_passes=2,
        )
        valid, errors, warnings = validate_ensemble_config(cfg)
        assert not valid
        assert any("resume_from_pass" in e for e in errors)

    def test_resume_from_pass_zero_is_disabled(self):
        """resume_from_pass=0 means disabled, should pass."""
        cfg = _make_config(resume_from_pass=0)
        valid, errors, warnings = validate_ensemble_config(cfg)
        assert valid

    def test_resume_from_pass_valid(self):
        """resume_from_pass within range should pass."""
        cfg = _make_config(
            window_sizes=[[64, 64], [32, 32]],
            overlaps=[50, 50],
            resume_from_pass=2,
            num_passes=2,
        )
        valid, errors, warnings = validate_ensemble_config(cfg)
        assert valid


# ===========================================================================
# Tests for validate_batch_size_for_pod
# ===========================================================================


class TestValidateBatchSizeForPod:
    """Test validate_batch_size_for_pod edge cases."""

    def test_no_pod_filter_always_valid(self):
        """Without POD filter, any batch size is valid."""
        cfg = _make_config(filters=[{"type": "gaussian", "sigma": 1.0}])
        valid, msg = validate_batch_size_for_pod(cfg, 1)
        assert valid
        assert msg == ""

    def test_pod_batch_size_too_small(self):
        """POD with batch_size < 10 should fail."""
        cfg = _make_config(filters=[{"type": "pod"}])
        valid, msg = validate_batch_size_for_pod(cfg, 5)
        assert not valid
        assert "batch_size" in msg.lower()

    def test_pod_batch_size_marginal(self):
        """POD with batch_size 10-19 should pass with warning."""
        cfg = _make_config(filters=[{"type": "pod"}])
        valid, msg = validate_batch_size_for_pod(cfg, 15)
        assert valid
        assert "suboptimal" in msg.lower()

    def test_pod_batch_size_sufficient(self):
        """POD with batch_size >= 20 should pass with no warning."""
        cfg = _make_config(filters=[{"type": "pod"}])
        valid, msg = validate_batch_size_for_pod(cfg, 50)
        assert valid
        assert msg == ""

    def test_empty_filters(self):
        """Empty filter list is fine."""
        cfg = _make_config(filters=[])
        valid, msg = validate_batch_size_for_pod(cfg, 1)
        assert valid

    def test_none_filters(self):
        """None filters should not crash."""
        cfg = _make_config(filters=None)
        # filters property returns None, validate should handle gracefully
        type(cfg).filters = PropertyMock(return_value=None)
        valid, msg = validate_batch_size_for_pod(cfg, 1)
        assert valid


# ---------------------------------------------------------------------------
# Window-size restriction (codelet FFT engine supports a fixed set of sizes)
# ---------------------------------------------------------------------------


def _window_config(
    instantaneous,
    ensemble=None,
    ensemble_enabled=False,
    ensemble_types=None,
    sum_window=None,
):
    """Minimal mock Config exposing only what validate_window_sizes reads.

    ``ensemble_type`` defaults to all-'std', one entry per pass.
    """
    cfg = MagicMock()
    ensemble_sizes = ensemble if ensemble is not None else instantaneous
    type(cfg).window_sizes = PropertyMock(return_value=instantaneous)
    type(cfg).ensemble_window_sizes = PropertyMock(return_value=ensemble_sizes)
    type(cfg).ensemble_type = PropertyMock(
        return_value=ensemble_types
        if ensemble_types is not None
        else ["std"] * len(ensemble_sizes or [])
    )
    # The keys validate_window_sizes reads raw: Config always holds them, so a
    # test that sets none gets the template's values.
    data = {
        "processing": {"instantaneous": True, "ensemble": ensemble_enabled},
        "ensemble_piv": {
            "sum_window": sum_window
            if sum_window is not None
            else template_document()["ensemble_piv"]["sum_window"]
        },
    }
    if ensemble_types is not None:
        data["ensemble_piv"]["type"] = ensemble_types
    cfg.data = data
    return cfg


class TestCheckBuiltSizes:
    def test_all_built_sizes_pass(self):
        sizes = [[s, s] for s in BUILT_FFT_SIZES]
        assert _check_built_sizes(sizes, "x") == []

    def test_rectangular_built_sizes_pass(self):
        assert _check_built_sizes([[16, 32], [32, 16], [96, 128]], "x") == []

    def test_unsupported_size_reported(self):
        errors = _check_built_sizes([[100, 100]], "instantaneous_piv.window_size")
        assert len(errors) == 1
        assert "100" in errors[0]
        assert "instantaneous_piv.window_size pass 1" in errors[0]

    def test_one_bad_axis_reported(self):
        # 128 is built, 100 is not -> still an error
        errors = _check_built_sizes([[128, 100]], "x")
        assert len(errors) == 1
        assert "100" in errors[0]

    def test_common_256_rejected(self):
        # 256 is a common PIV size but is NOT built -> must fail loud
        assert 256 not in BUILT_FFT_SIZES
        errors = _check_built_sizes([[256, 256]], "x")
        assert len(errors) == 1

    def test_malformed_size_reported(self):
        errors = _check_built_sizes([[32]], "x")
        assert len(errors) == 1
        assert "malformed" in errors[0].lower()


class TestValidateWindowSizes:
    def test_valid_instantaneous_no_ensemble(self):
        cfg = _window_config([[128, 128], [64, 64], [32, 32]])
        assert validate_window_sizes(cfg) == []

    def test_bad_instantaneous_fails(self):
        cfg = _window_config([[128, 128], [100, 100]])
        errors = validate_window_sizes(cfg)
        assert any("100" in e for e in errors)

    def test_ensemble_checked_when_enabled(self):
        cfg = _window_config(
            instantaneous=[[64, 64]],
            ensemble=[[64, 64], [256, 256]],
            ensemble_enabled=True,
        )
        errors = validate_window_sizes(cfg)
        assert any("ensemble_piv.window_size" in e for e in errors)

    def test_ensemble_ignored_when_disabled(self):
        cfg = _window_config(
            instantaneous=[[64, 64]],
            ensemble=[[256, 256]],
            ensemble_enabled=False,
        )
        assert validate_window_sizes(cfg) == []

    def test_sum_window_checked_in_single_mode(self):
        # sum_window is the FFT computation size in 'single' mode -> must be built
        cfg = _window_config(
            instantaneous=[[64, 64]],
            ensemble=[[64, 64]],
            ensemble_enabled=True,
            ensemble_types=["single"],
            sum_window=[20, 20],
        )
        errors = validate_window_sizes(cfg)
        assert any("ensemble_piv.sum_window" in e and "20" in e for e in errors)

    def test_valid_sum_window_passes_in_single_mode(self):
        cfg = _window_config(
            instantaneous=[[64, 64]],
            ensemble=[[64, 64]],
            ensemble_enabled=True,
            ensemble_types=["single"],
            sum_window=[32, 32],
        )
        assert validate_window_sizes(cfg) == []

    def test_sum_window_ignored_in_std_mode(self):
        # No 'single' pass -> sum_window is unused, so it is not checked
        cfg = _window_config(
            instantaneous=[[64, 64]],
            ensemble=[[64, 64]],
            ensemble_enabled=True,
            ensemble_types=["std"],
            sum_window=[20, 20],
        )
        assert validate_window_sizes(cfg) == []


class TestSingleModeFrameASizes:
    """A single-mode pass's window_size is the Frame-A mask, not an FFT length.

    It therefore additionally admits SINGLE_MODE_A_SIZES, while std passes,
    the instantaneous schedule and sum_window stay restricted to built sizes.
    """

    @pytest.mark.parametrize("size", SINGLE_MODE_A_SIZES)
    def test_frame_a_size_accepted_on_single_pass(self, size):
        cfg = _window_config(
            instantaneous=[[64, 64]],
            ensemble=[[size, size]],
            ensemble_enabled=True,
            ensemble_types=["single"],
            sum_window=[48, 48],
        )
        assert validate_window_sizes(cfg) == []

    def test_rectangular_frame_a_accepted(self):
        cfg = _window_config(
            instantaneous=[[64, 64]],
            ensemble=[[4, 6]],
            ensemble_enabled=True,
            ensemble_types=["single"],
            sum_window=[48, 48],
        )
        assert validate_window_sizes(cfg) == []

    def test_frame_a_size_mixed_with_built_size_accepted(self):
        # 6 rows in a 48-row sum window, 16 cols: both legal for single mode
        cfg = _window_config(
            instantaneous=[[64, 64]],
            ensemble=[[6, 16]],
            ensemble_enabled=True,
            ensemble_types=["single"],
            sum_window=[48, 48],
        )
        assert validate_window_sizes(cfg) == []

    @pytest.mark.parametrize("size", [1, 2, 3, 5, 7, 100])
    def test_other_small_sizes_still_rejected_on_single_pass(self, size):
        # Only 4 and 6 were vetted. 2 and 1 cost 64x / 256x the plane memory of
        # a 16 px window and their AB peak has almost no correlated support, so
        # they must still fail loud. (They are NOT mathematically degenerate --
        # AA/BB use the full sum-window mask regardless of this size.)
        cfg = _window_config(
            instantaneous=[[64, 64]],
            ensemble=[[size, size]],
            ensemble_enabled=True,
            ensemble_types=["single"],
            sum_window=[48, 48],
        )
        errors = validate_window_sizes(cfg)
        assert any("ensemble_piv.window_size pass 1" in e for e in errors)
        assert any(str(size) in e for e in errors)

    def test_single_mode_error_does_not_claim_fft_constraint(self):
        cfg = _window_config(
            instantaneous=[[64, 64]],
            ensemble=[[5, 5]],
            ensemble_enabled=True,
            ensemble_types=["single"],
            sum_window=[48, 48],
        )
        errors = validate_window_sizes(cfg)
        assert len(errors) == 1
        assert "FFT engine" not in errors[0]
        assert "Frame-A mask support" in errors[0]

    @pytest.mark.parametrize("size", SINGLE_MODE_A_SIZES)
    def test_frame_a_size_rejected_on_std_pass(self, size):
        cfg = _window_config(
            instantaneous=[[64, 64]],
            ensemble=[[size, size]],
            ensemble_enabled=True,
            ensemble_types=["std"],
        )
        errors = validate_window_sizes(cfg)
        assert any("ensemble_piv.window_size" in e for e in errors)
        # The error must point at the fix, not just list the FFT sizes
        assert any("ensemble_piv.type: single" in e for e in errors)

    @pytest.mark.parametrize("size", SINGLE_MODE_A_SIZES)
    def test_frame_a_size_rejected_on_instantaneous(self, size):
        cfg = _window_config([[64, 64], [size, size]])
        errors = validate_window_sizes(cfg)
        assert any("instantaneous_piv.window_size pass 2" in e for e in errors)

    def test_frame_a_size_rejected_as_sum_window(self):
        # sum_window IS the FFT size in single mode -> 4 is not legal there
        cfg = _window_config(
            instantaneous=[[64, 64]],
            ensemble=[[4, 4]],
            ensemble_enabled=True,
            ensemble_types=["single"],
            sum_window=[4, 4],
        )
        errors = validate_window_sizes(cfg)
        assert any("ensemble_piv.sum_window" in e for e in errors)
        assert not any("ensemble_piv.window_size" in e for e in errors)

    def test_mixed_schedule_judged_per_pass(self):
        # pass 1 std 32 (ok), pass 2 single 4 (ok), pass 3 std 4 (error)
        cfg = _window_config(
            instantaneous=[[64, 64]],
            ensemble=[[32, 32], [4, 4], [4, 4]],
            ensemble_enabled=True,
            ensemble_types=["std", "single", "std"],
            sum_window=[48, 48],
        )
        errors = validate_window_sizes(cfg)
        assert len(errors) == 1
        assert "ensemble_piv.window_size pass 3" in errors[0]

    def test_pass_numbering_reflects_schedule_position(self):
        # The offending pass is 2nd in the schedule -> must be reported as 2
        cfg = _window_config(
            instantaneous=[[64, 64]],
            ensemble=[[4, 4], [5, 5]],
            ensemble_enabled=True,
            ensemble_types=["single", "single"],
            sum_window=[48, 48],
        )
        errors = validate_window_sizes(cfg)
        assert len(errors) == 1
        assert "ensemble_piv.window_size pass 2" in errors[0]

    def test_standard_alias_treated_as_std(self):
        # config.ensemble_type normalizes 'standard' -> 'std' before we see it
        cfg = _window_config(
            instantaneous=[[64, 64]],
            ensemble=[[4, 4]],
            ensemble_enabled=True,
            ensemble_types=["std"],  # property already normalized the alias
        )
        assert any("ensemble_piv.window_size" in e for e in validate_window_sizes(cfg))

    def test_existing_16_at_48_config_unchanged(self):
        # The production single-mode config must validate exactly as before
        cfg = _window_config(
            instantaneous=[[64, 64]],
            ensemble=[[16, 16]],
            ensemble_enabled=True,
            ensemble_types=["single"],
            sum_window=[48, 48],
        )
        assert validate_window_sizes(cfg) == []


class TestSingleModeSizesOnRealCliConfig:
    """End-to-end over the CLI's own template with a real Config object.

    The mock-based tests above could drift from the real property behaviour, and
    this also proves the template YAML still parses after the size comments were
    added to it.
    """

    @staticmethod
    def _cli_config(tmp_path, window_size, pass_type):
        from pivtools_cli.cli import create_default_config
        from pivtools_core.config import Config

        path = tmp_path / "config.yaml"
        create_default_config(str(path))
        cfg = Config(str(path))
        cfg.data["processing"]["ensemble"] = True
        # Template ships 3 std passes; flip the last one.
        cfg.data["ensemble_piv"]["window_size"][2] = list(window_size)
        cfg.data["ensemble_piv"]["type"][2] = pass_type
        cfg.data["ensemble_piv"]["sum_window"] = [48, 48]
        return cfg

    def test_template_parses_and_defaults_validate(self, tmp_path):
        from pivtools_cli.cli import create_default_config
        from pivtools_core.config import Config

        path = tmp_path / "config.yaml"
        create_default_config(str(path))
        cfg = Config(str(path))
        cfg.data["processing"]["ensemble"] = True
        assert cfg.data["ensemble_piv"]["type"] == ["std", "std", "std"]
        assert validate_window_sizes(cfg) == []

    @pytest.mark.parametrize("size", SINGLE_MODE_A_SIZES)
    def test_frame_a_size_accepted_on_real_single_pass(self, tmp_path, size):
        cfg = self._cli_config(tmp_path, (size, size), "single")
        assert validate_window_sizes(cfg) == []

    @pytest.mark.parametrize("size", SINGLE_MODE_A_SIZES)
    def test_frame_a_size_rejected_on_real_std_pass(self, tmp_path, size):
        cfg = self._cli_config(tmp_path, (size, size), "std")
        errors = validate_window_sizes(cfg)
        assert any("ensemble_piv.window_size pass 3" in e for e in errors)

    def test_standard_alias_normalized_by_real_property(self, tmp_path):
        # 'standard' is an accepted alias for 'std' -> must NOT admit size 4
        cfg = self._cli_config(tmp_path, (4, 4), "standard")
        errors = validate_window_sizes(cfg)
        assert any("ensemble_piv.window_size pass 3" in e for e in errors)

    def test_real_type_length_mismatch_is_refused_at_read(self, tmp_path):
        from fixtures.configs import make_refused_test_config
        from fixtures.refusals import issues_at_read

        path = make_refused_test_config(
            tmp_path,
            {"processing": {"ensemble": True}},
            {"ensemble_piv": {"type": ["single"]}},
        )
        issues = issues_at_read(path)  # 1 type, 3 passes
        assert [issue.path for issue in issues] == ["ensemble_piv.type"]
        assert "1 entries for 3 passes" in issues[0].message

    def test_size_1_rejected_on_real_single_pass(self, tmp_path):
        cfg = self._cli_config(tmp_path, (1, 1), "single")
        errors = validate_window_sizes(cfg)
        assert any("ensemble_piv.window_size pass 3" in e for e in errors)


class TestSingleModeSizeConstants:
    def test_single_mode_set_is_superset_of_built(self):
        assert set(BUILT_FFT_SIZES) <= set(SINGLE_MODE_WINDOW_SIZES)

    def test_frame_a_sizes_are_not_fft_sizes(self):
        assert not set(SINGLE_MODE_A_SIZES) & set(BUILT_FFT_SIZES)

    def test_unvetted_small_sizes_excluded(self):
        # Both dropped on plane-memory cost and negligible AB correlated
        # support, not on a degeneracy -- see SINGLE_MODE_A_SIZES docstring.
        assert 1 not in SINGLE_MODE_WINDOW_SIZES
        assert 2 not in SINGLE_MODE_WINDOW_SIZES

    def test_sorted(self):
        assert list(SINGLE_MODE_WINDOW_SIZES) == sorted(SINGLE_MODE_WINDOW_SIZES)
