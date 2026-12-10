"""The vector transform processor's command line offers the result types a transform
acts on: instantaneous and ensemble results. Statistics are not transformed (they are
recomputed from the transformed vectors), so no statistics type is offered."""

from __future__ import annotations

import runpy
import sys
from unittest import mock

import pytest

MODULE = "pivtools_gui.transforms.vector_transform_processor"
# argparse's exit status for a command line it refuses.
ARGPARSE_USAGE_ERROR = 2


def test_statistics_is_not_a_type(tmp_path, capsys):
    argv = [
        MODULE,
        "--base-path",
        str(tmp_path),
        "--transformations",
        "flip_ud",
        "--type",
        "statistics",
    ]
    with mock.patch.object(sys, "argv", argv):
        with pytest.raises(SystemExit) as info:
            runpy.run_module(MODULE, run_name="__main__")

    assert info.value.code == ARGPARSE_USAGE_ERROR
    assert "invalid choice: 'statistics'" in capsys.readouterr().err
