"""``pivtools-cli transform``: what it refuses and what it reports.

It does not offer stereo (3C) transforms yet. The operations are written for 2C fields and
their effect on uz / the right-handed stereo frame is unverified, so a stereo request must
stop before any file is written, never fall through to transforming the per-camera data.
``-s stereo`` on the command line is not a choice, so argparse rejects it (exit 2,
"invalid choice"); a stereo endpoint read from config.yaml is refused by
``transform_command`` itself (exit 1).

Each tree's line is the processor's own: its message when it has one (a Merged tree whose
cameras' operations cancel out), else its file counts, else its error.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import pivtools_core.config as config_mod
import pivtools_gui.transforms.transform_production as tp
from pivtools_cli import cli


class _FakeConfig:
    """The config surface ``transform_command`` reads."""

    def __init__(self, source_endpoint):
        self.camera_numbers = [1, 2]
        self.transforms_cameras = {1: ["flip_ud"]}
        self.transforms_type_name = "instantaneous"
        self.transforms_source_endpoint = source_endpoint
        self.base_paths = ["/data/run"]
        self.active_paths = [0]
        self.data = {}

    def save(self):
        """Config persistence is not under test."""


# A tree's result as ``TransformProcessor._transform_tree`` returns it.
_TRANSFORMED = {
    "success": True,
    "transforms": ["flip_ud"],
    "transformed_files": 3,
    "already_transformed_files": 0,
    "total_files": 3,
    "elapsed_time": 0.1,
}


def _run(monkeypatch, cfg, source_endpoint=None, processor=None):
    calls: list = []

    class _Recorder:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def process_trees(self):
            return {"success": True, "tree_results": {"Camera 1": _TRANSFORMED}}

    monkeypatch.setattr(tp, "TransformProcessor", processor or _Recorder)
    monkeypatch.setattr(config_mod, "get_config", lambda: cfg)
    args = SimpleNamespace(
        operations=None,
        camera=None,
        type_name=None,
        merged=False,
        source_endpoint=source_endpoint,
        active_paths=None,
    )
    with pytest.raises(SystemExit) as info:
        cli.transform_command(args)
    return calls, info.value.code


def test_stereo_from_config_is_refused_before_processing(monkeypatch, capsys):
    calls, code = _run(monkeypatch, _FakeConfig("stereo"))
    assert code == 1 and calls == []
    assert "stereo transforms are not supported yet" in capsys.readouterr().out


def test_stereo_is_not_a_cli_choice(monkeypatch):
    monkeypatch.setattr(
        "sys.argv", ["pivtools-cli", "transform", "--source-endpoint", "stereo"]
    )
    with pytest.raises(SystemExit) as info:
        cli.main()
    assert info.value.code == 2  # argparse: invalid choice


def test_regular_endpoint_still_transforms(monkeypatch):
    calls, code = _run(monkeypatch, _FakeConfig("regular"))
    assert code == 0 and len(calls) == 1
    assert calls[0]["camera_transforms"] == {1: ["flip_ud"]}


def test_a_merged_tree_left_alone_reports_the_processors_message(monkeypatch, capsys):
    cfg = _FakeConfig("merged")
    cfg.transforms_cameras = {1: ["flip_ud", "flip_ud"]}  # cancels out

    _, code = _run(monkeypatch, cfg, processor=tp.TransformProcessor)

    out = capsys.readouterr().out
    assert code == 0
    assert "  Merged: No transforms configured for the Merged tree\n" in out
    assert "Merged: 0 files" not in out


def test_a_transformed_tree_reports_its_file_count(monkeypatch, capsys):
    _, code = _run(monkeypatch, _FakeConfig("regular"))

    assert code == 0
    assert "  Camera 1: 3 files\n" in capsys.readouterr().out


def test_a_failed_tree_reports_its_error(monkeypatch, capsys):
    class _Failed:
        def __init__(self, **kwargs):
            pass

        def process_trees(self):
            return {
                "success": False,
                "tree_results": {
                    "Camera 1": {"success": False, "error": "Data directory not found"}
                },
            }

    _, code = _run(monkeypatch, _FakeConfig("regular"), processor=_Failed)

    assert code == 1
    assert "  Camera 1: FAILED - Data directory not found\n" in capsys.readouterr().out


def test_a_camera_whose_list_cancels_out_reports_the_processors_message(
    monkeypatch, capsys
):
    cfg = _FakeConfig("regular")
    cfg.transforms_cameras = {1: ["flip_ud", "flip_ud"]}  # cancels out

    _, code = _run(monkeypatch, cfg, processor=tp.TransformProcessor)

    assert code == 0
    assert "  Camera 1: No transforms configured for camera 1\n" in (
        capsys.readouterr().out
    )


def test_a_list_the_processor_refuses_is_reported_as_failed(monkeypatch, capsys):
    cfg = _FakeConfig("regular")
    cfg.transforms_cameras = {1: ["not_a_transform"]}

    _, code = _run(monkeypatch, cfg, processor=tp.TransformProcessor)

    assert code == 1
    out = capsys.readouterr().out
    assert "  FAILED - " in out and "not_a_transform" in out


def test_a_fault_in_the_processor_is_raised_not_reported_as_failed(monkeypatch, capsys):
    """A programming error is not a refusal: it reaches the user with its
    traceback, never as one "FAILED" line."""

    class _Faulty:
        def __init__(self, **kwargs):
            pass

        def process_trees(self):
            raise TypeError("a fault in the processor")

    with pytest.raises(TypeError, match="a fault in the processor"):
        _run(monkeypatch, _FakeConfig("regular"), processor=_Faulty)
    assert "FAILED" not in capsys.readouterr().out
