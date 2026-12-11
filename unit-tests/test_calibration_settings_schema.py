"""The calibration settings sidecar (settings.yaml) is checked against a schema.

Every key the writers write is required, every other key is refused (a removed one
with its replacement, a misspelt one with the nearest name), and each value has
its type, allowed names and range. A refused file is refused at read and before a
save; a refused save writes nothing. The refusal is a ``ConfigRefused`` naming the
sidecar file, which the GUI answers as a CONFIG_REFUSED body and the CLI prints.

The accepted and refused shapes below are the shapes found on disk:
the current writer's file, a file written before the start index was removed and
the use-images toggle added, a stepped stereo file with its few-view k2 switch, and
the blank file ``init-settings`` and the run import write.

Usage:
    pytest unit-tests/test_calibration_settings_schema.py -v
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from pivtools_core import calibration_settings as cs
from pivtools_core.config_schema import ConfigRefused
from pivtools_core.config_schema.calibration_sidecar import SCALE_FACTOR_AXIS_PAIRS


def _source(tmp_path: Path) -> Path:
    src = tmp_path / "calib_src"
    src.mkdir()
    return src


def _current_file() -> dict:
    """A sidecar as today's writers write it: the template with the image block set."""
    doc = cs.default_settings()
    doc["image"]["image_format"] = "calib%05d.tif"
    doc["image"]["image_type"] = "standard"
    doc["rig"]["dt"] = 5e-6
    return doc


def _write(src: Path, doc) -> Path:
    path = cs.settings_path(src)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return path


def _refusal(src: Path) -> cs.CalibrationSettingsRefused:
    with pytest.raises(cs.CalibrationSettingsRefused) as info:
        cs.load_settings(src)
    return info.value


def _paths(refusal: ConfigRefused) -> list:
    return [issue.path for issue in refusal.issues]


# ---------------------------------------------------------------------------
# Shapes found on disk
# ---------------------------------------------------------------------------


def test_current_writer_file_is_accepted(tmp_path):
    src = _source(tmp_path)
    _write(src, _current_file())
    loaded = cs.load_settings(src)
    assert loaded["image"]["image_format"] == "calib%05d.tif"
    assert loaded["methods"]["charuco"]["min_corners"] == 6


def test_the_dot_grid_walks_neighbour_count_is_not_a_setting(tmp_path):
    """The dot detector labels from the board drawing: no grid walk, no neighbour count."""
    src = _source(tmp_path)
    doc = _current_file()
    doc["methods"]["dotboard"] = {"k_neighbors": 9}
    _write(src, doc)
    assert _paths(_refusal(src)) == ["methods.dotboard"]


def test_file_from_before_the_start_index_removal_is_refused(tmp_path):
    """An older writer's file: carries image.start_index, lacks the use-images toggle."""
    src = _source(tmp_path)
    doc = _current_file()
    doc["image"] = {
        "image_format": "B%05d.im7",
        "image_type": "lavision_im7",
        "n_views": 1,
        "start_index": 1,
        "zero_based_indexing": False,
        "use_camera_subfolders": True,
        "camera_subfolders": ["camera1", "camera2"],
    }
    del doc["methods"]["scale_factor"]["use_images"]
    path = _write(src, doc)
    refusal = _refusal(src)
    assert _paths(refusal) == [
        "image.start_index",
        "methods.scale_factor.use_images",
    ]
    removed, missing = refusal.issues
    assert removed.message == "was removed"
    assert "zero_based_indexing" in removed.hint
    assert missing.message == "required key is missing"
    assert "use_images: true" in missing.hint
    assert refusal.path == path
    assert str(path) in str(refusal)


@pytest.mark.parametrize(
    "key, value",
    [
        ("world_frame", "default"),
        ("world_frame_cam2", None),
        ("world_frame_grid", None),
        ("world_frame_grid_cam2", None),
    ],
)
def test_the_removed_headless_world_frame_keys_are_refused_naming_the_inputs_file(
    tmp_path, key, value
):
    """The world-frame clicks live only in the model's inputs.mat, never in settings."""
    src = _source(tmp_path)
    doc = _current_file()
    doc["fit"][key] = value
    _write(src, doc)
    refusal = _refusal(src)
    assert _paths(refusal) == [f"fit.{key}"]
    (removed,) = refusal.issues
    assert removed.message == "was removed"
    assert "inputs.mat" in removed.hint


def test_the_template_has_no_world_frame_keys():
    assert not [k for k in cs.default_settings()["fit"] if k.startswith("world_frame")]


def test_blank_file_is_stored_but_not_loadable(tmp_path):
    """init-settings and the run import write the image block unset, on purpose."""
    src = _source(tmp_path)
    cs.save_settings(src, {})
    stored = cs.read_stored_settings(src)
    assert stored["image"]["image_format"] is None
    with pytest.raises(cs.CalibrationSettingsError) as info:
        cs.load_settings(src)
    assert not isinstance(info.value, ConfigRefused)
    assert "image.image_format" in str(info.value)


# ---------------------------------------------------------------------------
# One rule each
# ---------------------------------------------------------------------------


def test_unknown_key_is_refused_with_the_nearest_name(tmp_path):
    src = _source(tmp_path)
    doc = _current_file()
    doc["rig"]["interpolater"] = "cubic"
    _write(src, doc)
    (issue,) = _refusal(src).issues
    assert issue.path == "rig.interpolater"
    assert issue.message == "unknown key"
    assert issue.hint == "did you mean 'interpolator'?"


def test_unknown_section_is_refused(tmp_path):
    src = _source(tmp_path)
    doc = _current_file()
    doc["calibration"] = {"dt": 1.0}
    _write(src, doc)
    assert _paths(_refusal(src)) == ["calibration"]


@pytest.mark.parametrize(
    "block, key, value, message",
    [
        ("rig", "dt", "5e-6", "must be a finite number"),
        ("rig", "dt", 0.0, "must be > 0"),
        ("rig", "camera_pair", [1], "must have exactly 2 entries"),
        ("rig", "interpolator", "bilinear", "is not one of linear, cubic, lanczos"),
        ("image", "zero_based_indexing", "no", "must be true or false"),
        ("image", "n_views", 0, "must be >= 1"),
        ("fit", "distortion_model", "fisheye", "is not one of"),
    ],
)
def test_a_wrong_value_is_refused(tmp_path, block, key, value, message):
    src = _source(tmp_path)
    doc = _current_file()
    doc[block][key] = value
    _write(src, doc)
    (issue,) = _refusal(src).issues
    assert issue.path == f"{block}.{key}"
    assert message in issue.message


def test_the_planar_model_is_stored_by_family(tmp_path):
    """The board picks a polynomial's dimension, so polynomial3d is never stored."""
    src = _source(tmp_path)
    doc = _current_file()
    doc["methods"]["planar"]["model_type"] = "polynomial3d"
    _write(src, doc)
    (issue,) = _refusal(src).issues
    assert issue.path == "methods.planar.model_type"
    assert "is not one of pinhole, polynomial" in issue.message


def test_a_pivraw_image_type_is_refused_with_the_tiff_folder_hint(tmp_path):
    src = _source(tmp_path)
    doc = _current_file()
    doc["image"]["image_type"] = "pivraw"
    _write(src, doc)
    (issue,) = _refusal(src).issues
    assert issue.path == "image.image_type"
    assert "standard" in issue.hint and "%05d.tif" in issue.hint


def test_an_overlap_pair_needs_every_key(tmp_path):
    src = _source(tmp_path)
    doc = _current_file()
    doc["global_coordinates"]["overlap_pairs"] = [
        {"camera_a": 1, "camera_b": 2, "pixel_on_a": [10.0, 20.0], "pixel_on_b": None}
    ]
    _write(src, doc)
    assert _paths(_refusal(src)) == [
        "global_coordinates.overlap_pairs[0].frame_a",
        "global_coordinates.overlap_pairs[0].frame_b",
    ]


def test_a_stale_schema_version_is_refused(tmp_path):
    src = _source(tmp_path)
    doc = _current_file()
    doc["schema_version"] = 99
    _write(src, doc)
    (issue,) = _refusal(src).issues
    assert issue.path == "schema_version"
    assert "99" in issue.message


def test_a_file_that_is_not_yaml_is_refused(tmp_path):
    src = _source(tmp_path)
    path = cs.settings_path(src)
    path.parent.mkdir(parents=True)
    path.write_text("image: [unclosed\n", encoding="utf-8")
    (issue,) = _refusal(src).issues
    assert issue.path == "<root>"
    assert issue.message.startswith("line 2, column 1: not valid YAML: ")
    assert issue.message.endswith("(while parsing a flow sequence)")


def test_both_readers_word_a_yaml_syntax_error_alike():
    from pivtools_core.config_schema import ROOT_PATH, yaml_syntax_issue

    try:
        yaml.safe_load("image: [unclosed\n")
    except yaml.YAMLError as exc:
        error = exc
    sidecar = yaml_syntax_issue(ROOT_PATH, error)
    config = yaml_syntax_issue("config.yaml", error)
    assert (sidecar.path, config.path) == (ROOT_PATH, "config.yaml")
    assert sidecar.message == config.message


def test_a_file_that_is_not_a_mapping_is_refused(tmp_path):
    src = _source(tmp_path)
    _write(src, ["a", "list"])
    (issue,) = _refusal(src).issues
    assert issue.path == "<root>"


def test_read_stored_settings_refuses_too(tmp_path):
    src = _source(tmp_path)
    doc = _current_file()
    doc["image"]["start_index"] = 1
    _write(src, doc)
    with pytest.raises(cs.CalibrationSettingsRefused):
        cs.read_stored_settings(src)
    with pytest.raises(cs.CalibrationSettingsRefused):
        cs.try_load_settings(src)


def test_a_refused_file_is_refused_again_after_a_cached_load(tmp_path):
    """The load cache never serves a file that was edited into a refused one."""
    src = _source(tmp_path)
    path = _write(src, _current_file())
    cs.load_settings(src)
    text = path.read_text(encoding="utf-8").replace("min_corners: 6", "min_corners: 0")
    path.write_text(text, encoding="utf-8")
    assert _paths(_refusal(src)) == ["methods.charuco.min_corners"]


# ---------------------------------------------------------------------------
# Saves
# ---------------------------------------------------------------------------


def test_a_refused_change_writes_nothing(tmp_path):
    src = _source(tmp_path)
    path = _write(src, _current_file())
    before = path.read_bytes()
    with pytest.raises(cs.CalibrationSettingsRefused) as info:
        cs.save_settings(src, {"rig": {"dt": -1.0}, "image": {"image_fromat": "x"}})
    refusal = info.value
    assert refusal.unsaved_change is True
    assert _paths(refusal) == ["image.image_fromat", "rig.dt"]
    assert str(refusal).startswith(
        f"The change was not saved ({path} is unchanged): 2 problems."
    )
    assert path.read_bytes() == before


def test_a_refused_first_save_says_nothing_was_written(tmp_path):
    """With no file yet there is nothing to leave unchanged: the refusal says no
    file was written, and none is."""
    src = _source(tmp_path)
    path = cs.settings_path(src)
    with pytest.raises(cs.CalibrationSettingsRefused) as info:
        cs.save_settings(src, {"rig": {"dt": -1.0}})
    assert info.value.unsaved_change is True
    assert str(info.value).startswith(
        f"The change was not saved (nothing was written to {path}): 1 problem."
    )
    assert "is unchanged" not in str(info.value)
    assert not path.exists()


def test_a_hand_typed_e_notation_dt_is_refused_naming_how_to_write_it(tmp_path):
    """``dt: 1e-5`` typed in settings.yaml is text to YAML 1.1 (it needs a decimal
    point and a signed exponent): refused, with the spelling it reads."""
    src = _source(tmp_path)
    path = _write(src, _current_file())
    text = path.read_text(encoding="utf-8")
    assert text.count("dt: 5.0e-06") == 1
    path.write_text(text.replace("dt: 5.0e-06", "dt: 1e-5"), encoding="utf-8")
    refusal = _refusal(src)
    assert [str(issue) for issue in refusal.issues] == [
        "rig.dt: must be a finite number, got str '1e-5' "
        "(YAML reads it as text: write 1.0e-5)"
    ]


def test_a_bare_datum_position_is_refused_asking_for_both_coordinates():
    doc = _current_file()
    doc["global_coordinates"]["datum_physical"] = 0.5
    assert [str(issue) for issue in cs.validate_settings(doc)] == [
        "global_coordinates.datum_physical: must be a list, got float 0.5 "
        "(write it as a list of exactly 2 entries: [value, value])"
    ]
    doc["global_coordinates"]["datum_physical"] = [0.5, 1.5]
    assert cs.validate_settings(doc) == []


def test_a_save_onto_a_refused_file_writes_nothing(tmp_path):
    src = _source(tmp_path)
    doc = _current_file()
    doc["image"]["start_index"] = 1
    path = _write(src, doc)
    before = path.read_bytes()
    with pytest.raises(cs.CalibrationSettingsRefused) as info:
        cs.save_settings(src, {"rig": {"dt": 1e-3}})
    assert info.value.unsaved_change is False
    assert _paths(info.value) == ["image.start_index"]
    assert path.read_bytes() == before


def test_a_refused_first_save_creates_no_file(tmp_path):
    src = _source(tmp_path)
    with pytest.raises(cs.CalibrationSettingsRefused):
        cs.save_settings(src, {"methods": {"charuco": {"min_corners": "six"}}})
    assert not cs.settings_path(src).exists()


def test_a_valid_partial_save_still_merges(tmp_path):
    src = _source(tmp_path)
    _write(src, _current_file())
    merged = cs.save_settings(src, {"methods": {"charuco": {"min_corners": 11}}})
    assert merged["methods"]["charuco"]["min_corners"] == 11
    assert cs.load_settings(src)["image"]["image_format"] == "calib%05d.tif"


def test_every_key_of_the_template_is_required(tmp_path):
    """Every writer starts a new file from default_settings(), so all its keys are."""
    template = cs.default_settings()

    def leaves(d, prefix=""):
        for key, value in d.items():
            path = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                yield from leaves(value, path)
            else:
                yield path

    for dotted in leaves(template):
        doc = _current_file()
        parent = doc
        *head, last = dotted.split(".")
        for part in head:
            parent = parent[part]
        del parent[last]
        assert [i.path for i in cs.validate_settings(copy.deepcopy(doc))] == [dotted]


# ---------------------------------------------------------------------------
# The GUI routes: a refused file is answered before any calibration route runs
# ---------------------------------------------------------------------------


class _RouteConfig:
    """The Config members the calibration blueprints read, with one source."""

    def __init__(self, source: Path):
        self._source = source
        self.calibration = {"active": "planar", "source_idx": 0}
        self.camera_count = 1
        self.camera_numbers = [1]
        self.time_resolved = False

    def get_calibration_source(self, idx: int) -> Path:
        return self._source


@pytest.fixture
def client_for(monkeypatch):
    """A backend client over both calibration blueprints for a source."""
    from flask import Flask

    import pivtools_gui.calibration.app.stepped_views as stepped_views
    import pivtools_gui.calibration.app.views as views
    from pivtools_gui.errors import register_json_error_handlers

    def make(source: Path):
        config = _RouteConfig(source)
        monkeypatch.setattr(views, "get_config", lambda: config)
        monkeypatch.setattr(stepped_views, "get_config", lambda: config)
        app = Flask(__name__)
        register_json_error_handlers(app)
        app.register_blueprint(views.calibration_bp, url_prefix="/backend")
        app.register_blueprint(
            stepped_views.calibration_stepped_bp, url_prefix="/backend"
        )
        return app.test_client()

    return make


def _refused_source(tmp_path: Path) -> tuple:
    src = _source(tmp_path)
    doc = _current_file()
    doc["image"]["start_index"] = 1
    return src, _write(src, doc)


def _assert_refused_file_body(response, path: Path) -> None:
    from pivtools_core.config_schema.calibration_sidecar import START_INDEX_HINT

    assert response.status_code == 422
    body = response.get_json()
    assert body["status"] == "CONFIG_REFUSED"
    assert body["success"] is False
    assert body["settings_file"] == str(path)
    assert body["issues"] == [
        {
            "path": "image.start_index",
            "message": "was removed",
            "hint": START_INDEX_HINT,
        }
    ]
    assert body["text"] == body["error"]
    assert body["text"].startswith(
        f"Calibration settings {path} were refused: 1 problem."
    )


@pytest.mark.parametrize(
    "url",
    [
        "/backend/calibration/settings?source_path_idx=0",
        "/backend/calibration/figures?source_path_idx=0&camera=1",
        "/backend/calibration/stepped/restore_sequence?source_path_idx=0&method=planar&camera=1",
    ],
)
def test_a_refused_file_answers_every_calibration_route(tmp_path, client_for, url):
    src, path = _refused_source(tmp_path)
    _assert_refused_file_body(client_for(src).get(url), path)


@pytest.mark.parametrize(
    "verb, url, body",
    [
        (
            "GET",
            "/backend/calibration/stepped/sequence_pose_detection"
            "?sequence_id=gone&camera=1&frame_idx=1",
            None,
        ),
        (
            "POST",
            "/backend/calibration/stepped/snap_fiducial",
            {"sequence_id": "gone", "camera": 1, "click_x": 1.0, "click_y": 2.0},
        ),
    ],
    ids=["pose", "snap"],
)
def test_a_stepped_route_reading_only_its_sequence_is_not_gated_on_an_unnamed_source(
    tmp_path, client_for, verb, url, body
):
    """The pose fetch and the snap read the cached sequence alone and name no source:
    a refused settings.yaml of some source does not stop them; the sequence answers."""
    src, _path = _refused_source(tmp_path)
    client = client_for(src)
    r = client.get(url) if verb == "GET" else client.post(url, json=body)
    assert r.status_code == 410, r.get_json()
    assert "not found" in r.get_json()["error"]


class _TwoSourceConfig(_RouteConfig):
    """Two calibration sources: index 0 and index 1."""

    def __init__(self, first: Path, second: Path):
        super().__init__(first)
        self._sources = [first, second]

    def get_calibration_source(self, idx: int) -> Path:
        return self._sources[idx]


def test_a_live_sequence_of_another_source_is_refused_without_reading_that_source(
    tmp_path, monkeypatch, client_for
):
    """The request names a good source; the detected sequence belongs to another
    source whose settings.yaml is refused. A generate acts on the request's source
    alone, so the sequence is refused as another source's and that file is never
    read."""
    import time
    from types import SimpleNamespace

    import pivtools_gui.calibration.app.stepped_views as stepped_views
    import pivtools_gui.calibration.app.views as views

    good = tmp_path / "good"
    good.mkdir()
    _write(good, _current_file())
    refused, _path = _refused_source(tmp_path)
    client = client_for(good)
    config = _TwoSourceConfig(good, refused)
    monkeypatch.setattr(views, "get_config", lambda: config)
    monkeypatch.setattr(stepped_views, "get_config", lambda: config)
    monkeypatch.setitem(
        stepped_views._sequence_cache,
        "seq",
        {
            "created_at": time.time(),
            "cameras": [1],
            "frame_indices": [1],
            "datum_frame_idx": 1,
            "params": SimpleNamespace(board=lambda: "stepped"),
            "source": refused,
        },
    )
    response = client.post(
        "/backend/calibration/stepped/generate_model",
        json={
            "source_path_idx": 0,
            "sequence_id": "seq",
            "method": "planar",
            "camera": 1,
        },
    )
    assert response.status_code == 409, response.get_json()
    assert response.get_json() == {
        "success": False,
        "error": stepped_views.SEQUENCE_OF_ANOTHER_SOURCE,
    }


def _stepped_generate_with_figures(monkeypatch, client_for, tmp_path, own_source):
    """Generate, with figures, from a restored sequence of ``own_source`` (index 1),
    whose frames hold no pixels. The request names that source and carries dt; its
    settings.yaml is read (the gate's check, then the model type) before the frames
    are re-read for the figures."""
    import time
    from types import SimpleNamespace

    import pivtools_gui.calibration.app.stepped_views as stepped_views
    import pivtools_gui.calibration.app.views as views

    good = tmp_path / "good"
    good.mkdir()
    _write(good, _current_file())
    client = client_for(good)
    config = _TwoSourceConfig(good, own_source)
    monkeypatch.setattr(views, "get_config", lambda: config)
    monkeypatch.setattr(stepped_views, "get_config", lambda: config)
    monkeypatch.setitem(
        stepped_views._sequence_cache,
        "seq",
        {
            "created_at": time.time(),
            "cameras": [1],
            "frame_indices": [1],
            "datum_frame_idx": 1,
            "params": SimpleNamespace(board=lambda: "stepped"),
            "source": own_source,
            "image_format": None,
            "image_type": None,
            "images": {},
        },
    )
    monkeypatch.setattr(
        stepped_views.job_manager,
        "create_job",
        lambda *a, **k: pytest.fail("the settings refusal must stop the route"),
    )
    return client.post(
        "/backend/calibration/stepped/generate_model",
        json={
            "source_path_idx": 1,
            "sequence_id": "seq",
            "method": "planar",
            "camera": 1,
            "dt": 1e-3,
        },
    )


def test_a_refused_file_of_a_sequence_generated_with_figures_reaches_the_client(
    tmp_path, monkeypatch, client_for
):
    """The sequence's own source's settings.yaml is refused: it is answered as the
    refused file, not turned into a placeholder figure and a log line."""
    refused, path = _refused_source(tmp_path)
    response = _stepped_generate_with_figures(
        monkeypatch, client_for, tmp_path, refused
    )
    _assert_refused_file_body(response, path)


def test_a_missing_file_of_a_sequence_generated_with_figures_is_refused_naming_it(
    tmp_path, monkeypatch, client_for
):
    own = tmp_path / "no_settings"
    own.mkdir()
    response = _stepped_generate_with_figures(monkeypatch, client_for, tmp_path, own)
    assert response.status_code == 400
    assert response.get_json() == {
        "success": False,
        "error": cs.missing_settings_message(own),
    }


def test_the_stepped_figure_reload_leaves_a_placeholder_for_an_unreadable_frame(
    tmp_path, monkeypatch, caplog
):
    """A frame whose image file is gone since detection (the restored sequence holds
    no pixels) gets a placeholder figure and a warning naming the frame: the fit
    needs no pixels, so the model is still generated."""
    import logging

    import pivtools_gui.calibration.app.stepped_views as stepped_views

    src = _source(tmp_path)
    _write(src, _current_file())
    config = _RouteConfig(src)
    monkeypatch.setattr(stepped_views, "get_config", lambda: config)
    entry = {
        "cameras": [1],
        "frame_indices": [3],
        "image_format": "calib%05d.tif",
        "image_type": "standard",
        "images": {},
    }
    with caplog.at_level(logging.WARNING, logger=stepped_views.logger.name):
        stepped_views._reread_images(entry, 0)
    assert entry["images"] == {1: [None]}
    assert "cam1 frame3 failed" in caplog.text


def test_a_refused_file_answers_a_post_that_names_its_source(tmp_path, client_for):
    src, path = _refused_source(tmp_path)
    response = client_for(src).post(
        "/backend/calibration/detect_datum", json={"source_path_idx": 0, "camera": 1}
    )
    _assert_refused_file_body(response, path)


def test_a_job_poll_answers_while_the_file_is_refused(tmp_path, client_for):
    src, _ = _refused_source(tmp_path)
    response = client_for(src).get("/backend/calibration/apply/status/no-such-job")
    assert response.status_code != 422
    assert response.get_json().get("status") != "CONFIG_REFUSED"


def test_a_refused_save_answers_400_and_writes_nothing(tmp_path, client_for):
    src = _source(tmp_path)
    path = _write(src, _current_file())
    before = path.read_bytes()
    response = client_for(src).post(
        "/backend/calibration/settings",
        json={"source_path_idx": 0, "settings": {"rig": {"interpolator": "bilinear"}}},
    )
    assert response.status_code == 400
    body = response.get_json()
    assert body["status"] == "CONFIG_REFUSED"
    assert body["settings_file"] == str(path)
    assert [i["path"] for i in body["issues"]] == ["rig.interpolator"]
    assert body["text"].startswith(f"The change was not saved ({path} is unchanged)")
    assert path.read_bytes() == before


def test_a_refused_first_save_through_the_route_says_nothing_was_written(
    tmp_path, client_for
):
    src = _source(tmp_path)
    path = cs.settings_path(src)
    response = client_for(src).post(
        "/backend/calibration/settings",
        json={"source_path_idx": 0, "settings": {"rig": {"interpolator": "bilinear"}}},
    )
    assert response.status_code == 400
    body = response.get_json()
    assert body["status"] == "CONFIG_REFUSED"
    assert body["text"].startswith(
        f"The change was not saved (nothing was written to {path})"
    )
    assert not path.exists()


def test_an_unknown_settings_block_is_a_refused_save(tmp_path, client_for):
    src = _source(tmp_path)
    _write(src, _current_file())
    response = client_for(src).post(
        "/backend/calibration/settings",
        json={"source_path_idx": 0, "settings": {"methodz": {}}},
    )
    assert response.status_code == 400
    body = response.get_json()
    assert [i["path"] for i in body["issues"]] == ["methodz"]
    assert body["issues"][0]["hint"] == "did you mean 'methods'?"


def test_a_refused_first_save_leaves_no_seeded_file(tmp_path, client_for):
    """The first save writes the record seed and the change together, or nothing."""
    src = _source(tmp_path)
    response = client_for(src).post(
        "/backend/calibration/settings",
        json={"source_path_idx": 0, "settings": {"rig": {"dt": -1.0}}},
    )
    assert response.status_code == 400
    assert not cs.settings_path(src).exists()


# How long a seed waits for a second save to reach the seed too. Long enough for a
# thread that is not held by the save's lock to arrive; short enough that a save
# that is held (the fixed behaviour) costs the test one wait.
_SEED_RENDEZVOUS_S = 1.0


def _rendezvous_seed(calls: list):
    """A seed that records its calls and waits for a second caller to arrive.

    Two saves that both decide the file is absent both reach the seed together,
    so the one that writes second carries a seed without the other's block.
    """
    import threading

    both_in = threading.Event()
    count_lock = threading.Lock()

    def seed(*_args) -> dict:
        with count_lock:
            calls.append(threading.get_ident())
            if len(calls) >= 2:
                both_in.set()
        both_in.wait(timeout=_SEED_RENDEZVOUS_S)
        doc = cs.default_settings()
        doc["rig"]["dt"] = 7e-6
        return doc

    return seed


def _run_together(*actions) -> list:
    """Run each action on its own thread at once; their results, re-raising any error."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=len(actions)) as pool:
        futures = [pool.submit(action) for action in actions]
        return [future.result() for future in futures]


_GLOBAL_BLOCK = {"global_coordinates": {"enabled": True, "datum_pixel": [10.0, 20.0]}}
_SCALE_BLOCK = {"methods": {"scale_factor": {"px_per_mm": 12.5, "use_images": False}}}


def test_two_first_saves_at_once_keep_both_blocks(tmp_path):
    """Two first saves of one source at once: the seed is taken once, by whichever
    save finds the file absent under the lock, and the other merges over the file
    it wrote, so neither save's block is lost."""
    src = _source(tmp_path)
    calls: list = []
    seed = _rendezvous_seed(calls)
    _run_together(
        lambda: cs.save_settings(src, _GLOBAL_BLOCK, base_when_absent=seed),
        lambda: cs.save_settings(src, _SCALE_BLOCK, base_when_absent=seed),
    )
    stored = cs.read_stored_settings(src)
    assert len(calls) == 1
    assert stored["rig"]["dt"] == 7e-6
    assert stored["global_coordinates"]["enabled"] is True
    assert stored["global_coordinates"]["datum_pixel"] == [10.0, 20.0]
    assert stored["methods"]["scale_factor"]["px_per_mm"] == 12.5


def test_two_first_saves_through_the_route_at_once_keep_both_blocks(
    tmp_path, monkeypatch, client_for
):
    """The global-coordinates autosave and the scale-factor form both saving a new
    source at once: the stored file holds the record seed and both blocks."""
    import pivtools_gui.calibration.app.views as views

    src = _source(tmp_path)
    calls: list = []
    monkeypatch.setattr(views, "seed_settings", _rendezvous_seed(calls))
    clients = [client_for(src), client_for(src)]

    def post(client, block):
        return lambda: client.post(
            "/backend/calibration/settings",
            json={"source_path_idx": 0, "settings": block},
        )

    responses = _run_together(
        post(clients[0], _GLOBAL_BLOCK), post(clients[1], _SCALE_BLOCK)
    )
    assert [r.status_code for r in responses] == [200, 200]
    stored = cs.read_stored_settings(src)
    assert stored["global_coordinates"]["datum_pixel"] == [10.0, 20.0]
    assert stored["methods"]["scale_factor"]["px_per_mm"] == 12.5
    assert stored["rig"]["dt"] == 7e-6
    assert len(calls) == 1


def test_a_save_to_an_existing_file_takes_no_seed(tmp_path):
    src = _source(tmp_path)
    _write(src, _current_file())
    calls: list = []
    cs.save_settings(src, _SCALE_BLOCK, base_when_absent=_rendezvous_seed(calls))
    assert calls == []
    assert cs.read_stored_settings(src)["rig"]["dt"] == 5e-6


def test_a_blank_file_opens_in_the_gui(tmp_path, client_for):
    """init-settings writes the image block unset; the GUI must show it to be filled."""
    src = _source(tmp_path)
    cs.save_settings(src, {})
    response = client_for(src).get("/backend/calibration/settings?source_path_idx=0")
    assert response.status_code == 200
    body = response.get_json()
    assert body["exists"] is True
    assert body["settings"]["image"]["image_format"] is None
    assert body["settings"] == cs.read_stored_settings(src)


def test_the_check_leaves_a_form_body_to_its_route(tmp_path):
    """Reading the body for a source index must not consume a form upload."""
    from flask import Blueprint, Flask, jsonify, request

    from pivtools_gui.calibration.settings_gate import gate_settings

    src = _source(tmp_path)
    _write(src, _current_file())
    blueprint = Blueprint("form_echo", __name__)
    gate_settings(blueprint, lambda params: src)

    @blueprint.route("/echo", methods=["POST"])
    def echo():
        return jsonify(request.form.to_dict())

    app = Flask(__name__)
    app.register_blueprint(blueprint)
    response = app.test_client().post("/echo", data={"source_path_idx": "0", "a": "1"})
    assert response.get_json() == {"source_path_idx": "0", "a": "1"}


# ---------------------------------------------------------------------------
# The CLI prints the refusal and exits 1
# ---------------------------------------------------------------------------


def test_a_cli_calibration_command_prints_the_refusal_and_exits_1(
    tmp_path, monkeypatch, capsys
):
    import sys

    import pivtools_cli.calibration_cli as calibration_cli
    from pivtools_cli import cli as top_cli

    src, path = _refused_source(tmp_path)
    config = _RouteConfig(src)
    config.calibration["active"] = "planar"
    monkeypatch.setattr(calibration_cli, "get_config", lambda: config)
    monkeypatch.delenv("PIVTOOLS_DEBUG", raising=False)
    monkeypatch.setattr(sys, "argv", ["pivtools-cli", "detect-charuco"])
    with pytest.raises(SystemExit) as info:
        top_cli.main()
    assert info.value.code == 1
    err = capsys.readouterr().err
    assert err.startswith(f"Calibration settings {path} were refused: 1 problem.")
    assert "image.start_index: was removed" in err
    assert "Traceback" not in err


# ---------------------------------------------------------------------------
# The record seed writes only keys the schema accepts
# ---------------------------------------------------------------------------

_STEPPED_GEOMETRY = {
    "board_type": "stepped",
    "dot_spacing_mm": 15.0,
    "step_height_mm": 3.0,
    "board_thickness_mm": 14.8,
    "model_type": "polynomial3d",
}


_SEEDED_STEPPED_BOARD = {
    "kind": "custom_dot",
    "pitch_mm": 15.0,
    "dot_diameter_mm": None,
    "stepped": True,
    "step_mm": 3.0,
    "level_offset_mm": None,
    "thickness_mm": 14.8,
}


def test_a_seed_from_a_stepped_stereo_record_saves(tmp_path):
    """A stepped stereo record seeds a custom stepped board; the Stereo tab stores
    no model, so its stamped model type seeds nothing."""
    from test_calibration_self_cal import _stereo_record

    from pivtools_gui.calibration import record as REC
    from pivtools_gui.calibration.settings_seed import seed_settings

    src = _source(tmp_path)
    record = _stereo_record()
    record.board_type = "stepped"
    record.board_meta = {"geometry": dict(_STEPPED_GEOMETRY)}
    REC.save_stereo(record, REC.stereo_model_dir_for_source(src, 1, 2, "stepped"))
    seeded = seed_settings(src)
    assert seeded["board"] == _SEEDED_STEPPED_BOARD
    assert seeded["methods"]["planar"]["model_type"] == "polynomial"
    cs.save_settings(src, seeded)
    assert cs.load_settings(src)["board"] == _SEEDED_STEPPED_BOARD


def test_a_seed_from_a_stepped_mono_record_saves(tmp_path):
    """A mono stepped record seeds its board and the Planar polynomial."""
    from pivtools_gui.calibration import record as REC
    from pivtools_gui.calibration.pipeline import build_scale_factor_record
    from pivtools_gui.calibration.settings_seed import seed_settings

    src = _source(tmp_path)
    record = build_scale_factor_record(
        camera=1,
        origin_px=(0.0, 0.0),
        px_per_mm=10.0,
        dt=1.0,
        x_dir="right",
        y_dir="up",
    )
    record.board_meta = {"geometry": dict(_STEPPED_GEOMETRY)}
    REC.save_mono(record, REC.mono_model_dir_for_source(src, 1, "stepped"))
    seeded = seed_settings(src)
    assert seeded["board"] == _SEEDED_STEPPED_BOARD
    assert seeded["methods"]["planar"]["model_type"] == "polynomial"
    cs.save_settings(src, seeded)
    assert cs.planar_model_type(cs.load_settings(src)) == "polynomial3d"


def test_a_custom_stepped_board_is_seeded_back_from_its_newest_record(tmp_path):
    """A custom stepped board whose second level is not offset by half the pitch comes
    back whole from the geometry its record stamps: pitch, dot diameter, step, level
    offset and thickness."""
    from pivtools_gui.calibration import record as REC
    from pivtools_gui.calibration.detection.dot_board import (
        DotBoardParams,
        detector_board,
    )
    from pivtools_gui.calibration.pipeline import build_scale_factor_record
    from pivtools_gui.calibration.settings_seed import seed_settings

    block = {
        "kind": "custom_dot",
        "pitch_mm": 10.0,
        "dot_diameter_mm": 2.5,
        "stepped": True,
        "step_mm": 2.0,
        "level_offset_mm": 3.0,  # not pitch / 2
        "thickness_mm": 12.0,
    }
    src = _source(tmp_path)
    record = build_scale_factor_record(
        camera=1,
        origin_px=(0.0, 0.0),
        px_per_mm=10.0,
        dt=1.0,
        x_dir="right",
        y_dir="up",
    )
    record.board_meta = {
        "geometry": REC.geometry_meta(
            "stepped",
            DotBoardParams(detector_board(block)),
            model_type="pinhole",
        )
    }
    REC.save_mono(record, REC.mono_model_dir_for_source(src, 1, "stepped"))
    seeded = seed_settings(src)
    assert seeded["board"] == block
    cs.save_settings(src, seeded)
    assert detector_board(cs.load_settings(src)["board"]) == detector_board(block)


# ---------------------------------------------------------------------------
# The schema's name lists are the readers' name lists
# ---------------------------------------------------------------------------


def test_the_allowed_names_match_their_readers():
    from pivtools_core.config_schema import calibration_sidecar as sidecar
    from pivtools_core.config_schema.spec import IMAGE_TYPE_PIVRAW, IMAGE_TYPES
    from pivtools_gui.calibration import record as REC
    from pivtools_gui.calibration.camera_model import DistortionModel

    assert sidecar.DISTORTION_MODELS == tuple(m.value for m in DistortionModel)
    assert set(sidecar.PLANAR_MODEL_TYPES) <= set(REC.KNOWN_MODEL_TYPES)
    assert cs.STEREO_MODEL_TYPE in REC.STEREO_MODEL_TYPES
    assert set(cs.BOARD_BACKENDS) == {"charuco", "dotboard", "stepped"}
    assert set(sidecar.CALIBRATION_IMAGE_TYPES) | {IMAGE_TYPE_PIVRAW} == set(
        IMAGE_TYPES
    )
    assert cs.NON_CALIBRATION_IMAGE_TYPES == sidecar.NON_CALIBRATION_IMAGE_TYPES


# ---------------------------------------------------------------------------
# Reset: a refused file set aside, so the source reopens from its model records
# ---------------------------------------------------------------------------


def _set_aside_files(src: Path) -> list:
    return sorted(cs.settings_path(src).parent.glob("settings.refused-*.yaml"))


def test_a_refused_file_is_set_aside_whole(tmp_path):
    src, path = _refused_source(tmp_path)
    before = path.read_bytes()
    kept = cs.set_aside_refused_settings(src)
    assert not path.exists()
    assert _set_aside_files(src) == [kept]
    assert kept.read_bytes() == before


def test_a_file_that_reads_is_never_set_aside(tmp_path):
    src = _source(tmp_path)
    path = _write(src, _current_file())
    before = path.read_bytes()
    with pytest.raises(ValueError, match="nothing to reset"):
        cs.set_aside_refused_settings(src)
    assert path.read_bytes() == before
    assert _set_aside_files(src) == []


def test_a_source_with_no_file_has_nothing_to_set_aside(tmp_path):
    with pytest.raises(cs.CalibrationSettingsMissing):
        cs.set_aside_refused_settings(_source(tmp_path))


def test_the_refusal_text_names_the_reset_button(tmp_path):
    src, _ = _refused_source(tmp_path)
    assert "Reset settings" in str(_refusal(src))


def test_the_reset_route_passes_the_gate_and_the_source_reopens_from_its_records(
    tmp_path, client_for
):
    src, path = _refused_source(tmp_path)
    client = client_for(src)
    response = client.post(
        "/backend/calibration/settings/reset", json={"source_path_idx": 0}
    )
    assert response.status_code == 200
    body = response.get_json()
    assert body["status"] == "success"
    assert body["settings_file"] == str(path)
    assert [Path(body["kept_as"])] == _set_aside_files(src)
    reopened = client.get("/backend/calibration/settings?source_path_idx=0")
    assert reopened.status_code == 200
    assert reopened.get_json()["exists"] is False


def test_the_reset_route_leaves_a_file_that_reads(tmp_path, client_for):
    src = _source(tmp_path)
    path = _write(src, _current_file())
    before = path.read_bytes()
    response = client_for(src).post(
        "/backend/calibration/settings/reset", json={"source_path_idx": 0}
    )
    assert response.status_code == 409
    assert "nothing to reset" in response.get_json()["error"]
    assert path.read_bytes() == before


# ---------------------------------------------------------------------------
# Schema 2: a file from an older PIVTOOLs is refused with one sentence
# ---------------------------------------------------------------------------

# A schema-1 settings.yaml as its writer wrote it: board geometry in the
# per-board method blocks, fix_k2 and use_release_object untemplated.
_SCHEMA_1_FILE = {
    "schema_version": 1,
    "image": {
        "image_format": "calib%05d.tif",
        "image_type": "standard",
        "n_views": None,
        "zero_based_indexing": False,
        "use_camera_subfolders": False,
        "camera_subfolders": [],
    },
    "rig": {
        "camera": 1,
        "camera_pair": [1, 2],
        "dt": 5e-6,
        "datum_frame": 1,
        "interpolator": "lanczos",
        "piv_type": "instantaneous",
    },
    "fit": {
        "distortion_model": "standard",
        "fix_aspect_ratio": True,
        "self_cal_n_images": 20,
        "world_frame": "default",
        "world_frame_cam2": None,
        "world_frame_grid": None,
        "world_frame_grid_cam2": None,
    },
    "global_coordinates": {
        "enabled": False,
        "datum_camera": 1,
        "datum_pixel": None,
        "datum_physical": [0.0, 0.0],
        "datum_frame": 1,
        "overlap_pairs": [],
    },
    "methods": {
        "dotboard": {"dot_spacing_mm": 15.0, "k_neighbors": 9, "model_type": "pinhole"},
        "charuco": {
            "squares_h": None,
            "squares_v": None,
            "square_size": None,
            "marker_ratio": 0.5,
            "aruco_dict": "DICT_4X4_1000",
            "min_corners": 6,
            "model_type": "pinhole",
        },
        "stepped": {
            "dot_spacing_mm": None,
            "step_height_mm": None,
            "board_thickness_mm": None,
            "level_offset_mm": None,
        },
        "stepped_stereo": {"stereo_config": "auto", "model_type": "pinhole"},
        "scale_factor": {"px_per_mm": None, "use_images": True},
    },
}

OLDER_FILE_SENTENCE = "made by an older PIVTOOLs, please recalibrate"


def test_a_file_from_an_older_pivtools_is_refused_with_one_sentence(tmp_path):
    src = _source(tmp_path)
    path = _write(src, _SCHEMA_1_FILE)
    refusal = _refusal(src)
    (issue,) = refusal.issues
    assert issue.path == "schema_version"
    assert OLDER_FILE_SENTENCE in issue.message
    assert "Reset settings" in str(refusal)
    assert refusal.path == path


def test_a_file_from_a_newer_pivtools_is_refused_asking_for_an_update(tmp_path):
    src = _source(tmp_path)
    doc = _current_file()
    doc["schema_version"] = cs.SCHEMA_VERSION + 1
    _write(src, doc)
    (issue,) = _refusal(src).issues
    assert issue.path == "schema_version"
    assert "newer PIVTOOLs" in issue.message


def test_an_older_file_is_set_aside_and_the_source_reopens_from_its_records(tmp_path):
    from pivtools_gui.calibration.settings_seed import seed_settings

    src = _source(tmp_path)
    path = _write(src, _SCHEMA_1_FILE)
    kept = cs.set_aside_refused_settings(src)
    assert not path.exists()
    assert kept.exists()
    cs.save_settings(src, seed_settings(src))
    assert cs.read_stored_settings(src)["schema_version"] == cs.SCHEMA_VERSION


# ---------------------------------------------------------------------------
# Schema 2: the board block
# ---------------------------------------------------------------------------


def _with_board(board) -> dict:
    doc = _current_file()
    doc["board"] = board
    return doc


def _custom_dot(**values) -> dict:
    board = cs.board_templates()["custom_dot"]
    board.update(values)
    return board


def _charuco(**values) -> dict:
    board = cs.board_templates()["charuco"]
    board.update(values)
    return board


def test_a_new_file_has_no_board_and_a_reader_that_needs_one_says_so():
    settings = _current_file()
    assert settings["board"] is None
    assert cs.validate_settings(settings) == []
    with pytest.raises(ValueError, match="no calibration board"):
        cs.board_backend(settings)


def test_the_board_templates_are_valid_board_blocks():
    templates = cs.board_templates()
    assert sorted(templates) == ["charuco", "custom_dot"]
    for kind, board in templates.items():
        assert board["kind"] == kind
        assert cs.validate_settings(_with_board(board)) == []


@pytest.mark.parametrize(
    "preset_id", ["lavision-309-15-3", "lavision-type-11", "lavision-qr7-560-21.2"]
)
def test_a_preset_board_round_trips_to_the_detector_drawing(tmp_path, preset_id):
    """The stored geometry is the preset file exactly: the detector's board input."""
    from pivtools_gui.calibration import boards

    src = _source(tmp_path)
    cs.save_settings(src, _with_board(boards.preset_board(preset_id)))
    board = cs.load_settings(src)["board"]
    assert board["kind"] == "preset"
    assert board["preset"] == preset_id
    assert board["geometry"] == boards.load_preset(preset_id)


def test_a_custom_dot_board_and_a_charuco_board_are_stored(tmp_path):
    src = _source(tmp_path)
    dot = _custom_dot(pitch_mm=10.0, dot_diameter_mm=2.0, stepped=True, step_mm=2.0)
    cs.save_settings(src, _with_board(dot))
    assert cs.load_settings(src)["board"] == dot
    charuco = _charuco(squares_h=10, squares_v=7, square_size=0.03)
    cs.save_settings(src, {"board": charuco})
    assert cs.load_settings(src)["board"] == charuco


def test_a_board_save_replaces_the_whole_board(tmp_path):
    """Switching board kind leaves no key of the old kind behind."""
    from pivtools_gui.calibration import boards

    src = _source(tmp_path)
    cs.save_settings(src, _with_board(boards.preset_board("lavision-309-15-3")))
    charuco = _charuco(squares_h=10, squares_v=7, square_size=0.03)
    cs.save_settings(src, {"board": charuco})
    assert cs.load_settings(src)["board"] == charuco


def test_a_malformed_preset_geometry_is_refused_naming_the_key():
    from pivtools_gui.calibration import boards

    board = boards.preset_board("lavision-309-15-3")
    del board["geometry"]["pitch_mm"]
    issues = cs.validate_settings(_with_board(board))
    assert [i.path for i in issues] == ["board.geometry.pitch_mm"]


def test_a_preset_whose_id_disagrees_with_its_geometry_is_refused():
    from pivtools_gui.calibration import boards

    board = boards.preset_board("lavision-309-15-3")
    board["preset"] = "lavision-type-11"
    (issue,) = cs.validate_settings(_with_board(board))
    assert issue.path == "board.preset"
    assert "lavision-309-15-3" in issue.message


@pytest.mark.parametrize("old", ["dotboard", "stepped"])
def test_an_old_board_name_is_refused_naming_the_new_kinds(old):
    (issue,) = cs.validate_settings(_with_board({"kind": old}))
    assert issue.path == "board.kind"
    assert "custom_dot" in issue.hint and "preset" in issue.hint


@pytest.mark.parametrize(
    "board, path, message",
    [
        (_custom_dot(pitch_mm=0.0), "board.pitch_mm", "must be > 0"),
        (_custom_dot(stepped="yes"), "board.stepped", "must be true or false"),
        (_custom_dot(step_mm=-1.0), "board.step_mm", "must be > 0"),
        (_charuco(marker_ratio=1.0), "board.marker_ratio", "must be < 1"),
        (_charuco(marker_ratio=0.0), "board.marker_ratio", "must be > 0"),
        (_charuco(squares_h=1), "board.squares_h", "must be >= 2"),
        (_charuco(aruco_dict="DICT_4X4_100O"), "board.aruco_dict", "is not one of"),
    ],
)
def test_a_board_value_a_detector_cannot_use_is_refused(board, path, message):
    (issue,) = cs.validate_settings(_with_board(board))
    assert issue.path == path
    assert message in issue.message


def test_a_missing_board_key_names_its_template_value():
    board = _custom_dot()
    del board["stepped"]
    (issue,) = cs.validate_settings(_with_board(board))
    assert issue.path == "board.stepped"
    assert issue.hint == "add 'stepped: false', the value a new settings.yaml has"


@pytest.mark.parametrize(
    "board, backend",
    [
        ("lavision-309-15-3", "stepped"),
        ("lavision-type-11", "stepped"),
        ("lavision-qr7-560-21.2", "dotboard"),
        (_custom_dot(pitch_mm=5.0), "dotboard"),
        (_custom_dot(pitch_mm=5.0, stepped=True), "stepped"),
        (_charuco(squares_h=5), "charuco"),
    ],
)
def test_the_board_picks_the_detection_backend(board, backend):
    from pivtools_gui.calibration import boards

    if isinstance(board, str):
        board = boards.preset_board(board)
    assert cs.board_backend(_with_board(board)) == backend


# ---------------------------------------------------------------------------
# Schema 2: models and fit knobs
# ---------------------------------------------------------------------------


def test_the_template_models_are_polynomial_planar_and_pinhole_stereo():
    template = cs.default_settings()
    assert template["methods"]["planar"] == {"model_type": "polynomial"}
    assert "model_type" not in template["methods"]["stereo"]
    assert cs.STEREO_MODEL_TYPE == "pinhole"


@pytest.mark.parametrize(
    "stored, board, resolved",
    [
        ("polynomial", _custom_dot(pitch_mm=5.0), "polynomial"),
        ("polynomial", _custom_dot(pitch_mm=5.0, stepped=True), "polynomial3d"),
        ("polynomial", "lavision-309-15-3", "polynomial3d"),
        ("pinhole", "lavision-309-15-3", "pinhole"),
        ("polynomial", _charuco(squares_h=5), "polynomial"),
    ],
)
def test_a_planar_polynomial_is_three_dimensional_on_a_stepped_board(
    stored, board, resolved
):
    from pivtools_gui.calibration import boards

    if isinstance(board, str):
        board = boards.preset_board(board)
    settings = _with_board(board)
    settings["methods"]["planar"]["model_type"] = stored
    assert cs.planar_model_type(settings) == resolved


@pytest.mark.parametrize("stored", ["pinhole", "polynomial"])
@pytest.mark.parametrize(
    "board",
    ["lavision-309-15-3", _custom_dot(pitch_mm=5.0), _charuco(squares_h=5)],
)
def test_the_multi_camera_model_is_the_stored_planar_type_on_every_board(stored, board):
    """The multi-camera polynomial is one 2D polynomial per camera on any board, so the
    stored type is read as stored, never as the single-camera 3D polynomial."""
    from pivtools_gui.calibration import boards

    if isinstance(board, str):
        board = boards.preset_board(board)
    settings = _with_board(board)
    settings["methods"]["planar"]["model_type"] = stored
    assert cs.joint_model_type(settings) == stored


def test_fix_k2_and_use_release_object_are_templated():
    fit = cs.default_settings()["fit"]
    assert fit["fix_k2"] is True
    assert fit["use_release_object"] is False


@pytest.mark.parametrize(
    "stored, n_views, applied",
    [(True, 1, True), (True, 2, True), (True, 3, False), (False, 1, False)],
)
def test_fix_k2_applies_only_below_three_fitted_views(stored, n_views, applied):
    assert cs.fix_k2_applies(stored, n_views) is applied


@pytest.mark.parametrize("stored", [True, False])
def test_fit_knobs_carry_the_stored_fix_k2_uncounted(stored):
    settings = _current_file()
    settings["fit"]["fix_k2"] = stored
    assert cs.fit_knobs(settings)["few_view_fix_k2"] is stored


def test_the_fit_knobs_are_read_from_the_fit_block():
    settings = _current_file()
    settings["fit"]["use_release_object"] = True
    settings["fit"]["distortion_model"] = "rational"
    settings["fit"]["fix_aspect_ratio"] = False
    assert cs.fit_knobs(settings) == {
        "distortion_model": "rational",
        "fix_aspect_ratio": False,
        "few_view_fix_k2": True,
        "use_release_object": True,
    }


# ---------------------------------------------------------------------------
# The scale-factor axis pair: templated, and one of the four right-handed pairs
# ---------------------------------------------------------------------------


def test_the_scale_factor_axes_are_templated_as_right_and_up():
    block = cs.default_settings()["methods"]["scale_factor"]
    assert (block["x_dir"], block["y_dir"]) == ("right", "up")


@pytest.mark.parametrize("pair", SCALE_FACTOR_AXIS_PAIRS)
def test_every_right_handed_scale_factor_pair_is_accepted(tmp_path, pair):
    src = _source(tmp_path)
    doc = _current_file()
    doc["methods"]["scale_factor"].update(x_dir=pair[0], y_dir=pair[1])
    _write(src, doc)
    loaded = cs.load_settings(src)
    assert (
        loaded["methods"]["scale_factor"]["x_dir"],
        loaded["methods"]["scale_factor"]["y_dir"],
    ) == pair


@pytest.mark.parametrize(
    "x_dir, y_dir, path",
    [
        ("left", "up", "methods.scale_factor"),  # mirrored
        ("right", "left", "methods.scale_factor"),  # one image axis
        ("across", "up", "methods.scale_factor.x_dir"),  # not a direction
    ],
)
def test_a_scale_factor_pair_that_is_not_right_handed_is_refused(
    tmp_path, x_dir, y_dir, path
):
    src = _source(tmp_path)
    doc = _current_file()
    doc["methods"]["scale_factor"].update(x_dir=x_dir, y_dir=y_dir)
    _write(src, doc)
    assert path in _paths(_refusal(src))


def test_the_scale_factor_model_knows_every_direction_the_schema_allows():
    from pivtools_core.config_schema.calibration_sidecar import SCALE_FACTOR_DIRECTIONS
    from pivtools_gui.calibration.camera_model import IMAGE_DIRECTIONS

    assert tuple(IMAGE_DIRECTIONS) == SCALE_FACTOR_DIRECTIONS
