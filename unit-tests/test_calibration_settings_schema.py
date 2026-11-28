"""The calibration settings sidecar (settings.yaml) is checked against a schema.

Every key the writers write is required, every other key is refused (a removed one
with its replacement, a misspelt one with the nearest name), and each value has
its type, allowed names and range. A refused file is refused at read and before a
save; a refused save writes nothing. The refusal is a ``ConfigRefused`` naming the
sidecar file, which the GUI answers as a CONFIG_REFUSED body and the CLI prints.

The accepted and refused shapes below are the shapes found on disk on 27 Nov 2026:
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
    assert loaded["methods"]["dotboard"]["k_neighbors"] == 9


def test_file_from_before_the_start_index_removal_is_refused(tmp_path):
    """Written before 18 Oct: carries image.start_index, lacks the use-images toggle."""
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


def test_stepped_stereo_few_view_switch_is_accepted(tmp_path):
    src = _source(tmp_path)
    doc = _current_file()
    doc["methods"]["stepped_stereo"]["fix_k2"] = True
    doc["methods"]["dotboard"]["fix_k2"] = False
    doc["fit"]["use_release_object"] = True
    _write(src, doc)
    loaded = cs.load_settings(src)
    assert loaded["methods"]["stepped_stereo"]["fix_k2"] is True
    assert cs.fit_knobs(loaded, "dotboard")["use_release_object"] is True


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


@pytest.mark.parametrize(
    "key, value, message",
    [
        ("marker_ratio", 1.0, "must be < 1"),
        ("marker_ratio", 0.0, "must be > 0"),
        ("squares_h", 1, "must be >= 2"),
        ("aruco_dict", "DICT_4X4_100O", "is not one of"),
        ("model_type", "polynomial3d", "is not one of pinhole, polynomial"),
    ],
)
def test_a_charuco_board_opencv_cannot_build_is_refused(tmp_path, key, value, message):
    src = _source(tmp_path)
    doc = _current_file()
    doc["methods"]["charuco"][key] = value
    _write(src, doc)
    (issue,) = _refusal(src).issues
    assert issue.path == f"methods.charuco.{key}"
    assert message in issue.message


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
    text = path.read_text(encoding="utf-8").replace("k_neighbors: 9", "k_neighbors: 0")
    path.write_text(text, encoding="utf-8")
    assert _paths(_refusal(src)) == ["methods.dotboard.k_neighbors"]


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
        cs.save_settings(src, {"methods": {"dotboard": {"k_neighbors": "nine"}}})
    assert not cs.settings_path(src).exists()


def test_a_valid_partial_save_still_merges(tmp_path):
    src = _source(tmp_path)
    _write(src, _current_file())
    merged = cs.save_settings(src, {"methods": {"charuco": {"squares_h": 11}}})
    assert merged["methods"]["charuco"]["squares_h"] == 11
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
        self.calibration = {"active": "dotboard", "source_idx": 0}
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
        "/backend/calibration/figures?camera=1&board=dotboard",
        "/backend/calibration/stepped/inputs?camera=1",
    ],
)
def test_a_refused_file_answers_every_calibration_route(tmp_path, client_for, url):
    src, path = _refused_source(tmp_path)
    _assert_refused_file_body(client_for(src).get(url), path)


class _TwoSourceConfig(_RouteConfig):
    """Two calibration sources: index 0 and index 1."""

    def __init__(self, first: Path, second: Path):
        super().__init__(first)
        self._sources = [first, second]

    def get_calibration_source(self, idx: int) -> Path:
        return self._sources[idx]


def test_a_refused_file_of_a_sequences_own_source_answers_the_stepped_generate(
    tmp_path, monkeypatch, client_for
):
    """The request names a good source; the detected sequence belongs to another
    source whose settings.yaml is refused. The route reads that file itself (the
    gate checked the request's source), and its refusal reaches the client as the
    refused-file answer, not the route's own error."""
    import time
    from types import SimpleNamespace

    import pivtools_gui.calibration.app.stepped_views as stepped_views
    import pivtools_gui.calibration.app.views as views

    good = tmp_path / "good"
    good.mkdir()
    _write(good, _current_file())
    refused, path = _refused_source(tmp_path)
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
            "source_idx": 1,
        },
    )
    response = client.post(
        "/backend/calibration/stepped/generate_model",
        json={
            "source_path_idx": 0,
            "sequence_id": "seq",
            "cameras": [1],
            "model_type": "pinhole",
        },
    )
    _assert_refused_file_body(response, path)


def _stepped_generate_with_figures(monkeypatch, client_for, tmp_path, own_source):
    """Generate from a restored sequence of ``own_source`` (index 1), whose frames
    hold no pixels, so the route re-reads them for the figures. The request names a
    good source (index 0) and carries dt and the clicks, so the sequence's own
    settings.yaml is first read by that figure reload."""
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
            "source_idx": 1,
            "image_format": None,
            "image_type": None,
            "images": {},
        },
    )
    monkeypatch.setattr(
        stepped_views.job_manager,
        "create_job",
        lambda *a, **k: pytest.fail("the figure reload refusal must stop the route"),
    )
    return client.post(
        "/backend/calibration/stepped/generate_model",
        json={
            "source_path_idx": 0,
            "sequence_id": "seq",
            "cameras": [1],
            "model_type": "pinhole",
            "dt": 1e-3,
            "fiducials": {"origin": [0, 0], "x_axis": [1, 0], "y_axis": [0, 1]},
            "clicked_level": "peak",
            "pose_levels": {"1": "peak"},
        },
    )


def test_a_refused_file_read_by_the_stepped_figure_reload_reaches_the_client(
    tmp_path, monkeypatch, client_for
):
    """The figure reload re-reads the sequence's frames through its own source's
    settings.yaml. A refused file there is answered as the refused file, not turned
    into a placeholder figure and a log line."""
    refused, path = _refused_source(tmp_path)
    response = _stepped_generate_with_figures(
        monkeypatch, client_for, tmp_path, refused
    )
    _assert_refused_file_body(response, path)


def test_a_missing_file_read_by_the_stepped_figure_reload_is_refused_naming_it(
    tmp_path, monkeypatch, client_for
):
    own = tmp_path / "no_settings"
    own.mkdir()
    response = _stepped_generate_with_figures(monkeypatch, client_for, tmp_path, own)
    assert response.status_code == 400
    assert response.get_json() == {"error": cs.missing_settings_message(own)}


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
        "source_idx": 0,
        "image_format": "calib%05d.tif",
        "image_type": "standard",
        "images": {},
    }
    with caplog.at_level(logging.WARNING, logger=stepped_views.logger.name):
        stepped_views._reread_images(entry)
    assert entry["images"] == {1: [None]}
    assert "cam1 frame3 failed" in caplog.text


def test_a_refused_file_answers_a_post_that_names_its_source(tmp_path, client_for):
    src, path = _refused_source(tmp_path)
    response = client_for(src).post(
        "/backend/calibration/detect_frame", json={"source_path_idx": 0, "camera": 1}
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
    config.calibration["active"] = "charuco"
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


def test_a_seed_from_a_stepped_stereo_record_saves(tmp_path):
    """A stepped record stamps its model type; it belongs to the stepped stereo block."""
    from test_calibration_self_cal import _stereo_record

    from pivtools_gui.calibration import record as REC
    from pivtools_gui.calibration.settings_seed import seed_settings

    src = _source(tmp_path)
    record = _stereo_record()
    record.board_type = "stepped"
    record.board_meta = {"geometry": dict(_STEPPED_GEOMETRY)}
    REC.save_stereo(record, REC.stereo_model_dir_for_source(src, 1, 2, "stepped"))
    seeded = seed_settings(src)
    assert "model_type" not in seeded["methods"]["stepped"]
    assert seeded["methods"]["stepped"]["dot_spacing_mm"] == 15.0
    assert seeded["methods"]["stepped_stereo"]["model_type"] == "polynomial3d"
    cs.save_settings(src, seeded)
    stored = cs.load_settings(src)["methods"]["stepped_stereo"]
    assert stored["model_type"] == "polynomial3d"


def test_a_seed_from_a_stepped_mono_record_saves(tmp_path):
    """A mono stepped record's model type has no settings key; its geometry is kept."""
    from pivtools_gui.calibration import record as REC
    from pivtools_gui.calibration.pipeline import build_scale_factor_record
    from pivtools_gui.calibration.settings_seed import seed_settings

    src = _source(tmp_path)
    record = build_scale_factor_record(
        camera=1, origin_px=(0.0, 0.0), px_per_mm=10.0, dt=1.0
    )
    record.board_meta = {"geometry": dict(_STEPPED_GEOMETRY)}
    REC.save_mono(record, REC.mono_model_dir_for_source(src, 1, "stepped"))
    seeded = seed_settings(src)
    assert seeded["methods"]["stepped"]["step_height_mm"] == 3.0
    cs.save_settings(src, seeded)
    stored = cs.load_settings(src)["methods"]["stepped"]
    assert stored["board_thickness_mm"] == 14.8


# ---------------------------------------------------------------------------
# The schema's name lists are the readers' name lists
# ---------------------------------------------------------------------------


def test_the_allowed_names_match_their_readers():
    from pivtools_core.config_schema import calibration_sidecar as sidecar
    from pivtools_core.config_schema.spec import IMAGE_TYPE_PIVRAW, IMAGE_TYPES
    from pivtools_gui.calibration import record as REC
    from pivtools_gui.calibration.camera_model import DistortionModel

    assert sidecar.DISTORTION_MODELS == tuple(m.value for m in DistortionModel)
    assert sidecar.STEPPED_STEREO_MODEL_TYPES == REC.STEREO_MODEL_TYPES
    assert set(sidecar.PLANAR_MODEL_TYPES) <= set(REC.KNOWN_MODEL_TYPES)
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
