"""A config change is checked against the schema before it is saved.

``Config.save`` refuses a document the schema refuses: nothing is written, and the
in-memory document goes back to what was last read or written, so a refused change
never lingers in the GUI's shared config. So does a failed write, and a save over
a config.yaml changed on disk since it was read is refused, keeping that change.
The GUI's ``update_config`` route checks
the merged document before saving and answers the CONFIG_REFUSED body
(``pivtools_gui/errors.py``); ``GET /config`` answers it for a refused file, and
carries the computed pair counts in their own ``computed`` field.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml
from fixtures.configs import make_test_config

from pivtools_core.config import Config, ConfigUpdateRefused

TYPO_PATH = "outlier_detection.methods[0].treshold"


def _peak_mag_with_typo(cfg: Config) -> None:
    """Misspell the first outlier test's threshold in ``cfg.data``, as a hand edit would."""
    method = cfg.data["outlier_detection"]["methods"][0]
    assert method["type"] == "peak_mag"
    method["treshold"] = method.pop("threshold")


def test_save_refuses_a_document_the_schema_refuses_and_writes_nothing(tmp_path):
    path = make_test_config(tmp_path)
    before = path.read_bytes()
    cfg = Config(path=str(path))
    saved = copy.deepcopy(cfg.data)

    _peak_mag_with_typo(cfg)
    with pytest.raises(ConfigUpdateRefused) as refused:
        cfg.save()

    assert [issue.path for issue in refused.value.issues] == [
        TYPO_PATH,
        "outlier_detection.methods[0].threshold",
    ]
    assert path.read_bytes() == before
    assert cfg.data == saved


def test_a_refused_save_restores_the_document_last_written(tmp_path):
    """The document a refused save goes back to is the last one saved, not the first read."""
    path = make_test_config(tmp_path)
    cfg = Config(path=str(path))
    cfg.data["images"]["num_images"] = 7
    cfg.save()
    written = path.read_bytes()

    cfg.data["images"]["num_images"] = 0
    with pytest.raises(ConfigUpdateRefused):
        cfg.save()

    assert cfg.data["images"]["num_images"] == 7
    assert path.read_bytes() == written
    assert yaml.safe_load(written)["images"]["num_images"] == 7


def test_a_valid_save_writes_the_document(tmp_path):
    path = make_test_config(tmp_path)
    cfg = Config(path=str(path))
    cfg.data["images"]["num_images"] = 12
    expected = copy.deepcopy(cfg.data)
    cfg.save()
    assert Config(path=str(path)).data == expected
    assert expected["images"]["num_images"] == 12


def test_a_valid_save_holds_and_writes_the_normalised_document(tmp_path):
    """A name written in another case is saved, and then held, as the schema reads it."""
    path = make_test_config(tmp_path)
    cfg = Config(path=str(path))
    cfg.data["instantaneous_piv"]["window_type"] = "Gaussian"
    cfg.data["logging"]["level"] = "debug"

    cfg.save()

    assert cfg.data["instantaneous_piv"]["window_type"] == "gaussian"
    assert cfg.data["logging"]["level"] == "DEBUG"
    assert cfg.data == Config(path=str(path)).data
    written = yaml.safe_load(path.read_text())
    assert written["instantaneous_piv"]["window_type"] == "gaussian"


# ---------------------------------------------------------------- GUI routes


@pytest.fixture
def gui(tmp_path, monkeypatch):
    """The GUI's api blueprint and error handlers on ``tmp_path/config.yaml``.

    No Config is cached at a test's start (``conftest.no_cached_config``), so the
    shared config is read afresh from ``tmp_path`` as on start-up, and the
    routes use the real shared Config, so a refused change that lingered in
    memory would show in the next request.
    """
    from flask import Flask

    import pivtools_gui.app as gui_app
    from pivtools_gui.errors import register_json_error_handlers

    monkeypatch.chdir(tmp_path)
    app = Flask(__name__)
    app.register_blueprint(gui_app.api_bp)
    register_json_error_handlers(app)
    return app.test_client()


def _typo_update() -> dict:
    """An update whose one outlier test misspells ``threshold``."""
    return {"outlier_detection": {"methods": [{"type": "peak_mag", "treshold": 0.3}]}}


def test_an_update_with_a_misspelt_key_is_refused_and_nothing_is_written(tmp_path, gui):
    path = make_test_config(tmp_path)
    before = path.read_bytes()

    r = gui.post("/backend/update_config", json=_typo_update())

    assert r.status_code == 400
    body = r.get_json()
    assert body["status"] == "CONFIG_REFUSED"
    assert {
        "path": TYPO_PATH,
        "message": "unknown key",
        "hint": "did you mean 'threshold'?",
    } in body["issues"]
    assert body["text"].startswith("The change was not saved")
    assert path.read_bytes() == before


def test_a_refused_update_leaves_the_served_config_as_the_file(tmp_path, gui):
    make_test_config(tmp_path)
    before = gui.get("/backend/config").get_json()

    assert gui.post("/backend/update_config", json=_typo_update()).status_code == 400

    assert gui.get("/backend/config").get_json() == before


def test_a_valid_partial_update_is_saved(tmp_path, gui):
    path = make_test_config(tmp_path)

    r = gui.post(
        "/backend/update_config",
        json={
            "outlier_detection": {"methods": [{"type": "peak_mag", "threshold": 0.3}]}
        },
    )

    assert r.status_code == 200
    assert r.get_json()["status"] == "success"
    saved = yaml.safe_load(path.read_text())
    assert saved["outlier_detection"]["methods"] == [
        {"type": "peak_mag", "threshold": 0.3}
    ]


def test_a_refused_file_on_disk_answers_config_refused_from_get_config(tmp_path, gui):
    path = make_test_config(tmp_path)
    doc = yaml.safe_load(path.read_text())
    method = doc["outlier_detection"]["methods"][0]
    method["treshold"] = method.pop("threshold")
    path.write_text(yaml.safe_dump(doc, sort_keys=False))

    r = gui.get("/backend/config")

    assert r.status_code == 503
    body = r.get_json()
    assert body["status"] == "CONFIG_REFUSED"
    assert TYPO_PATH in [issue["path"] for issue in body["issues"]]
    assert body["text"].startswith("config.yaml was refused: 2 problems.")


def test_a_yaml_typo_on_disk_answers_config_refused_with_the_one_line(tmp_path, gui):
    path = make_test_config(tmp_path)
    lines = path.read_text().splitlines()
    lines.insert(1, "  unclosed: [1, 2")
    path.write_text("\n".join(lines) + "\n")

    r = gui.get("/backend/config")

    assert r.status_code == 503
    body = r.get_json()
    assert body["status"] == "CONFIG_REFUSED"
    assert len(body["issues"]) == 1
    assert "\n" not in body["text"]
    assert "not valid YAML" in body["text"]
    assert body["issues"][0]["path"] == body["text"].split(": line ")[0]
    assert body["issues"][0]["path"].endswith("config.yaml")


COMPUTED_KEYS = ("num_frame_pairs", "per_loop_frame_pairs", "pairing_error")


def test_get_config_answers_the_document_and_the_pair_counts_under_their_own_keys(
    tmp_path, gui
):
    make_test_config(tmp_path, {"images": {"num_images": 10}})

    body = gui.get("/backend/config").get_json()

    assert set(body) == {"config", "computed"}
    assert body["computed"] == {
        "num_frame_pairs": 10,
        "per_loop_frame_pairs": 10,
        "pairing_error": None,
    }
    assert not set(COMPUTED_KEYS) & set(body["config"]["images"])
    assert (
        body["config"]["images"]
        == Config(path=str(tmp_path / "config.yaml")).data["images"]
    )


def test_the_served_document_posts_back_unchanged(tmp_path, gui):
    """The document holds config keys only, so the GUI can post it as it came."""
    make_test_config(tmp_path, {"images": {"num_images": 10}})
    before = gui.get("/backend/config").get_json()

    r = gui.post("/backend/update_config", json=before["config"])

    assert r.status_code == 200, r.get_json()
    assert gui.get("/backend/config").get_json() == before


def test_an_update_of_images_or_paths_answers_the_new_counts_in_computed(tmp_path, gui):
    make_test_config(tmp_path, {"images": {"num_images": 10}})

    r = gui.post("/backend/update_config", json={"images": {"num_images": 6}})

    body = r.get_json()
    assert body["computed"] == {
        "num_frame_pairs": 6,
        "per_loop_frame_pairs": 6,
        "pairing_error": None,
    }
    assert not set(COMPUTED_KEYS) & set(body["updated"]["images"])


def test_an_update_of_neither_images_nor_paths_answers_no_counts(tmp_path, gui):
    make_test_config(tmp_path)

    r = gui.post("/backend/update_config", json={"batches": {"size": 4}})

    assert r.status_code == 200
    assert "computed" not in r.get_json()


def _two_cameras(tmp_path: Path) -> Path:
    return make_test_config(
        tmp_path,
        {
            "paths": {
                "camera_count": 2,
                "camera_numbers": [1, 2],
                "camera_subfolders": ["Left", "Right"],
            }
        },
    )


def test_a_camera_count_below_a_selected_camera_is_refused_not_reset(tmp_path, gui):
    """Lowering the count without the selection leaves camera 2 selected on a
    one-camera rig: refused, naming it, rather than the selection rewritten."""
    path = _two_cameras(tmp_path)
    before = path.read_bytes()

    r = gui.post("/backend/update_config", json={"paths": {"camera_count": 1}})

    assert r.status_code == 400
    assert [i["path"] for i in r.get_json()["issues"]] == ["paths.camera_numbers[1]"]
    assert path.read_bytes() == before


def test_a_selected_camera_above_the_count_is_refused_not_clipped(tmp_path, gui):
    path = _two_cameras(tmp_path)

    r = gui.post("/backend/update_config", json={"paths": {"camera_numbers": [2, 3]}})

    assert r.status_code == 400
    assert [i["path"] for i in r.get_json()["issues"]] == ["paths.camera_numbers[1]"]
    assert yaml.safe_load(path.read_text())["paths"]["camera_numbers"] == [1, 2]


def test_a_count_change_with_its_selection_is_saved_as_sent(tmp_path, gui):
    path = _two_cameras(tmp_path)

    r = gui.post(
        "/backend/update_config",
        json={"paths": {"camera_count": 3, "camera_numbers": [2, 3]}},
    )

    assert r.status_code == 200
    assert r.get_json()["updated"]["paths"]["camera_numbers"] == [2, 3]
    saved = yaml.safe_load(path.read_text())["paths"]
    assert (saved["camera_count"], saved["camera_numbers"]) == (3, [2, 3])


def test_a_vector_format_without_a_frame_number_is_refused_not_dropped(tmp_path, gui):
    path = make_test_config(tmp_path)
    before = path.read_bytes()

    r = gui.post("/backend/update_config", json={"images": {"vector_format": [""]}})

    assert r.status_code == 400
    assert [i["path"] for i in r.get_json()["issues"]] == ["images.vector_format[0]"]
    assert path.read_bytes() == before


def test_transform_cameras_posted_as_json_keys_are_saved_as_camera_numbers(
    tmp_path, gui
):
    """JSON object keys are text; the camera of ``"1"`` is camera 1, with no
    second entry beside the one config.yaml already holds."""
    path = make_test_config(
        tmp_path, {"transforms": {"cameras": {1: {"operations": ["flip_ud"]}}}}
    )

    r = gui.post(
        "/backend/update_config",
        json={"transforms": {"cameras": {"1": {"operations": ["rotate_90_cw"]}}}},
    )

    assert r.status_code == 200
    assert yaml.safe_load(path.read_text())["transforms"]["cameras"] == {
        1: {"operations": ["rotate_90_cw"]}
    }


# ---------------------------------------------------------------- defaults route


@pytest.mark.parametrize(
    ("kind", "method"),
    [("outlier", "median_2d"), ("infill", "KNN"), ("filter", "gaussian")],
)
def test_the_defaults_route_serves_the_schema_entry(tmp_path, gui, kind, method):
    from pivtools_core.config_schema import defaults_for

    r = gui.get(f"/backend/config/defaults?kind={kind}&method={method}")

    assert r.status_code == 200
    assert r.get_json() == defaults_for(kind, method)


def test_a_new_entry_from_the_defaults_route_passes_the_save_check(tmp_path, gui):
    """What the GUI pre-fills is exactly what the schema requires."""
    path = make_test_config(tmp_path)
    entry = gui.get("/backend/config/defaults?kind=outlier&method=sigma").get_json()

    r = gui.post(
        "/backend/update_config", json={"outlier_detection": {"methods": [entry]}}
    )

    assert r.status_code == 200
    assert yaml.safe_load(path.read_text())["outlier_detection"]["methods"] == [entry]


@pytest.mark.parametrize(
    ("query", "named"),
    [
        ("kind=outlyer&method=sigma", "one of: outlier, infill, filter"),
        ("kind=filter&method=gauss", "one of: time, pod, gaussian"),
        ("kind=outlier", "kind and method are required"),
        ("", "kind and method are required"),
    ],
)
def test_a_bad_kind_or_method_is_400_naming_the_allowed_values(gui, query, named):
    r = gui.get(f"/backend/config/defaults?{query}")

    assert r.status_code == 400
    assert r.get_json()["success"] is False
    assert named in r.get_json()["error"]


def test_two_updates_at_once_both_reach_the_file(tmp_path, gui, monkeypatch):
    """Each update merges onto a copy of the config, so the read-merge-save is one
    step at a time: the second update merges onto the first one's result, not onto
    the config both started from. The first update is held inside its check while
    the second is sent; with the two interleaved, the second update's save would
    carry the old batch size and the first one's the old image count."""
    import threading

    import pivtools_gui.app as gui_app

    path = make_test_config(
        tmp_path, {"batches": {"size": 10}, "images": {"num_images": 100}}
    )
    real = gui_app.normalised_document
    first_inside, release = threading.Event(), threading.Event()
    calls = []

    def held_first(doc):
        calls.append(None)
        if len(calls) == 1:
            first_inside.set()
            release.wait(timeout=5)
        return real(doc)

    monkeypatch.setattr(gui_app, "normalised_document", held_first)
    app = gui.application
    answers = {}

    def post(name, body):
        answers[name] = app.test_client().post("/backend/update_config", json=body)

    first = threading.Thread(target=post, args=("batches", {"batches": {"size": 4}}))
    second = threading.Thread(
        target=post, args=("images", {"images": {"num_images": 7}})
    )
    first.start()
    assert first_inside.wait(timeout=5)
    second.start()
    second.join(timeout=0.5)
    release.set()
    first.join(timeout=10)
    second.join(timeout=10)

    assert [answers[k].status_code for k in ("batches", "images")] == [200, 200]
    saved = yaml.safe_load(path.read_text())
    assert (saved["batches"]["size"], saved["images"]["num_images"]) == (4, 7)


# ---------------------------------------------------------------- infill passes

INFILL_SECTIONS = ("infilling", "ensemble_infilling")


def _infill(method: str, final: bool) -> dict:
    """An infill pass block for ``method`` with the schema's parameters."""
    from pivtools_core.config_schema import defaults_for

    block = defaults_for("infill", method)
    return {"enabled": True, **block} if final else block


@pytest.mark.parametrize("section", INFILL_SECTIONS)
@pytest.mark.parametrize(
    ("pass_name", "old", "new"),
    [("mid_pass", "knn", "nearest"), ("final_pass", "rbf_local", "harmonic")],
)
def test_an_infill_method_change_replaces_the_pass_and_leaves_no_old_parameters(
    tmp_path, gui, section, pass_name, old, new
):
    """A posted pass block replaces the pass whole: the old method's parameters
    are not merged into the new method's (they would be refused as unknown)."""
    final = pass_name == "final_pass"
    path = make_test_config(tmp_path, {section: {pass_name: _infill(old, final)}})
    assert yaml.safe_load(path.read_text())[section][pass_name]["parameters"]

    posted = _infill(new, final)
    r = gui.post("/backend/update_config", json={section: {pass_name: posted}})

    assert r.status_code == 200, r.get_json()
    saved = yaml.safe_load(path.read_text())[section]
    assert saved[pass_name] == posted
    other = "mid_pass" if final else "final_pass"
    assert saved[other] == _infill("harmonic" if not final else "nearest", not final)


@pytest.mark.parametrize("section", INFILL_SECTIONS)
def test_an_infill_pass_posted_without_a_required_key_is_refused(
    tmp_path, gui, section
):
    """Replacing the pass means a key left out is missing, not kept from before."""
    path = make_test_config(tmp_path)
    before = path.read_bytes()

    r = gui.post(
        "/backend/update_config",
        json={section: {"final_pass": {"method": "nearest", "parameters": {}}}},
    )

    assert r.status_code == 400
    assert [i["path"] for i in r.get_json()["issues"]] == [
        f"{section}.final_pass.enabled"
    ]
    assert path.read_bytes() == before


# ------------------------------------------------- the shared config follows the file


def _misspell_threshold(path: Path) -> None:
    """Hand-edit config.yaml so the first outlier test misspells ``threshold``."""
    doc = yaml.safe_load(path.read_text())
    method = doc["outlier_detection"]["methods"][0]
    method["treshold"] = method.pop("threshold")
    path.write_text(yaml.safe_dump(doc, sort_keys=False))


def _hand_set_num_images(path: Path, value: int) -> None:
    """Hand-edit ``images.num_images`` in config.yaml, keeping every other key."""
    doc = yaml.safe_load(path.read_text())
    doc["images"]["num_images"] = value
    path.write_text(yaml.safe_dump(doc, sort_keys=False))


def test_the_shared_config_is_reread_when_the_file_changes(tmp_path, monkeypatch):
    import pivtools_core.config as config_module

    monkeypatch.chdir(tmp_path)
    path = make_test_config(tmp_path)
    first = config_module.get_config()
    assert config_module.get_config() is first

    _hand_set_num_images(path, 7)

    assert config_module.get_config().num_images == 7


def test_a_change_of_modification_time_alone_rereads_the_file(tmp_path, monkeypatch):
    """Same size, new time stamp: the file is read again."""
    import os

    import pivtools_core.config as config_module

    monkeypatch.chdir(tmp_path)
    path = make_test_config(tmp_path)
    first = config_module.get_config()
    size = path.stat().st_size
    _hand_set_num_images(path, 200)
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert path.stat().st_size == size

    second = config_module.get_config()

    assert second is not first
    assert second.num_images == 200


def test_a_refused_read_leaves_nothing_cached_until_the_file_is_fixed(
    tmp_path, monkeypatch
):
    import pivtools_core.config as config_module
    from pivtools_core.config_schema import ConfigRefused

    monkeypatch.chdir(tmp_path)
    path = make_test_config(tmp_path)
    config_module.get_config()
    _misspell_threshold(path)

    for read in (config_module.reload_config, config_module.get_config):
        with pytest.raises(ConfigRefused):
            read()
        assert config_module._CONFIG is None

    _hand_set_num_images(make_test_config(tmp_path), 9)
    assert config_module.get_config().num_images == 9


def test_a_file_broken_while_open_is_refused_by_every_route_until_fixed(tmp_path, gui):
    path = make_test_config(tmp_path)
    assert gui.get("/backend/config").status_code == 200
    _misspell_threshold(path)
    broken = path.read_bytes()

    got = gui.get("/backend/config")
    posted = gui.post("/backend/update_config", json={"images": {"num_images": 12}})

    for r in (got, posted):
        assert r.status_code == 503
        assert r.get_json()["status"] == "CONFIG_REFUSED"
        assert TYPO_PATH in [issue["path"] for issue in r.get_json()["issues"]]
    assert path.read_bytes() == broken

    _hand_set_num_images(make_test_config(tmp_path), 9)
    fixed = gui.get("/backend/config")
    assert fixed.status_code == 200
    assert fixed.get_json()["config"]["images"]["num_images"] == 9


def test_a_hand_edit_while_open_is_served_and_kept_by_the_next_save(tmp_path, gui):
    path = make_test_config(tmp_path)
    assert (
        gui.get("/backend/config").get_json()["config"]["images"]["num_images"] == 100
    )

    _hand_set_num_images(path, 9)
    assert gui.get("/backend/config").get_json()["config"]["images"]["num_images"] == 9

    r = gui.post(
        "/backend/update_config",
        json={
            "outlier_detection": {"methods": [{"type": "peak_mag", "threshold": 0.3}]}
        },
    )

    assert r.status_code == 200, r.get_json()
    saved = yaml.safe_load(path.read_text())
    assert saved["images"]["num_images"] == 9
    assert saved["outlier_detection"]["methods"] == [
        {"type": "peak_mag", "threshold": 0.3}
    ]


def test_the_shared_config_is_the_working_directory_file(tmp_path, monkeypatch):
    """A Config cached from another folder is not served once the working
    directory's config.yaml is a different file."""
    import pivtools_core.config as config_module

    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    _hand_set_num_images(make_test_config(first), 7)
    _hand_set_num_images(make_test_config(second), 9)
    monkeypatch.chdir(first)
    assert config_module.get_config().num_images == 7

    monkeypatch.chdir(second)

    assert config_module.get_config().num_images == 9


# ------------------------------------------------- a save that does not reach the file


def _write_fails(monkeypatch) -> None:
    """Make config.yaml's atomic write fail, as a lock held past the retries does."""
    import pivtools_core.config as config_module

    def refuse(target, writer):
        raise PermissionError(13, "held open by another process", str(target))

    monkeypatch.setattr(config_module, "write_atomically", refuse)


def test_a_save_whose_write_fails_puts_the_document_back_and_re_raises(
    tmp_path, monkeypatch
):
    path = make_test_config(tmp_path)
    before = path.read_bytes()
    cfg = Config(path=str(path))
    saved = copy.deepcopy(cfg.data)
    _write_fails(monkeypatch)

    cfg.data["images"]["num_images"] = 12
    with pytest.raises(PermissionError):
        cfg.save()

    assert cfg.data == saved
    assert path.read_bytes() == before


def test_an_update_whose_write_fails_is_not_served_as_saved(tmp_path, gui, monkeypatch):
    """The 500 is followed by a GET that shows the file, which is what a run reads."""
    make_test_config(tmp_path)
    assert (
        gui.get("/backend/config").get_json()["config"]["images"]["num_images"] == 100
    )
    _write_fails(monkeypatch)

    r = gui.post("/backend/update_config", json={"images": {"num_images": 12}})

    assert r.status_code == 500
    assert "PermissionError" in r.get_json()["error"]
    assert (
        gui.get("/backend/config").get_json()["config"]["images"]["num_images"] == 100
    )


# ------------------------------------------- a save over a file changed since its read


def test_a_save_over_a_file_changed_since_its_read_is_refused_and_keeps_the_edit(
    tmp_path,
):
    from pivtools_core.config import ConfigChangedOnDisk

    path = make_test_config(tmp_path)
    cfg = Config(path=str(path))
    saved = copy.deepcopy(cfg.data)
    _hand_set_num_images(path, 9)
    hand_edit = path.read_bytes()

    cfg.data["batches"]["size"] = 4
    with pytest.raises(ConfigChangedOnDisk) as refused:
        cfg.save()

    assert isinstance(refused.value, ConfigUpdateRefused)
    assert str(refused.value) == (
        f"{path} changed on disk since it was read; the change was not saved. "
        "Reload and try again."
    )
    assert path.read_bytes() == hand_edit
    assert cfg.data == saved


def test_a_save_over_a_file_removed_since_its_read_is_refused(tmp_path):
    from pivtools_core.config import ConfigChangedOnDisk

    path = make_test_config(tmp_path)
    cfg = Config(path=str(path))
    path.unlink()

    with pytest.raises(ConfigChangedOnDisk):
        cfg.save()

    assert not path.exists()


def test_a_second_save_by_the_same_config_is_not_refused(tmp_path):
    """Its own write is what it last saw, so saving twice is not a change on disk."""
    path = make_test_config(tmp_path)
    cfg = Config(path=str(path))
    cfg.data["images"]["num_images"] = 7
    cfg.save()
    cfg.data["images"]["num_images"] = 8
    cfg.save()

    assert yaml.safe_load(path.read_text())["images"]["num_images"] == 8


def test_an_update_over_a_hand_edit_made_during_it_is_refused_and_keeps_the_edit(
    tmp_path, gui, monkeypatch
):
    """The hand edit lands after update_config read the file and before it saves;
    the route answers the CONFIG_REFUSED body for a refused change, the file keeps
    the edit, and the next GET serves it."""
    import pivtools_gui.app as gui_app

    path = make_test_config(tmp_path)
    assert (
        gui.get("/backend/config").get_json()["config"]["images"]["num_images"] == 100
    )
    real = gui_app.normalised_document

    def edited_by_hand_meanwhile(doc):
        _hand_set_num_images(path, 9)
        return real(doc)

    monkeypatch.setattr(gui_app, "normalised_document", edited_by_hand_meanwhile)

    r = gui.post("/backend/update_config", json={"batches": {"size": 4}})

    assert r.status_code == 400
    body = r.get_json()
    assert body["status"] == "CONFIG_REFUSED"
    assert body["issues"] == [
        {
            "path": str(path),
            "message": "changed on disk since it was read",
            "hint": "reload and try again",
        }
    ]
    assert "changed on disk since it was read" in body["text"]
    saved = yaml.safe_load(path.read_text())
    assert (saved["images"]["num_images"], saved["batches"]["size"]) == (9, 10)
    assert gui.get("/backend/config").get_json()["config"]["images"]["num_images"] == 9


# ------------------------------------------------- each test starts with no cached config


def test_a_test_that_reads_the_shared_config_leaves_it_cached(tmp_path, monkeypatch):
    """Sets up the next test: this read is cached when the test ends."""
    import pivtools_core.config as config_module

    monkeypatch.chdir(tmp_path)
    make_test_config(tmp_path)
    assert config_module.get_config() is config_module._CONFIG


def test_the_next_test_starts_with_no_cached_config():
    """The suite's autouse fixture clears the shared config before every test, so
    no test is served a Config another test read from another folder."""
    import pivtools_core.config as config_module

    assert config_module._CONFIG is None
