# ruff: noqa: F811  (the imported clean_set_cache fixture is re-bound as a test argument)
"""The folder picker's backend routes under ``/backend/source_picker``.

Drives the real blueprint through a Flask test client: the drive rail
(``roots``), one folder's listing for the Browse dialog (``list``), suggestions
as a path is typed (``complete``) and the silent fill of a picked path
(``detect``), whose settings must pass the config schema.

Usage:
    pytest unit-tests/test_source_picker_routes.py -v
"""

import dataclasses
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402
from fixtures.detection_layouts import DETECTION_LAYOUTS, TWO_PIV_KEYS  # noqa: E402
from fixtures.diagnosis import (  # noqa: E402
    davis_im7_project,
    frame_names,
    touch,
)
from fixtures.lavision import (  # noqa: E402,F401
    build_labelled_set,
    build_raw16_set,
    clean_set_cache,
)
from flask import Flask  # noqa: E402

import pivtools_gui.source_picker.views as V  # noqa: E402
from pivtools_core.image_handling.source_detection import detect_source  # noqa: E402
from pivtools_core.image_handling.source_diagnosis import APPLY_FIELDS  # noqa: E402
from pivtools_gui.errors import register_json_error_handlers  # noqa: E402
from pivtools_gui.source_picker import listing  # noqa: E402
from pivtools_gui.source_picker.views import source_picker_bp  # noqa: E402

WINDOWS = os.name == "nt"


@pytest.fixture
def client():
    """Test client for the picker blueprint, mounted as the GUI app mounts it."""
    app = Flask(__name__)
    app.register_blueprint(source_picker_bp, url_prefix="/backend")
    register_json_error_handlers(app)
    return app.test_client()


def _roots(client):
    response = client.get("/backend/source_picker/roots")
    assert response.status_code == 200
    return response.get_json()["roots"]


def test_roots_end_with_home(client):
    roots = _roots(client)
    assert roots[-1] == {
        "kind": "home",
        "name": "Home",
        "path": str(Path.home()),
        "letter": None,
        "label": "",
        "error": None,
    }


@pytest.mark.skipif(not WINDOWS, reason="drive letters exist on Windows only")
def test_roots_list_every_drive_with_its_volume_label(client):
    roots = _roots(client)
    drives = [r for r in roots if r["kind"] != "home"]
    assert [r["path"] for r in drives] == os.listdrives()
    system = next(r for r in drives if r["letter"] == "C:")
    assert system["kind"] == "fixed"
    assert system["error"] is None
    shown = system["label"] or "Local Disk"
    assert system["name"] == f"{shown} (C:)"


@pytest.mark.skipif(not WINDOWS, reason="drive letters exist on Windows only")
def test_a_drive_whose_volume_cannot_be_read_says_why(client, monkeypatch):
    """An empty card reader stays on the rail, named by its kind, with the error."""

    def not_ready(drive):
        raise OSError(21, "The device is not ready")

    monkeypatch.setattr(listing, "volume_label", not_ready)
    monkeypatch.setattr(listing, "drive_kind", lambda drive: "removable")
    drives = [r for r in _roots(client) if r["kind"] != "home"]
    assert drives[0]["name"] == f"USB Drive ({drives[0]['letter']})"
    assert drives[0]["label"] == ""
    assert drives[0]["error"] == "The device is not ready"


def test_roots_off_windows_are_the_filesystem_and_volumes(
    client, monkeypatch, tmp_path
):
    monkeypatch.setattr(listing, "IS_WINDOWS", False)
    monkeypatch.setattr(listing, "_MAC_VOLUMES", tmp_path)
    kinds = [(r["kind"], r["name"], r["path"]) for r in _roots(client)]
    assert kinds == [
        ("filesystem", "/", str(Path("/"))),
        ("volumes", "Volumes", str(tmp_path)),
        ("home", "Home", str(Path.home())),
    ]


def test_roots_off_windows_without_volumes_skip_it(client, monkeypatch, tmp_path):
    monkeypatch.setattr(listing, "IS_WINDOWS", False)
    monkeypatch.setattr(listing, "_MAC_VOLUMES", tmp_path / "absent")
    assert [r["kind"] for r in _roots(client)] == ["filesystem", "home"]


def test_the_gui_app_serves_the_picker_under_backend():
    import pivtools_gui.app as A

    response = A.app.test_client().get("/backend/source_picker/roots")
    assert response.status_code == 200
    assert response.get_json()["roots"][-1]["kind"] == "home"


def _list(client, path, status=200):
    response = client.get(
        "/backend/source_picker/list", query_string={"path": str(path)}
    )
    assert response.status_code == status, response.get_json()
    return response.get_json()


def _mixed_folder(root: Path) -> Path:
    """One folder holding every kind of entry the dialog groups."""
    touch(root / "export" / "Cam1", frame_names("B%05d.tif", 1, 3))
    touch(root / "export" / "Cam2", frame_names("B%05d.tif", 1, 3))
    touch(root / "export", ["readme.txt"])
    (root / "empty").mkdir(parents=True)
    build_labelled_set(root, TWO_PIV_KEYS, n_images=3, name="run1")
    (root / "Properties.set").write_bytes(b"stub")
    touch(root, frame_names("B%05d_A.tif", 1, 4) + frame_names("B%05d_B.tif", 1, 4))
    touch(root, ["notes.txt", "setup.xlsx", ".hidden.tif"])
    (root / ".git").mkdir()
    return root


def test_a_folder_lists_folders_recordings_runs_and_other_files(
    client, tmp_path, clean_set_cache
):
    root = _mixed_folder(tmp_path)
    listed = _list(client, root)
    assert listed["path"] == str(root)
    assert listed["selected"] is None
    assert listed["truncated"] is False
    assert listed["folders"] == [
        {
            "name": "empty",
            "path": str(root / "empty"),
            "counted": True,
            "contents": {
                "images": {},
                "subfolders": 0,
                "camera_folders": [],
                "capped": False,
            },
            "error": None,
        },
        {
            "name": "export",
            "path": str(root / "export"),
            "counted": True,
            "contents": {
                "images": {},
                "subfolders": 2,
                "camera_folders": ["Cam1", "Cam2"],
                "capped": False,
            },
            "error": None,
        },
    ]
    assert [r["name"] for r in listed["recordings"]] == ["run1"]
    assert listed["runs"] == [
        {
            "first": "B00001_A.tif",
            "last": "B00004_A.tif",
            "path": str(root / "B00001_A.tif"),
            "count": 4,
            "pattern": "B%05d_A.tif",
            "pattern_reason": None,
            "family": "raster",
            "extension": ".tif",
        },
        {
            "first": "B00001_B.tif",
            "last": "B00004_B.tif",
            "path": str(root / "B00001_B.tif"),
            "count": 4,
            "pattern": "B%05d_B.tif",
            "pattern_reason": None,
            "family": "raster",
            "extension": ".tif",
        },
    ]
    assert listed["project_files"] == [
        {
            "name": "Properties.set",
            "path": str(root / "Properties.set"),
            "reason": "no data folder Properties/ beside it",
            "error": None,
        }
    ]
    assert listed["other_files"] == ["notes.txt", "setup.xlsx"]
    assert listed["other_files_more"] == 0


def test_a_recording_row_carries_its_cameras_and_sizes(
    client, tmp_path, clean_set_cache
):
    set_file = build_labelled_set(tmp_path, TWO_PIV_KEYS, n_images=3, name="run1")
    (row,) = _list(client, tmp_path)["recordings"]
    camera = {"label": "", "model": "X", "double_frame": True, "width": 6, "height": 4}
    assert row == {
        "name": "run1",
        "path": str(set_file),
        "entries": 3,
        "cameras": [
            {"number": 1, **camera, "label": "Camera 1"},
            {"number": 2, **camera, "label": "Camera 2"},
        ],
        "streams": [{"width": 6, "height": 4}] * 4,
        "error": None,
    }


def test_an_unlabelled_recording_lists_its_streams_without_cameras(
    client, tmp_path, clean_set_cache
):
    build_raw16_set(tmp_path, [(4, 6), (6, 8)], name="raw")
    (row,) = _list(client, tmp_path)["recordings"]
    assert row["cameras"] is None
    assert row["streams"] == [{"width": 6, "height": 4}, {"width": 8, "height": 6}]


def test_a_recording_that_cannot_be_read_says_why_on_its_row(
    client, tmp_path, clean_set_cache
):
    (tmp_path / "broken.set").write_bytes(b"not a set file")
    touch(tmp_path / "broken", ["Frame0-0.ims"])
    (row,) = _list(client, tmp_path)["recordings"]
    assert row["entries"] is None and row["cameras"] is None and row["streams"] is None
    assert row["error"].startswith("Could not read this recording: ")


def test_each_project_file_says_why_it_is_not_a_recording(client, tmp_path):
    davis_im7_project(tmp_path)
    project = _list(client, tmp_path)["project_files"]
    assert [(p["name"], p["reason"], p["error"]) for p in project] == [
        (
            "Calibration.set",
            "its folder Calibration/ holds no frame streams (StreamSet.xml or *-0.ims)",
            None,
        ),
        ("Properties.set", "no data folder Properties/ beside it", None),
    ]


def test_a_project_file_whose_folder_cannot_be_read_says_so(
    client, tmp_path, monkeypatch
):
    (tmp_path / "run.set").write_bytes(b"stub")
    (tmp_path / "run").mkdir()
    locked = tmp_path / "run"
    real_scandir = os.scandir

    def scandir(path):
        if Path(path) == locked:
            raise PermissionError(13, "Access is denied", str(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", scandir)
    (project,) = _list(client, tmp_path)["project_files"]
    assert project["reason"] is None
    assert project["error"] == f"Could not read {locked}: Access is denied."


def test_a_data_folder_lands_on_its_parent_with_the_recording_selected(
    client, tmp_path, clean_set_cache
):
    set_file = build_labelled_set(tmp_path, TWO_PIV_KEYS, name="run1")
    listed = _list(client, tmp_path / "run1")
    assert listed["path"] == str(tmp_path)
    assert listed["selected"] == str(set_file)
    assert [r["path"] for r in listed["recordings"]] == [str(set_file)]
    assert listed["folders"] == []


def test_crumbs_run_from_the_drive_to_the_folder(client, tmp_path):
    folder = tmp_path / "a" / "b"
    folder.mkdir(parents=True)
    listed = _list(client, folder)
    crumbs = listed["crumbs"]
    assert crumbs[0]["path"] == folder.anchor
    if WINDOWS:
        assert crumbs[0]["name"].endswith(f"({folder.drive})")
    assert [c["name"] for c in crumbs[1:]] == list(folder.parts[1:])
    assert crumbs[-1]["path"] == str(folder)
    assert listed["parent"] == str(folder.parent)


def test_a_drive_root_has_no_parent(client, tmp_path):
    listed = _list(client, Path(tmp_path.anchor))
    assert listed["parent"] is None
    assert [c["path"] for c in listed["crumbs"]] == [tmp_path.anchor]


def test_quotes_and_dot_segments_are_normalised(client, tmp_path):
    (tmp_path / "a").mkdir()
    listed = _list(client, f'"{tmp_path / "a" / ".."}"')
    assert listed["path"] == str(tmp_path)


@pytest.mark.parametrize(
    "path, status, error",
    [
        ("", 400, "No path given."),
        ("  ", 400, "No path given."),
        (
            "relative/folder",
            400,
            "relative/folder is not a full path. Give the whole "
            "path, starting from the drive.",
        ),
    ],
)
def test_a_path_that_is_not_a_full_path_is_refused(client, path, status, error):
    assert _list(client, path, status) == {"success": False, "error": error}


def test_a_missing_folder_is_404(client, tmp_path):
    missing = tmp_path / "nowhere"
    assert _list(client, missing, 404)["error"] == f"{missing} does not exist."


def test_a_frame_lists_its_folder_with_its_run_selected(client, tmp_path):
    """Browse on a box holding a frame opens on that frame's run."""
    touch(tmp_path, frame_names("B%05d.tif", 1, 3) + ["notes.txt"])
    listed = _list(client, tmp_path / "B00002.tif")
    assert listed["path"] == str(tmp_path)
    assert listed["selected"] == str(tmp_path / "B00001.tif")
    assert [run["path"] for run in listed["runs"]] == [listed["selected"]]


@pytest.mark.parametrize("name", ["notes.txt", "Properties.set"])
def test_another_file_lists_its_folder_with_it_selected(client, tmp_path, name):
    touch(tmp_path, ["B00001.tif", name])
    listed = _list(client, tmp_path / name)
    assert listed["path"] == str(tmp_path)
    assert listed["selected"] == str(tmp_path / name)


def test_a_recording_lists_its_folder_with_it_selected(
    client, tmp_path, clean_set_cache
):
    set_file = build_labelled_set(tmp_path, TWO_PIV_KEYS, name="run1")
    listed = _list(client, set_file)
    assert listed["path"] == str(tmp_path)
    assert listed["selected"] == str(set_file)


def test_a_file_in_a_data_folder_lands_on_its_recording(
    client, tmp_path, clean_set_cache
):
    set_file = build_labelled_set(tmp_path, TWO_PIV_KEYS, name="run1")
    listed = _list(client, tmp_path / "run1" / "Frame0-0.ims")
    assert listed["path"] == str(tmp_path)
    assert listed["selected"] == str(set_file)


def test_a_folder_that_cannot_be_listed_says_why(client, tmp_path, monkeypatch):
    def denied(folder):
        raise PermissionError(13, "Access is denied", str(folder))

    monkeypatch.setattr(listing, "_entries", denied)
    error = _list(client, tmp_path, 400)["error"]
    assert error == f"Could not read {tmp_path}: Access is denied."


def test_a_subfolder_that_cannot_be_read_says_why_on_its_row(
    client, tmp_path, monkeypatch
):
    (tmp_path / "locked").mkdir()
    (tmp_path / "open").mkdir()
    real = listing.folder_contents

    def contents(folder):
        if folder.name == "locked":
            raise PermissionError(13, "Access is denied", str(folder))
        return real(folder)

    monkeypatch.setattr(listing, "folder_contents", contents)
    locked, opened = _list(client, tmp_path)["folders"]
    assert locked["contents"] is None
    assert locked["error"] == f"Could not read {tmp_path / 'locked'}: Access is denied."
    assert opened["error"] is None and opened["contents"] is not None


def test_a_huge_folder_stops_at_the_entry_cap_and_says_so(
    client, tmp_path, monkeypatch
):
    monkeypatch.setattr(listing, "LIST_MAX_ENTRIES", 3)
    touch(tmp_path, frame_names("B%05d.tif", 1, 5))
    listed = _list(client, tmp_path)
    assert listed["truncated"] is True
    assert sum(run["count"] for run in listed["runs"]) == 3


def test_subfolders_past_the_count_cap_are_listed_uncounted(
    client, tmp_path, monkeypatch
):
    monkeypatch.setattr(listing, "COUNTED_FOLDERS_MAX", 2)
    for name in ("a", "b", "c"):
        (tmp_path / name).mkdir()
    folders = _list(client, tmp_path)["folders"]
    assert [(f["name"], f["counted"]) for f in folders] == [
        ("a", True),
        ("b", True),
        ("c", False),
    ]
    assert folders[2]["contents"] is None and folders[2]["error"] is None


def test_a_subfolder_past_its_entry_cap_shows_capped_counts(
    client, tmp_path, monkeypatch
):
    monkeypatch.setattr(listing, "FOLDER_COUNT_MAX_ENTRIES", 2)
    touch(tmp_path / "frames", frame_names("B%05d.tif", 1, 5))
    (folder,) = _list(client, tmp_path)["folders"]
    assert folder["contents"]["capped"] is True
    assert folder["contents"]["images"] == {"raster": 2}


def test_other_files_past_the_shown_cap_are_counted(client, tmp_path, monkeypatch):
    monkeypatch.setattr(listing, "OTHER_FILES_SHOWN", 2)
    touch(tmp_path, ["a.txt", "b.txt", "c.txt", "d.txt"])
    listed = _list(client, tmp_path)
    assert listed["other_files"] == ["a.txt", "b.txt"]
    assert listed["other_files_more"] == 2


def test_a_run_without_a_frame_number_says_why_it_has_no_pattern(client, tmp_path):
    touch(tmp_path, ["background.tif"])
    (run,) = _list(client, tmp_path)["runs"]
    assert run["pattern"] is None
    assert run["pattern_reason"] == "no frame number found in 'background.tif'"


@pytest.mark.skipif(not WINDOWS, reason="the hidden attribute is a Windows one")
def test_windows_hidden_entries_are_not_shown(client, tmp_path):
    import ctypes

    touch(tmp_path, ["shown.txt", "hidden.txt"])
    file_attribute_hidden = 0x2
    assert ctypes.windll.kernel32.SetFileAttributesW(
        str(tmp_path / "hidden.txt"), file_attribute_hidden
    )
    assert _list(client, tmp_path)["other_files"] == ["shown.txt"]


def _complete(client, text, status=200):
    response = client.get("/backend/source_picker/complete", query_string={"q": text})
    assert response.status_code == status, response.get_json()
    return response.get_json()


def test_suggestions_are_folders_and_recordings_starting_as_typed(
    client, tmp_path, clean_set_cache
):
    set_file = build_labelled_set(tmp_path, TWO_PIV_KEYS, name="Run2")
    (tmp_path / "run10").mkdir()
    (tmp_path / "other").mkdir()
    touch(tmp_path, ["run_notes.txt"])
    found = _complete(client, str(tmp_path / "ru"))
    assert found["base"] == str(tmp_path)
    assert [(i["kind"], i["name"], i["path"]) for i in found["items"]] == [
        ("recording", "Run2", str(set_file)),
        ("folder", "run10", str(tmp_path / "run10")),
    ]
    assert found["items"][0]["entries"] == 1
    assert found["items"][1]["contents"]["subfolders"] == 0
    assert found["more"] == 0 and found["truncated"] is False


def test_a_trailing_separator_suggests_everything_in_the_folder(client, tmp_path):
    for name in ("b", "a"):
        (tmp_path / name).mkdir()
    found = _complete(client, str(tmp_path) + os.sep)
    assert [i["name"] for i in found["items"]] == ["a", "b"]


def test_suggestions_past_the_cap_are_counted(client, tmp_path, monkeypatch):
    monkeypatch.setattr(listing, "COMPLETE_MAX_ITEMS", 2)
    for name in ("a1", "a2", "a3"):
        (tmp_path / name).mkdir()
    found = _complete(client, str(tmp_path / "a"))
    assert [i["name"] for i in found["items"]] == ["a1", "a2"]
    assert found["more"] == 1


@pytest.mark.parametrize("text", ["", "relative/fol", "{missing}/fol"])
def test_text_naming_no_folder_yet_has_no_suggestions(client, tmp_path, text):
    found = _complete(client, text.format(missing=tmp_path / "nowhere"))
    assert found == {"base": None, "items": [], "more": 0, "truncated": False}


def test_a_typed_folder_that_cannot_be_listed_says_why(client, tmp_path, monkeypatch):
    def denied(folder):
        raise PermissionError(13, "Access is denied", str(folder))

    monkeypatch.setattr(listing, "_entries", denied)
    error = _complete(client, str(tmp_path / "a"), 400)["error"]
    assert error == f"Could not read {tmp_path}: Access is denied."


@pytest.mark.skipif(not WINDOWS, reason="drive letters exist on Windows only")
def test_a_bare_drive_letter_means_the_drive_root(client, tmp_path):
    drive = Path(tmp_path.anchor).drive
    assert _complete(client, drive)["base"] == tmp_path.anchor
    assert _list(client, drive)["path"] == tmp_path.anchor


def _detect(client, body, status=200):
    response = client.post("/backend/source_picker/detect", json=body)
    assert response.status_code == status, response.get_json()
    return response.get_json()


@pytest.mark.parametrize(
    "layout", DETECTION_LAYOUTS, ids=[layout.id for layout in DETECTION_LAYOUTS]
)
def test_every_detected_fill_passes_the_config_schema(
    client, tmp_path, clean_set_cache, layout
):
    picked, _ = layout.build(tmp_path)
    calibration = layout.calibration
    found = _detect(client, {"path": str(picked), "calibration": calibration})
    assert found["status"] == layout.status
    detected = dataclasses.asdict(detect_source(picked, calibration=calibration))
    expected = json.loads(json.dumps(detected))  # tuples arrive as lists
    assert {**found, "recordings": expected["recordings"]} == expected
    if layout.status == "applied":
        assert V.fill_issues(found["apply"]) == []


def test_the_schema_check_knows_where_every_fill_field_lands():
    assert set(V.FILL_CONFIG_KEYS) == APPLY_FIELDS


@pytest.mark.parametrize(
    "bad, issue",
    [
        (
            {"camera_count": 2, "camera_numbers": [3]},
            {
                "path": "paths.camera_numbers[0]",
                "message": "camera 3 is above camera_count 2",
                "hint": "cameras are numbered 1 to 2",
            },
        ),
        ({"start_index": -1}, {"path": "images.start_index"}),
        ({"image_type": "tiff"}, {"path": "images.image_type"}),
    ],
    ids=["camera above the count", "negative start", "unknown type"],
)
def test_a_fill_the_schema_refuses_is_an_error_with_every_issue(
    client, tmp_path, monkeypatch, bad, issue
):
    """A detected fill that would be refused on save is a bug, never offered."""
    touch(tmp_path, frame_names("B%05d.tif", 1, 3))
    real = detect_source(tmp_path, calibration=False)
    broken = dataclasses.replace(real, apply={**real.apply, **bad})
    monkeypatch.setattr(V, "detect_source", lambda path, calibration: broken)
    answer = _detect(client, {"path": str(tmp_path), "calibration": False}, 500)
    assert answer["success"] is False
    assert answer["error"].startswith(
        f"The settings detected for {tmp_path} fail the config schema, which is a "
        f"PIVTOOLs bug: {issue['path']}: "
    )
    (found,) = answer["issues"]
    assert {k: found[k] for k in issue} == issue


def test_several_recordings_come_back_as_rows_to_choose_from(
    client, tmp_path, clean_set_cache
):
    run10 = build_labelled_set(tmp_path, TWO_PIV_KEYS, name="run10")
    run2 = build_labelled_set(tmp_path, TWO_PIV_KEYS, name="run2")
    found = _detect(client, {"path": str(tmp_path), "calibration": False})
    assert found["status"] == "choose"
    assert found["apply"] == {}
    assert [r["path"] for r in found["recordings"]] == [str(run2), str(run10)]
    assert found["recordings"][0]["cameras"][0]["double_frame"] is True


def test_a_quoted_pasted_path_is_detected(client, tmp_path):
    touch(tmp_path, frame_names("B%05d.tif", 1, 3))
    found = _detect(client, {"path": f'  "{tmp_path}" ', "calibration": False})
    assert found["status"] == "applied"
    assert found["source_path"] == str(tmp_path)


@pytest.mark.parametrize(
    "body, error",
    [
        (
            None,
            'The request body must be a JSON object: {"path": ..., "calibration": ...}.',
        ),
        (
            [],
            'The request body must be a JSON object: {"path": ..., "calibration": ...}.',
        ),
        ({"calibration": False}, "path must be a string."),
        ({"path": 3, "calibration": False}, "path must be a string."),
        ({"path": "/x"}, "calibration must be true or false."),
        ({"path": "/x", "calibration": "false"}, "calibration must be true or false."),
        ({"path": "", "calibration": False}, "No path given."),
        (
            {"path": "data/run1", "calibration": False},
            "data/run1 is not a full path. Give the whole path, starting from the drive.",
        ),
    ],
    ids=[
        "no body",
        "not an object",
        "no path",
        "path not text",
        "no calibration",
        "calibration quoted",
        "blank path",
        "relative path",
    ],
)
def test_a_bad_detect_request_is_refused_with_its_reason(client, body, error):
    if body is None:
        response = client.post("/backend/source_picker/detect")
    else:
        response = client.post("/backend/source_picker/detect", json=body)
    assert response.status_code == 400
    assert response.get_json() == {"success": False, "error": error}
