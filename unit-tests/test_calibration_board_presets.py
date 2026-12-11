"""Shipped calibration-board presets: listed, loaded verbatim, validated, packaged.

A preset is a read-only YAML drawing of a commercial dot board (fiducials, lattices,
levels) shipped inside the package. The dot detector takes the loaded dict as its
``board`` input, so a load returns the file exactly; a malformed file is refused
with the key named.
"""

from __future__ import annotations

import copy
import fnmatch
import tomllib
from pathlib import Path

import pytest
import yaml

from pivtools_core.config_schema import board_preset
from pivtools_gui.calibration import boards

REPO = Path(__file__).resolve().parents[1]
BOARDS_DIR = REPO / "pivtools_gui" / "calibration" / "boards"

SHIPPED = {
    "lavision-309-15-3": ("LaVision 309-15-3", "stepped"),
    "lavision-type-11": ("LaVision Type 11", "stepped"),
    "lavision-type-7": ("LaVision Type 7", "stepped"),
    "lavision-qr7-560-21.2": ("QR7-560-21.2 (2)", "flat"),
}


def test_lists_the_shipped_presets_with_id_name_and_kind():
    listed = {p["id"]: (p["name"], p["kind"]) for p in boards.list_presets()}
    assert listed == SHIPPED


def test_a_load_returns_the_file_exactly():
    for preset_id in SHIPPED:
        path = BOARDS_DIR / f"{preset_id}.yaml"
        assert boards.load_preset(preset_id) == yaml.safe_load(path.read_text())


def test_a_load_is_a_fresh_copy():
    first = boards.load_preset("lavision-309-15-3")
    first["pitch_mm"] = 99.0
    assert boards.load_preset("lavision-309-15-3")["pitch_mm"] == 15.0


def test_an_unknown_preset_is_refused_naming_the_shipped_ones():
    with pytest.raises(boards.BoardPresetError) as err:
        boards.load_preset("lavision-309-15-4")
    message = str(err.value)
    assert "lavision-309-15-4" in message
    for preset_id in SHIPPED:
        assert preset_id in message


def _stepped() -> dict:
    return boards.load_preset("lavision-309-15-3")


def _flat() -> dict:
    return boards.load_preset("lavision-qr7-560-21.2")


def _drop(doc: dict, *path) -> dict:
    node = doc
    for key in path[:-1]:
        node = node[key]
    del node[path[-1]]
    return doc


def _set(doc: dict, value, *path) -> dict:
    node = doc
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return doc


FRONT_A = ("sides", "front", "levels", 0)


@pytest.mark.parametrize(
    "make, named",
    [
        (lambda: _drop(_stepped(), "pitch_mm"), "pitch_mm"),
        (lambda: _set(_stepped(), "round", "kind"), "kind"),
        (lambda: _set(_stepped(), 0.0, "pitch_mm"), "pitch_mm"),
        (lambda: _drop(_stepped(), "mark", "diameter_mm"), "mark.diameter_mm"),
        (lambda: _set(_stepped(), "square", "mark", "form"), "mark.form"),
        (lambda: _drop(_stepped(), "plate"), "plate"),
        (lambda: _drop(_stepped(), "sides", "front"), "sides.front"),
        (lambda: _set(_stepped(), "C", *FRONT_A, "lattice"), "lattice"),
        (lambda: _set(_stepped(), 0, *FRONT_A, "nx"), "nx"),
        (lambda: _drop(_stepped(), *FRONT_A, "ny"), "ny"),
        (lambda: _set(_stepped(), [0.0, 0.0, 0.0], *FRONT_A, "offset_mm"), "offset_mm"),
        (
            lambda: _set(_stepped(), "star", *FRONT_A, "fiducials", 0, "form"),
            "fiducials[0].form",
        ),
        (
            lambda: _set(_stepped(), [10.0], *FRONT_A, "fiducials", 0, "index"),
            "fiducials[0].index",
        ),
        (lambda: _set(_stepped(), 440, *FRONT_A, "n_marks"), "n_marks"),
        (lambda: _set(_stepped(), 3.0, "unexpected_key"), "unexpected_key"),
        (lambda: _set(_stepped(), 0.0, "step_mm"), "step_mm"),
        (lambda: _set(_flat(), 2.0, "step_mm"), "step_mm"),
        (
            lambda: _set(
                _stepped(),
                _stepped()["sides"]["front"]["levels"][:1],
                "sides",
                "front",
                "levels",
            ),
            "sides.front.levels",
        ),
        (
            lambda: _set(
                _flat(),
                _flat()["sides"]["front"]["levels"] * 2,
                "sides",
                "front",
                "levels",
            ),
            "sides.front.levels",
        ),
    ],
)
def test_a_malformed_preset_is_refused_naming_the_key(make, named):
    doc = make()
    problems = boards.preset_problems(doc)
    assert problems, "the malformed preset was accepted"
    assert any(named in str(p) for p in problems), [str(p) for p in problems]


def test_every_shipped_preset_is_valid():
    for preset_id in SHIPPED:
        assert boards.preset_problems(boards.load_preset(preset_id)) == []


def test_validation_does_not_modify_the_document():
    doc = _stepped()
    before = copy.deepcopy(doc)
    boards.preset_problems(doc)
    assert doc == before


def test_a_malformed_shipped_file_is_refused_at_load(tmp_path, monkeypatch):
    broken = _stepped()
    del broken["pitch_mm"]
    (tmp_path / "lavision-309-15-3.yaml").write_text(yaml.safe_dump(broken))
    monkeypatch.setattr(boards, "PRESETS_DIR", tmp_path)
    with pytest.raises(boards.BoardPresetError, match="pitch_mm"):
        boards.load_preset("lavision-309-15-3")


# ---------------------------------------------------------------------------
# One rule set: a preset is a valid drawing plus the preset's own rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "make",
    [
        lambda: _set(_stepped(), "Stepped", "kind"),
        lambda: _set(_stepped(), "15", "pitch_mm"),
        lambda: _set(_stepped(), 0.0, "pitch_mm"),
        lambda: _set(_stepped(), "3", "mark", "diameter_mm"),
        lambda: _set(_stepped(), "C", *FRONT_A, "lattice"),
        lambda: _set(_stepped(), [0.0], *FRONT_A, "offset_mm"),
        lambda: _set(_stepped(), 21.5, *FRONT_A, "nx"),
        lambda: _set(_stepped(), [[1]], *FRONT_A, "missing"),
        lambda: _set(_stepped(), "circle", *FRONT_A, "fiducials", 0, "form"),
        lambda: _set(_stepped(), [1.0, "a"], *FRONT_A, "fiducials", 0, "index"),
    ],
    ids=[
        "kind",
        "pitch text",
        "pitch zero",
        "diameter text",
        "lattice",
        "offset",
        "nx",
        "missing",
        "fiducial form",
        "fiducial index",
    ],
)
def test_a_preset_is_refused_by_the_drawing_rule_itself(make):
    """A value the detector refuses is refused in a preset by the same rule, word for word."""
    doc = make()
    drawing = [str(p) for p in board_preset.drawing_problems(doc)]
    assert drawing, "the drawing rules accepted a malformed value"
    preset = [str(p) for p in boards.preset_problems(doc)]
    assert set(drawing) <= set(preset), (drawing, preset)


def test_the_preset_rules_beyond_the_drawing_rules():
    """The detector labels a drawing with no pitch, sizes or diameter by clicks alone; a preset must state them."""
    doc = _stepped()
    doc["pitch_mm"] = None
    doc["mark"]["diameter_mm"] = None
    level = doc["sides"]["front"]["levels"][0]
    level["nx"] = level["ny"] = None
    del level["fiducials"]
    doc["plate_colour"] = "black"
    assert board_preset.drawing_problems(doc) == []
    refused = {p.path for p in boards.preset_problems(doc)}
    assert refused == {
        "pitch_mm",
        "mark.diameter_mm",
        "sides.front.levels[0].nx",
        "sides.front.levels[0].ny",
        "sides.front.levels[0].fiducials",
        "plate_colour",
    }


def test_the_detector_reads_exactly_the_fiducial_forms_a_drawing_may_name():
    from pivtools_gui.calibration.detection.dots.fiducials import FORM_CLASS

    assert set(FORM_CLASS) == set(board_preset.FIDUCIAL_FORMS)


def test_the_preset_files_are_package_data():
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text())
    globs = pyproject["tool"]["setuptools"]["package-data"][
        "pivtools_gui.calibration.boards"
    ]
    shipped = sorted(p.name for p in BOARDS_DIR.glob("*.yaml"))
    assert shipped == sorted(f"{i}.yaml" for i in SHIPPED)
    for name in shipped:
        assert any(fnmatch.fnmatch(name, g) for g in globs), name
    manifest = (REPO / "MANIFEST.in").read_text()
    assert "recursive-include pivtools_gui/calibration/boards *.yaml" in manifest


# ---------------------------------------------------------------------------
# GET /calibration/defaults: the template, the custom boards and the presets
# ---------------------------------------------------------------------------


@pytest.fixture
def defaults_client(tmp_path, monkeypatch):
    """The calibration blueprint as the app mounts it, its config a stub naming one
    empty source: the route reads no config.yaml of the machine running the test."""
    from flask import Flask
    from test_calibration_detect_views_routes import _FakeConfig

    import pivtools_gui.calibration.app.views as V
    from pivtools_gui.errors import register_json_error_handlers

    monkeypatch.setattr(V, "get_config", lambda: _FakeConfig(tmp_path))
    app = Flask(__name__)
    register_json_error_handlers(app)
    app.register_blueprint(V.calibration_bp, url_prefix="/backend")
    return app.test_client()


def test_the_defaults_route_answers_the_template_the_boards_and_the_presets(
    defaults_client,
):
    from pivtools_core import calibration_settings as cs

    response = defaults_client.get("/backend/calibration/defaults")
    assert response.status_code == 200
    body = response.get_json()
    assert body["settings"] == cs.default_settings()
    assert body["board_templates"] == cs.board_templates()
    assert [p["id"] for p in body["presets"]] == list(boards.SHIPPED_PRESETS)
    for entry in body["presets"]:
        assert (entry["name"], entry["kind"]) == SHIPPED[entry["id"]]
        assert entry["board"] == boards.preset_board(entry["id"])


def test_a_preset_board_from_the_defaults_route_saves_and_round_trips(
    defaults_client, tmp_path
):
    """The block the GUI is given is the block a save accepts, geometry unchanged."""
    from pivtools_core import calibration_settings as cs

    body = defaults_client.get("/backend/calibration/defaults").get_json()
    for entry in body["presets"]:
        cs.save_settings(tmp_path, {"board": entry["board"]})
        stored = cs.read_stored_settings(tmp_path)
        assert stored["board"]["geometry"] == boards.load_preset(entry["id"])


def test_the_defaults_route_answers_the_constants_the_gui_would_otherwise_copy(
    defaults_client,
):
    """The few-view limit, the offered ArUco dictionaries and the scale-factor axis pairs.

    The GUI reads them here, so the backend is their one home.
    """
    from pivtools_core import calibration_settings as cs
    from pivtools_core.config_schema.calibration_sidecar import SCALE_FACTOR_AXIS_PAIRS
    from pivtools_gui.calibration.detection.charuco import GUI_ARUCO_DICTS

    body = defaults_client.get("/backend/calibration/defaults").get_json()
    assert body["few_view_limit"] == cs.FEW_VIEW_LIMIT
    assert body["aruco_dicts"] == list(GUI_ARUCO_DICTS)
    assert body["scale_factor_axis_pairs"] == [
        {"x_dir": x, "y_dir": y} for x, y in SCALE_FACTOR_AXIS_PAIRS
    ]
    template = body["settings"]["methods"]["scale_factor"]
    assert {"x_dir": template["x_dir"], "y_dir": template["y_dir"]} in body[
        "scale_factor_axis_pairs"
    ]
