"""The schema of a calibration-board preset: the drawing of a commercial dot board.

A preset is a read-only YAML file shipped with the package
(``pivtools_gui/calibration/boards/``) and copied, whole, into a calibration source's
``settings.yaml`` ``board`` block when the user picks it. The dot detector takes the
same mapping as its ``board`` input, so this schema checks every key the detector
reads (``kind``, ``pitch_mm``, ``mark.diameter_mm`` and each level's ``lattice``,
``offset_mm``, ``fiducials``, ``nx``, ``ny``, ``missing``) and the provenance keys a
preset file carries. It is in ``pivtools_core`` so the settings sidecar schema can
check a copied preset without importing the GUI package.

A board has one side (``front``) or two (``front`` and ``back``). Each side lists its
levels nearest the camera first: one level on a flat board, two on a stepped board
(lattice ``A`` and lattice ``B``, offset from each other by ``offset_mm``).
"""

from __future__ import annotations

from typing import Any, List

from .engine import ROOT_PATH, UNFILLED, Block, Field, Issue, Validator, join_path

PRESET_SCHEMA_VERSION = 1
"""The preset file format this build reads."""

BOARD_KINDS = ("flat", "stepped")

LEVELS_PER_KIND = {"flat": 1, "stepped": 2}
"""How many levels each side of a board of that kind has: one plane on a flat board,
the raised and the recessed plane on a stepped board."""

LATTICES = ("A", "B")
"""A board's two dot lattices; lattice B sits half a pitch from lattice A on a
stepped board, and a flat board has lattice A only."""

FIDUCIAL_FORMS = ("opencircle", "cross", "triangle", "rectangle")
"""The fiducial marks the dot detector recognises (its form classes)."""

MARK_FORMS = ("dot",)
"""Mark shapes a preset may draw; every shipped board is a dot board."""

MARK_POLARITIES = ("bright_on_dark", "dark_on_bright")
"""What the plate file states; null when it states nothing. The detector finds the
polarity in the image either way."""

SIDES = ("front", "back")


def _index_pair() -> Field:
    """A position in lattice pitches, ``[i, j]``; a half pitch marks a site between dots."""
    return Field("list", item=Field("float"), length=2)


def _whole_pair() -> Field:
    return Field("list", item=Field("int"), length=2)


FIDUCIAL = Block(
    fields={
        "form": Field("str", choices=FIDUCIAL_FORMS),
        "index": _index_pair(),
    }
)


def _marks_counted(level: dict, path: str) -> List[Issue]:
    """``n_marks`` is the lattice's nx x ny sites less the ``missing`` ones."""
    nx, ny, n_marks = level.get("nx"), level.get("ny"), level.get("n_marks")
    missing = level.get("missing") or []
    if not all(isinstance(v, int) for v in (nx, ny, n_marks)):
        return []
    expected = nx * ny - len(missing)
    if n_marks == expected:
        return []
    return [
        Issue(
            join_path(path, "n_marks"),
            f"is {n_marks}, but nx x ny less missing is {expected} "
            f"({nx} x {ny} - {len(missing)})",
        )
    ]


LEVEL = Block(
    fields={
        "lattice": Field("str", choices=LATTICES),
        "nx": Field("int", lo=1),
        "ny": Field("int", lo=1),
        "offset_mm": _index_pair(),
        "n_marks": Field("int", lo=1),
        "fiducials": Field("list", item=FIDUCIAL),
        "missing": Field("list", item=_whole_pair(), default=UNFILLED),
    },
    checks=(_marks_counted,),
)

SIDE = Block(fields={"levels": Field("list", item=LEVEL, min_len=1)})


def _schema_version_problem(value: Any) -> str:
    if value == PRESET_SCHEMA_VERSION:
        return ""
    return f"is {value}; this PIVTOOLs reads board presets of version {PRESET_SCHEMA_VERSION}"


def _kind_matches_levels(doc: dict, path: str) -> List[Issue]:
    """A flat board has one level a side and no step; a stepped board two and a step."""
    kind = doc.get("kind")
    if kind not in LEVELS_PER_KIND:
        return []
    issues: List[Issue] = []
    step = doc.get("step_mm")
    if isinstance(step, (int, float)) and not isinstance(step, bool):
        if kind == "flat" and step != 0:
            issues.append(
                Issue(
                    join_path(path, "step_mm"),
                    f"must be 0 on a flat board, got {step!r}",
                )
            )
        if kind == "stepped" and step <= 0:
            issues.append(
                Issue(
                    join_path(path, "step_mm"),
                    f"must be > 0 on a stepped board, got {step!r}",
                )
            )
    want = LEVELS_PER_KIND[kind]
    for side, body in (doc.get("sides") or {}).items():
        levels = body.get("levels") if isinstance(body, dict) else None
        if isinstance(levels, list) and len(levels) != want:
            issues.append(
                Issue(
                    join_path(path, f"sides.{side}.levels"),
                    f"a {kind} board has {want} level{'s' if want > 1 else ''} a side, "
                    f"got {len(levels)}",
                )
            )
    return issues


PRESET = Block(
    fields={
        "schema_version": Field("int", check=_schema_version_problem),
        "id": Field("str", pattern=r"^[a-z0-9][a-z0-9.\-]*$"),
        "name": Field("str"),
        "kind": Field("str", choices=BOARD_KINDS),
        "source": Field("str"),
        "mark": Block(
            fields={
                "form": Field("str", choices=MARK_FORMS),
                "diameter_mm": Field("float", lo=0, lo_open=True),
                "polarity": Field("str", choices=MARK_POLARITIES, nullable=True),
            }
        ),
        "polarity_observed": Field("str", default=UNFILLED),
        "pitch_mm": Field("float", lo=0, lo_open=True),
        "step_mm": Field("float", lo=0),
        "plate": Block(
            fields={
                "width_mm": Field("float", lo=0, lo_open=True),
                "height_mm": Field("float", lo=0, lo_open=True),
                "thickness_mm": Field("float", lo=0),
            }
        ),
        "origin_index": Field("list", item=Field("int"), length=2, default=UNFILLED),
        "davis": Field("any", default=UNFILLED),
        "sides": Block(
            fields={
                "front": SIDE,
                "back": Block(fields=SIDE.fields, optional=True),
            }
        ),
    },
    checks=(_kind_matches_levels,),
)


def preset_problems(doc: Any) -> List[Issue]:
    """Every problem in a board preset document; empty when it is valid.

    ``doc`` is the mapping ``yaml.safe_load`` reads from a preset file, and is not
    modified. Each issue names the key path it is about.
    """
    validator = Validator()
    if not isinstance(doc, dict):
        what = "the file is empty" if doc is None else f"got {type(doc).__name__}"
        validator.add(ROOT_PATH, f"must be a mapping describing one board ({what})")
        return validator.issues
    validator.node(PRESET, doc, "")
    return validator.issues
