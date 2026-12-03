"""The schema of a dot-board drawing, and of a calibration-board preset built on it.

A board drawing is what the dot detector takes as its ``board`` input: ``kind``,
``pitch_mm``, ``mark.diameter_mm`` and, per side, its levels with each level's
``lattice``, ``offset_mm``, ``nx``, ``ny``, ``missing`` and ``fiducials``. Those are
the only keys the detector reads, and :data:`DRAWING` holds the rules for them; any
other key is ignored. A drawing without a pitch, sizes or a dot diameter is valid,
because the user's three clicks can label its dots alone.

A preset is a read-only YAML file shipped with the package
(``pivtools_gui/calibration/boards/``) and copied, whole, into a calibration source's
``settings.yaml`` ``board`` block when the user picks it. :data:`PRESET` is the drawing
rules plus the preset's own:

* ``pitch_mm``, ``mark.diameter_mm`` and each level's ``offset_mm``, ``nx``, ``ny`` and
  ``fiducials`` are present and not null (a preset is a complete drawing);
* the sides are ``front`` and, optionally, ``back``, with one level a side on a flat
  board and two on a stepped board, and a step that matches the kind;
* each level's ``n_marks`` is its nx x ny sites less the missing ones;
* the provenance keys (``schema_version``, ``id``, ``name``, ``source``, ``plate``,
  ``davis``, ...) are present and typed, and no other key is allowed.

It is in ``pivtools_core`` so the settings sidecar schema can check a copied preset
without importing the GUI package.
"""

from __future__ import annotations

import dataclasses
from typing import Any, List

from .engine import (
    REQUIRED,
    ROOT_PATH,
    UNFILLED,
    Block,
    Field,
    Issue,
    Validator,
    join_path,
)

PRESET_SCHEMA_VERSION = 1
"""The preset file format this build reads."""

FLAT_BOARD = "flat"
STEPPED_BOARD = "stepped"
BOARD_KINDS = (FLAT_BOARD, STEPPED_BOARD)
"""A drawing's ``kind``: one plane of dots, or a raised and a recessed plane."""

LEVELS_PER_KIND = {FLAT_BOARD: 1, STEPPED_BOARD: 2}
"""How many levels each side of a preset of that kind has: one plane on a flat board,
the raised and the recessed plane on a stepped board."""

LATTICE_A = "A"
LATTICE_B = "B"
LATTICES = (LATTICE_A, LATTICE_B)
"""A board's two dot lattices; lattice B sits half a pitch from lattice A on a
stepped board, and a flat board has lattice A only."""

FRONT_SIDE = "front"
BACK_SIDE = "back"
SIDES = (FRONT_SIDE, BACK_SIDE)
"""The faces of a board. The board frame's +z points out of the front face."""

FIDUCIAL_FORMS = ("opencircle", "cross", "triangle", "rectangle")
"""The fiducial marks the dot detector recognises (its form classes)."""

MARK_FORMS = ("dot",)
"""Mark shapes a preset may draw; every shipped board is a dot board."""

MARK_POLARITIES = ("bright_on_dark", "dark_on_bright")
"""What the plate file states; null when it states nothing. The detector finds the
polarity in the image either way."""


def _index_pair(**kw: Any) -> Field:
    """A position in lattice pitches, ``[i, j]``; a half pitch marks a site between dots."""
    return Field("list", item=Field("float"), length=2, **kw)


def _whole_pair() -> Field:
    return Field("list", item=Field("int"), length=2)


def _optional(**kw: Any) -> dict:
    """The keywords of a drawing key that may be absent or null."""
    return {"default": UNFILLED, "nullable": True, **kw}


def required(spec: Field) -> Field:
    """``spec`` with its value rules kept, made present and not null."""
    return dataclasses.replace(spec, default=REQUIRED, nullable=False)


# ---------------------------------------------------------------------- the drawing

FIDUCIAL = Block(
    fields={
        "form": Field("str", choices=FIDUCIAL_FORMS),
        "index": _index_pair(),
    },
    other_keys=True,
)


def _sizes_together(level: dict, path: str) -> List[Issue]:
    """``nx`` and ``ny`` are both sizes or both absent: a lattice is bounded on both axes or neither."""
    nx, ny = level.get("nx"), level.get("ny")
    if (nx is None) == (ny is None):
        return []
    return [
        Issue(
            join_path(path, "nx" if nx is None else "ny"),
            f"nx and ny are both sizes or both absent, got nx={nx!r}, ny={ny!r}",
        )
    ]


DRAWING_LEVEL = Block(
    fields={
        "lattice": Field("str", choices=LATTICES),
        "nx": Field("int", lo=1, **_optional()),
        "ny": Field("int", lo=1, **_optional()),
        "offset_mm": _index_pair(**_optional()),
        "fiducials": Field("list", item=FIDUCIAL, **_optional()),
        "missing": Field("list", item=_whole_pair(), **_optional()),
    },
    checks=(_sizes_together,),
    other_keys=True,
)

DRAWING_SIDE = Block(
    fields={"levels": Field("list", item=DRAWING_LEVEL, min_len=1)},
    other_keys=True,
)


def _has_a_side(doc: dict, path: str) -> List[Issue]:
    """A drawing draws at least one face of the board."""
    if doc.get("sides") == {}:
        return [
            Issue(
                join_path(path, "sides"),
                "must name at least one side of the board and its levels",
            )
        ]
    return []


DRAWING = Block(
    fields={
        "kind": Field("str", choices=BOARD_KINDS),
        "mark": Block(
            fields={"diameter_mm": Field("float", lo=0, lo_open=True, **_optional())},
            optional=True,
            other_keys=True,
        ),
        "pitch_mm": Field("float", lo=0, lo_open=True, **_optional()),
        "sides": Block(keys=Field("str"), values=DRAWING_SIDE),
    },
    checks=(_has_a_side,),
    other_keys=True,
)
"""The dot detector's board input: the keys it reads and their rules."""


# ---------------------------------------------------------------------- the preset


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


_LEVEL = DRAWING_LEVEL.fields
LEVEL = Block(
    fields={
        "lattice": _LEVEL["lattice"],
        "nx": required(_LEVEL["nx"]),
        "ny": required(_LEVEL["ny"]),
        "offset_mm": required(_LEVEL["offset_mm"]),
        "n_marks": Field("int", lo=1),
        "fiducials": required(
            dataclasses.replace(
                _LEVEL["fiducials"],
                item=dataclasses.replace(FIDUCIAL, other_keys=False),
            )
        ),
        "missing": dataclasses.replace(_LEVEL["missing"], nullable=False),
    },
    checks=DRAWING_LEVEL.checks + (_marks_counted,),
)

SIDE = Block(
    fields={
        "levels": dataclasses.replace(DRAWING_SIDE.fields["levels"], item=LEVEL),
    }
)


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
        if kind == FLAT_BOARD and step != 0:
            issues.append(
                Issue(
                    join_path(path, "step_mm"),
                    f"must be 0 on a flat board, got {step!r}",
                )
            )
        if kind == STEPPED_BOARD and step <= 0:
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
        "kind": DRAWING.fields["kind"],
        "source": Field("str"),
        "mark": Block(
            fields={
                "form": Field("str", choices=MARK_FORMS),
                "diameter_mm": required(DRAWING.fields["mark"].fields["diameter_mm"]),
                "polarity": Field("str", choices=MARK_POLARITIES, nullable=True),
            }
        ),
        "polarity_observed": Field("str", default=UNFILLED),
        "pitch_mm": required(DRAWING.fields["pitch_mm"]),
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
                FRONT_SIDE: SIDE,
                BACK_SIDE: dataclasses.replace(SIDE, optional=True),
            }
        ),
    },
    checks=(_kind_matches_levels,),
)
"""A shipped preset: the drawing rules (each value rule taken from :data:`DRAWING`)
plus the preset's own, listed in the module docstring."""


def _problems(schema: Block, doc: Any, what: str) -> List[Issue]:
    validator = Validator()
    if not isinstance(doc, dict):
        shown = "the file is empty" if doc is None else f"got {type(doc).__name__}"
        validator.add(ROOT_PATH, f"must be a mapping describing {what} ({shown})")
        return validator.issues
    validator.node(schema, doc, "")
    return validator.issues


def drawing_problems(doc: Any) -> List[Issue]:
    """Every problem in a board drawing the dot detector reads; empty when it is valid.

    ``doc`` is not modified. Each issue names the key path it is about.
    """
    return _problems(DRAWING, doc, "one board drawing")


def preset_problems(doc: Any) -> List[Issue]:
    """Every problem in a board preset document; empty when it is valid.

    ``doc`` is the mapping ``yaml.safe_load`` reads from a preset file, and is not
    modified. Each issue names the key path it is about.
    """
    return _problems(PRESET, doc, "one board")
