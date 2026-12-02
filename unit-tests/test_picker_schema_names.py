"""The folder picker and the image reading name image types and pairing presets only through the schema.

Detection, diagnosis, the image readers' dispatch and the run's validation
compare and write ``images.image_type`` and ``images.pairing_preset`` values. The
config schema defines one constant per name and builds its lists from them; these
modules import those constants, so a renamed or removed name fails at import,
never as a comparison that silently stops matching. These tests pin that the
lists are the constants, that every table keyed by those names covers the
schema's list, and that no spelling of a name is left in those modules' code.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from pivtools_core import validation
from pivtools_core.config_schema import spec
from pivtools_core.config_schema.spec import IMAGE_TYPES, PAIRING_PRESETS
from pivtools_core.image_handling import (
    load_images,
    path_utils,
    source_detection,
    source_diagnosis,
)
from pivtools_gui.source_picker import listing

GUARDED_MODULES = (
    source_detection,
    source_diagnosis,
    path_utils,
    listing,
    load_images,
    validation,
)
SCHEMA_NAMES = frozenset(IMAGE_TYPES) | frozenset(PAIRING_PRESETS)


def test_the_schema_lists_are_built_from_one_constant_per_name():
    assert IMAGE_TYPES == (
        spec.IMAGE_TYPE_STANDARD,
        spec.IMAGE_TYPE_CINE,
        spec.IMAGE_TYPE_LAVISION_SET,
        spec.IMAGE_TYPE_LAVISION_IM7,
        spec.IMAGE_TYPE_PIVRAW,
    )
    assert PAIRING_PRESETS == (
        spec.PAIRING_AB_FORMAT,
        spec.PAIRING_SKIP_FRAMES,
        spec.PAIRING_TIME_RESOLVED,
        spec.PAIRING_PRE_PAIRED,
        spec.PAIRING_CUSTOM,
    )


def test_every_image_type_has_a_family_and_a_label():
    assert set(source_diagnosis.TYPE_FAMILY) == set(IMAGE_TYPES)
    assert set(source_diagnosis.IMAGE_TYPE_LABELS) == set(IMAGE_TYPES)


def test_every_image_family_is_a_named_constant_and_every_type_has_one():
    """Families have their own names; a container's family is named after its type."""
    families = {
        path_utils.FAMILY_RASTER,
        path_utils.FAMILY_SET,
        path_utils.FAMILY_IMS,
        path_utils.FAMILY_IM7,
        path_utils.FAMILY_CINE,
        path_utils.FAMILY_PIVRAW,
    }
    assert set(source_diagnosis.FAMILY_EXTS) == families
    assert set(source_diagnosis.TYPE_FAMILY.values()) <= families


def test_every_pairing_the_picker_fills_is_a_schema_preset_with_a_label():
    filled = set(source_detection.IM7_PAIRING_BY_FRAMES.values()) | set(
        source_detection.PIVRAW_PAIRING.values()
    )
    assert filled <= set(source_detection.PAIRING_LABELS) <= set(PAIRING_PRESETS)


def _docstrings(tree: ast.AST) -> set:
    """The ids of the docstring constants of a module and its classes and functions."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            first = node.body[0] if node.body else None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                found.add(id(first.value))
    return found


def _spelt(module, names: frozenset) -> list:
    """Each code constant of ``module`` that spells one of ``names``, by line."""
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    docstrings = _docstrings(tree)
    return sorted(
        f"line {node.lineno}: {node.value!r}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and node.value in names
        and id(node) not in docstrings
    )


@pytest.mark.parametrize("module", GUARDED_MODULES, ids=lambda m: m.__name__)
def test_a_module_spells_no_image_type_or_pairing_preset(module):
    assert _spelt(module, SCHEMA_NAMES) == []


# path_utils defines the family names; every other picker module imports them.
FAMILY_USERS = (source_detection, source_diagnosis, listing)


@pytest.mark.parametrize("module", FAMILY_USERS, ids=lambda m: m.__name__)
def test_a_picker_module_spells_no_image_family(module):
    assert _spelt(module, frozenset(source_diagnosis.FAMILY_EXTS)) == []
