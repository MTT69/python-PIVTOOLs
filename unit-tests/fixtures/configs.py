"""Test configs built from the config template plus each test's overrides.

A test names only the settings it changes; the template supplies every other key,
so each config the suite writes passes the schema that ``Config`` applies. The
merged document is validated before it is returned or written: a misspelt or
unknown override key, or a refused value, raises :class:`ConfigRefused` with the
schema's path and hint, so a typo in a test fails at the helper instead of
running on a template value.

A test of a refusal uses :func:`refused_config_document` or
:func:`make_refused_test_config`: the same valid config, then the deliberately
refused values merged on top, checked to be the only problems ``validate`` reports.
A refused value wrapped in :class:`Whole` is set as written instead of merged, for
a block refused as a whole (a partial block, a stale key holding a mapping).

Import as ``from fixtures.configs import config_document, make_test_config``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

from pivtools_core.config_schema import ConfigRefused, template_document, validate

CONFIG_FILE_NAME = "config.yaml"
"""The file name ``Config()`` reads from the working directory."""

OUTPUT_FOLDER = "out"
"""The output folder the shared builders put in ``paths.base_paths``, inside the
test's ``tmp_path``: the template's placeholder base path is a real absolute path,
and a test must never write outside its own temporary folder."""


@dataclass(frozen=True)
class Whole:
    """A refused value set as written at its key, never merged into what is there.

    A mapping in ``refused`` otherwise merges key by key into the template's
    block, and the refused keys checked are its leaves. Wrapped, the mapping
    replaces the block (a partial ``masking.rectangular`` loses the template
    sides it leaves out), and the wrapped key itself is the refused key (a
    stale ``calibration.dotboard`` holding a mapping is one issue at that key).
    """

    value: Any


def _merge(base: dict, overrides: Mapping[str, Any]) -> None:
    """Deep-merge ``overrides`` into ``base`` in place.

    A mapping merges key by key into a mapping; anything else (a list, a scalar,
    a mapping over a non-mapping, a :class:`Whole`) replaces the value whole, as
    the GUI's config update merges a partial payload. Overriding values are
    deep-copied so the caller's overrides never alias the result.
    """
    for key, value in overrides.items():
        if isinstance(value, Whole):
            base[key] = copy.deepcopy(value.value)
        elif isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)


def config_document(overrides: Optional[Mapping[str, Any]] = None) -> dict:
    """The template document with ``overrides`` deep-merged in, validated.

    Parameters
    ----------
    overrides : mapping, optional
        Nested settings to change, shaped like config.yaml. Mappings merge key by
        key; lists and scalars replace the template value. A key may be any key
        the schema accepts at that place, including optional keys the template
        leaves out and entry keys of keyed blocks.

    Returns
    -------
    dict
        A new document every call.

    Raises
    ------
    ConfigRefused
        Carrying every schema issue of the merged document (an unknown or
        misspelt key, a refused value, an incomplete list entry).
    """
    doc = template_document()
    if overrides:
        _merge(doc, overrides)
    issues = validate(doc)
    if issues:
        raise ConfigRefused(issues)
    return doc


def make_test_config(
    directory: Path, overrides: Optional[Mapping[str, Any]] = None
) -> Path:
    """Write ``directory/config.yaml`` from the template plus ``overrides``.

    The document is :func:`config_document` of ``overrides``, written as
    ``Config.save`` writes (block style, template key order), so a later save by
    the code under test changes only what it sets.

    Parameters
    ----------
    directory : Path
        An existing folder, usually the test's ``tmp_path``.
    overrides : mapping, optional
        As for :func:`config_document`.

    Returns
    -------
    Path
        The written file.

    Raises
    ------
    ConfigRefused
        As for :func:`config_document`; nothing is written.
    """
    return _write(directory, config_document(overrides))


def refused_config_document(
    overrides: Optional[Mapping[str, Any]], refused: Mapping[str, Any]
) -> dict:
    """:func:`config_document` of ``overrides``, then ``refused`` merged on top.

    For a test of a refusal: the config is valid before ``refused`` is merged,
    and every issue ``validate`` reports after lies at or under a key path that
    ``refused`` sets, so the deliberate values are the only problems.

    Parameters
    ----------
    overrides : mapping or None
        Valid settings, as for :func:`config_document`.
    refused : mapping
        The deliberately bad settings, shaped and merged like ``overrides``; a
        value wrapped in :class:`Whole` is set as written, and its key is the
        refused key.

    Returns
    -------
    dict
        A new document every call.

    Raises
    ------
    ConfigRefused
        When ``overrides`` alone already fails the schema.
    ValueError
        When the merged document passes the schema (the test would test no
        refusal), or an issue lies outside the keys ``refused`` sets.
    """
    doc = config_document(overrides)
    _merge(doc, refused)
    issues = validate(doc)
    if not issues:
        raise ValueError(
            f"the refused values {dict(refused)!r} pass the config schema; a "
            "refusal test needs a value the schema refuses"
        )
    targets = list(_leaf_paths(refused))
    stray = [i for i in issues if not any(_under(i.path, t) for t in targets)]
    if stray:
        raise ValueError(
            "issues outside the refused keys "
            f"{targets}: {'; '.join(str(i) for i in stray)}"
        )
    return doc


def make_refused_test_config(
    directory: Path, overrides: Optional[Mapping[str, Any]], refused: Mapping[str, Any]
) -> Path:
    """Write ``directory/config.yaml`` from :func:`refused_config_document`.

    Written as :func:`make_test_config` writes. Raises as
    :func:`refused_config_document` does; nothing is written then.
    """
    return _write(directory, refused_config_document(overrides, refused))


def _leaf_paths(settings: Mapping[str, Any], prefix: str = ""):
    """Dotted key paths of the non-mapping values in ``settings`` (a :class:`Whole`
    is not a mapping), in schema issue form."""
    for key, value in settings.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping) and value:
            yield from _leaf_paths(value, path)
        else:
            yield path


def _under(issue_path: str, target: str) -> bool:
    """True when ``issue_path`` is ``target`` or a key or list entry inside it."""
    return issue_path == target or issue_path.startswith((target + ".", target + "["))


def _write(directory: Path, doc: dict) -> Path:
    """Write ``doc`` to ``directory/config.yaml`` as ``Config.save`` writes."""
    path = Path(directory) / CONFIG_FILE_NAME
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(doc, fh, default_flow_style=False, sort_keys=False)
    return path
