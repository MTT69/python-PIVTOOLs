"""Key-name and type checking for config.yaml, against one schema.

Every key of the file is checked on every read, including sections the run does
not use: an unknown key is an error with the nearest valid name as its hint, every
template key is required unless its spec marks it optional (``default=UNFILLED``:
an older file lacks it and is held without it, its reader refusing what needs it),
and each outlier, infill and filter entry carries every parameter of its method.
All problems are reported at once.

Public names:

* :func:`validate` - every :class:`Issue` in a document (empty when it is valid);
* :func:`normalised_document` - the document Config holds, or :class:`ConfigRefused`
  carrying every issue;
* :func:`refusal_text` - the message a refused config shows;
* :func:`defaults_for` - the pre-filled entry for a new outlier test, infill method
  or filter;
* :func:`template_document` - the document a fresh config holds;
* :func:`emit_template` - the text of a fresh config.yaml, comments included;
* :func:`yaml_syntax_issue` - the one issue a file that is not YAML makes;
* :data:`SCHEMA` and the node types in :mod:`.engine` - for writing the template.
"""

from __future__ import annotations

from typing import Any, Dict, List

import yaml

from .engine import ROOT_PATH, Block, Field, Issue, Tagged, run, template_value
from .spec import ENTRY_KINDS, SCHEMA
from .template import emit_template

__all__ = [
    "MANUAL_URL",
    "MANY_CONFIG_ISSUES",
    "ROOT_PATH",
    "SCHEMA",
    "Block",
    "ConfigRefused",
    "Field",
    "Issue",
    "Tagged",
    "defaults_for",
    "emit_template",
    "normalised_document",
    "refusal_text",
    "template_document",
    "validate",
    "yaml_syntax_issue",
]

MANY_CONFIG_ISSUES = 5
"""Above this many problems the refusal says to start from a clean default config:
beyond a handful, a fresh template is faster than editing."""

MANUAL_URL = "https://www.piv.tools/manual/cli-reference#config-refused"
"""The manual section that explains each kind of refusal and how to clean it."""


def yaml_syntax_issue(where: str, error: yaml.YAMLError) -> Issue:
    """The one issue a YAML syntax error makes, positioned when it can be.

    ``where`` is the issue's path: the file for config.yaml, :data:`ROOT_PATH` for
    a refusal whose text already names the file. A scanner or parser error
    carries ``problem_mark`` (0-based line and column) and ``problem`` and
    ``context`` texts; a reader error (a character YAML does not allow) carries
    neither, so its own text is used, folded onto one line.
    """
    mark = getattr(error, "problem_mark", None)
    problem = getattr(error, "problem", None)
    if mark is None or problem is None:
        return Issue(where, f"not valid YAML: {' '.join(str(error).split())}")
    context = getattr(error, "context", None)
    within = f" ({context})" if context else ""
    return Issue(
        where,
        f"line {mark.line + 1}, column {mark.column + 1}: not valid YAML: "
        f"{problem}{within}",
    )


def refusal_text(issues: List[Issue], *, unsaved_change: bool = False) -> str:
    """The message a refused config shows: one line per issue, then the manual link.

    Above :data:`MANY_CONFIG_ISSUES` issues a last line says to start from a clean
    default config instead of editing.

    With ``unsaved_change`` the issues are in a change to a valid config (a GUI
    save) rather than in the file: the first line says the change was not saved
    and the file is unchanged, and there is no clean-config line, because the
    file itself is fine.
    """
    count = len(issues)
    problems = f"{count} problem{'s' if count != 1 else ''}"
    if unsaved_change:
        lines = [f"The change was not saved (config.yaml is unchanged): {problems}."]
    else:
        lines = [f"config.yaml was refused: {problems}."]
    lines += [f"  {issue}" for issue in issues]
    lines.append(f"How to fix each kind of problem: {MANUAL_URL}")
    if count > MANY_CONFIG_ISSUES and not unsaved_change:
        lines.append(
            "With this many problems, starting from a clean default config is faster "
            "than editing: move config.yaml aside and restart the GUI, or run "
            "`pivtools-cli init` in the workspace folder; either writes a fresh "
            "config.yaml. Then copy your settings across."
        )
    return "\n".join(lines)


class ConfigRefused(ValueError):
    """A config document that fails the schema, carrying every issue at once.

    ``str()`` is :func:`refusal_text` of the issues.
    """

    def __init__(self, issues: List[Issue]) -> None:
        if not issues:
            raise ValueError("ConfigRefused needs at least one issue")
        self.issues = list(issues)
        super().__init__(refusal_text(self.issues))


def validate(doc: Any) -> List[Issue]:
    """Every problem in config document ``doc`` (as ``yaml.safe_load`` reads it).

    Returns an empty list for a valid document. ``doc`` is not modified.
    """
    return run(SCHEMA, doc)[1]


def normalised_document(doc: Any) -> Dict[str, Any]:
    """The document Config holds: ``doc`` checked and normalised in one pass.

    Normalising lower-cases enumerated names (upper-cases the log level), fills
    each absent optional key with its one default, and reads transform camera
    keys as camera numbers. Lists stay lists and numbers keep their written type,
    so the result saves back to plain YAML. ``doc`` is not modified.

    Raises
    ------
    ConfigRefused
        Carrying every issue, when ``doc`` has any.
    """
    out, issues = run(SCHEMA, doc)
    if issues:
        raise ConfigRefused(issues)
    return out


def template_document() -> Dict[str, Any]:
    """The document a fresh config holds (a new copy on each call)."""
    return template_value(SCHEMA)


def defaults_for(entry_kind: str, method: str) -> Dict[str, Any]:
    """A new list entry, pre-filled with every parameter its method requires.

    Parameters
    ----------
    entry_kind : str
        ``"outlier"`` (an outlier test in either outlier section), ``"infill"``
        (an infill pass's method and parameters; a final pass also has
        ``enabled``, which this leaves to the caller) or ``"filter"``.
    method : str
        The test, infill method or filter type, in any case.

    Returns
    -------
    dict
        ``{"type": ..., <parameters>}`` for an outlier test or filter,
        ``{"method": ..., "parameters": {...}}`` for an infill method; a new copy.

    Raises
    ------
    ValueError
        An unknown kind or method, naming the allowed ones.
    """
    if entry_kind not in ENTRY_KINDS:
        raise ValueError(
            f"Unknown entry kind {entry_kind!r}; one of: {', '.join(ENTRY_KINDS)}"
        )
    entry: Tagged = ENTRY_KINDS[entry_kind]
    name = method.lower() if isinstance(method, str) else method
    if name not in entry.variants:
        raise ValueError(
            f"Unknown {entry_kind} {method!r}; one of: {', '.join(entry.variants)}"
        )
    fields = entry.variants[name].fields
    return {
        entry.tag: name,
        **{key: template_value(spec) for key, spec in fields.items()},
    }
