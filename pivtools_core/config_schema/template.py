"""The fresh config.yaml as text: the schema's template values with their comments.

PyYAML writes every value; this module only lays the values out in schema order
and places each comment. A key's ``doc`` is written as ``# `` lines above it, or
after the value on the key's own line when ``inline`` is set. A block's ``doc``
opens the block's body. A block marked ``commented_example`` is written commented
out, under its ``doc``, from its keys' template values, for the user to uncomment.
"""

from __future__ import annotations

from typing import List

import yaml

from .engine import Block, Field, Spec, template_value

INDENT = "  "
"""One nesting level: the two spaces PyYAML's block style indents a mapping by."""

INLINE_COMMENT_GAP = "  "
"""Spaces between a value and its same-line comment (the YAML and PEP 8 habit)."""


def emit_template(schema: Block) -> str:
    """The text of a fresh config.yaml for ``schema``, ending in a newline.

    ``yaml.safe_load`` of the text equals :func:`template_value` of ``schema``.

    Raises
    ------
    ValueError
        A schema bug: a same-line comment on a value that spans several lines, or a
        template key with no template value.
    """
    return "".join(line + "\n" for line in _block_body(schema, ""))


def _block_body(block: Block, indent: str) -> List[str]:
    """The lines of a fixed-key block's keys, each at ``indent``."""
    lines = _comment(block.doc, indent)
    for key, spec in block.fields.items():
        if isinstance(spec, Block) and spec.commented_example:
            lines += _comment(spec.doc, indent)
            lines += [
                f"{indent}# {line}" for line in _dumped(key, template_value(spec))
            ]
        elif spec.in_template:
            lines += _key(key, spec, indent)
    return lines


def _key(key: str, spec: Spec, indent: str) -> List[str]:
    """The lines of one template key and its value, each at ``indent``."""
    if isinstance(spec, Block) and spec.values is None and _has_template_key(spec):
        return [f"{indent}{key}:"] + _block_body(spec, indent + INDENT)
    lines = [f"{indent}{line}" for line in _dumped(key, template_value(spec))]
    # A tagged entry has no comment of its own.
    doc = getattr(spec, "doc", "")
    if isinstance(spec, Field) and spec.inline:
        if len(lines) != 1:
            raise ValueError(
                f"schema bug: {key!r} has a same-line comment but its template "
                f"value spans {len(lines)} lines"
            )
        return [f"{lines[0]}{INLINE_COMMENT_GAP}# {doc}"]
    return _comment(doc, indent) + lines


def _has_template_key(block: Block) -> bool:
    return any(_written(spec) for spec in block.fields.values())


def _written(spec: Spec) -> bool:
    if isinstance(spec, Block) and spec.commented_example:
        return True
    return spec.in_template


def _comment(doc: str, indent: str) -> List[str]:
    """``doc`` as comment lines at ``indent``; none for an empty doc."""
    return [f"{indent}# {line}" for line in doc.split("\n")] if doc else []


def _dumped(key: str, value) -> List[str]:
    """``key: value`` in PyYAML block style, in written key order, as lines."""
    text = yaml.safe_dump({key: value}, sort_keys=False, default_flow_style=False)
    return text.rstrip("\n").split("\n")
