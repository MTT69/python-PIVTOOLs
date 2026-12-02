"""The fresh config.yaml is written from the config schema, comments included.

Ground truth: ``fixtures/config_template/config.yaml``, the file ``pivtools-cli init``
wrote when the template was a hand-written literal. The schema-written template
must hold the same document and every comment of that file, in order, and be the
same text apart from three differences, each named here and none changing a value:

* the old file ended without a final newline; the fixture and the written
  template end with one (the end-of-file hook adds it to any checked-in file);
* the old literal padded its two same-line comments by hand to different columns
  (3 and 14 spaces); the written template puts two spaces before each;
* in the commented-out Slurm example the old literal quoted ``'01:00:00'``; PyYAML
  writes it bare, and reads it back as the same text either way (its
  sexagesimal-number form needs a first digit of 1 to 9).
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import List

import pytest
import yaml

from pivtools_cli.cli import create_default_config, init_command
from pivtools_core.config_schema import (
    SCHEMA,
    Block,
    Field,
    emit_template,
    template_document,
)
from pivtools_gui import app as gui_app

OLD_TEMPLATE = Path(__file__).parent / "fixtures" / "config_template" / "config.yaml"

# A comment on the same line as a value: some text, a run of spaces, '# '.
INLINE_GAP = re.compile(r"(?<=\S) +(?=# )")
INLINE_GAP_WRITTEN = "  "
OLD_WALLTIME = "  #   walltime: '01:00:00'"
WRITTEN_WALLTIME = "  #   walltime: 01:00:00"
# The old template's lines the differences above touch: two same-line comments
# and the Slurm walltime.
LINES_WITH_ACCEPTED_DIFFERENCES = 3
OLD_COMMENT_COUNT = 46


def written_bytes() -> bytes:
    """The bytes a writer puts on disk: text mode, so the platform's line ending,
    as the old writer did."""
    return emit_template(SCHEMA).replace("\n", os.linesep).encode("utf-8")


def old_template() -> str:
    return OLD_TEMPLATE.read_text(encoding="utf-8")


def with_accepted_differences(text: str) -> str:
    """``text`` with the same-line comment gaps and the Slurm walltime as written."""
    lines = []
    for line in text.split("\n"):
        line = WRITTEN_WALLTIME if line == OLD_WALLTIME else line
        lines.append(INLINE_GAP.sub(INLINE_GAP_WRITTEN, line))
    return "\n".join(lines)


def comment_texts(text: str) -> List[str]:
    """Every comment's text, in file order: whole-line and same-line comments."""
    out = []
    for line in text.split("\n"):
        stripped = line.lstrip()
        if stripped.startswith("#"):
            out.append(stripped[1:].strip())
            continue
        match = INLINE_GAP.search(line)
        if match:
            out.append(line[match.end() + 1 :].strip())
    return out


def test_the_accepted_differences_touch_three_lines_of_the_old_template():
    """Bounds what the golden comparison forgives, so it cannot hide more."""
    old = old_template().split("\n")
    accepted = with_accepted_differences(old_template()).split("\n")
    changed = [o for o, a in zip(old, accepted, strict=True) if o != a]
    assert len(changed) == LINES_WITH_ACCEPTED_DIFFERENCES
    assert [ln.split(":")[0].strip(" #") for ln in changed] == [
        "use_camera_subfolders",
        "walltime",
        "source_idx",
    ]


def test_the_written_template_is_the_old_template_with_the_accepted_differences():
    assert emit_template(SCHEMA) == with_accepted_differences(old_template())


def test_the_written_template_holds_the_old_document():
    assert yaml.safe_load(emit_template(SCHEMA)) == yaml.safe_load(old_template())


def test_the_written_template_carries_every_old_comment_in_order():
    old = comment_texts(with_accepted_differences(old_template()))
    assert len(old) == OLD_COMMENT_COUNT
    assert comment_texts(emit_template(SCHEMA)) == old


def test_the_uncommented_slurm_example_reads_as_the_old_one():
    """Uncommenting the Slurm example gives the values the old template's gave."""

    def slurm(text: str) -> dict:
        lines = text.split("\n")
        start = lines.index("  # slurm:")
        block = [lines[start]]
        block += [ln for ln in lines[start + 1 :] if ln.startswith("  #   ")]
        return yaml.safe_load("\n".join(ln.replace("  # ", "", 1) for ln in block))

    written = slurm(emit_template(SCHEMA))
    assert written == slurm(old_template())
    assert written["slurm"]["walltime"] == "01:00:00"
    assert written["slurm"]["nnodes"] == 4


def test_the_written_template_reads_as_the_schema_template_document():
    assert yaml.safe_load(emit_template(SCHEMA)) == template_document()


def test_create_default_config_writes_the_template(tmp_path):
    path = tmp_path / "config.yaml"
    create_default_config(path)
    assert path.read_bytes() == written_bytes()


def test_pivtools_cli_init_writes_the_template(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init_command(argparse.Namespace(from_run=None, base_path=None, force=False))
    written = (tmp_path / "config.yaml").read_bytes()
    assert written == written_bytes()


def test_the_gui_writes_the_template_into_an_empty_workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    gui_app.ensure_config_exists()
    written = (tmp_path / "config.yaml").read_bytes()
    assert written == written_bytes()


# --------------------------------------------------------------------------- emitter


def test_a_multi_line_comment_is_written_line_by_line_above_its_key():
    schema = Block({"a": Field("int", template=1, doc="first line\nsecond line")})
    assert emit_template(schema) == "# first line\n# second line\na: 1\n"


def test_a_block_comment_opens_the_block_body():
    schema = Block({"b": Block({"x": Field("bool", template=True)}, doc="about b")})
    assert emit_template(schema) == "b:\n  # about b\n  x: true\n"


def test_a_commented_example_block_is_written_commented_out_under_its_comment():
    example = Block(
        {"n": Field("int", template=4), "s": Field("str", template="01:00:00")},
        doc="uncomment to use",
        in_template=False,
        commented_example=True,
    )
    schema = Block({"top": Block({"ex": example, "k": Field("int", template=0)})})
    assert emit_template(schema) == (
        "top:\n  # uncomment to use\n  # ex:\n  #   n: 4\n  #   s: 01:00:00\n  k: 0\n"
    )


def test_a_key_left_out_of_the_template_is_not_written():
    schema = Block(
        {
            "kept": Field("int", template=1),
            "absent": Field("int", default=1, in_template=False),
        }
    )
    assert emit_template(schema) == "kept: 1\n"


def test_a_same_line_comment_on_a_multi_line_value_is_a_schema_bug():
    schema = Block({"a": Field("list", template=[1, 2], doc="no room", inline=True)})
    with pytest.raises(ValueError, match="same-line comment"):
        emit_template(schema)
