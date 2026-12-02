"""Read a config.yaml that the schema refuses, and return the issues it names.

For a refusal that :func:`fixtures.configs.make_refused_test_config` cannot write:
a required key left out of the template config, or a document broken in a way a
merge cannot express (a stale key whose value is a whole mapping).

Import as ``from fixtures.refusals import issues_at_read, write_without``.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import pytest
import yaml

from fixtures.configs import CONFIG_FILE_NAME, config_document
from pivtools_core.config import Config
from pivtools_core.config_schema import ConfigRefused, Issue


def write_unvalidated(directory: Path, doc: dict) -> Path:
    """Write ``doc`` to ``directory/config.yaml`` as it is, without validating it."""
    path = Path(directory) / CONFIG_FILE_NAME
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(doc, fh, default_flow_style=False, sort_keys=False)
    return path


def write_without(
    directory: Path, key_path: Sequence[str], overrides: Optional[dict] = None
) -> Path:
    """Write the template config (with ``overrides``) minus the key at ``key_path``.

    Parameters
    ----------
    directory : Path
        An existing folder, usually the test's ``tmp_path``.
    key_path : sequence of str
        Section then keys down to the one to leave out, e.g.
        ``("ensemble_piv", "kspace_shape")``.
    overrides : dict, optional
        Valid settings applied first, as for :func:`fixtures.configs.config_document`.

    Raises
    ------
    KeyError
        When the config has no key at ``key_path`` (the test would leave out nothing).
    """
    doc = config_document(overrides)
    node = doc
    for key in key_path[:-1]:
        node = node[key]
    del node[key_path[-1]]
    return write_unvalidated(directory, doc)


def issues_at_read(path: Path) -> List[Issue]:
    """Read ``path`` with ``Config``, require the refusal and return its issues."""
    with pytest.raises(ConfigRefused) as refused:
        Config(path=str(path))
    return refused.value.issues
