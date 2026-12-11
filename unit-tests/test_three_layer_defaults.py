"""Each config key has one default, the CLI template's, in every backend layer.

The layers compared, for every key of a fresh config.yaml:

1. **CLI template.** The file ``create_default_config`` writes.
2. **Config.** With the key removed, ``Config`` refuses the file and names the
   key, so no property can stand in a default of its own. A key the schema marks
   optional by design (an older config.yaml lacks it) is accepted absent and left
   out of the held document, so no default stands in for it either.
3. **Consumers.** The method functions that outlier and infill entries dispatch
   to keep keyword defaults for direct callers; each equals the schema's value
   for a new entry. No module outside the config reader reads a section of
   ``Config.data`` with ``.get`` or ``.setdefault``, so no consumer carries a
   fallback for a key the file must hold. (That the outlier and infill
   dispatchers carry none is tested with each dispatcher.)

The GUI's own fallbacks are a separate layer, outside this repository.
"""

from __future__ import annotations

import ast
import copy
import inspect
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Tuple

import pytest
import yaml

from pivtools_cli.cli import create_default_config
from pivtools_cli.piv.piv_backend import infilling, outlier_detection
from pivtools_core.config import Config
from pivtools_core.config_schema import SCHEMA, ConfigRefused, defaults_for
from pivtools_core.config_schema.engine import REQUIRED, Block, Field, Spec

REPO = Path(__file__).resolve().parent.parent
PACKAGES = ("pivtools_core", "pivtools_cli", "pivtools_gui")
# The config reader and the schema are where the template's values live.
CONFIG_READER_FILES = ("pivtools_core/config.py",)
CONFIG_READER_DIRS = ("pivtools_core/config_schema/",)

# A receiver that is Config.data, or a section of it.
CONFIG_DATA = re.compile(r"\b(?:cfg|config|get_config\(\))\.data\b")
SECTION_METHODS = ("get", "setdefault")

# Raw reads of Config.data left in place, each with its reason. An entry that no
# longer matches any code fails the test, so the list only shrinks.
_UPDATE_CONFIG = (
    "update_config merges a partial GUI document before saving; that route is "
    "being rebuilt to validate the merged document instead"
)
LEFT_RAW_READS: Dict[Tuple[str, str], str] = {
    ("pivtools_gui/app.py", "cfg.data.get('post_processing', [])"): _UPDATE_CONFIG,
}

# (method function, schema entry kind, method name)
METHOD_FUNCTIONS: List[Tuple[Callable[..., Any], str, str]] = [
    (outlier_detection.peak_magnitude_detection, "outlier", "peak_mag"),
    (outlier_detection.median_outlier_detection, "outlier", "median_2d"),
    (outlier_detection.sigma_outlier_detection, "outlier", "sigma"),
    (outlier_detection.div_vort_outliers, "outlier", "div_vort"),
    (infilling.infill_knn, "infill", "knn"),
    (infilling.infill_griddata_linear, "infill", "griddata_linear"),
    (infilling.infill_rbf_local, "infill", "rbf_local"),
]


# ------------------------------------------------------------------ the template
@pytest.fixture(scope="module")
def template_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A folder holding the CLI template as config.yaml.

    The template's relative log file is opened in the working directory when a
    Config is first built, so the tests run from this folder, not a checkout.
    """
    folder = tmp_path_factory.mktemp("template")
    create_default_config(str(folder / "config.yaml"))
    return folder


@pytest.fixture(scope="module")
def template(template_dir: Path) -> dict:
    return yaml.safe_load((template_dir / "config.yaml").read_text(encoding="utf-8"))


def _leaf_paths(doc: dict, prefix: str = "") -> Iterator[str]:
    """Dotted paths of every leaf; a list or an empty mapping is a leaf."""
    for key, value in doc.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict) and value:
            yield from _leaf_paths(value, path)
        else:
            yield path


def _is_required(spec: Spec) -> bool:
    """Whether the validator refuses a file without a key of this spec.

    A Field is required unless its schema gives it a default; a Block unless it is
    marked optional; a Tagged entry always (the validator's rule for an absent key).
    """
    if isinstance(spec, Field):
        return spec.default is REQUIRED
    if isinstance(spec, Block):
        return not spec.optional
    return True


def _child_is_required(spec: Spec, key: str, block: dict) -> Tuple[Spec, bool]:
    """The spec of ``key`` inside a template mapping of ``spec``, and whether it is required.

    A Tagged entry's tag key is always required; its other keys belong to the
    variant the template's tag names, or to the keys every variant shares.
    """
    if isinstance(spec, Block):
        child = spec.fields[key]
        return child, _is_required(child)
    if key == spec.tag:
        return spec, True
    child = spec.common.get(key) or spec.variants[block[spec.tag]].fields[key]
    return child, _is_required(child)


def _template_leaves(
    spec: Spec, doc: dict, prefix: str = ""
) -> Iterator[Tuple[str, bool]]:
    """Each template leaf path (as ``_leaf_paths`` reads them) and whether it is required."""
    for key, value in doc.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        child, required = _child_is_required(spec, key, doc)
        if isinstance(value, dict) and value:
            yield from _template_leaves(child, value, path)
        else:
            yield path, required


def _template_leaf_paths(required: bool) -> List[str]:
    """The template's required, or optional, leaf paths, read once at collection.

    Every template key is required unless the schema marks it optional by design
    (an older config.yaml lacks it, and its reader refuses only what needs it).
    """
    template = yaml.safe_load(_template_text())
    return [
        path
        for path, is_required in _template_leaves(SCHEMA, template)
        if is_required is required
    ]


def _template_text() -> str:
    from pivtools_core.config_schema import SCHEMA, emit_template

    return emit_template(SCHEMA)


def _without(doc: dict, path: str) -> dict:
    out = copy.deepcopy(doc)
    node = out
    *parents, leaf = path.split(".")
    for part in parents:
        node = node[part]
    del node[leaf]
    return out


# ------------------------------------------------------------- layers 1 and 2
def test_the_cli_template_is_the_schema_template(template: dict) -> None:
    """The file ``pivtools-cli init`` writes is the one the leaf list is read from."""
    assert template == yaml.safe_load(_template_text())


def test_the_template_leaves_are_read_whole() -> None:
    """The required and optional leaves together are every leaf of the template."""
    every_leaf = list(_leaf_paths(yaml.safe_load(_template_text())))

    assert sorted(_template_leaf_paths(True) + _template_leaf_paths(False)) == sorted(
        every_leaf
    )


@pytest.mark.parametrize("path", _template_leaf_paths(required=True))
def test_config_refuses_a_file_without_the_key_naming_it(
    template_dir: Path, template: dict, path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No Config default stands behind a template key: without it the file is refused."""
    monkeypatch.chdir(template_dir)
    probe = template_dir / "without_key.yaml"
    probe.write_text(yaml.safe_dump(_without(template, path)), encoding="utf-8")

    with pytest.raises(ConfigRefused) as refused:
        Config(path=str(probe))

    assert path in [issue.path for issue in refused.value.issues]


@pytest.mark.parametrize("path", _template_leaf_paths(required=False))
def test_config_leaves_an_optional_template_key_absent(
    template_dir: Path, template: dict, path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A template key optional by design is accepted absent, and no default fills it.

    Its reader then refuses only what needs it (a camera transform list saved
    without the rules version, say), so Config holds the file as written.
    """
    monkeypatch.chdir(template_dir)
    probe = template_dir / "without_optional_key.yaml"
    probe.write_text(yaml.safe_dump(_without(template, path)), encoding="utf-8")

    held = Config(path=str(probe)).data

    *parents, leaf = path.split(".")
    for part in parents:
        held = held[part]
    assert leaf not in held


# ------------------------------------------------------------------- layer 3
@pytest.mark.parametrize(
    "function, kind, method",
    METHOD_FUNCTIONS,
    ids=[f"{kind}-{method}" for _f, kind, method in METHOD_FUNCTIONS],
)
def test_a_method_function_default_equals_the_new_entry_value(
    function: Callable[..., Any], kind: str, method: str
) -> None:
    entry = defaults_for(kind, method)
    schema = entry["parameters"] if kind == "infill" else entry
    schema = {key: value for key, value in schema.items() if key != "type"}
    signature = inspect.signature(function).parameters

    assert set(schema) <= set(signature), (
        f"{function.__name__} no longer takes every {method} parameter"
    )
    defaults = {
        key: signature[key].default
        for key in schema
        if signature[key].default is not inspect.Parameter.empty
    }
    assert defaults == {key: schema[key] for key in defaults}


def _section_reads() -> Iterator[Tuple[str, int, str]]:
    """(file, line, call) for every ``.get``/``.setdefault`` on Config.data or a section."""
    for package in PACKAGES:
        for path in sorted((REPO / package).rglob("*.py")):
            rel = path.relative_to(REPO).as_posix()
            if rel in CONFIG_READER_FILES or rel.startswith(CONFIG_READER_DIRS):
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in SECTION_METHODS
                    and CONFIG_DATA.search(ast.unparse(node.func.value))
                ):
                    yield rel, node.lineno, ast.unparse(node)


def test_no_consumer_reads_a_config_section_with_a_fallback() -> None:
    """Every key is present once Config has read the file, so a consumer indexes it."""
    found = list(_section_reads())
    unexpected = [
        f"  {rel}:{line}: {call}"
        for rel, line, call in found
        if (rel, call) not in LEFT_RAW_READS
    ]
    stale = sorted(
        f"  {rel}: {call}"
        for rel, call in LEFT_RAW_READS
        if not any((r, c) == (rel, call) for r, _l, c in found)
    )
    assert not unexpected, (
        "Config.data read with a fallback; index the key instead:\n"
        + "\n".join(unexpected)
    )
    assert not stale, "LEFT_RAW_READS entries match no code:\n" + "\n".join(stale)


def test_the_scan_sees_a_section_read() -> None:
    """The scan's pattern matches the forms it exists to catch."""
    for receiver in ("cfg.data", "self.config.data", "config.data['processing']"):
        assert CONFIG_DATA.search(receiver), receiver
    assert not CONFIG_DATA.search("request.args")
    assert all((REPO / package).is_dir() for package in PACKAGES)
