"""Default agreement for the masked-predictor-fill config key.

The CLI template (``create_default_config``) is the one source of the default.
``Config`` holds no default of its own: a config without the key is refused when
it is read. The GUI reads the value from the config and keeps no fallback of its
own. These tests pin ``masking.predictor_fill`` (default ``harmonic``) in each place.
"""

from pathlib import Path

import pytest
import yaml
from fixtures.configs import make_refused_test_config
from fixtures.refusals import issues_at_read, write_without

from pivtools_cli.cli import create_default_config
from pivtools_core.config import Config

# gui/ sits beside PyPIVTools/ in the fullstack checkout.
_MASKING_HOOK = (
    Path(__file__).resolve().parents[2]
    / "gui"
    / "src"
    / "hooks"
    / "useMaskingConfig.ts"
)


@pytest.fixture
def template_path(tmp_path: Path) -> Path:
    """Write the CLI default config template and return its path."""
    path = tmp_path / "config.yaml"
    create_default_config(str(path))
    return path


def test_template_predictor_fill_default(template_path: Path) -> None:
    raw = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    assert raw["masking"]["predictor_fill"] == "harmonic"
    assert Config(str(template_path)).masking_predictor_fill == "harmonic"


def test_a_missing_predictor_fill_is_refused_at_read(tmp_path: Path) -> None:
    path = write_without(tmp_path, ("masking", "predictor_fill"))
    assert [issue.path for issue in issues_at_read(path)] == ["masking.predictor_fill"]


def test_an_invalid_predictor_fill_is_refused_at_read(tmp_path: Path) -> None:
    path = make_refused_test_config(
        tmp_path, None, {"masking": {"predictor_fill": "biharmonic"}}
    )
    issues = issues_at_read(path)
    assert [issue.path for issue in issues] == ["masking.predictor_fill"]
    assert "harmonic, nearest, none" in issues[0].message


def test_frontend_reads_predictor_fill_with_no_fallback() -> None:
    if not _MASKING_HOOK.is_file():
        pytest.skip(f"frontend source not present at {_MASKING_HOOK}")
    source = _MASKING_HOOK.read_text(encoding="utf-8")
    assert "initialConfig.predictor_fill" in source
    assert "predictor_fill ??" not in source
