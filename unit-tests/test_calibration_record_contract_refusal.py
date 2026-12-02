"""A calibration record from an older coordinate contract is refused with one sentence.

Every record stamps the coordinate contract it was written under. A record with no
stamp, or an older one, was made by an older PIVTOOLs: loading it raises
``OutdatedRecordError`` with the same sentence as any other outdated record, asking for
a recalibration, which the routes show verbatim. A record stamped with a NEWER contract
than this build reads is not outdated: it says so and names both versions.
"""

from __future__ import annotations

import pytest
from fixtures.stale import rewrite_mat
from test_charuco_record_opencv_stamp import (  # noqa: E402  (sibling-test reuse)
    KINDS,
    REFUSAL,
)

from pivtools_gui.calibration import record as REC


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_record_without_a_contract_stamp_is_outdated(kind, tmp_path):
    save, load = KINDS[kind]
    path = rewrite_mat(save(tmp_path, "dotboard"), drop="contract_version")
    with pytest.raises(REC.OutdatedRecordError, match=REFUSAL) as exc:
        load(path)
    assert path.name in str(exc.value)


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_record_from_an_older_contract_is_outdated(kind, tmp_path, monkeypatch):
    save, load = KINDS[kind]
    path = save(tmp_path, "dotboard")
    monkeypatch.setattr(REC, "CONTRACT_VERSION", REC.CONTRACT_VERSION + 1)
    with pytest.raises(REC.OutdatedRecordError, match=REFUSAL):
        load(path)


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_record_from_a_newer_contract_names_both_versions(
    kind, tmp_path, monkeypatch
):
    save, load = KINDS[kind]
    written = REC.CONTRACT_VERSION
    path = save(tmp_path, "dotboard")
    monkeypatch.setattr(REC, "CONTRACT_VERSION", written - 1)
    with pytest.raises(ValueError, match="newer PIVTOOLs") as exc:
        load(path)
    assert not isinstance(exc.value, REC.OutdatedRecordError)
    assert f"contract_version {written}" in str(exc.value)
