"""Trigger alignment of ``.pivraw`` runs.

Ground truth is the recorder's own record of each contract fixture
(``pivraw_contract/expected.json``): the pairs and the 1-based file frames per
camera, or the reason the run must be refused. A run with any drop is refused
(``dropped``). The same
outcomes pin the acquisition app's ``export.align_run``, so the two
aligners agree case by case. Edited copies of the fixtures cover the cases the
recorder cannot be made to write (a software tick, a flipped camera clock).
"""

import json
import shutil

import numpy as np
import pytest
import yaml
from fixtures.diagnosis import make_ctx
from fixtures.pivraw import (
    CONTRACT_DIR,
    IDX_DTYPE,
    contract_cases,
    copy_case,
    edit_index,
    edit_run_yaml,
    edit_sidecar,
    expected_frames,
    write_piv_config,
)

from pivtools_core.config import Config
from pivtools_core.image_handling.load_images import _read_batch, read_pair
from pivtools_core.image_handling.path_utils import validate_images_generic
from pivtools_core.image_handling.readers.pivraw_reader import (
    PivrawAlignmentError,
    PivrawError,
    align_pivraw_run,
    clear_alignment_cache,
    read_pivraw_header,
    read_pivraw_single,
)
from pivtools_core.validation import validate_config

CASES = contract_cases()
# The fixtures were decided with the presets a user picks for each mode:
# double-frame skip_frames (frame_stride 1, pair_stride 2), time-resolved
# time_resolved (1, 1).
STRIDES = {"double_frame": (1, 2), "time_resolved": (1, 1)}


@pytest.fixture(autouse=True)
def _fresh_cache():
    clear_alignment_cache()
    yield
    clear_alignment_cache()


@pytest.mark.parametrize("case", sorted(CASES))
def test_alignment_matches_the_decided_outcome(case):
    truth = CASES[case]
    frame_stride, pair_stride = STRIDES[truth["mode"]]
    if truth["outcome"].startswith("must_raise:"):
        reason = truth["outcome"].split(":", 1)[1]
        with pytest.raises(PivrawAlignmentError) as info:
            align_pivraw_run(CONTRACT_DIR / case, frame_stride, pair_stride)
        assert info.value.reason == reason, str(info.value)
        return
    assert truth["outcome"] == "pairs"
    alignment = align_pivraw_run(CONTRACT_DIR / case, frame_stride, pair_stride)
    got = [
        (list(p.run_triggers), {str(s): list(f) for s, f in p.file_frames.items()})
        for p in alignment.pairs
    ]
    want = [(p["run_triggers"], p["file_frames"]) for p in truth["pairs"]]
    assert got == want


# ---------------------------------------------------------------------------
# Refusals name the camera, the trigger and the reason
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case, words",
    [
        ("df_lost_first_frame", ["Camera1", "A->B", "camera clock", "first frame"]),
        (
            "df_2cam_lost_first_pair_cam1",
            [
                "Camera2 reaches the PC typically -40.0 ms (-1.00 periods)",
                "from Camera1 over 1 pair(s)",
                "first frame(s) lost",
            ],
        ),
        (
            "df_2cam_missed_trigger_cam2",
            [
                "Camera2 run triggers 0 and 1",
                "80.0 ms apart on the camera's clock, expected 40.0 ms",
                "ignored a trigger",
            ],
        ),
        ("df_2cam_cam2_empty", ["Camera2 holds no frames"]),
    ],
)
def test_refusal_message_names_camera_and_reason(case, words):
    with pytest.raises(PivrawAlignmentError) as info:
        align_pivraw_run(CONTRACT_DIR / case, 1, 2)
    for word in words:
        assert word in str(info.value), str(info.value)
    assert str(CONTRACT_DIR / case) in str(info.value)


# ---------------------------------------------------------------------------
# A run with any drop is refused (pairs are never dropped;
# a run that lost one is recorded again)
# ---------------------------------------------------------------------------


def _refused_as_dropped(run, frame_stride=1, pair_stride=2, cameras=None):
    with pytest.raises(PivrawAlignmentError) as info:
        align_pivraw_run(run, frame_stride, pair_stride, cameras=cameras)
    assert info.value.reason == "dropped", str(info.value)
    message = str(info.value)
    assert message.startswith(str(run)) and message.endswith("Re-record the run.")
    return message


def test_a_camera_with_missing_indices_is_refused_as_dropped(tmp_path):
    message = _refused_as_dropped(_cam2_dropped_pair_2(tmp_path))
    assert "Camera2 lost 1 pair (run trigger 1). PIVTOOLs processes" in message
    assert "Camera1" not in message, message


def test_fewer_triggers_than_requested_is_refused_as_dropped(tmp_path):
    """run.yaml asks for 3 triggers and both cameras hold 2: one was lost
    before the first or after the last delivered frame, on every camera."""
    run = copy_case(tmp_path, "df_2cam_clean")
    edit_run_yaml(run, record_n=3)
    message = _refused_as_dropped(run)
    assert (
        "Camera1 lost 1 pair (run trigger 2); Camera2 lost 1 pair (run trigger 2)."
        in message
    ), message


def test_a_camera_whose_frames_stop_early_is_refused_as_dropped(tmp_path):
    """Camera 2 holds triggers 0 and 1 of 3, with nothing in missing_indices:
    its last trigger never arrived. Stand-in: df_2cam_missed_trigger_cam2 with
    camera 2's host times moved onto camera 1's triggers 0 and 1, so only the
    lost last trigger is wrong with it: its own clock ticks as camera 1's does
    (from its own origin)."""
    run = copy_case(tmp_path, "df_2cam_missed_trigger_cam2", "cam2_stops_early")
    cam1 = read_pivraw_header(run / "Camera1.pivraw").index
    origin = int(read_pivraw_header(run / "Camera2.pivraw").index["camera_ns"][0])
    ticks = cam1["camera_ns"][:4].astype(np.int64) - int(cam1["camera_ns"][0])
    edit_index(run, 2, host_ns=cam1["host_ns"][:4], camera_ns=origin + ticks)
    assert read_pivraw_header(run / "Camera2.pivraw").missing_indices == ()
    message = _refused_as_dropped(run)
    assert (
        "Camera2 lost 1 pair (run trigger 2)." in message and "Camera1" not in message
    )


def test_a_time_resolved_lost_frame_is_refused_as_dropped(tmp_path):
    run = copy_case(tmp_path, "tr_lost_frame")
    message = _refused_as_dropped(run, 1, 1)
    assert "Camera1 lost 1 frame (run trigger 1)." in message


@pytest.mark.parametrize(
    "case, reason",
    [
        ("df_lost_first_frame", "ab_phase"),  # also missing_indices [4, 5]
        ("df_2cam_lost_first_pair_cam1", "camera_offset"),  # Camera1 short
        ("df_2cam_missed_trigger_cam2", "trigger_gap"),  # Camera2 short
    ],
)
def test_a_specific_reason_wins_over_dropped(case, reason):
    """Each of these runs also lost a frame, and the specific reason says what
    happened, so it is the one given (the acquisition export agrees)."""
    with pytest.raises(PivrawAlignmentError) as info:
        align_pivraw_run(CONTRACT_DIR / case, 1, 2)
    assert info.value.reason == reason, str(info.value)


def test_no_complete_pair_after_drops_is_refused_as_dropped(tmp_path):
    """Camera 1 holds triggers 0 and 1, camera 2 triggers 2 and 3: no pair is
    complete on both, and the drops are why, so the reason is ``dropped``
    (the acquisition export agrees). Stand-in: df_2cam_clean with camera 2's
    ids moved on by two triggers and run.yaml asking for 4."""
    run = copy_case(tmp_path, "df_2cam_clean", "disjoint")
    edit_index(run, 2, frame_id=[5004, 5005, 5006, 5007])
    edit_sidecar(run, 2, missing_indices=[0, 1, 2, 3], dropped_pairs=2)
    edit_run_yaml(run, record_n=4)
    message = _refused_as_dropped(run)
    assert (
        "Camera1 lost 2 pairs (run triggers 2-3); Camera2 lost 2 pairs "
        "(run triggers 0-1)." in message
    ), message


def test_a_stale_run_yaml_wins_over_dropped(tmp_path):
    run = _cam2_dropped_pair_2(tmp_path)
    edit_run_yaml(run, record_n=1)
    with pytest.raises(PivrawAlignmentError) as info:
        align_pivraw_run(run, 1, 2)
    assert info.value.reason == "run_file_count", str(info.value)


def test_a_drop_on_a_deselected_camera_does_not_refuse_the_run(tmp_path):
    """Camera 2 lost trigger 1. Over camera 1 alone the run aligns all three
    triggers; over camera 2, or both, it is refused."""
    run = _cam2_dropped_pair_2(tmp_path)
    one = align_pivraw_run(run, 1, 2, cameras=(1,))
    assert [p.run_triggers for p in one.pairs] == [(0, 0), (1, 1), (2, 2)]
    assert one.pairs[1].file_frames == {1: (3, 4)}
    _refused_as_dropped(run, cameras=(2,))
    _refused_as_dropped(run, cameras=(1, 2))


def test_cross_camera_check_uses_host_time_not_the_camera_clocks():
    """The fixtures' camera clocks are hours apart (CAMERA_CLOCK_OFFSET_NS);
    a clean run must still align, so the cross-camera check is on host time."""
    clocks = [
        read_pivraw_header(CONTRACT_DIR / "df_2cam_clean" / f"Camera{c}.pivraw").index
        for c in (1, 2)
    ]
    hours_apart = abs(int(clocks[1]["camera_ns"][0]) - int(clocks[0]["camera_ns"][0]))
    assert hours_apart > 3600e9
    assert len(align_pivraw_run(CONTRACT_DIR / "df_2cam_clean", 1, 2).pairs) == 2


def _late_tick(tmp_path, trigger):
    """tr_bayer_clean with its third frame 30 ms late (70 ms after the second
    at a 40 ms period): a software tick that fired late, or a DAQ run whose
    camera ignored a trigger."""
    run = copy_case(tmp_path, "tr_bayer_clean", f"late_tick_{trigger}")
    host = read_pivraw_header(run / "Camera1.pivraw").index["host_ns"].copy()
    host[2] = host[1] + 70_000_000
    edit_index(run, 1, host_ns=host)
    edit_run_yaml(run, trigger=trigger)
    return run


def test_late_software_tick_points_to_the_daq(tmp_path):
    run = _late_tick(tmp_path, "software")
    with pytest.raises(PivrawAlignmentError) as info:
        align_pivraw_run(run, 1, 1)
    assert info.value.reason == "tr_interval"
    message = str(info.value)
    for word in [
        "Camera1 run triggers (1, 2)",
        "70.0 ms apart, expected 40.0 ms",
        "software-triggered",
        "DAQ trigger",
    ]:
        assert word in message, message


def test_late_frame_on_a_daq_run_says_a_trigger_was_ignored(tmp_path):
    run = _late_tick(tmp_path, "daq")
    with pytest.raises(PivrawAlignmentError, match="ignored a trigger") as info:
        align_pivraw_run(run, 1, 1)
    assert "software" not in str(info.value)


def test_phase_is_judged_on_the_camera_clock(tmp_path):
    """Host time says flipped, the camera clock says A then B: the camera clock
    decides. Stand-in: df_2cam_clean camera 1 with host A->B made 39 ms."""
    run = copy_case(tmp_path, "df_2cam_clean")
    host = read_pivraw_header(run / "Camera1.pivraw").index["host_ns"].copy()
    host[1] = host[0] + 39_000_000
    host[3] = host[2] + 39_000_000
    edit_index(run, 1, host_ns=host)
    alignment = align_pivraw_run(run, 1, 2)
    assert len(alignment.pairs) == 2 and alignment.notes == ()


# ---------------------------------------------------------------------------
# A/B order from the absolute camera-clock gaps: the camera stamps each frame
# when its read-out ends, so A->B is one read-out, 1 / (2 max_rate_hz), and
# B->next A is the trigger period minus that.
# ---------------------------------------------------------------------------

# The CX-25's read-back maximum (pairs/s) in every rig header.
CX25_MAX_RATE_HZ = 9.6
# The rig run's measured A->B was this much shorter than the header predicts,
# and B->next A this much longer (pivraw_rig_cx25/README.md).
RIG_OFFSET_MS = 0.082
RIG_INDEX = CONTRACT_DIR.parent / "pivraw_rig_cx25" / "Camera1.pivraw.idx"


def _expected_gaps_ms(rate_hz, max_rate_hz=CX25_MAX_RATE_HZ):
    """(A->B, B->next A) in ms that the header predicts for the recorded order."""
    a_to_b = 1e3 / (2 * max_rate_hz)
    return a_to_b, 1e3 / rate_hz - a_to_b


def _gapped_run(
    tmp_path, rate_hz, a_to_b_ms, b_to_next_a_ms, max_rate_hz=CX25_MAX_RATE_HZ
):
    """df_2cam_clean with both cameras' header rates set and their camera-clock
    gaps A->B, B->next A, A->B (each camera keeps its own clock origin)."""
    run = copy_case(tmp_path, "df_2cam_clean", "gapped")
    ab, ba = a_to_b_ms * 1e6, b_to_next_a_ms * 1e6
    for cam in (1, 2):
        edit_sidecar(run, cam, rate_hz=rate_hz, max_rate_hz=max_rate_hz)
        origin = int(
            read_pivraw_header(run / f"Camera{cam}.pivraw").index["camera_ns"][0]
        )
        times = [0.0, ab, ab + ba, 2 * ab + ba]
        edit_index(run, cam, camera_ns=[origin + round(t) for t in times])
    return run


@pytest.mark.parametrize("rate_hz", [5.0, 9.0])
def test_recorded_order_is_proven_from_the_absolute_gaps(tmp_path, rate_hz):
    """Gaps as the rig measured them (0.082 ms off the header's prediction):
    the recorded order, no note."""
    e_ab, e_ba = _expected_gaps_ms(rate_hz)
    run = _gapped_run(tmp_path, rate_hz, e_ab - RIG_OFFSET_MS, e_ba + RIG_OFFSET_MS)
    alignment = align_pivraw_run(run, 1, 2)
    assert len(alignment.pairs) == 2 and alignment.notes == ()


@pytest.mark.parametrize("rate_hz", [5.0, 9.0])
def test_flipped_order_is_refused(tmp_path, rate_hz):
    """Each file pair is B of one trigger and A of the next: A->B measures the
    long gap and B->next A the read-out. Refused, the first frame was lost."""
    e_ab, e_ba = _expected_gaps_ms(rate_hz)
    run = _gapped_run(tmp_path, rate_hz, e_ba + RIG_OFFSET_MS, e_ab - RIG_OFFSET_MS)
    with pytest.raises(PivrawAlignmentError) as info:
        align_pivraw_run(run, 1, 2)
    assert info.value.reason == "ab_phase"
    message = str(info.value)
    for word in [
        str(run),
        "Camera1",
        "A->B",
        "camera clock",
        "swapped",
        "first frame",
        "Re-record",
    ]:
        assert word in message, message


def test_order_at_the_camera_maximum_is_not_provable(tmp_path):
    """At 9.6 pairs/s on a 9.6 pairs/s camera both gaps are one read-out, so
    the order cannot be told: a note per camera, the pairs read as recorded."""
    e_ab, e_ba = _expected_gaps_ms(9.6)
    run = _gapped_run(tmp_path, 9.6, e_ab - RIG_OFFSET_MS, e_ba + RIG_OFFSET_MS)
    alignment = align_pivraw_run(run, 1, 2)
    assert len(alignment.pairs) == 2
    assert [n.split(":")[0] for n in alignment.notes] == ["Camera1", "Camera2"]
    for note in alignment.notes:
        assert "A/B phase not provable at 9.6 pairs/s" in note, note
        assert "A->B (52.08 ms) and B->next A (52.08 ms) differ by 0.00 ms" in note, (
            note
        )
        assert note.endswith("pairs are read as recorded."), note


def test_gaps_that_match_neither_order_are_a_note_naming_the_fault(tmp_path):
    """A->B 40 ms and B->next A 71.11 ms at 9 pairs/s fit neither order (52.08
    and 59.03 ms, or swapped): the camera's timing is not what its header
    says, a different fault from a lost frame, and the note says so."""
    run = _gapped_run(tmp_path, 9.0, 40.0, 1e3 / 9.0 - 40.0)
    alignment = align_pivraw_run(run, 1, 2)
    assert len(alignment.pairs) == 2
    note = alignment.notes[0]
    for word in [
        "Camera1: A/B phase not provable",
        "40.00 ms",
        "71.11 ms",
        "match neither",
        "52.08 ms",
        "59.03 ms",
        "pairs are read as recorded.",
    ]:
        assert word in note, note


@pytest.mark.parametrize(
    ("a_to_b_ms", "b_to_next_a_ms"),
    [
        (62.0, 49.11),  # A->B the longer gap by 12.89 ms
        (57.0, 55.0),  # by exactly AB_GAP_MIN_SEPARATION_NS, 2 ms
    ],
)
def test_gaps_that_match_neither_order_the_wrong_way_round_are_refused(
    tmp_path, a_to_b_ms, b_to_next_a_ms
):
    """At 9 pairs/s a correct run has A->B 52.08 ms shorter than B->next A
    59.03 ms. Gaps that fit neither that pair nor its swap, with A->B the
    longer by 2 ms or more, are the opposite order to a correct run: refused
    as the swapped order is."""
    run = _gapped_run(tmp_path, 9.0, a_to_b_ms, b_to_next_a_ms)
    with pytest.raises(PivrawAlignmentError) as info:
        align_pivraw_run(run, 1, 2)
    assert info.value.reason == "ab_phase"
    message = str(info.value)
    for word in [
        str(run),
        "Camera1",
        f"A->B {a_to_b_ms:.2f} ms",
        f"B->next A {b_to_next_a_ms:.2f} ms",
        "match neither",
        "A->B 52.08 ms",
        "B->next A 59.03 ms",
        "opposite order to a correctly recorded run",
        "Re-record the run.",
    ]:
        assert word in message, message


@pytest.mark.parametrize(
    ("a_to_b_ms", "b_to_next_a_ms"),
    [
        (50.0, 1e3 / 9.0 - 50.0),  # A->B the shorter, as in a correct run
        (56.0, 1e3 / 9.0 - 56.0),  # A->B the longer, by 0.89 ms (< 2 ms)
    ],
)
def test_gaps_that_match_neither_order_and_are_not_plainly_reversed_are_a_note(
    tmp_path, a_to_b_ms, b_to_next_a_ms
):
    """Gaps that fit neither order at 9 pairs/s but run the same way as a
    correct run, or differ by under 2 ms, cannot show the order: a note, the
    pairs read as recorded."""
    run = _gapped_run(tmp_path, 9.0, a_to_b_ms, b_to_next_a_ms)
    alignment = align_pivraw_run(run, 1, 2)
    assert len(alignment.pairs) == 2
    assert [n.split(":")[0] for n in alignment.notes] == ["Camera1", "Camera2"]
    for note in alignment.notes:
        assert "match neither" in note, note
        assert note.endswith("pairs are read as recorded."), note


@pytest.mark.parametrize("max_rate_hz", [0.0, -9.6])
def test_a_header_without_a_positive_max_rate_cannot_time_the_order(
    tmp_path, max_rate_hz
):
    run = _gapped_run(tmp_path, 9.0, 52.0, 59.1, max_rate_hz=max_rate_hz)
    with pytest.raises(PivrawError, match="max_rate_hz") as info:
        align_pivraw_run(run, 1, 2)
    assert "Camera1.pivraw.json" in str(info.value)


def _rig_run(tmp_path, records, name):
    """A one-camera run holding ``records`` of the rig's index: df_2cam_clean's
    camera 1 with the rig header's rates and frame count, and a sparse data
    file of the size the reader requires (the frames are never read)."""
    run = copy_case(tmp_path, "df_2cam_clean", name)
    for suffix in ("", ".json", ".idx"):
        (run / f"Camera2.pivraw{suffix}").unlink()
    data = edit_sidecar(
        run,
        1,
        n_frames=len(records),
        first_frame_id=int(records["frame_id"][0]),
        rate_hz=9.0,
        max_rate_hz=CX25_MAX_RATE_HZ,
    )
    records.tofile(run / "Camera1.pivraw.idx")
    stride = json.loads((run / "Camera1.pivraw.json").read_text(encoding="utf-8"))[
        "frame_stride"
    ]
    with open(data, "r+b") as fh:
        fh.truncate(len(records) * stride)
    edit_run_yaml(run, record_n=len(records) // 2)
    return run


def test_the_rig_runs_recorded_order_is_proven(tmp_path):
    """The real CX-25 index of 2000 pairs at 9 pairs/s: A->B 52.00 ms and
    B->next A 59.11 ms against 52.08 and 59.03 ms from its header."""
    records = np.fromfile(RIG_INDEX, dtype=IDX_DTYPE)
    alignment = align_pivraw_run(_rig_run(tmp_path, records, "rig"), 1, 2)
    assert len(alignment.pairs) == 2000 and alignment.notes == ()


def test_the_rig_run_with_its_first_frame_lost_is_refused(tmp_path):
    """The same index without its first frame A (and its last B, so the file
    ends on a whole pair): every file pair is B of one trigger and A of the
    next, and the run is refused."""
    records = np.fromfile(RIG_INDEX, dtype=IDX_DTYPE)[1:-1]
    with pytest.raises(PivrawAlignmentError) as info:
        align_pivraw_run(_rig_run(tmp_path, records, "rig_lost_first"), 1, 2)
    assert info.value.reason == "ab_phase", str(info.value)
    assert "59.11 ms" in str(info.value) and "52.00 ms" in str(info.value)


# ---------------------------------------------------------------------------
# Two cameras on one trigger: the cameras' own clocks say whether a camera
# missed a trigger, and the typical host arrival difference says whether one
# counts from another trigger. A single late host stamp is neither.
# Stand-in: the rig's real 2000-pair index on both cameras (the second with its
# own clock origin), edited to each fault.
# ---------------------------------------------------------------------------

RIG_PERIOD_NS = round(1e9 / 9.0)
# 34 single pairs spread evenly through the run, never two in a row: as many
# as the Lab 8-1 run of 15 Dec 2026 stamped more than a quarter period apart
# (each 28 to 40 ms).
LATE_PAIRS = tuple(range(46, 2000, 58))[:34]


def _two_camera_rig_run(tmp_path, name, camera2=None, trigger="daq", rate_hz=9.0):
    """A two-camera run of the rig's 2000 pairs. ``camera2(records)`` edits
    camera 2's index records in place (its clock origin is an hour from
    camera 1's, its host stamps 0.16 ms behind). ``rate_hz`` below the rig's
    9 pairs/s moves each pair later by the longer period, keeping the camera's
    A->B read-out gap."""
    records = np.fromfile(RIG_INDEX, dtype=IDX_DTYPE)
    stretch = np.repeat(np.arange(len(records) // 2), 2) * (
        round(1e9 / rate_hz) - RIG_PERIOD_NS
    )
    records["host_ns"] += stretch
    records["camera_ns"] += stretch
    run = copy_case(tmp_path, "df_2cam_clean", name)
    for cam in (1, 2):
        rec = records.copy()
        if cam == 2:
            rec["camera_ns"] += 3_600_000_000_000
            rec["host_ns"] -= 160_000
            if camera2 is not None:
                camera2(rec)
        data = edit_sidecar(
            run,
            cam,
            n_frames=len(rec),
            first_frame_id=int(rec["frame_id"][0]),
            rate_hz=rate_hz,
            max_rate_hz=CX25_MAX_RATE_HZ,
        )
        rec.tofile(run / f"Camera{cam}.pivraw.idx")
        stride = json.loads(
            (run / f"Camera{cam}.pivraw.json").read_text(encoding="utf-8")
        )["frame_stride"]
        with open(data, "r+b") as fh:
            fh.truncate(len(rec) * stride)
    edit_run_yaml(run, record_n=len(records) // 2, trigger=trigger)
    return run


def _late_host_stamps(rec):
    """Camera 2's pairs LATE_PAIRS reach the PC 40 ms late, the next on time."""
    for pair in LATE_PAIRS:
        rec["host_ns"][2 * pair : 2 * pair + 2] += 40_000_000
    rec["host_ns"][:] = np.maximum.accumulate(rec["host_ns"])


def test_late_host_stamps_on_steady_camera_clocks_align(tmp_path):
    """34 single pairs stamped 40 ms late (a quarter period is 27.8 ms) while
    both camera clocks tick steadily: every pair is the same trigger."""
    run = _two_camera_rig_run(tmp_path, "late_stamps", _late_host_stamps)
    alignment = align_pivraw_run(run, 1, 2)
    assert len(alignment.pairs) == 2000
    (note,) = alignment.notes
    for word in ["34 of 2000", "Camera2", "Camera1", "+39.8 ms", "late"]:
        assert word in note, note


def test_a_camera_counting_from_the_next_trigger_is_refused(tmp_path):
    """Camera 2 lost its first pair before the run: each of its pairs is the
    next trigger, one period later on the host clock."""

    def one_trigger_behind(rec):
        rec["host_ns"] += RIG_PERIOD_NS
        _late_host_stamps(rec)

    run = _two_camera_rig_run(tmp_path, "next_trigger", one_trigger_behind)
    with pytest.raises(PivrawAlignmentError) as info:
        align_pivraw_run(run, 1, 2)
    assert info.value.reason == "camera_offset"
    message = str(info.value)
    for word in ["Camera2", "typically +111.0 ms (+1.00 periods)", "Camera1"]:
        assert word in message, message


def _ignored_trigger_at(pair):
    """An index edit: the camera ignores the trigger before pair ``pair``, so that
    pair and every later one is one period later on both clocks while the
    frame ids stay contiguous."""

    def edit(rec):
        rec["camera_ns"][2 * pair :] += RIG_PERIOD_NS
        rec["host_ns"][2 * pair :] += RIG_PERIOD_NS

    return edit


def test_a_trigger_ignored_late_in_the_run_is_refused_where_it_happens(tmp_path):
    """Camera 2 ignores a trigger three quarters through (its ids stay
    contiguous): the typical host difference is still zero, its own clock
    shows the doubled gap."""
    run = _two_camera_rig_run(tmp_path, "ignored_late", _ignored_trigger_at(1500))
    with pytest.raises(PivrawAlignmentError) as info:
        align_pivraw_run(run, 1, 2)
    assert info.value.reason == "trigger_gap"
    message = str(info.value)
    for word in [
        "Camera2 run triggers 1499 and 1500",
        "222.2 ms apart on the camera's clock, expected 111.1 ms",
        "ignored a trigger",
    ]:
        assert word in message, message


def test_one_camera_that_ignored_a_trigger_is_refused(tmp_path):
    """The camera clock needs no second camera to show a doubled gap."""
    records = np.fromfile(RIG_INDEX, dtype=IDX_DTYPE)
    _ignored_trigger_at(700)(records)
    with pytest.raises(PivrawAlignmentError) as info:
        align_pivraw_run(_rig_run(tmp_path, records, "one_camera"), 1, 2)
    assert info.value.reason == "trigger_gap"
    assert "Camera1 run triggers 699 and 700" in str(info.value)


def test_the_limits_are_fractions_of_the_trigger_period(tmp_path):
    """At 4.5 pairs/s the period is 222.2 ms and a quarter of it 55.6 ms: the
    stamps 40 ms late that are a note at 9 pairs/s are within the limit, and an
    ignored trigger is a gap of two of the longer periods."""
    late = _two_camera_rig_run(tmp_path, "late_slow", _late_host_stamps, rate_hz=4.5)
    alignment = align_pivraw_run(late, 1, 2)
    assert len(alignment.pairs) == 2000 and alignment.notes == ()

    def ignored(rec):
        rec["camera_ns"][3000:] += round(1e9 / 4.5)
        rec["host_ns"][3000:] += round(1e9 / 4.5)

    run = _two_camera_rig_run(tmp_path, "ignored_slow", ignored, rate_hz=4.5)
    with pytest.raises(PivrawAlignmentError) as info:
        align_pivraw_run(run, 1, 2)
    assert info.value.reason == "trigger_gap"
    assert "444.4 ms apart on the camera's clock, expected 222.2 ms" in str(info.value)


def test_a_time_resolved_run_still_refuses_on_one_stamp(tmp_path):
    """No camera-clock check stands behind a median for a time-resolved run, so
    one frame 15 ms late on camera 2 (a quarter of the 40 ms period is 10 ms)
    refuses it. Stand-in: tr_bayer_clean with its camera copied as camera 2."""
    run = copy_case(tmp_path, "tr_bayer_clean", "tr_two_cameras")
    for suffix in ("", ".json", ".idx"):
        shutil.copy(run / f"Camera1.pivraw{suffix}", run / f"Camera2.pivraw{suffix}")
    edit_sidecar(run, 2, slot=2, camera_serial="SIM2")
    run_yaml = yaml.safe_load((run / "run.yaml").read_text(encoding="utf-8"))
    slots = run_yaml["config"]["cameras"]["slots"]
    slots.append({**slots[0], "slot": 2, "serial": "SIM2"})
    (run / "run.yaml").write_text(
        yaml.safe_dump(run_yaml, sort_keys=False), encoding="utf-8"
    )
    assert len(align_pivraw_run(run, 1, 1).pairs) == 2
    host = read_pivraw_header(run / "Camera2.pivraw").index["host_ns"].copy()
    host[1] += 15_000_000
    edit_index(run, 2, host_ns=host)
    clear_alignment_cache()
    with pytest.raises(PivrawAlignmentError) as info:
        align_pivraw_run(run, 1, 1)
    assert info.value.reason == "camera_offset"
    assert "Camera2 run trigger 1 arrives +15.0 ms (+0.38 periods)" in str(info.value)


def _uneven_tick(rec):
    """Software ticks are uneven: pair 300 and all after it 40 ms late."""
    rec["camera_ns"][600:] += 40_000_000
    rec["host_ns"][600:] += 40_000_000


def test_software_ticks_seen_by_both_cameras_align(tmp_path):
    """A software-triggered run is spaced by the PC, unevenly, so a camera's
    gaps are compared with the lowest camera's, not with the trigger period."""
    records = np.fromfile(RIG_INDEX, dtype=IDX_DTYPE)
    _uneven_tick(records)
    run = _two_camera_rig_run(tmp_path, "soft", _uneven_tick, trigger="software")
    records.tofile(run / "Camera1.pivraw.idx")
    assert len(align_pivraw_run(run, 1, 2).pairs) == 2000


def test_a_software_tick_one_camera_missed_is_refused(tmp_path):
    run = _two_camera_rig_run(
        tmp_path, "soft_missed", _ignored_trigger_at(1500), trigger="software"
    )
    with pytest.raises(PivrawAlignmentError) as info:
        align_pivraw_run(run, 1, 2)
    assert info.value.reason == "trigger_gap"
    message = str(info.value)
    for word in ["Camera2 run triggers 1499 and 1500", "Camera1"]:
        assert word in message, message


def test_phase_with_one_pair_per_run_is_a_note(tmp_path):
    """Stand-in for a run of one trigger: camera 1 of
    df_2cam_lost_first_pair_cam1 (one A/B pair) with run.yaml asking for 1."""
    run = copy_case(tmp_path, "df_2cam_lost_first_pair_cam1", "one_trigger")
    edit_run_yaml(run, record_n=1)
    alignment = align_pivraw_run(run, 1, 2, cameras=(1,))
    assert len(alignment.pairs) == 1
    assert alignment.notes == (
        "Camera1: A/B phase not provable (fewer than two consecutive pairs); "
        "pairs are read as recorded.",
    )


def test_fewer_triggers_requested_than_recorded_is_refused(tmp_path):
    """run.yaml asks for 1 trigger, the cameras hold 2: the run.yaml is stale
    or belongs to another run, so the run is refused by name."""
    run = copy_case(tmp_path, "df_2cam_clean")
    edit_run_yaml(run, record_n=1)
    with pytest.raises(PivrawAlignmentError) as info:
        align_pivraw_run(run, 1, 2)
    assert info.value.reason == "run_file_count"
    message = str(info.value)
    for word in [str(run), "requested 1 trigger(s)", "account for 2", "run.yaml"]:
        assert word in message, message


@pytest.mark.parametrize("suffix", [".json", ".idx"])
def test_a_missing_camera_file_is_refused_by_name(tmp_path, suffix):
    """A run folder missing Camera2's sidecar or index: a PivrawError naming
    the file, which every route answers as 400, not a bare FileNotFoundError."""
    run = copy_case(tmp_path, "df_2cam_clean")
    missing = run / f"Camera2.pivraw{suffix}"
    missing.unlink()
    with pytest.raises(PivrawError) as info:
        align_pivraw_run(run, 1, 2)
    assert str(missing) in str(info.value)


def test_clearing_the_header_cache_drops_the_alignments_too(tmp_path):
    """clear_header_cache drops every cached view of the run's files, so the
    alignment is computed again (a new object, not the cached one)."""
    from pivtools_core.image_handling.readers.pivraw_reader import clear_header_cache

    run = copy_case(tmp_path, "df_2cam_clean")
    first = align_pivraw_run(run, 1, 2)
    assert align_pivraw_run(run, 1, 2) is first
    clear_header_cache()
    assert align_pivraw_run(run, 1, 2) is not first


def test_missing_run_yaml_is_refused(tmp_path):
    run = copy_case(tmp_path, "df_2cam_clean")
    (run / "run.yaml").unlink()
    with pytest.raises(
        PivrawError, match=r"run\.yaml: cannot read the run description"
    ):
        align_pivraw_run(run, 1, 2)


def test_cameras_on_different_rates_are_refused(tmp_path):
    run = copy_case(tmp_path, "df_2cam_clean")
    edit_sidecar(run, 2, rate_hz=10.0)
    with pytest.raises(PivrawAlignmentError, match="disagree") as info:
        align_pivraw_run(run, 1, 2)
    assert info.value.reason == "cameras_disagree"


def test_alignment_is_recomputed_when_a_file_changes(tmp_path):
    run = copy_case(tmp_path, "df_2cam_clean")
    assert align_pivraw_run(run, 1, 2).triggers_requested == 2
    edit_run_yaml(run, record_n=5)
    _refused_as_dropped(run)


# ---------------------------------------------------------------------------
# Validation reports the alignment per camera and refuses what cannot align
# ---------------------------------------------------------------------------


def _validate(run, camera, pair_strides):
    path = run / f"Camera{camera}.pivraw"
    return validate_images_generic(
        camera_path=run,
        camera=camera,
        image_format="Camera%d.pivraw",
        image_type="pivraw",
        expected_count=4,
        zero_based_indexing=False,
        read_frame_fn=lambda idx: read_pivraw_single(path, idx),
        diagnosis=make_ctx(
            run,
            image_type="pivraw",
            image_format=("Camera%d.pivraw",),
            camera_count=2,
            camera_numbers=(1, 2),
        ),
        pair_strides=pair_strides,
    )


def test_validation_reports_the_alignment(tmp_path):
    run = copy_case(tmp_path, "df_2cam_clean")
    for camera in (1, 2):
        result = _validate(run, camera, (1, 2))
        assert result["valid"] is True, result["error"]
        assert result["pivraw_alignment"] == {
            "pairs": 2,
            "triggers_requested": 2,
            "summary": "2 pair(s) aligned by trigger on every camera.",
            "notes": [],
        }


def test_validation_refuses_a_run_with_a_drop(tmp_path):
    run = _cam2_dropped_pair_2(tmp_path)
    result = _validate(run, 1, (1, 2))
    assert result["valid"] is False
    assert "Camera2 lost 1 pair (run trigger 1)" in result["error"]
    assert result["error"].endswith("Re-record the run.")
    assert result["read_error"] == result["error"]
    assert result["pivraw_alignment"] is None


def test_validation_refuses_a_run_that_cannot_align(tmp_path):
    run = copy_case(tmp_path, "df_2cam_lost_first_pair_cam1")
    result = _validate(run, 1, (1, 2))
    assert result["valid"] is False
    assert "Camera2 reaches the PC typically -40.0 ms" in result["error"]
    assert result["read_error"] == result["error"]
    assert result["pivraw_alignment"] is None


def test_a_preview_that_cannot_render_is_a_note_and_leaves_no_size(tmp_path):
    """Stand-in: a first frame of zero rows, which the preview renderer cannot
    draw. The user reads why there is no preview, and no size is reported
    for a frame that was not shown."""
    run = copy_case(tmp_path, "df_2cam_clean")
    result = validate_images_generic(
        camera_path=run,
        camera=1,
        image_format="Camera%d.pivraw",
        image_type="pivraw",
        expected_count=4,
        zero_based_indexing=False,
        read_frame_fn=lambda idx: np.zeros((0, 5)),
        diagnosis=make_ctx(run, image_type="pivraw", image_format=("Camera%d.pivraw",)),
        pair_strides=(1, 2),
    )
    assert result["valid"] is True, result["error"]
    assert result["image_size"] is None and result["first_image_preview"] is None
    assert any(
        n.startswith("No preview of Camera1.pivraw frame 1:") for n in result["notes"]
    ), result["notes"]


def test_piv_validation_of_a_run_needs_the_strides(tmp_path):
    run = copy_case(tmp_path, "df_2cam_clean")
    with pytest.raises(ValueError, match="pair_strides"):
        _validate(run, 1, None)


def test_validate_config_refuses_a_run_with_a_drop(tmp_path):
    run = _cam2_dropped_pair_2(tmp_path)
    cfg = _config_with_base(tmp_path, run, num_images=6)
    ok, error, _warnings = validate_config(cfg)
    assert not ok
    assert "Camera2 lost 1 pair (run trigger 1)" in error and "Re-record" in error


def test_validate_config_says_when_num_images_caps_the_pairs(tmp_path):
    run = copy_case(tmp_path, "df_2cam_clean")
    cfg = _config_with_base(tmp_path, run, num_images=2)
    ok, error, warnings = validate_config(cfg)
    assert ok, error
    assert any(
        "Processing 1 of 2 aligned pairs: images.num_images (2) caps them." in w
        for w in warnings
    ), warnings


def _unprovable_phase(tmp_path, name, camera):
    """df_2cam_clean with one camera's A->B and B->next A both 20 ms on its own
    clock, so that camera's A/B phase cannot be proven."""
    run = copy_case(tmp_path, "df_2cam_clean", name)
    cam = read_pivraw_header(run / f"Camera{camera}.pivraw").index["camera_ns"].copy()
    cam[1] = cam[0] + 20_000_000
    cam[2] = cam[1] + 20_000_000
    cam[3] = cam[2] + 20_000_000
    edit_index(run, camera, camera_ns=cam)
    return run


def test_validate_config_reports_every_runs_findings(tmp_path):
    """Two runs of 2 aligned pairs each: the first cannot prove Camera2's
    phase, the second Camera1's. Both runs' notes reach the warnings, each
    named by its run, and an aligned run adds no summary warning."""
    first = _unprovable_phase(tmp_path, "first_run", 2)
    second = _unprovable_phase(tmp_path, "second_run", 1)
    cfg = _config_with_base(tmp_path, first, num_images=4)
    cfg.data["paths"]["source_paths"] = [str(first), str(second)]
    cfg.data["paths"]["base_paths"] = [str(tmp_path / "o1"), str(tmp_path / "o2")]
    cfg.data["paths"]["active_paths"] = [0, 1]
    ok, error, warnings = validate_config(cfg)
    assert ok, error
    assert any(
        w.startswith(f"{first}: Camera2: A/B phase not provable") for w in warnings
    ), warnings
    assert any(
        w.startswith(f"{second}: Camera1: A/B phase not provable") for w in warnings
    ), warnings
    assert not any("pair(s) aligned" in w for w in warnings), warnings


def test_validate_config_refuses_a_run_that_cannot_align(tmp_path):
    run = copy_case(tmp_path, "df_2cam_missed_trigger_cam2")
    cfg = _config_with_base(tmp_path, run, num_images=4)
    ok, error, _warnings = validate_config(cfg)
    assert not ok
    assert "Camera2 run triggers 0 and 1" in error and "ignored a trigger" in error


def _config_with_base(tmp_path, run, num_images):
    """A two-camera config over ``run`` with its output folder under ``tmp_path``."""
    return Config(path=str(write_piv_config(tmp_path, run, 2, num_images)))


# ---------------------------------------------------------------------------
# dropped_pairs against missing_indices (writer: len(missing) // 2 for
# double-frame, 0 for time-resolved)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case, camera, dropped",
    [
        ("df_2cam_unequal_drops", 1, 0),  # missing [2, 3] says 1
        ("df_2cam_unequal_drops", 1, 2),
        ("tr_lost_frame", 1, 1),  # time-resolved is always 0
    ],
)
def test_dropped_pairs_must_match_missing_indices(tmp_path, case, camera, dropped):
    run = copy_case(tmp_path, case)
    path = edit_sidecar(run, camera, dropped_pairs=dropped)
    with pytest.raises(PivrawError, match=r"dropped_pairs .* missing_indices"):
        read_pivraw_header(path)


def _cam2_dropped_pair_2(tmp_path):
    """A two-camera run in which camera 2 dropped run trigger 1.

    Stand-in built from ``df_2cam_missed_trigger_cam2``: camera 2's second file
    pair is relabelled run trigger 2 (ids 5004, 5005, with trigger 1 in
    ``missing_indices``). Its host times already sit on camera 1's trigger 2,
    so this is the run the recorder writes when camera 2 drops pair 2. Camera 1
    holds all three triggers.
    """
    run = copy_case(tmp_path, "df_2cam_missed_trigger_cam2", "cam2_dropped_pair_2")
    edit_index(run, 2, frame_id=[5000, 5001, 5004, 5005])
    edit_sidecar(run, 2, missing_indices=[2, 3], dropped_pairs=1)
    return run


def test_config_and_read_pair_follow_the_alignment_per_camera(tmp_path):
    run = copy_case(tmp_path, "df_2cam_clean")
    cfg = Config(path=str(write_piv_config(tmp_path, run, 2, 4)))
    assert cfg.num_frame_pairs == 2
    assert cfg.get_frame_pair_indices(2, camera=1) == (3, 4)
    assert cfg.get_frame_pair_indices(2, camera=2) == (3, 4)

    cam1, cam2 = (
        expected_frames("df_2cam_clean", 1),
        expected_frames("df_2cam_clean", 2),
    )
    np.testing.assert_array_equal(read_pair(2, run, 1, cfg), cam1[2:4])
    np.testing.assert_array_equal(read_pair(2, run, 2, cfg), cam2[2:4])
    batch = _read_batch(1, 2, run, 2, cfg)
    np.testing.assert_array_equal(batch[0], cam2[0:2])
    np.testing.assert_array_equal(batch[1], cam2[2:4])


def test_a_reader_refusal_reaches_shape_detection_unchanged(tmp_path):
    """The reader's PivrawError is what the caller sees, not a ValueError
    wrapping it in 'could not read image file' advice."""
    run = copy_case(tmp_path, "df_2cam_unequal_drops")
    edit_sidecar(run, 1, dropped_pairs=0)
    cfg = Config(path=str(write_piv_config(tmp_path, run, 2, 4)))
    with pytest.raises(PivrawError) as info:
        cfg.image_shape_for(1)
    message = str(info.value)
    assert "dropped_pairs" in message and "missing_indices" in message
    assert "Could not read" not in message


def test_a_batch_resolves_the_alignment_once(tmp_path, monkeypatch):
    """A batch of pairs looks the run's alignment up once, not once per pair
    (each lookup lists the run folder and stats every camera's files). The
    frames read are the same as pair by pair."""
    from pivtools_core.image_handling.readers import pivraw_reader

    run = copy_case(tmp_path, "df_2cam_clean")
    cfg = Config(path=str(write_piv_config(tmp_path, run, 2, 4)))
    cfg.image_shape_for(2)
    calls = []
    align = pivraw_reader.align_pivraw_run

    def counting(*args, **kwargs):
        calls.append(args)
        return align(*args, **kwargs)

    monkeypatch.setattr(pivraw_reader, "align_pivraw_run", counting)
    batch = _read_batch(1, 2, run, 2, cfg)
    assert len(calls) == 1
    np.testing.assert_array_equal(batch[1], expected_frames("df_2cam_clean", 2)[2:4])


def test_pivraw_pair_indices_need_the_camera(tmp_path):
    run = copy_case(tmp_path, "df_2cam_clean")
    cfg = Config(path=str(write_piv_config(tmp_path, run, 2, 4)))
    with pytest.raises(ValueError, match="per camera"):
        cfg.get_frame_pair_indices(1)


def test_num_images_caps_the_aligned_pairs(tmp_path):
    """num_images keeps its subset meaning: the first aligned pairs, at most as
    many as that many frames of a clean run would give."""
    run = copy_case(tmp_path, "df_2cam_clean")
    cfg = Config(path=str(write_piv_config(tmp_path, run, 2, 2)))
    assert cfg.num_frame_pairs == 1
    assert cfg.get_frame_pair_indices(1, camera=2) == (1, 2)


@pytest.mark.parametrize(
    "images, message",
    [
        ({"start_index": 0}, "start_index"),
        ({"num_loops": 2}, "num_loops"),
        ({"pairing_preset": "time_resolved", "pair_stride": 1}, "skip_frames"),
        ({"pairing_preset": "ab_format", "frame_stride": 0}, "skip_frames"),
    ],
)
def test_unsupported_pairing_is_refused_by_name(tmp_path, images, message):
    run = copy_case(tmp_path, "df_2cam_clean")
    cfg = Config(path=str(write_piv_config(tmp_path, run, 2, 4)))
    cfg.data["images"].update(images)
    with pytest.raises(PivrawError, match=message):
        cfg.num_frame_pairs
    with pytest.raises(PivrawError, match=message):
        read_pair(1, run, 1, cfg)


def test_two_runs_with_different_pair_counts_are_refused(tmp_path):
    """One config, two runs of camera 1: 2 aligned pairs and 3. A single pair
    count would read past the end of one run, so the config is refused naming
    both. Camera 1 of df_2cam_missed_trigger_cam2 holds all 3 triggers."""
    two = copy_case(tmp_path, "df_2cam_clean")
    three = copy_case(tmp_path, "df_2cam_missed_trigger_cam2")
    cfg = Config(path=str(write_piv_config(tmp_path, two, 2, 6)))
    cfg.data["paths"]["source_paths"] = [str(two), str(three)]
    cfg.data["paths"]["active_paths"] = [0, 1]
    cfg.data["paths"]["camera_numbers"] = [1]
    with pytest.raises(PivrawError, match="same number of aligned pairs") as info:
        cfg.num_frame_pairs
    assert str(two) in str(info.value) and str(three) in str(info.value)


def test_an_inactive_run_does_not_block_the_active_one(tmp_path):
    """source_paths [clean, refused], active_paths [0]: only the active run is
    aligned, so the refused one does not stop it."""
    clean = copy_case(tmp_path, "df_2cam_clean")
    refused = copy_case(tmp_path, "df_2cam_missed_trigger_cam2")
    cfg = _config_with_base(tmp_path, clean, num_images=4)
    cfg.data["paths"]["source_paths"] = [str(clean), str(refused)]
    cfg.data["paths"]["base_paths"] = [str(tmp_path / "o1"), str(tmp_path / "o2")]
    cfg.data["paths"]["active_paths"] = [0]
    assert cfg.num_frame_pairs == 2
    ok, error, _warnings = validate_config(cfg)
    assert ok, error


def test_the_alignment_covers_the_selected_cameras_only():
    """Camera 2 of df_2cam_cam2_empty holds no frames. Aligned over every
    camera the run is refused; over camera 1 alone it aligns."""
    run = CONTRACT_DIR / "df_2cam_cam2_empty"
    with pytest.raises(PivrawAlignmentError, match="Camera2 holds no frames"):
        align_pivraw_run(run, 1, 2)
    alignment = align_pivraw_run(run, 1, 2, cameras=(1,))
    assert alignment.cameras == (1,)
    assert len(alignment.pairs) >= 1


def test_deselecting_a_dead_camera_unblocks_the_config(tmp_path):
    run = copy_case(tmp_path, "df_2cam_cam2_empty")
    cfg = _config_with_base(tmp_path, run, num_images=4)
    cfg.data["paths"]["camera_numbers"] = [1]
    assert cfg.num_frame_pairs >= 1
    ok, error, warnings = validate_config(cfg)
    assert ok, error
    assert any(
        "Camera2 is in the run but not selected" in w and "holds no frames" in w
        for w in warnings
    ), warnings


def test_a_selected_camera_missing_from_the_run_is_refused(tmp_path):
    run = copy_case(tmp_path, "df_2cam_clean")
    with pytest.raises(PivrawError, match="camera 3") as info:
        align_pivraw_run(run, 1, 2, cameras=(1, 3))
    assert "[1, 2]" in str(info.value)


def test_recorded_dropped_pairs_are_accepted():
    for case, truth in CASES.items():
        for camera, cam in truth["cameras"].items():
            header = read_pivraw_header(CONTRACT_DIR / case / f"Camera{camera}.pivraw")
            assert header.dropped_pairs == cam["dropped_pairs"]
