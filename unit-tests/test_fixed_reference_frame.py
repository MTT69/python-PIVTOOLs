"""A fixed reference frame: one file read as frame A or frame B of every pair.

Background-oriented schlieren (BOS) correlates each numbered image against one
reference image of the undisturbed background. For standard image types, an
A/B ``images.image_format`` whose A or B pattern holds no ``%`` field names that
one file, and it is read as that frame of every pair. The number of pairs, and
the file count the run checks, come from the numbered pattern.

Refused before a run, by name: both patterns fixed (every pair would be the same
image), a single pattern with no field (no pair to form), a pattern with two or
more fields, and a fixed file that does not exist.

The GUI's Setup check (``/backend/validate_files``) and its pair listing
(``/backend/preview_frame_pairs``) answer as the run does.
"""

from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest
import tifffile
from fixtures.diagnosis import piv_route_response, write_config
from flask import Flask

from pivtools_core.config import Config
from pivtools_core.image_handling.load_images import read_pair
from pivtools_core.image_handling.path_utils import camera_path_for
from pivtools_core.validation import validate_config

N_PAIRS = 4
FRAME_SHAPE = (16, 24)
FIXED_NAME = "background.tif"


def _image(seed: int) -> np.ndarray:
    """A distinct, non-constant 16-bit frame for ``seed``."""
    return np.random.default_rng(seed).integers(0, 4096, FRAME_SHAPE, dtype=np.uint16)


def _write(folder: Path, names: List[str]) -> Dict[str, np.ndarray]:
    """Write one distinct frame per name in ``folder``; the pixels by name."""
    folder.mkdir(parents=True, exist_ok=True)
    written = {}
    for seed, name in enumerate(names, start=1):
        written[name] = _image(seed)
        tifffile.imwrite(folder / name, written[name])
    return written


def _config(tmp_path: Path, image_format: List[str], **images) -> Config:
    """A one-camera standard config over ``tmp_path/src`` with ``image_format``."""
    return write_config(
        tmp_path,
        images={
            "image_format": image_format,
            "num_images": N_PAIRS,
            "frame_stride": 0,
            "pair_stride": 1,
            "start_index": 1,
            **images,
        },
    )


def _numbered(template: str, count: int = N_PAIRS) -> List[str]:
    return [template % i for i in range(1, count + 1)]


def test_a_fixed_frame_b_is_frame_b_of_every_pair(tmp_path):
    """``[B%05d_A.tif, background.tif]``: pair n reads B0000n_A.tif and the background."""
    frames = _write(tmp_path / "src", [*_numbered("B%05d_A.tif"), FIXED_NAME])
    cfg = _config(tmp_path, ["B%05d_A.tif", FIXED_NAME])

    valid, error, _ = validate_config(cfg)
    assert valid, error

    camera_path = camera_path_for(cfg, cfg.source_paths[0], 1)
    for pair in range(1, N_PAIRS + 1):
        read = read_pair(pair, camera_path, 1, cfg)
        np.testing.assert_array_equal(read[0], frames[f"B{pair:05d}_A.tif"])
        np.testing.assert_array_equal(read[1], frames[FIXED_NAME])


def test_a_fixed_frame_a_is_frame_a_of_every_pair_and_the_b_files_are_counted(
    tmp_path,
):
    """``[background.tif, B%05d_B.tif]``: the image count comes from the B pattern."""
    spare = 2
    frames = _write(
        tmp_path / "src", [FIXED_NAME, *_numbered("B%05d_B.tif", N_PAIRS + spare)]
    )
    cfg = _config(tmp_path, [FIXED_NAME, "B%05d_B.tif"])

    valid, error, warnings = validate_config(cfg)
    assert valid, error
    # Counted from the numbered pattern: the fixed pattern matches one file.
    assert any(
        f"using {N_PAIRS} of {N_PAIRS + spare} available files" in w for w in warnings
    ), warnings
    # The image size is read from frame A's file, here the fixed one.
    assert cfg.image_shape_for(1) == FRAME_SHAPE

    camera_path = camera_path_for(cfg, cfg.source_paths[0], 1)
    for pair in range(1, N_PAIRS + 1):
        read = read_pair(pair, camera_path, 1, cfg)
        np.testing.assert_array_equal(read[0], frames[FIXED_NAME])
        np.testing.assert_array_equal(read[1], frames[f"B{pair:05d}_B.tif"])


def test_both_frames_fixed_is_refused(tmp_path):
    """Two fixed names: every pair would correlate the same two images."""
    _write(tmp_path / "src", ["frame_A.tif", "frame_B.tif"])
    cfg = _config(tmp_path, ["frame_A.tif", "frame_B.tif"])

    valid, error, _ = validate_config(cfg)

    assert not valid
    assert "images.image_format" in error
    assert (
        "both frames name one fixed file: every pair would be the same image" in error
    )


def test_a_single_pattern_with_no_field_is_refused(tmp_path):
    """One pattern gives both frames of a pair; with no field there is no pair to form."""
    _write(tmp_path / "src", [FIXED_NAME])
    cfg = _config(tmp_path, [FIXED_NAME], frame_stride=1, num_images=N_PAIRS)

    valid, error, _ = validate_config(cfg)

    assert not valid
    assert "images.image_format" in error
    assert "no pair to form" in error


@pytest.mark.parametrize(
    "image_format",
    [
        ["B%05d_%d_A.tif", "B%05d_%d_B.tif"],
        ["B%05d_%d_A.tif", FIXED_NAME],
        [FIXED_NAME, "B%05d_%d_B.tif"],
    ],
)
def test_a_pattern_with_two_fields_is_refused(tmp_path, image_format):
    """Two fields cannot be filled with one frame number, beside a fixed file or not."""
    _write(tmp_path / "src", [*_numbered("B%05d_A.tif"), FIXED_NAME])
    cfg = _config(tmp_path, image_format)

    valid, error, _ = validate_config(cfg)

    assert not valid
    assert "images.image_format" in error
    assert "exactly one frame-number field" in error


@pytest.mark.parametrize(
    ("image_format", "frame"),
    [(["B%05d_A.tif", FIXED_NAME], "B"), ([FIXED_NAME, "B%05d_B.tif"], "A")],
)
def test_a_missing_fixed_file_is_refused_naming_it(tmp_path, image_format, frame):
    """The fixed file is named once, as the fixed frame, not once per pair."""
    numbered = next(p for p in image_format if "%" in p)
    _write(tmp_path / "src", _numbered(numbered))
    cfg = _config(tmp_path, image_format)

    valid, error, _ = validate_config(cfg)

    assert not valid
    assert (
        f"the fixed frame {frame} file {FIXED_NAME} is missing in "
        f"{tmp_path / 'src'}" in error
    )
    assert "pair 2: background.tif" not in error


def test_a_fixed_file_of_another_size_is_refused_naming_both_files(tmp_path):
    """A reference image cropped differently from the recording is refused by name."""
    _write(tmp_path / "src", _numbered("B%05d_A.tif"))
    tifffile.imwrite(tmp_path / "src" / FIXED_NAME, np.zeros((8, 8), np.uint16))
    cfg = _config(tmp_path, ["B%05d_A.tif", FIXED_NAME])

    valid, error, _ = validate_config(cfg)

    assert not valid
    assert (
        f"(B00001_A.tif, {FIXED_NAME}): frames A and B have different shapes "
        f"{FRAME_SHAPE} and (8, 8)" in error
    )


# ------------------------------------------------------------------ GUI routes

BOS_FORMATS = [
    pytest.param(["B%05d_A.tif", FIXED_NAME], id="fixed-B"),
    pytest.param([FIXED_NAME, "B%05d_B.tif"], id="fixed-A"),
]


def _write_bos(tmp_path: Path, image_format: List[str]) -> None:
    """The numbered frames of ``image_format`` and the fixed file, in ``tmp_path/src``."""
    numbered = next(p for p in image_format if "%" in p)
    _write(tmp_path / "src", [*_numbered(numbered), FIXED_NAME])


@pytest.mark.parametrize("image_format", BOS_FORMATS)
def test_the_setup_check_accepts_a_fixed_frame(tmp_path, monkeypatch, image_format):
    """Counted from the numbered pattern; the fixed file is one file, not a short count."""
    _write_bos(tmp_path, image_format)

    response = piv_route_response(
        tmp_path,
        monkeypatch,
        images={
            "image_format": image_format,
            "num_images": N_PAIRS,
            "frame_stride": 0,
            "pair_stride": 1,
        },
    )

    body = response.get_json()
    camera = body["details"]["camera_1"]
    assert camera["status"] == "ok", camera["error"]
    assert body["valid"] is True
    assert camera["actual_count"] == N_PAIRS
    assert camera["ab_count_warning"] is None
    fixed = next(
        pv for pv in camera["pattern_validations"] if pv["pattern"] == FIXED_NAME
    )
    assert fixed["valid"] and fixed["found_count"] == 1


def test_the_setup_check_names_a_missing_fixed_file(tmp_path, monkeypatch):
    """The fixed file absent: the check fails naming it as the fixed frame."""
    _write(tmp_path / "src", _numbered("B%05d_A.tif"))

    response = piv_route_response(
        tmp_path,
        monkeypatch,
        images={
            "image_format": ["B%05d_A.tif", FIXED_NAME],
            "num_images": N_PAIRS,
            "frame_stride": 0,
            "pair_stride": 1,
        },
    )

    camera = response.get_json()["details"]["camera_1"]
    assert camera["status"] == "error"
    assert f"the fixed frame B file {FIXED_NAME} is missing" in camera["error"]


def _pair_listing(tmp_path: Path, monkeypatch, image_format: List[str], **images):
    """``GET /backend/preview_frame_pairs`` for a one-camera standard config."""
    import pivtools_gui.app as gui_app

    cfg = _config(tmp_path, image_format, **images)
    monkeypatch.setattr(gui_app, "get_config", lambda: cfg)
    app = Flask(__name__)
    app.register_blueprint(gui_app.api_bp)
    return app.test_client().get("/backend/preview_frame_pairs?count=3")


@pytest.mark.parametrize(
    ("image_format", "expected"),
    [
        pytest.param(
            ["B%05d_A.tif", FIXED_NAME],
            [(f"B{n:05d}_A.tif", FIXED_NAME) for n in (1, 2, 3)],
            id="fixed-B",
        ),
        pytest.param(
            [FIXED_NAME, "B%05d_B.tif"],
            [(FIXED_NAME, f"B{n:05d}_B.tif") for n in (1, 2, 3)],
            id="fixed-A",
        ),
    ],
)
def test_the_pair_listing_names_the_files_the_run_reads(
    tmp_path, monkeypatch, image_format, expected
):
    """Each pair lists the numbered file and the fixed file, never a raw pattern."""
    response = _pair_listing(tmp_path, monkeypatch, image_format)

    assert response.status_code == 200
    listed = [(p["frame_a"], p["frame_b"]) for p in response.get_json()["pairs"]]
    assert listed == expected


def test_the_pair_listing_names_frame_b_by_its_own_index(tmp_path, monkeypatch):
    """A/B patterns with frame_stride 1: frame B's file is frame B's index, as read."""
    response = _pair_listing(
        tmp_path, monkeypatch, ["B%05d_A.tif", "B%05d_B.tif"], frame_stride=1
    )

    listed = [(p["frame_a"], p["frame_b"]) for p in response.get_json()["pairs"]]
    assert listed[0] == ("B00001_A.tif", "B00002_B.tif")


def test_the_pair_listing_refuses_both_frames_fixed_by_name(tmp_path, monkeypatch):
    """A pattern pair that names no frame files is a 400 with the run's refusal."""
    response = _pair_listing(tmp_path, monkeypatch, ["frame_A.tif", "frame_B.tif"])

    assert response.status_code == 400
    assert "both frames name one fixed file" in response.get_json()["error"]


def _setup_check(tmp_path: Path, monkeypatch, image_format: List[str]) -> dict:
    """The Setup check's camera 1 answer for a 4-pair fixed-frame config."""
    response = piv_route_response(
        tmp_path,
        monkeypatch,
        images={
            "image_format": image_format,
            "num_images": N_PAIRS,
            "frame_stride": 0,
            "pair_stride": 1,
        },
    )
    return response.get_json()["details"]["camera_1"]


@pytest.mark.parametrize("image_format", BOS_FORMATS)
def test_the_setup_check_says_what_loaded_for_a_fixed_frame(
    tmp_path, monkeypatch, image_format
):
    """The numbered frames are described, not the folder's file count."""
    _write_bos(tmp_path, image_format)

    camera = _setup_check(tmp_path, monkeypatch, image_format)

    assert camera["found"] == f"{N_PAIRS} .tif, {FRAME_SHAPE[1]}×{FRAME_SHAPE[0]}."


@pytest.mark.parametrize("image_format", BOS_FORMATS)
def test_a_fixed_frame_config_numbered_from_0_is_offered_the_start_index(
    tmp_path, monkeypatch, image_format
):
    """Numbered frames from 0 with start_index 1: the 0-based switch is offered."""
    numbered = next(p for p in image_format if "%" in p)
    _write(tmp_path / "src", [*(numbered % i for i in range(N_PAIRS)), FIXED_NAME])

    camera = _setup_check(tmp_path, monkeypatch, image_format)

    assert camera["status"] == "error"
    assert {"start_index": 0} in [s["apply"] for s in camera["suggestions"]]


@pytest.mark.parametrize("image_format", BOS_FORMATS)
def test_a_numbered_pattern_matching_nothing_is_named_in_the_diagnosis(
    tmp_path, monkeypatch, image_format
):
    """The numbered pattern is named, and its fix keeps the fixed frame's file."""
    numbered = next(p for p in image_format if "%" in p)
    role = numbered[-5]
    _write(tmp_path / "src", [f"img_{i:04d}_{role}.tif" for i in range(1, N_PAIRS + 1)])

    camera = _setup_check(tmp_path, monkeypatch, image_format)

    fixes = [s for s in camera["suggestions"] if s["id"] == "pattern"]
    assert len(fixes) == 1, camera["suggestions"]
    assert f'matches "{numbered}"' in fixes[0]["message"]
    suggested = f"img_%04d_{role}.tif"
    assert fixes[0]["apply"]["image_format"] == [
        suggested if p == numbered else p for p in image_format
    ]


MISSING_FIXED = [
    pytest.param(["B%05d_A.tif", FIXED_NAME], "B", id="fixed-B"),
    pytest.param([FIXED_NAME, "B%05d_B.tif"], "A", id="fixed-A"),
]


@pytest.mark.parametrize(("image_format", "frame"), MISSING_FIXED)
def test_a_missing_fixed_file_is_the_run_checks_only_finding(
    tmp_path, image_format, frame
):
    """Named once as the fixed frame; no first-pair read error beside it."""
    numbered = next(p for p in image_format if "%" in p)
    _write(tmp_path / "src", _numbered(numbered))
    cfg = _config(tmp_path, image_format)

    valid, error, _ = validate_config(cfg)

    assert not valid
    assert error.splitlines() == [
        f"Camera 1: the fixed frame {frame} file {FIXED_NAME} is missing in "
        f"{tmp_path / 'src'}"
    ]


@pytest.mark.parametrize(("image_format", "frame"), MISSING_FIXED)
def test_a_missing_fixed_file_is_the_setup_checks_only_finding(
    tmp_path, monkeypatch, image_format, frame
):
    """The Setup check answers the one named line, as the run's check does."""
    numbered = next(p for p in image_format if "%" in p)
    _write(tmp_path / "src", _numbered(numbered))

    camera = _setup_check(tmp_path, monkeypatch, image_format)

    assert camera["status"] == "error"
    assert camera["error"] == (
        f"Camera 1: the fixed frame {frame} file {FIXED_NAME} is missing in "
        f"{tmp_path / 'src'}"
    )


def test_a_fixed_file_missing_from_a_later_loop_is_named_once(tmp_path):
    """Loop 1 lacks the fixed file: one finding naming the loop, no pair-read error."""
    image_format = ["B%05d_A.tif", FIXED_NAME]
    _write(tmp_path / "run_0", [*_numbered("B%05d_A.tif"), FIXED_NAME])
    _write(tmp_path / "run_1", _numbered("B%05d_A.tif"))
    cfg = write_config(
        tmp_path,
        paths={"source_paths": [str(tmp_path / "run_0")]},
        images={
            "image_format": image_format,
            "num_images": N_PAIRS,
            "num_loops": 2,
            "frame_stride": 0,
            "pair_stride": 1,
        },
    )

    valid, error, _ = validate_config(cfg)

    assert not valid
    assert error.splitlines() == [
        f"Camera 1: Loop 1 (run_1): the fixed frame B file {FIXED_NAME} is missing "
        f"in {tmp_path / 'run_1'}"
    ]


# --------------------------------------------- the fixed frame is said out loud

# A pattern that lost its % field (a typo of b%05d.tif) is also read as a fixed
# frame, so both checks say which file every pair reads, without failing.
FIXED_NOTES = [
    pytest.param(["B%05d_A.tif", FIXED_NAME], "B", id="fixed-B"),
    pytest.param([FIXED_NAME, "B%05d_B.tif"], "A", id="fixed-A"),
]


def _fixed_note(frame: str) -> str:
    return (
        f"Frame {frame} is the fixed file {FIXED_NAME}, read in every pair, because "
        "its images.image_format pattern has no frame-number field such as %05d."
    )


@pytest.mark.parametrize(("image_format", "frame"), FIXED_NOTES)
def test_the_run_check_says_which_file_is_the_fixed_frame(
    tmp_path, image_format, frame
):
    """The run's check passes and prints the fixed frame among its notes."""
    _write_bos(tmp_path, image_format)
    cfg = _config(tmp_path, image_format)

    valid, error, warnings = validate_config(cfg)

    assert valid, error
    assert warnings.count(_fixed_note(frame)) == 1, warnings


def test_the_run_check_has_no_fixed_frame_note_for_numbered_patterns(tmp_path):
    _write(tmp_path / "src", [*_numbered("B%05d_A.tif"), *_numbered("B%05d_B.tif")])
    cfg = _config(tmp_path, ["B%05d_A.tif", "B%05d_B.tif"])

    valid, error, warnings = validate_config(cfg)

    assert valid, error
    assert not any("fixed file" in w for w in warnings), warnings


@pytest.mark.parametrize(("image_format", "frame"), FIXED_NOTES)
def test_the_setup_check_says_which_file_is_the_fixed_frame(
    tmp_path, monkeypatch, image_format, frame
):
    """The Setup check passes and lists the fixed frame among the camera's notes."""
    _write_bos(tmp_path, image_format)

    camera = _setup_check(tmp_path, monkeypatch, image_format)

    assert camera["status"] == "ok", camera["error"]
    assert camera["notes"].count(_fixed_note(frame)) == 1, camera["notes"]
