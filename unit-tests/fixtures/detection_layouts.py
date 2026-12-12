"""Folder layouts for silent source detection, shared by the detection and route tests.

Each layout builds itself under a test's ``tmp_path`` and returns the path a user
picks with the whole ``apply`` detection must fill for it (``{}`` when it fills
nothing), so a field left stale by a previous source shows as a failure. The
detection tests check each fill; the route tests send each layout through
``POST /source_picker/detect``, whose fill must also pass the config schema.

Layouts holding a ``.set`` need the ``clean_set_cache`` fixture in the test.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from .diagnosis import davis_im7_project, frame_names, touch, write_im7
from .lavision import build_labelled_set, build_raw16_set
from .pivraw import copy_case

Apply = Dict[str, Any]
Built = Tuple[Path, Apply]

AB = ["B%05d_A.tif", "B%05d_B.tif"]
TIFF_AB = ["B%05d_A.tiff", "B%05d_B.tiff"]

# Two double-frame PIV cameras, labelled the way DaVis labels them.
TWO_PIV_KEYS = [
    ("Camera 1", "Camera.X: 11", "1A: X"),
    ("Camera 1", "Camera.X: 11", "1B: X"),
    ("Camera 2", "Camera.X: 12", "2A: X"),
    ("Camera 2", "Camera.X: 12", "2B: X"),
]
# Those two plus two single-frame (PLIF) cameras.
PIV_PLIF_KEYS = TWO_PIV_KEYS + [
    ("Camera 3", "Camera.S: 31", "3: S"),
    ("Camera 4", "Camera.S: 32", "4: S"),
]
PIV_PLIF_SHAPES = [(6, 6)] * 4 + [(4, 5)] * 2
SINGLE_FRAME_KEYS = [
    ("Camera 1", "Camera.S: 31", "1: S"),
    ("Camera 2", "Camera.S: 32", "2: S"),
]


@dataclass(frozen=True)
class Layout:
    """One folder layout: ``build(root)`` makes it and returns (picked, apply)."""

    id: str
    build: Callable[[Path], Built]
    calibration: bool
    status: str


def standard(source: Path, **changes: Any) -> Apply:
    """The full Setup ``apply`` for a standard source, with ``changes`` over it."""
    apply = {
        "source_path": str(source),
        "image_type": "standard",
        "image_format": ["B%05d.tif"],
        "start_index": 1,
        "use_camera_subfolders": False,
        "camera_subfolders": [],
        "camera_count": 1,
        "camera_numbers": [1],
        "pairing_preset": "time_resolved",
    }
    apply.update(changes)
    return apply


def without(apply: Apply, *keys: str) -> Apply:
    """``apply`` with ``keys`` left out (settings detection leaves alone)."""
    return {k: v for k, v in apply.items() if k not in keys}


def ab_names(start: int, stop: int, ext: str = "tif") -> List[str]:
    return frame_names(f"B%05d_A.{ext}", start, stop) + frame_names(
        f"B%05d_B.{ext}", start, stop
    )


# ------------------------------------------------------------------ raster files


def flat_ab_tiff(root: Path) -> Built:
    """``B00001_A.tif`` .. ``B00003_B.tif`` in one folder."""
    touch(root, ab_names(1, 3))
    return root, standard(root, image_format=AB, pairing_preset="ab_format")


def a_frame_of_flat_ab_tiff(root: Path) -> Built:
    _, apply = flat_ab_tiff(root)
    return root / "B00002_B.tif", apply


def single_tiff_sequence(root: Path) -> Built:
    touch(root, frame_names("B%05d.tif", 1, 5))
    return root, standard(root)


def tiff_from_zero(root: Path) -> Built:
    touch(root, frame_names("B%05d.tif", 0, 4))
    return root, standard(root, start_index=0)


def tiff_camera_folders(root: Path) -> Built:
    """A TIFF export in DaVis's shape: ``cam1/`` and ``cam2/`` with A/B frames."""
    for camera in ("cam1", "cam2"):
        touch(root / camera, ab_names(1, 4, "tiff"))
    return root, standard(
        root,
        image_format=TIFF_AB,
        pairing_preset="ab_format",
        camera_count=2,
        camera_numbers=[1, 2],
        camera_subfolders=["cam1", "cam2"],
    )


def inside_a_tiff_camera_folder(root: Path) -> Built:
    _, apply = tiff_camera_folders(root)
    return root / "cam1", apply


def a_frame_in_a_tiff_camera_folder(root: Path) -> Built:
    _, apply = tiff_camera_folders(root)
    return root / "cam1" / "B00001_A.tiff", apply


# -------------------------------------------------------------------- .im7 files


def im7(source: Path, **changes: Any) -> Apply:
    """The full Setup ``apply`` for an ``.im7`` source, with ``changes`` over it."""
    return standard(
        source, image_type="lavision_im7", image_format=["B%05d.im7"], **changes
    )


def im7_two_folders(root: Path, pairing: str) -> Apply:
    return im7(
        root,
        pairing_preset=pairing,
        use_camera_subfolders=True,
        camera_subfolders=["camera1", "camera2"],
        camera_count=2,
        camera_numbers=[1, 2],
    )


def write_im7s(root: Path, frames: int, per_camera: bool = False) -> Path:
    """``B00001.im7`` .. ``B00003.im7`` of ``frames`` frames, flat or per camera."""
    for folder in [root / "camera1", root / "camera2"] if per_camera else [root]:
        for name in frame_names("B%05d.im7", 1, 3):
            write_im7(folder / name, frames)
    return root


def flat_im7(frames: int, pairing: str) -> Callable[[Path], Built]:
    def build(root: Path) -> Built:
        return write_im7s(root, frames), im7(root, pairing_preset=pairing)

    return build


def im7_per_camera(frames: int, pairing: str) -> Callable[[Path], Built]:
    def build(root: Path) -> Built:
        export = write_im7s(root / "export", frames, per_camera=True)
        return export, im7_two_folders(export, pairing)

    return build


def inside_an_im7_camera_folder(root: Path) -> Built:
    export, apply = im7_per_camera(2, "pre_paired")(root)
    return export / "camera2", apply


def im7_export_in_a_davis_project(root: Path) -> Built:
    export = davis_im7_project(root)
    return export, im7_two_folders(export, "time_resolved")


def flat_im7_four_frames(root: Path) -> Built:
    """Four frames in one file are 2 double-frame or 4 single-frame cameras."""
    for name in frame_names("B%05d.im7", 1, 2):
        write_im7(root / name, 4)
    return root, without(im7(root), "camera_count", "camera_numbers", "pairing_preset")


def im7_per_camera_four_frames(root: Path) -> Built:
    export = write_im7s(root / "export", 4, per_camera=True)
    return export, without(im7_two_folders(export, "time_resolved"), "pairing_preset")


# ------------------------------------------------------------- .set recordings


def recording(set_file: Path, **changes: Any) -> Apply:
    """The full Setup ``apply`` for a ``.set`` recording, with ``changes`` over it."""
    fields = {
        "image_type": "lavision_set",
        "image_format": [set_file.name],
        "pairing_preset": "pre_paired",
        "camera_count": 2,
        "camera_numbers": [1, 2],
        **changes,
    }
    return standard(set_file, **fields)


def two_piv_recording(root: Path) -> Path:
    """``rec/lab.set`` with its data folder: two A/B cameras, 3 entries."""
    (root / "rec").mkdir()
    return build_labelled_set(root / "rec", TWO_PIV_KEYS, n_images=3)


def recording_picked(pick: Callable[[Path], Path]) -> Callable[[Path], Built]:
    def build(root: Path) -> Built:
        set_file = two_piv_recording(root)
        return pick(set_file), recording(set_file)

    return build


# How a user can land on one recording: the .set, its data folder, a file in the
# data folder, or the folder holding it.
RECORDING_PICKS: List[Tuple[str, Callable[[Path], Path]]] = [
    ("the .set", lambda s: s),
    ("its data folder", lambda s: s.with_suffix("")),
    ("a file in its data folder", lambda s: s.with_suffix("") / "Frame0-0.ims"),
    ("folder with one recording", lambda s: s.parent),
]


def several_recordings(root: Path) -> Built:
    for name in ("run10", "run2"):
        build_labelled_set(root, TWO_PIV_KEYS, name=name)
    return root, {}


def project_set_without_folder(root: Path) -> Built:
    (root / "Properties.set").write_bytes(b"stub")
    return root / "Properties.set", {}


def project_set_with_folder_without_streams(root: Path) -> Built:
    picked, apply = project_set_without_folder(root)
    touch(root / "Properties", ["MarkTable.xml"])
    return picked, apply


def piv_beside_plif(root: Path) -> Built:
    set_file = build_labelled_set(root, PIV_PLIF_KEYS, PIV_PLIF_SHAPES)
    return set_file, recording(set_file, camera_count=4)


def single_frame_rig(root: Path) -> Built:
    set_file = build_labelled_set(root, SINGLE_FRAME_KEYS)
    return set_file, recording(set_file, pairing_preset="time_resolved")


def unlabelled_one_split(root: Path) -> Built:
    """Neighbouring streams of different shapes cannot pair: one camera each."""
    set_file = build_raw16_set(root, [(4, 6), (6, 8)])
    return set_file, recording(set_file, pairing_preset="time_resolved")


def unlabelled_several_splits(root: Path) -> Built:
    """Two equal streams are one A/B camera or two single-frame cameras."""
    set_file = build_raw16_set(root, [(4, 6), (4, 6)])
    fill = recording(set_file)
    return set_file, without(fill, "camera_count", "camera_numbers", "pairing_preset")


# --------------------------------------------------------- .cine and .pivraw runs


def cine_files(names: List[str], pattern: str, cameras: List[int]):
    def build(root: Path) -> Built:
        touch(root, names)
        return root, standard(
            root,
            image_type="cine",
            image_format=[pattern],
            camera_count=len(cameras),
            camera_numbers=cameras,
        )

    return build


def pivraw_run(case: str, pattern: str, cameras: List[int], pairing: str):
    def build(root: Path) -> Built:
        run = copy_case(root, case)
        return run, standard(
            run,
            image_type="pivraw",
            image_format=[pattern],
            camera_count=len(cameras),
            camera_numbers=cameras,
            pairing_preset=pairing,
        )

    return build


# ------------------------------------------------------------ nothing to fill


def tif_and_im7(tifs: int) -> Callable[[Path], Built]:
    """``tifs`` TIFF frames beside three ``.im7`` files in one folder."""

    def build(root: Path) -> Built:
        touch(root, frame_names("B%05d.tif", 1, tifs))
        write_im7s(root, 1)
        return root, {}

    return build


def two_raster_extensions(
    first: str, second: str, pick: str = ""
) -> Callable[[Path], Built]:
    """Six ``img_%05d`` frames of ``first`` beside three of ``second``, one stem.

    ``pick`` names the file picked; blank picks the folder.
    """

    def build(root: Path) -> Built:
        touch(root, frame_names(f"img_%05d{first}", 1, 6))
        touch(root, frame_names(f"img_%05d{second}", 1, 3))
        return root / pick if pick else root, {}

    return build


def camera_folders_of_tif_and_im7(root: Path) -> Built:
    for camera in ("cam1", "cam2"):
        touch(root / camera, frame_names("B%05d.tif", 1, 2))
        write_im7(root / camera / "B00001.im7")
    return root, {}


def empty_folder(root: Path) -> Built:
    return root, {}


def missing_path(root: Path) -> Built:
    return root / "nowhere", {}


# ------------------------------------------------------------------ calibration


def calibration_camera_folders(root: Path) -> Built:
    for camera in ("Cam1", "Cam2"):
        touch(root / camera, frame_names("calib%05d.tif", 1, 3))
    apply = standard(
        root, image_format=["calib%05d.tif"], camera_count=2, camera_numbers=[1, 2]
    )
    return root, without(apply, "pairing_preset")


def calibration_recording(root: Path) -> Built:
    set_file, apply = piv_beside_plif(root)
    return set_file, without(apply, "pairing_preset")


def calibration_pivraw(root: Path) -> Built:
    return copy_case(root, "df_2cam_clean"), {}


def tiff_from_five(root: Path) -> Built:
    touch(root, frame_names("B%05d.tif", 5, 8))
    return root, {}


DETECTION_LAYOUTS: List[Layout] = [
    Layout("flat A/B tiff", flat_ab_tiff, False, "applied"),
    Layout("a frame", a_frame_of_flat_ab_tiff, False, "applied"),
    Layout("single tiff sequence", single_tiff_sequence, False, "applied"),
    Layout("files from 0", tiff_from_zero, False, "applied"),
    Layout("camera folders", tiff_camera_folders, False, "applied"),
    Layout("inside a camera folder", inside_a_tiff_camera_folder, False, "applied"),
    Layout(
        "frame in a camera folder", a_frame_in_a_tiff_camera_folder, False, "applied"
    ),
    Layout("flat im7, 1 frame", flat_im7(1, "time_resolved"), False, "applied"),
    Layout("flat im7, 2 frames", flat_im7(2, "pre_paired"), False, "applied"),
    Layout(
        "im7 per camera, 1 frame", im7_per_camera(1, "time_resolved"), False, "applied"
    ),
    Layout(
        "im7 per camera, 2 frames", im7_per_camera(2, "pre_paired"), False, "applied"
    ),
    Layout("im7 inside a camera folder", inside_an_im7_camera_folder, False, "applied"),
    Layout(
        "im7 export in a DaVis project", im7_export_in_a_davis_project, False, "applied"
    ),
    Layout("flat im7, 4 frames", flat_im7_four_frames, False, "applied"),
    Layout("im7 per camera, 4 frames", im7_per_camera_four_frames, False, "applied"),
    *[
        Layout(f"recording: {name}", recording_picked(pick), False, "applied")
        for name, pick in RECORDING_PICKS
    ],
    Layout("folder with several recordings", several_recordings, False, "choose"),
    Layout(".set without a data folder", project_set_without_folder, False, "none"),
    Layout(
        ".set whose folder has no streams",
        project_set_with_folder_without_streams,
        False,
        "none",
    ),
    Layout("PIV beside PLIF cameras", piv_beside_plif, False, "applied"),
    Layout("single-frame rig", single_frame_rig, False, "applied"),
    Layout("unlabelled, one split", unlabelled_one_split, False, "applied"),
    Layout("unlabelled, several splits", unlabelled_several_splits, False, "applied"),
    Layout(
        "cine per camera",
        cine_files(["Camera1.cine", "Camera2.cine"], "Camera%d.cine", [1, 2]),
        False,
        "applied",
    ),
    Layout("one cine", cine_files(["run.cine"], "run.cine", [1]), False, "applied"),
    Layout(
        "pivraw double-frame",
        pivraw_run("df_2cam_clean", "Camera%d.pivraw", [1, 2], "skip_frames"),
        False,
        "applied",
    ),
    Layout(
        "pivraw time-resolved",
        pivraw_run("tr_bayer_clean", "Camera%d.pivraw", [1], "time_resolved"),
        False,
        "applied",
    ),
    Layout("as many tif as im7", tif_and_im7(3), False, "none"),
    Layout("fewer tif than im7", tif_and_im7(2), False, "none"),
    Layout(
        "camera folders of tif and im7", camera_folders_of_tif_and_im7, False, "none"
    ),
    Layout("tif and png", two_raster_extensions(".tif", ".png"), False, "none"),
    Layout(
        "a tif among tif and png",
        two_raster_extensions(".tif", ".png", "img_00002.tif"),
        False,
        "none",
    ),
    Layout("tif and tiff", two_raster_extensions(".tif", ".tiff"), False, "none"),
    Layout(
        "calibration tif and png", two_raster_extensions(".tif", ".png"), True, "none"
    ),
    Layout(
        "calibration, a tif among tif and png",
        two_raster_extensions(".tif", ".png", "img_00002.tif"),
        True,
        "none",
    ),
    Layout("empty folder", empty_folder, False, "none"),
    Layout("missing path", missing_path, False, "none"),
    Layout("calibration camera folders", calibration_camera_folders, True, "applied"),
    Layout("calibration recording", calibration_recording, True, "applied"),
    Layout("calibration pivraw", calibration_pivraw, True, "none"),
    Layout("calibration files from 5", tiff_from_five, True, "none"),
]
