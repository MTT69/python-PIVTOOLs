"""A calibration proof figure names each image as the Calibration tab does.

The tab numbers a camera's calibration images from 1 ("camera 1 image 1"). The proof
figures take the same numbers in their titles and in their file names
(``detection_cam1_01.png`` is image 1), never the 0-based position of the image in the
list the fit read, and a title separates what it shows from its counts with a colon, not
a dash.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402
from test_calibration_joint import (  # noqa: E402  (sibling-test reuse)
    _IMG_SIZES,
    SPACING,
    _dataset,
    _gradient_image,
)

from pivtools_gui.calibration import figures as FIG  # noqa: E402
from pivtools_gui.calibration.joint import (  # noqa: E402
    run_joint,
    run_joint_polynomial,
)

EM_DASH = "—"
# Two of a camera's images, by their 0-based position in the list the fit read.
USED_VIEWS = (0, 3)
# The joint polynomial fit's datum image, by its 0-based position in that list.
DATUM_VIEW = 1


@pytest.fixture
def saved(monkeypatch):
    """Every figure a writer saves, kept open for its text instead of written."""
    figures = []
    monkeypatch.setattr(
        FIG, "_save", lambda fig, output_path, dpi=150: figures.append(fig)
    )
    yield figures
    plt.close("all")


def _detection_titles(monkeypatch) -> dict:
    """The detection overlay writer replaced by one recording each title by file name."""
    titles = {}

    def record(image, detection, output_path, title=None):
        titles[Path(output_path).name] = title

    monkeypatch.setattr(FIG, "write_detection_figure", record)
    return titles


def _skip(monkeypatch, *writers: str) -> None:
    """Figure writers this test does not read, made to draw nothing."""
    for name in writers:
        monkeypatch.setattr(FIG, name, lambda *args, **kwargs: None)


def test_a_detection_figure_titles_its_image_then_its_counts_after_a_colon(saved):
    detections, _, _ = _dataset(seed=0)

    FIG.write_detection_figure(
        _gradient_image(1, 0), detections[1][0], "unsaved.png", title="camera 1 image 1"
    )

    (fig,) = saved
    title = fig._suptitle.get_text()
    assert title.startswith("camera 1 image 1: "), title
    assert EM_DASH not in title


def test_the_reprojection_figure_numbers_its_bars_by_image_from_1(saved):
    FIG.write_reprojection_figure(
        [0.1, 0.2], 0.15, "unsaved.png", pose_indices=list(USED_VIEWS), title="camera 1"
    )

    (fig,) = saved
    fig.canvas.draw()
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["1", "4"]
    assert ax.get_xlabel() == "image"
    assert EM_DASH not in fig._suptitle.get_text()


def test_the_joint_figures_name_each_image_by_its_camera_and_number_from_1(
    tmp_path, monkeypatch
):
    titles = _detection_titles(monkeypatch)
    detections, gi, _ = _dataset(seed=0)
    result = run_joint(
        detections,
        gi,
        SPACING,
        datum_camera=1,
        datum_view=0,
        board_release="full3d",
        image_size_by_cam=_IMG_SIZES,
    )

    FIG.write_joint_figures(
        tmp_path,
        result=result,
        detections_by_cam=detections,
        global_index=gi,
        spacing=SPACING,
        board_type="dotboard",
        datum_view=0,
        image_loader=_gradient_image,
    )

    assert titles, "no detection figure drawn"
    for name, title in titles.items():
        camera, image = re.fullmatch(r"detection_cam(\d+)_(\d\d)\.png", name).groups()
        assert title == f"camera {int(camera)} image {int(image)}", name


@pytest.mark.parametrize("prefix", ["", "cam2_"])
def test_the_single_camera_figures_name_each_image_by_its_camera_and_number_from_1(
    tmp_path, monkeypatch, prefix
):
    titles = _detection_titles(monkeypatch)
    _skip(
        monkeypatch,
        "write_world_frame_figure",
        "write_reprojection_figure",
        "write_boards_planes_3d",
        "write_dewarp_single",
    )
    dets = _dataset(seed=0)[0][2]

    FIG.write_mono_figures(
        tmp_path,
        images=[_gradient_image(2, v) for v in range(len(dets))],
        detections=dets,
        used=[(v, dets[v]) for v in USED_VIEWS],
        K=None,
        dist=None,
        rvecs=[],
        tvecs=[],
        per_view=[],
        rms=0.0,
        cam=None,
        camera=2,
        wf=None,
        spacing=SPACING,
        board_type="dotboard",
        datum_index=0,
        prefix=prefix,
    )

    assert titles == {
        f"{prefix}detection_01.png": "camera 2 image 1",
        f"{prefix}detection_04.png": "camera 2 image 4",
    }


def test_the_stepped_figures_name_each_image_by_its_camera_and_number_from_1(
    tmp_path, monkeypatch
):
    titles = _detection_titles(monkeypatch)
    _skip(
        monkeypatch,
        "write_world_frame_figure",
        "write_reprojection_figure",
        "write_boards_planes_3d",
    )
    dets = _dataset(seed=0)[0][2]

    FIG.write_stepped_figures(
        tmp_path,
        images=[_gradient_image(2, v) for v in range(len(dets))],
        used_detections=[dets[v] for v in USED_VIEWS],
        used_pose_indices=list(USED_VIEWS),
        pose_obj_views=[],
        pose_img_views=[],
        rvecs=[],
        tvecs=[],
        per_view=[],
        rms=0.0,
        cam=None,
        camera=2,
        wf=None,
        spacing=SPACING,
        datum_index=0,
        datum_detection=dets[0],
    )

    assert titles == {
        "detection_01.png": "camera 2 image 1",
        "detection_04.png": "camera 2 image 4",
    }


def test_the_polynomial_figures_name_the_datum_image_by_its_camera_and_number_from_1(
    tmp_path, monkeypatch
):
    titles = _detection_titles(monkeypatch)
    _skip(
        monkeypatch,
        "write_world_frame_figure",
        "write_polynomial_fit_figure",
        "write_dewarp_single_poly",
    )
    det = _dataset(seed=0)[0][2][DATUM_VIEW]

    FIG.write_polynomial_figures(
        tmp_path,
        image=_gradient_image(2, DATUM_VIEW),
        detection=det,
        world_pts=None,
        model=None,
        wf=None,
        spacing=SPACING,
        camera=2,
        datum_index=DATUM_VIEW,
    )

    assert titles == {"detection_datum.png": f"camera 2 image {DATUM_VIEW + 1} (datum)"}


def test_the_joint_polynomial_detection_figures_number_the_datum_image_from_1(
    tmp_path, monkeypatch
):
    titles = _detection_titles(monkeypatch)
    _skip(
        monkeypatch,
        "write_polynomial_fit_figure",
        "write_dewarp_single_poly",
        "write_dewarp_dots_poly",
    )
    detections, gi, _ = _dataset(seed=7, flat=True)
    polys = run_joint_polynomial(
        detections,
        gi,
        SPACING,
        cameras=[1, 2, 3],
        datum_view=DATUM_VIEW,
        origin_mm=(0.0, 0.0),
        image_size_by_cam=_IMG_SIZES,
    )

    FIG.write_joint_polynomial_figures(
        tmp_path,
        models_by_cam=polys,
        detections_by_cam=detections,
        global_index=gi,
        spacing=SPACING,
        origin_mm=(0.0, 0.0),
        datum_view=DATUM_VIEW,
        image_loader=_gradient_image,
    )

    assert titles == {
        f"detection_cam{camera}_{DATUM_VIEW + 1:02d}.png": (
            f"camera {camera} image {DATUM_VIEW + 1} (datum)"
        )
        for camera in (1, 2, 3)
    }
