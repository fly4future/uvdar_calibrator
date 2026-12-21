"""Checks that "Mirror image" only changes what the page shows.

uvdar runs on the image exactly as the camera driver delivers it, so the
calibration must be made on that image too. A model solved on mirrored frames
has its centre column at ``width - 1 - col``: every bearing then lands on the
wrong side of the image centre, which looks like the camera being turned by
twice the centre's offset. The mirror is therefore applied to the rendered
page only -- the image, the detected points, the coverage map and the advice
-- and never to the frames, samples, solve or export.

Run: python3 test/test_mirror.py
"""

from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uvdar_calibrator.apps.session import (  # noqa: E402
    BRAND_SKY_BGR,
    CalibrationSession,
    swap_left_right,
    VIEW_SAMPLE,
)
from uvdar_calibrator.engine.board import LedGridBoard  # noqa: E402
from uvdar_calibrator.engine.calibrator import (  # noqa: E402
    Calibrator,
    CalibratorConfig,
    Sample,
)
from uvdar_calibrator.engine.detection import (  # noqa: E402
    find_image_files,
    get_corners,
    read_image_gray,
)

IMAGE_DIR = ROOT / "example_images"
BOARD = LedGridBoard(n_sq_x=6, n_sq_y=4, spacing_mm=50.0)
WIDTH, HEIGHT = 960, 600


def test_swap_left_right():
    """Advice about the image's sides follows the mirrored display."""
    assert swap_left_right("Move it to the left") == "Move it to the right"
    assert swap_left_right("Right edge, then LEFT") == "Left edge, then RIGHT"
    assert swap_left_right("top-left corner") == "top-right corner"
    assert swap_left_right("bright, upright") == "bright, upright"
    assert swap_left_right("") == ""
    print("ok: left and right swap in the advice, other words stay")


def _session_with_one_sample(mirror):
    """A session holding one synthetic sample: a bright left edge, one point."""
    calibrator = Calibrator(BOARD, CalibratorConfig())
    calibrator.image_size = (WIDTH, HEIGHT)
    image = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    image[:, :10] = 200
    corners = np.full((BOARD.n_cols * BOARD.n_rows, 2), np.nan)
    corners[0] = (300.0, 100.0)  # (row, col)
    calibrator.db.append(Sample(
        params=[0.2, 0.5, 0.2, 0.0],
        image=image,
        corners=corners,
        image_path="synthetic",
        metric=None,
    ))
    calibrator.calibrated = True
    session = CalibrationSession(calibrator, mirror=mirror, stream_max_width=None)
    session.view_mode = VIEW_SAMPLE
    session.current_sample_index = 0
    return session, image, corners


def _marker_cols(preview, row, half=8):
    """Columns near ``row`` where the point marker was drawn."""
    band = preview[row - half:row + half + 1]
    hits = np.all(band == np.array(BRAND_SKY_BGR, dtype=np.uint8), axis=2)
    return np.nonzero(hits.any(axis=0))[0]


def test_mirror_changes_the_page_only():
    """The rendered page is mirrored; the stored sample is not touched."""
    session, image, corners = _session_with_one_sample(mirror=True)
    before = image.copy()

    preview = session.render()
    assert preview.shape[:2] == (HEIGHT, WIDTH), preview.shape
    # The bright edge was on the left of the frame: the page shows it right.
    assert preview[HEIGHT // 2, WIDTH - 5, 0] == 200, "the page is not mirrored"
    assert preview[HEIGHT // 2, 5, 0] != 200, "the page is not mirrored"
    # The point marker follows the image to the mirrored column.
    cols = _marker_cols(preview, 300)
    assert cols.size and abs(np.median(cols) - (WIDTH - 1 - 100)) < 12, cols

    # Nothing that feeds the solve changed.
    sample = session.calibrator.db[0]
    assert np.array_equal(sample.image, before), "the sample's image was flipped"
    assert np.array_equal(sample.corners, corners, equal_nan=True), "the corners moved"

    # The coverage map shows the sample where the page shows it.
    state = session.snapshot()
    assert abs(state["samples"][0]["x"] - 0.8) < 1e-9, state["samples"]
    assert state["settings"]["mirror"] is True

    # Switching it off keeps the samples and the model, and shows the raw frame.
    session.set_mirror(False)
    assert len(session.calibrator.db) == 1, "switching the mirror dropped samples"
    assert session.calibrator.calibrated, "switching the mirror dropped the model"
    preview = session.render()
    assert preview[HEIGHT // 2, 5, 0] == 200, "the raw frame is not shown unmirrored"
    cols = _marker_cols(preview, 300)
    assert cols.size and abs(np.median(cols) - 100) < 12, cols
    assert abs(session.snapshot()["samples"][0]["x"] - 0.2) < 1e-9
    print("ok: the mirror flips the page, the samples and model stay as they were")


def test_mirrored_session_solves_on_the_drivers_frames():
    """
    With the mirror on, what reaches the solver is the frame as delivered.

    Frames go through the session's queue and consumer exactly as on the
    robot; every accepted sample must hold an unflipped frame and the points
    detected on it.
    """
    files = find_image_files(str(IMAGE_DIR))
    assert files, f"no example images in {IMAGE_DIR}"
    frames = [read_image_gray(f) for f in files]

    calibrator = Calibrator(BOARD, CalibratorConfig())
    session = CalibrationSession(calibrator, rate_hz=0, mirror=True)
    session.start()
    try:
        session.consumer.capturing.set()
        for frame in frames:
            session.raw_queue.put(frame)
            deadline = time.monotonic() + 30
            while not session.raw_queue.empty() and time.monotonic() < deadline:
                time.sleep(0.01)
            session.consumer.wait_until_idle()
            if len(calibrator.db) >= 5:
                break
    finally:
        session.stop()

    assert len(calibrator.db) >= 3, f"only {len(calibrator.db)} samples accepted"
    for sample in calibrator.db:
        match = [f for f in frames if np.array_equal(f, sample.image)]
        assert match, "a sample holds a frame that is not one of the delivered ones"
        ok, corners, _ = get_corners(match[0], BOARD)
        assert ok and np.allclose(np.asarray(corners, float), sample.corners), (
            "the sample's points were not detected on the delivered frame"
        )
    print(f"ok: {len(calibrator.db)} samples taken from the frames as the driver delivers them")


if __name__ == "__main__":
    test_swap_left_right()
    test_mirror_changes_the_page_only()
    test_mirrored_session_solves_on_the_drivers_frames()
    print("all checks passed")
