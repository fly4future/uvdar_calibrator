"""
The LED-grid geometry can be changed while a live session is running.

A new square count changes the point grid the detector must find and the
solver indexes points by, so samples collected for the old grid must go. A
pitch change alone leaves the points where they are; only the world scale
changes, so the samples are kept and the user re-solves.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uvdar_calibrator.apps.session import CalibrationSession, SessionError  # noqa: E402
from uvdar_calibrator.engine.board import LedGridBoard  # noqa: E402
from uvdar_calibrator.engine.calibrator import (  # noqa: E402
    Calibrator,
    CalibratorConfig,
    Sample,
)

BOARD = LedGridBoard(6, 4, 50.0)


def _build_session(board=BOARD):
    calibrator = Calibrator(board, CalibratorConfig())
    calibrator.image_size = (960, 600)
    session = CalibrationSession(calibrator)
    session.consumer.capturing.set()
    return session, calibrator


def _add_sample(calibrator, board):
    corners = np.zeros((board.n_cols * board.n_rows, 2), dtype=float)
    calibrator.db.append(Sample(
        params=[0.3, 0.3, 0.2, 0.0],
        image=np.zeros((600, 960), dtype=np.uint8),
        corners=corners,
        image_path="synthetic",
        metric=calibrator._build_metric(corners, "synthetic"),
    ))
    calibrator.calibrated = True


def test_settings_show_the_running_board():
    session, _calibrator = _build_session(LedGridBoard(5, 3, 25.0))
    settings = session.snapshot()["settings"]
    assert (settings["n_sq_x"], settings["n_sq_y"]) == (5, 3), settings
    assert abs(settings["spacing_mm"] - 25.0) < 1e-9
    print("ok: the page shows the running LED grid")


def test_count_change_swaps_the_board_and_drops_old_samples():
    session, calibrator = _build_session()
    _add_sample(calibrator, BOARD)
    _add_sample(calibrator, BOARD)

    message = session.set_board(4, 3, 40.0)

    assert calibrator.board == LedGridBoard(4, 3, 40.0), calibrator.board
    assert len(calibrator.db) == 0, "samples from the old grid survived"
    assert calibrator.calibrated is False
    assert calibrator.Xt.shape == (calibrator.board.n_points, 1), (
        "the world grid still describes the old board"
    )
    assert calibrator.Yt.shape == (calibrator.board.n_points, 1)
    assert calibrator.Xt[-1, 0] == 4 * 40.0
    assert calibrator.Yt[-1, 0] == 3 * 40.0
    assert session.consumer.capturing.is_set(), "capture was not resumed"
    assert "capture a new set" in message
    print("ok: a new square count swaps the board and drops the old samples")


def test_spacing_change_keeps_samples_but_invalidates_the_model():
    session, calibrator = _build_session()
    _add_sample(calibrator, BOARD)

    message = session.set_board(6, 4, 60.0)

    assert calibrator.board == LedGridBoard(6, 4, 60.0), calibrator.board
    assert len(calibrator.db) == 1, "the sample was dropped for a pitch change"
    assert calibrator.calibrated is False, "the old-scale model stayed valid"
    assert calibrator.Xt[-1, 0] == 6 * 60.0, "the world scale did not follow the pitch"
    assert calibrator.Yt[-1, 0] == 4 * 60.0
    assert session.snapshot()["calibration"]["calibrated"] is False
    assert "samples kept" in message
    print("ok: a pitch change keeps the samples and asks for a re-solve")


def test_board_swap_rebuilds_the_world_points_for_the_new_grid():
    cal = Calibrator(LedGridBoard(6, 4, 50.0), CalibratorConfig())
    cal.image_size = (960, 600)
    assert cal.Xt.shape == (35, 1)

    cal.board = LedGridBoard(7, 5, 50.0)
    assert cal.Xt.shape == (48, 1), "world points still describe the 6x4 grid"
    assert cal.Yt.shape == (48, 1)
    assert cal.calibrated is False

    cal.db.clear()
    _add_sample(cal, cal.board)
    Xp_abs, Yp_abs, ima_proc = cal.assemble()
    assert Xp_abs.shape == (48, 1, 1)
    assert Yp_abs.shape == (48, 1, 1)
    assert ima_proc == [1]
    print("ok: swapping the board rebuilds Xt/Yt for the new point grid")


def test_assemble_refuses_samples_from_another_grid():
    cal = Calibrator(LedGridBoard(7, 5, 50.0), CalibratorConfig())
    cal.image_size = (960, 600)
    _add_sample(cal, LedGridBoard(6, 4, 50.0))

    try:
        cal.assemble()
    except RuntimeError as exc:
        assert "geometry disagree" in str(exc), exc
    else:
        raise AssertionError("assemble accepted a sample from another grid")
    print("ok: assemble explains a sample/board grid mismatch")


def test_invalid_values_leave_the_running_board():
    session, calibrator = _build_session()
    for bad in ((0, 4, 50.0), (6, 31, 50.0), (6, 4, 0.0), (6, 4, float("nan")), ("x", 4, 1)):
        try:
            session.set_board(*bad)
        except SessionError as exc:
            assert "unchanged" in str(exc), exc
        else:
            raise AssertionError(f"accepted an invalid grid {bad}")
        assert calibrator.board == BOARD
    print("ok: invalid grid values are rejected and the board stays")


if __name__ == "__main__":
    test_settings_show_the_running_board()
    test_count_change_swaps_the_board_and_drops_old_samples()
    test_spacing_change_keeps_samples_but_invalidates_the_model()
    test_board_swap_rebuilds_the_world_points_for_the_new_grid()
    test_assemble_refuses_samples_from_another_grid()
    test_invalid_values_leave_the_running_board()
    print("all checks passed")
