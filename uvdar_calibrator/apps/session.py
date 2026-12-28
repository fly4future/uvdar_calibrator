"""
The live calibration session behind the web UI: state, actions, rendering.

This is what the Tkinter ``LiveCalibrationApp`` used to do, minus the widgets:
it owns the frame queues and the consumer thread that feeds
:class:`~uvdar_calibrator.engine.calibrator.Calibrator`, keeps the frame
counters, turns accepted samples into readiness text, range bars and the
coverage map, and draws the image the browser shows (detected points and the
"put the grid here" box on the live frame or on a browsed sample, optionally
through the forward view).

Every action is a method that either does what it says or raises
:class:`SessionError` with a message for the user. The HTTP layer in
:mod:`.web_app` only translates requests into these calls and
:meth:`CalibrationSession.snapshot` into JSON. Nothing here imports ROS: the
frame source (the ROS subscriber) is attached with :meth:`attach_source`, so
the session can be driven by plain frames in tests.

Threads: the consumer runs ``handle_frame`` (holding its ``handle_lock``),
two pumps drain the preview and result queues, and the HTTP server calls
actions from its own threads. Session state is guarded by ``self._lock``.
Whenever both locks are needed the consumer's ``handle_lock`` is taken
first, so the two can never deadlock.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
import io
import math
import re
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .frames import BufferQueue, DEFAULT_RATE_HZ, FrameConsumerThread
from ..engine import coverage
from ..engine import ocam_model
from ..engine.board import LedGridBoard
from ..engine.calibrator import Calibrator
from ..engine.detection import PATTERN_CHESSBOARD, PATTERNS

#: Seconds without a frame before the status says the camera went quiet.
STALE_AFTER_S = 3.0

#: Grid square counts the UI accepts.
MIN_SQUARES, MAX_SQUARES = 1, 30

#: Forward-view FOV bounds: past ~144 deg the mapping samples outside the
#: sensor and the view is mostly black.
MIN_FORWARD_HFOV, MAX_FORWARD_HFOV = 60.0, 140.0

VIEW_LIVE = "live"
VIEW_SAMPLE = "sample"

_SAFE_FILENAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


# Fly4Future brand colours, as OpenCV BGR: detected points in Sky Blue, the
# "put the grid here" box in Land Orange, matching the page.
BRAND_BLACK_BGR = (26, 29, 27)      # Midnight Black #1B1D1A
BRAND_GREY_BGR = (151, 146, 147)    # Tech Grey #939297
BRAND_SKY_BGR = (239, 225, 142)     # Sky Blue #8EE1EF
BRAND_ORANGE_BGR = (39, 105, 255)   # Land Orange #FF6927


class SessionError(Exception):
    """An action that cannot be done; the message is shown to the user."""

    status = 400


class ConfirmationRequired(SessionError):
    """The action needs the user's explicit go-ahead (sent as ``force``)."""

    status = 409


def sanitize_filename_part(text: str) -> str:
    """Make free-form text (a camera identifier, a topic) safe for a filename."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text or "").strip("._")


def default_export_name(camera_id: str) -> str:
    """``calib_results_<camera_id>.txt``, or the plain default if empty."""
    camera_id = sanitize_filename_part(camera_id)
    return f"calib_results_{camera_id}.txt" if camera_id else "calib_results.txt"


_LEFT_RIGHT = re.compile(r"\b(left|right|Left|Right|LEFT|RIGHT)\b")
_SWAP = {"left": "right", "right": "left", "Left": "Right", "Right": "Left",
         "LEFT": "RIGHT", "RIGHT": "LEFT"}


def swap_left_right(text: str) -> str:
    """Advice about the image's left and right, for a mirrored display."""
    return _LEFT_RIGHT.sub(lambda m: _SWAP[m.group(1)], text or "")


def guide_box_rect(
    guide: dict,
    image_size: Tuple[int, int],
    valid_region: Optional[Tuple[float, float, float]] = None,
) -> Tuple[int, int, int, int, int, int]:
    """
    Pixel geometry of the on-image "put the grid here" box.

    Returns ``(left, top, right, bottom, cx, cy)``: the (clipped) rectangle
    to stroke and the crosshair centre to draw on it.

    ``guide`` holds normalized coordinates in the same frame of reference as
    ``coverage.get_parameters`` -- the camera's usable region (the full
    frame, or the fisheye's valid circle when it has one). Scaling them by
    the raw image size would put the box on a different spot than the number
    means, so the mapping is undone here, once, for every caller.
    """
    width, height = image_size
    px, py = coverage.normalized_to_pixel(
        guide["x"], guide["y"], image_size, valid_region,
    )
    cx, cy = int(round(px)), int(round(py))

    scale = coverage.normalized_length_scale(image_size, valid_region)
    box = int(round(guide["size"] * scale * 2.2))
    box = max(60, min(box, int(0.85 * min(width, height))))

    left = max(0, cx - box // 2)
    top = max(0, cy - box // 2)
    right = min(width - 1, cx + box // 2)
    bottom = min(height - 1, cy + box // 2)
    return left, top, right, bottom, cx, cy


def readiness_text(goodenough, progress, n, min_db_size, guide) -> Tuple[str, str, str]:
    """
    The (verdict, action, detail) triple shown above the range bars.

    Answers "can I calibrate?", then what to do next, then the numbers.
    """
    if n == 0:
        return (
            "No photos accepted yet",
            "Check the LED grid is in view, well lit, and fills enough of "
            "the frame.",
            "",
        )

    axes_short = [name for name, _lo, _hi, p in progress if p < 1.0]
    count_short = n < min_db_size

    if goodenough:
        return (
            "Ready to calibrate",
            "Press CALIBRATE.",
            f"{n} photos accepted, all four views covered",
        )

    # The guide names the one thing that is blocking; when a range is short
    # and the count too, the count is appended.
    action = (guide["text"] + ".") if guide is not None else "Add more photos."
    if axes_short and count_short:
        action += f" Keep going -- {n} of {min_db_size} photos so far."

    detail = f"{n} of {min_db_size} photos" if count_short else f"{n} photos"
    for name, _lo, _hi, p in progress:
        if p < 1.0:
            detail += f" - {name}: {100.0 * p:.0f}% coverage"
        else:
            detail += f" - {name}: full coverage"

    return ("Not ready yet", action, detail)


class CalibrationSession:
    """One live calibration: frames in, samples, a solve, a file out."""

    def __init__(
        self,
        calibrator: Calibrator,
        rate_hz: float = DEFAULT_RATE_HZ,
        output_dir: str = ".",
        camera_id: str = "",
        mirror: bool = True,
        stream_max_width: Optional[int] = 1280,
        jpeg_quality: int = 80,
        on_file_written: Optional[Callable[[Path], None]] = None,
    ):
        self.calibrator = calibrator
        self.output_dir = Path(output_dir)
        self.camera_id = camera_id or ""
        #: Show the page mirrored. Display only: frames, samples, detection,
        #: the solve and the export always keep the driver's orientation, which
        #: is what uvdar sees -- a mirrored model would put every bearing on the
        #: wrong side of the image centre.
        self.mirror = bool(mirror)
        self.stream_max_width = int(stream_max_width) if stream_max_width else None
        self.jpeg_quality = int(jpeg_quality)
        self.on_file_written = on_file_written

        self.raw_queue: Queue = BufferQueue(maxsize=1)
        self.preview_queue: Queue = BufferQueue(maxsize=1)
        self.result_queue: Queue = Queue()
        self.consumer = FrameConsumerThread(
            self.raw_queue, self.result_queue, calibrator, rate_hz=rate_hz,
        )
        # Nothing to capture until a camera (or topic) is chosen.
        self.consumer.capturing.clear()

        #: The frame producer: ``subscribe(topic) -> resolved topic``. The ROS
        #: node, attached once rclpy is up.
        self.source = None
        self.topic = ""

        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._threads: List[threading.Thread] = []

        # Counters and the newest live frame.
        self.n_rejected = 0
        self.n_failed = 0
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_corners = None
        self._latest_outcome = "waiting for the first processed frame"
        self._last_frame_t: Optional[float] = None
        self._fps = 0.0

        # What the image shows.
        self.view_mode = VIEW_LIVE
        self.current_sample_index = 0
        self.forward_view = False
        self.forward_view_hfov = float(ocam_model.DEFAULT_FORWARD_VIEW_HFOV_DEG)
        self._forward_view_cache = None
        self._forward_view_key = None
        self._view_version = 0
        self._view_cond = threading.Condition()
        self._render_lock = threading.Lock()
        self._render_cache: Tuple[int, Optional[bytes]] = (-1, None)

        # The guide only depends on the accepted samples, so it is cached on
        # the db length and dropped explicitly whenever the db is rebuilt.
        self._guide_cache = None
        self._guide_db_len = -1

        # Solve state.
        self.solving = False
        self.solve_error: Optional[str] = None
        self.calibration_id = 0
        self._calibration_summary: Optional[dict] = None
        self._plots_lock = threading.Lock()
        self._plots_cache: Tuple[int, List[Tuple[str, bytes]]] = (-1, [])
        self._sample_plot_cache: Tuple[int, Dict[int, bytes]] = (-1, {})
        self.last_export: Optional[dict] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the consumer and the two queue pumps."""
        self.consumer.start()
        for target, name in (
            (self._pump_previews, "preview-pump"),
            (self._pump_results, "result-pump"),
        ):
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self) -> None:
        self._stop.set()
        self.consumer.stop()
        with self._view_cond:
            self._view_cond.notify_all()
        for thread in [self.consumer, *self._threads]:
            if thread.is_alive():
                thread.join(timeout=5.0)

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def attach_source(self, source) -> None:
        """Hand over the frame producer; resubscribes to the current topic."""
        with self._lock:
            self.source = source
            if self.topic:
                self.topic = source.subscribe(self.topic)

    # ------------------------------------------------------------------
    # Queue pumps
    # ------------------------------------------------------------------

    def _pump_previews(self) -> None:
        while not self._stop.is_set():
            try:
                frame = self.preview_queue.get(timeout=0.2)
            except Empty:
                continue
            now = time.monotonic()
            with self._lock:
                if self._last_frame_t is not None:
                    dt = now - self._last_frame_t
                    if dt > 0:
                        # A raw 1/dt reading jitters too much to be readable.
                        rate = 1.0 / dt
                        self._fps = rate if self._fps == 0 else 0.9 * self._fps + 0.1 * rate
                self._last_frame_t = now
                self._latest_frame = frame
                live = self.view_mode == VIEW_LIVE
            if live:
                self._bump_view()

    def _pump_results(self) -> None:
        while not self._stop.is_set():
            try:
                result, _image = self.result_queue.get(timeout=0.2)
            except Empty:
                continue
            with self._lock:
                self._apply_result(result)
            self._bump_view()

    def _apply_result(self, result) -> None:
        self._latest_corners = result.corners
        if result.accepted:
            self._latest_outcome = f"added as sample {result.sample_number}"
            # Keep browsing anchored to the newest accepted sample.
            self.current_sample_index = len(self.calibrator.db) - 1
            self.last_export = None
        elif result.similar_to is not None:
            self._latest_outcome = "grid found, too similar to an earlier sample"
            self.n_rejected += 1
        elif result.detected:
            self._latest_outcome = "grid found, but the sample limit is reached"
            self.n_rejected += 1
        elif "skipped" in result.reason:
            self._latest_outcome = result.reason
            self.n_failed += 1
        else:
            self._latest_outcome = "no grid detected"
            self.n_failed += 1

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def log_event(self, text: str) -> None:
        """Record something that happened to the session in the container log."""
        print(f"[{datetime.now():%H:%M:%S}] {text}", flush=True)

    # ------------------------------------------------------------------
    # Capture and source
    # ------------------------------------------------------------------

    @property
    def capturing(self) -> bool:
        return self.consumer.capturing.is_set()

    def _require_not_solving(self) -> None:
        if self.solving:
            raise SessionError("Calibration is being computed; wait for it to finish.")

    def set_capture(self, running: bool, topic: Optional[str] = None) -> str:
        """Start or pause capture; a new ``topic`` is subscribed first."""
        if not running:
            with self._lock:
                self.consumer.capturing.clear()
                self._latest_corners = None
            self._bump_view()
            return "Capture paused."
        topic = (topic if topic is not None else self.topic).strip()
        if not topic:
            raise SessionError("Choose a camera or an image topic first.")
        if topic != self.topic:
            # Not under self._lock: set_topic takes the consumer's lock first.
            self.set_topic(topic)
        with self._lock:
            self._require_not_solving()
            self.consumer.capturing.set()
            return f"Capturing from {self.topic}."

    def release_topic(self) -> str:
        """
        Stop listening to the image topic: the camera behind it was stopped.

        The samples stay. Starting the same camera again continues the set;
        another camera starts a new one (see ``set_topic``).
        """
        with self._capture_paused():
            with self._lock:
                if self.source is not None and hasattr(self.source, "unsubscribe"):
                    self.source.unsubscribe()
                self.topic = ""
                self._latest_frame = None
                self._latest_corners = None
                self._last_frame_t = None
                self._fps = 0.0
        self.consumer.capturing.clear()
        self._bump_view()
        return "No camera selected."

    def set_topic(
        self, topic: str, camera_id: Optional[str] = None, new_source: bool = False,
    ) -> str:
        """
        Subscribe to ``topic``, starting a new sample set.

        Another topic is normally another camera (or another resolution), so
        the samples and the image size of the old one are dropped. So they are
        with ``new_source`` and a different ``camera_id``: a newly started
        camera may well publish on the same topic as the one before it.
        Restarting the same camera keeps its samples.
        """
        topic = topic.strip()
        if not topic:
            raise SessionError("The image topic cannot be empty.")
        with self._capture_paused():
            with self._lock:
                self._require_not_solving()
                resolved = topic
                if self.source is not None:
                    try:
                        resolved = self.source.subscribe(topic)
                    except Exception as exc:  # noqa: BLE001 - rclpy raises its own
                        raise SessionError(f"Could not subscribe to {topic}: {exc}") from exc
                if new_source and camera_id is not None:
                    # A started camera: new exactly when it is another camera,
                    # whatever topic it publishes on.
                    changed = camera_id != self.camera_id
                else:
                    changed = resolved != self.topic
                self.topic = resolved
                if camera_id is not None:
                    self.camera_id = camera_id
                elif changed:
                    # A bare topic: no camera to name the file after, and
                    # the previous camera's name would be wrong.
                    self.camera_id = ""
                if changed:
                    self._last_frame_t = None
                    self._latest_frame = None
                    self._fps = 0.0
                    self.n_rejected = self.n_failed = 0
                    self._discard_samples(f"image topic {resolved}", "from the previous camera")
                    self.log_event(f"Subscribed to {resolved}")
        return f"Subscribed to {self.topic}."

    @contextmanager
    def _capture_paused(self):
        """
        Pause the consumer, drop queued frames, and resume afterwards.

        The consumer detects frames independently of the caller, so a frame
        processed under the old view or target could otherwise land in the db
        after it has been cleared. The consumer's lock is held for the
        duration: a frame it already pulled off the queue is detected under
        the new settings, or not at all.
        """
        was_running = self.consumer.capturing.is_set()
        self.consumer.capturing.clear()
        try:
            with self.consumer.handle_lock:
                self._drain_frame_queues()
                yield
        finally:
            if was_running:
                self.consumer.capturing.set()

    def _drain_frame_queues(self) -> None:
        for q in (self.raw_queue, self.result_queue):
            while True:
                try:
                    q.get_nowait()
                except Empty:
                    break
        with self._lock:
            self._latest_corners = None

    # ------------------------------------------------------------------
    # Target, orientation, samples
    # ------------------------------------------------------------------

    def _discard_samples(self, reason: str, detail: str = "") -> None:
        """Drop every accepted sample after the view, target or source changed."""
        cal = self.calibrator
        n_discarded = len(cal.db)
        cal.db.clear()
        # The next frame defines the image size again (a new camera may
        # deliver another resolution).
        cal.image_size = None
        cal.goodenough = False
        self._invalidate_calibration()
        if n_discarded:
            line = f"{reason}: dropped {n_discarded} sample(s)"
            if detail:
                line = f"{line} {detail}"
            self.log_event(line)

    def _invalidate_calibration(self, reset_view: bool = True) -> None:
        """Make any solved model stale without touching the accepted samples."""
        self.calibrator.calibrated = False
        if reset_view:
            self.current_sample_index = 0
        self._guide_db_len = -1
        self._forward_view_cache = None
        self._forward_view_key = None
        self.forward_view = False
        self.last_export = None
        self._bump_view()

    def set_board(self, n_sq_x, n_sq_y, spacing_mm) -> str:
        """
        Apply an edited LED-grid geometry to the running Calibrator.

        A new square count changes the point grid the detector must find and
        the solver indexes points by, so the samples collected for the old
        grid are dropped. A pitch change alone keeps the same physical
        points, so the samples survive -- only the world scale changes and
        the user re-solves.
        """
        try:
            board = LedGridBoard(
                n_sq_x=int(n_sq_x), n_sq_y=int(n_sq_y), spacing_mm=float(spacing_mm),
            )
        except (TypeError, ValueError):
            board = None
        if board is None or not (
            MIN_SQUARES <= board.n_sq_x <= MAX_SQUARES
            and MIN_SQUARES <= board.n_sq_y <= MAX_SQUARES
            and math.isfinite(board.spacing_mm)
            and board.spacing_mm > 0
        ):
            raise SessionError(
                f"LED grid unchanged: counts must be {MIN_SQUARES}-{MAX_SQUARES} "
                "and spacing above 0."
            )

        cal = self.calibrator
        with self._lock:
            self._require_not_solving()
            old = cal.board
            if board == old:
                return "LED grid unchanged."
            if (board.n_sq_x, board.n_sq_y) == (old.n_sq_x, old.n_sq_y):
                # Same target, new pitch: keep the samples, which still
                # describe the same points; the model must be re-solved.
                cal.board = board
                self._invalidate_calibration(reset_view=False)
                return (
                    f"LED grid spacing set to {board.spacing_mm:g} mm; samples "
                    "kept -- press CALIBRATE to re-solve."
                )

        with self._capture_paused():
            with self._lock:
                self._require_not_solving()
                cal.board = board
                self._discard_samples(
                    f"LED grid {board.n_sq_x} x {board.n_sq_y}, {board.spacing_mm:g} mm",
                    "captured for the previous grid",
                )
        return (
            f"LED grid {board.n_sq_x} x {board.n_sq_y}, {board.spacing_mm:g} mm "
            "spacing: capture a new set."
        )

    def set_pattern(self, pattern: str) -> str:
        """
        Switch between the UV LED grid and a printed checkerboard.

        A different target means different points, so the samples captured
        for the old one are dropped, the same as for a new grid size.
        """
        if pattern not in PATTERNS:
            raise SessionError(f"Unknown target '{pattern}'.")
        cal = self.calibrator
        if pattern == cal.pattern:
            return "Target unchanged."
        with self._capture_paused():
            with self._lock:
                self._require_not_solving()
                cal.pattern = pattern
                self._discard_samples(f"target: {pattern}", "captured for the previous target")
        label = "checkerboard" if pattern == PATTERN_CHESSBOARD else "UV LED grid"
        return f"Detecting a {label}: capture a new set."

    def set_mirror(self, mirrored: bool) -> str:
        """Show the image mirrored or not. Display only, so the samples stay."""
        with self._lock:
            self.mirror = bool(mirrored)
        self._bump_view()
        return f"The image is shown {'mirrored' if mirrored else 'as the camera delivers it'}."

    def delete_sample(self, index: Optional[int] = None) -> str:
        """
        Drop one accepted sample (the browsed one by default).

        A mis-ordered detection yields a plausible corners array that
        is_good_sample (which only sees four numbers) happily accepts, and it
        then poisons the solve; deleting it is the only recovery.
        """
        with self.consumer.handle_lock, self._lock:
            self._require_not_solving()
            cal = self.calibrator
            if not cal.db:
                raise SessionError("No accepted samples to delete.")
            if index is None:
                index = self.current_sample_index
            if not 0 <= index < len(cal.db):
                raise SessionError("No such sample.")
            cal.db.pop(index)
            cal.goodenough, _ = coverage.compute_goodenough(
                cal.db_params(), cal.param_ranges, cal.min_db_size,
            )
            self._invalidate_calibration(reset_view=False)
            self.current_sample_index = min(index, len(cal.db) - 1) if cal.db else 0
            if not cal.db:
                self.view_mode = VIEW_LIVE
            text = f"Deleted sample {index + 1} ({len(cal.db)} left)"
            self.log_event(text)
            return text + "."

    def clear_samples(self) -> str:
        with self._capture_paused():
            with self._lock:
                self._require_not_solving()
                self._discard_samples("cleared")
                self.view_mode = VIEW_LIVE
        return "All samples dropped."

    # ------------------------------------------------------------------
    # View
    # ------------------------------------------------------------------

    def set_view(self, mode=None, step=None, index=None, forward_view=None, hfov=None) -> None:
        with self._lock:
            cal = self.calibrator
            if mode is not None:
                if mode not in (VIEW_LIVE, VIEW_SAMPLE):
                    raise SessionError(f"Unknown view '{mode}'.")
                self.view_mode = mode
            n = len(cal.db)
            if n and step is not None:
                self.current_sample_index = (self.current_sample_index + int(step)) % n
                self.view_mode = VIEW_SAMPLE
            if n and index is not None:
                self.current_sample_index = max(0, min(int(index), n - 1))
                self.view_mode = VIEW_SAMPLE
            if self.view_mode == VIEW_SAMPLE and not n:
                self.view_mode = VIEW_LIVE
            if hfov is not None:
                try:
                    hfov = float(hfov)
                except (TypeError, ValueError):
                    raise SessionError("The FOV must be a number.") from None
                if not math.isfinite(hfov):
                    raise SessionError("The FOV must be a number.")
                self.forward_view_hfov = max(MIN_FORWARD_HFOV, min(MAX_FORWARD_HFOV, hfov))
            if forward_view is not None:
                if forward_view and not self._has_model():
                    raise SessionError("The forward view needs a calibration first.")
                self.forward_view = bool(forward_view)
        self._bump_view()

    def _has_model(self) -> bool:
        cal = self.calibrator
        return bool(cal.calibrated and cal.last_ocam_model is not None)

    # ------------------------------------------------------------------
    # Coverage guide
    # ------------------------------------------------------------------

    def _coverage_guide(self):
        """Position guide, recomputed only when the accepted-sample db changes."""
        n = len(self.calibrator.db)
        if n != self._guide_db_len:
            self._guide_cache = self._compute_coverage_guide()
            self._guide_db_len = n
        return self._guide_cache

    def _compute_coverage_guide(self):
        """
        Where to put the board next, as normalized image coordinates.

        The on-image box, the coverage map and the headline text all draw
        from this, so they cannot disagree. None only once the samples are
        ready (coverage.next_capture_guide).
        """
        cal = self.calibrator
        guide = coverage.next_capture_guide(
            cal.db_params(), cal.db_metrics(), cal.param_ranges, cal.min_db_size,
        )
        if guide is None:
            return None
        return {
            "x": max(0.05, min(0.95, guide["x"])),
            "y": max(0.05, min(0.95, guide["y"])),
            "size": max(0.08, min(0.45, guide["size"])),
            "text": guide["text"],
        }

    def _display_guide(self, guide):
        """The guide as the page shows it: mirrored along with the image."""
        if guide is None or not self.mirror:
            return guide
        return dict(guide, x=1.0 - guide["x"], text=swap_left_right(guide["text"]))

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _bump_view(self) -> None:
        with self._view_cond:
            self._view_version += 1
            self._view_cond.notify_all()

    def wait_for_view(self, seen_version: int, timeout: float) -> int:
        """Block until the image changes past ``seen_version`` (or timeout)."""
        with self._view_cond:
            if self._view_version == seen_version and not self._stop.is_set():
                self._view_cond.wait(timeout)
            return self._view_version

    def render_jpeg(self) -> Tuple[int, bytes]:
        """The current image as JPEG, rendered once per view version."""
        with self._render_lock:
            with self._view_cond:
                version = self._view_version
            if self._render_cache[0] == version and self._render_cache[1] is not None:
                return self._render_cache  # type: ignore[return-value]
            image = self.render()
            ok, buf = cv2.imencode(
                ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
            )
            data = buf.tobytes() if ok else b""
            self._render_cache = (version, data)
            return version, data

    def render(self) -> np.ndarray:
        """The BGR image the browser shows right now."""
        with self._lock:
            cal = self.calibrator
            # Mirrored with the image; the usable region is centred, so
            # mirroring the guide's normalized x is all it takes.
            guide = self._display_guide(self._coverage_guide())
            mirror = self.mirror
            valid_region = cal.valid_region_px()
            forward = self.forward_view and self._has_model()
            if self.view_mode == VIEW_SAMPLE and cal.db:
                self.current_sample_index %= len(cal.db)
                sample = cal.db[self.current_sample_index]
                image, corners = sample.image, sample.corners
            else:
                image, corners = self._latest_frame, self._latest_corners
            maps = self._forward_view_maps() if forward else None
        if image is None:
            return self._placeholder()

        if image.ndim == 2:
            preview = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        else:
            preview = image.copy()
        if maps is not None:
            # Point labels are in raw-image coordinates; the remap would
            # smear them, so the forward view shows the bare image.
            preview = cv2.remap(
                preview, maps[0], maps[1], interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
        # Mirroring is for the eye only: flip the pixels, then draw the
        # overlays at mirrored positions so their text stays readable.
        if mirror:
            preview = cv2.flip(preview, 1)
        if corners is not None and maps is None:
            if mirror:
                corners = np.column_stack([
                    np.asarray(corners, dtype=float)[:, 0],
                    preview.shape[1] - 1 - np.asarray(corners, dtype=float)[:, 1],
                ])
            self._draw_corners(preview, corners)
        if maps is None and guide is not None:
            # The box is placed in sensor coordinates (mirrored with the image
            # above); the forward view's remap would put it somewhere the board
            # isn't.
            preview = self._draw_guide(preview, guide, valid_region)

        if self.stream_max_width and preview.shape[1] > self.stream_max_width:
            scale = self.stream_max_width / float(preview.shape[1])
            size = (self.stream_max_width, max(1, int(round(preview.shape[0] * scale))))
            preview = cv2.resize(preview, size, interpolation=cv2.INTER_AREA)
        return preview

    def _placeholder(self) -> np.ndarray:
        image = np.empty((600, 960, 3), dtype=np.uint8)
        image[:] = BRAND_BLACK_BGR
        if not self.topic:
            text = "No camera selected"
        elif self.capturing or self._last_frame_t is None:
            text = "Waiting for frames"
        else:
            text = "Capture paused"
        (w, _h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)
        cv2.putText(image, text, ((960 - w) // 2, 310), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, BRAND_GREY_BGR, 2, cv2.LINE_AA)
        return image

    @staticmethod
    def _draw_corners(preview: np.ndarray, corners) -> None:
        for idx, (row, col) in enumerate(corners, start=1):
            if not np.isfinite(row) or not np.isfinite(col):
                continue
            center = (int(round(col)), int(round(row)))
            cv2.circle(preview, center, 5, BRAND_SKY_BGR, 1)
            cv2.putText(preview, str(idx), (center[0] + 5, center[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, BRAND_SKY_BGR, 1, cv2.LINE_AA)

    @staticmethod
    def _draw_guide(preview: np.ndarray, guide: dict, valid_region) -> np.ndarray:
        """Overlay the "put the grid here" target box on a BGR preview."""
        h, w = preview.shape[:2]
        x0, y0, x1, y1, cx, cy = guide_box_rect(guide, (w, h), valid_region)
        color = BRAND_ORANGE_BGR
        overlay = preview.copy()
        cv2.rectangle(overlay, (x0, y0), (x1, y1), color, 3)
        cv2.line(overlay, (cx - 18, cy), (cx + 18, cy), color, 2)
        cv2.line(overlay, (cx, cy - 18), (cx, cy + 18), color, 2)
        preview = cv2.addWeighted(overlay, 0.75, preview, 0.25, 0)
        cv2.putText(
            preview, "PUT LED GRID HERE", (max(5, x0), max(22, y0 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA,
        )
        hint = guide["text"]
        if len(hint) > 46:
            hint = hint[:43] + "..."
        cv2.putText(
            preview, hint, (max(5, x0), min(h - 12, y1 + 24)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA,
        )
        return preview

    def _forward_view_maps(self):
        """Return the cached forward-view remap LUT, rebuilding if stale."""
        model = self.calibrator.last_ocam_model
        key = (id(model), round(self.forward_view_hfov, 1))
        if self._forward_view_key != key:
            self._forward_view_cache = ocam_model.build_forward_view_maps(
                model, hfov_deg=self.forward_view_hfov,
            )
            self._forward_view_key = key
        return self._forward_view_cache

    def _view_caption(self) -> str:
        cal = self.calibrator
        suffix = " -- forward view" if self.forward_view and self._has_model() else ""
        if self.view_mode == VIEW_SAMPLE and cal.db:
            index = self.current_sample_index % len(cal.db)
            sample = cal.db[index]
            p_str = ", ".join(f"{v:.2f}" for v in sample.params)
            return f"Sample {index + 1}/{len(cal.db)}   p=[{p_str}]{suffix}"
        if not self.capturing:
            return f"Capture paused{suffix}"
        outcome = self._latest_outcome
        return f"{outcome[:1].upper()}{outcome[1:]}{suffix}"

    # ------------------------------------------------------------------
    # Calibration, plots, export
    # ------------------------------------------------------------------

    def calibrate(self, force: bool = False) -> str:
        """
        Start the solve in the background; poll :meth:`snapshot` for the end.

        Capture is paused first so the sample db cannot change underneath the
        solver; the user can restart it afterwards.
        """
        with self._lock:
            self._require_not_solving()
            cal = self.calibrator
            if not cal.db:
                raise SessionError("No accepted samples yet.")
            if not cal.goodenough and not force:
                raise ConfirmationRequired(
                    "The accepted samples do not yet cover enough X/Y/Size/Skew "
                    "variation. Calibrate anyway? Treat the result as preliminary."
                )
            self.consumer.capturing.clear()
            self._latest_corners = None
            self.solving = True
            self.solve_error = None
            n = len(cal.db)
        threading.Thread(target=self._solve, name="solver", daemon=True).start()
        return f"Solving over {n} samples. This can take a while..."

    def _solve(self) -> None:
        cal = self.calibrator
        try:
            self.consumer.wait_until_idle()
            cal.cal_fromcorners()
            avg = float(np.nanmean(cal.reprojection_err))
            with self._lock:
                self.calibration_id += 1
                self._calibration_summary = {
                    "id": self.calibration_id,
                    "avg_err": avg,
                    "mse": cal.reprojection_mse,
                    "center": [cal.last_ocam_model.xc, cal.last_ocam_model.yc],
                    "image_size": list(cal.image_size),
                    "ss": [float(v) for v in np.ravel(cal.last_ocam_model.ss)],
                    "n_samples": len(cal.db),
                    "per_sample_err": [
                        float(v) for v in np.ravel(cal.reprojection_err)
                    ],
                }
                self.forward_view = False
                self._forward_view_cache = None
                self._forward_view_key = None
                self.last_export = None
                self.log_event(
                    f"Calibrated over {len(cal.db)} samples: "
                    f"mean reprojection error {avg:.3f} px"
                )
        except Exception as exc:  # noqa: BLE001 - the solver raises anything
            with self._lock:
                self.solve_error = str(exc) or exc.__class__.__name__
                cal.calibrated = False
                self.log_event(f"Calibration failed: {self.solve_error}")
        finally:
            with self._lock:
                self.solving = False
            self._bump_view()

    def _plot_inputs(self) -> Tuple[int, dict]:
        """
        Snapshot what the plots need, under the consumer's lock and then ours.

        Called with ``_plots_lock`` held; the figures are drawn after both
        locks are released, from this copy.
        """
        with self.consumer.handle_lock, self._lock:
            cal = self.calibrator
            if not self._has_model() or self.solving:
                raise SessionError("Run CALIBRATE first.")
            Xp_abs, Yp_abs, ima_proc = cal.assemble()
            return self.calibration_id, {
                "ocam_model": cal.last_ocam_model, "RRfin": cal.RRfin,
                "ima_proc": ima_proc, "Xt": cal.Xt.copy(), "Yt": cal.Yt.copy(),
                "Xp_abs": Xp_abs, "Yp_abs": Yp_abs,
                "images": [s.image for s in cal.db], "n_sq_y": cal.board.n_sq_y,
                "errors": [float(v) for v in np.ravel(cal.reprojection_err)],
            }

    def reprojection_errors(self) -> List[float]:
        """Mean reprojection error of each accepted sample, in sample order."""
        with self._lock:
            if not self._has_model():
                return []
            return [float(v) for v in np.ravel(self.calibrator.reprojection_err)]

    def reprojection_sample_png(self, index: int) -> bytes:
        """One sample's reprojection, large and with a close-up of the grid."""
        with self._plots_lock:
            calibration_id, args = self._plot_inputs()
            if not 0 <= index < len(args["ima_proc"]):
                raise SessionError(f"There is no sample {index + 1}.")
            cached_id, cache = self._sample_plot_cache
            if cached_id != calibration_id:
                cache = {}
                self._sample_plot_cache = (calibration_id, cache)
            if index not in cache:
                from ..diagnostics import plots

                kk = args["ima_proc"][index]
                figure = plots.build_reprojection_sample_figure(
                    args["ocam_model"], args["RRfin"], kk, args["Xt"], args["Yt"],
                    args["Xp_abs"], args["Yp_abs"], image=args["images"][index],
                    n_sq_y=args["n_sq_y"], mean_error=args["errors"][index],
                )
                buf = io.BytesIO()
                figure.savefig(buf, format="png", dpi=110)
                cache[index] = buf.getvalue()
            return cache[index]

    def plots(self) -> List[Tuple[str, bytes]]:
        """The diagnostic figures of the current calibration, as PNGs."""
        with self._plots_lock:
            calibration_id, args = self._plot_inputs()
            if self._plots_cache[0] == calibration_id:
                return self._plots_cache[1]
            from ..diagnostics import plots

            figures = plots.build_diagnostic_figures(
                args["ocam_model"], args["RRfin"], args["ima_proc"], args["Xt"],
                args["Yt"], args["Xp_abs"], args["Yp_abs"],
                images=args["images"], n_sq_y=args["n_sq_y"],
            )
            rendered = []
            for title, figure in figures:
                buf = io.BytesIO()
                figure.savefig(buf, format="png", dpi=150)
                rendered.append((title, buf.getvalue()))
            self._plots_cache = (calibration_id, rendered)
            return rendered

    def export(self, filename: Optional[str] = None) -> dict:
        """Write ``calib_results.txt`` into the output directory."""
        name = (filename or "").strip() or default_export_name(self.camera_id)
        if not name.endswith(".txt"):
            name += ".txt"
        if not _SAFE_FILENAME.match(name):
            raise SessionError(
                "Use only letters, digits, '.', '_' and '-' in the file name."
            )
        with self._lock:
            self._require_not_solving()
            if not self._has_model():
                raise SessionError("Run CALIBRATE first.")
            self.output_dir.mkdir(parents=True, exist_ok=True)
            try:
                saved = self.calibrator.export_txt(
                    path=str(self.output_dir / name),
                    camera=f"{self.camera_id or 'unknown'}",
                )
            except Exception as exc:  # noqa: BLE001 - surface any write error
                raise SessionError(f"Export failed: {exc}") from exc
            if saved is None:
                raise SessionError("Export failed: nothing was written.")
            self.last_export = {"name": Path(saved).name, "path": str(saved)}
            self.log_event(f"Exported {saved}")
        if self.on_file_written is not None:
            self.on_file_written(Path(saved))
        return dict(self.last_export)

    def exported_file(self, name: str) -> Path:
        """Path of a file written by :meth:`export`, for downloading."""
        if not _SAFE_FILENAME.match(name or ""):
            raise SessionError("No such file.")
        path = self.output_dir / name
        if not path.is_file():
            raise SessionError("No such file.")
        return path

    # ------------------------------------------------------------------
    # State for the UI
    # ------------------------------------------------------------------

    def snapshot(self) -> Dict:
        """Everything the page shows, as JSON-ready data."""
        with self._lock:
            cal = self.calibrator
            goodenough, progress = coverage.compute_goodenough(
                cal.db_params(), cal.param_ranges, cal.min_db_size,
            )
            n = len(cal.db)
            guide = self._display_guide(self._coverage_guide())
            verdict, action, detail = readiness_text(
                goodenough, progress, n, cal.min_db_size, guide,
            )
            now = time.monotonic()
            if self._last_frame_t is None:
                age = None
            else:
                age = now - self._last_frame_t
            stale = self.capturing and (age is None or age > STALE_AFTER_S)
            if self.solving:
                status = f"Solving over {n} samples..."
            elif not self.topic:
                status = "No camera selected."
            elif stale:
                status = f"No frames on {self.topic} -- is the camera publishing?"
            else:
                state = "Capturing" if self.capturing else "Paused"
                status = (
                    f"{state} on {self.topic} at {self._fps:.1f} fps: {n} accepted, "
                    f"{self.n_rejected} rejected, {self.n_failed} without detection."
                )

            calibrated = self._has_model()
            board = cal.board
            with self._view_cond:
                view_version = self._view_version
            return {
                "status": status,
                "capture": {
                    "running": self.capturing,
                    "topic": self.topic,
                    "fps": round(self._fps, 1),
                    "stale": bool(stale),
                    "frame_age": None if age is None else round(age, 1),
                    "accepted": n,
                    "rejected": self.n_rejected,
                    "failed": self.n_failed,
                    "image_size": list(cal.image_size) if cal.image_size else None,
                },
                "settings": {
                    "n_sq_x": board.n_sq_x,
                    "n_sq_y": board.n_sq_y,
                    "spacing_mm": board.spacing_mm,
                    "pattern": cal.pattern,
                    "mirror": self.mirror,
                },
                "readiness": {
                    "goodenough": bool(goodenough),
                    "verdict": verdict,
                    "action": action,
                    "detail": detail,
                    "min_db_size": cal.min_db_size,
                    "progress": [
                        {"name": name, "lo": float(lo), "hi": float(hi), "p": float(p)}
                        for name, lo, hi, p in (progress or [
                            (name, 0.0, 0.0, 0.0) for name in coverage.PARAM_NAMES
                        ])
                    ],
                },
                "samples": [
                    {"x": float(1.0 - s.params[0] if self.mirror else s.params[0]),
                     "y": float(s.params[1]),
                     "size": float(s.params[2]), "skew": float(s.params[3])}
                    for s in cal.db
                ],
                "guide": guide,
                "view": {
                    "mode": self.view_mode if n else VIEW_LIVE,
                    "index": self.current_sample_index if n else None,
                    "caption": self._view_caption(),
                    "forward_view": bool(self.forward_view and calibrated),
                    "hfov": self.forward_view_hfov,
                    "version": view_version,
                },
                "calibration": {
                    "solving": self.solving,
                    "calibrated": calibrated,
                    "error": self.solve_error,
                    "summary": self._calibration_summary if calibrated else None,
                    "default_name": default_export_name(self.camera_id),
                    "last_export": self.last_export,
                    "output_dir": str(self.output_dir),
                },
            }
