"""
Frame plumbing shared by the ROS node and the web session, free of ROS.

- :class:`BufferQueue` keeps only the freshest frames (upstream
  camera_calibration's ``BufferQueue``).
- :class:`FrameConsumerThread` pulls frames off ``raw_queue`` -- throttled to
  at most ``rate_hz`` calls per second, since consecutive live frames are
  near-duplicates that would pay full detection cost only to be rejected by
  ``is_good_sample`` -- and feeds them to
  :meth:`~uvdar_calibrator.engine.calibrator.Calibrator.handle_frame`, pushing
  each result onto ``result_queue``.

Kept apart from :mod:`.live_node` so the session controller and its tests
need neither rclpy nor cv_bridge.
"""

from __future__ import annotations

from queue import Empty, Queue
import threading
import time

from ..engine.calibrator import Calibrator

DEFAULT_RATE_HZ = 2.0


class BufferQueue(Queue):
    """
    Queue that discards the oldest element when full.

    Same behavior as upstream camera_calibration's ``BufferQueue``: the
    consumer always sees the freshest frames instead of an ever-growing
    backlog.
    """

    def put(self, item, *args, **kwargs):
        with self.mutex:
            if self.maxsize > 0 and self._qsize() == self.maxsize:
                self._get()
            self._put(item)
            self.unfinished_tasks += 1
            self.not_empty.notify()


class FrameConsumerThread(threading.Thread):
    """
    Pull raw frames off a queue and run them through the Calibrator.

    Processing is throttled to at most ``rate_hz`` ``handle_frame`` calls
    per second (frames arriving faster are dropped before paying any
    detection cost). Each processed frame's ``FrameResult`` is pushed,
    together with the frame itself, onto ``result_queue``.
    """

    def __init__(
        self,
        raw_queue: Queue,
        result_queue: Queue,
        calibrator: Calibrator,
        rate_hz: float = DEFAULT_RATE_HZ,
    ):
        super().__init__(name="frame-consumer", daemon=True)
        self.raw_queue = raw_queue
        self.result_queue = result_queue
        #: Swapped by the session for a new camera; only while handle_lock
        #: is held, so no frame is detected half under the old one.
        self.calibrator = calibrator
        self.min_period = (1.0 / float(rate_hz)) if rate_hz > 0 else 0.0

        #: Cleared to pause capture (frames are still received but dropped).
        self.capturing = threading.Event()
        self.capturing.set()
        #: Held while handle_frame runs; lets callers wait out an in-flight
        #: frame before changing what it would be detected against.
        self.handle_lock = threading.Lock()

        self._stop_event = threading.Event()
        self._last_processed = 0.0
        self._seq = 0

    def stop(self):
        self._stop_event.set()

    def wait_until_idle(self):
        """Block until no handle_frame call is in flight."""
        with self.handle_lock:
            pass

    def run(self):
        while not self._stop_event.is_set():
            try:
                gray = self.raw_queue.get(timeout=0.1)
            except Empty:
                continue
            if not self.capturing.is_set():
                continue

            now = time.monotonic()
            if now - self._last_processed < self.min_period:
                continue  # throttle: drop frames arriving faster than rate_hz
            self._last_processed = now

            self._seq += 1
            with self.handle_lock:
                # Re-checked under the lock: a pause that waited for this lock
                # must not see a frame from before it slip through.
                if not self.capturing.is_set():
                    continue
                result = self.calibrator.handle_frame(gray, f"live_frame_{self._seq:05d}")
            self.result_queue.put((result, gray))
