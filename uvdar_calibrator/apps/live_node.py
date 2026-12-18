"""
Live ROS 2 image subscriber.

Mirrors the shape of ROS image_pipeline's ``CalibrationNode``, simplified for
monocular-only use and adapted to hand frames to the web session
(:mod:`uvdar_calibrator.apps.session`) instead of a cv2.imshow loop:

- ``CalibrationSubscriberNode`` subscribes to a ``sensor_msgs/Image``
  topic and pushes each grayscale frame onto *two* independent
  :class:`~uvdar_calibrator.apps.frames.BufferQueue`\\ s: ``preview_queue``
  (always the freshest frame, for the live camera view) and ``raw_queue``
  (feeds detection through
  :class:`~uvdar_calibrator.apps.frames.FrameConsumerThread`).
- ``rclpy.spin`` runs on a background :class:`SpinThread`; the HTTP server
  owns the main thread.

The camera preview and detection used to share one throttled queue, so the
live view could only update as fast as ``handle_frame`` completed.
``preview_queue`` decouples "what the camera sees right now" from "how often
we attempt to add a calibration sample". ``max_dimension`` additionally
shrinks frames (uniformly, preserving aspect ratio) before detection to reduce
that cost directly, since a non-uniform resize would distort the calibration
geometry.

There is deliberately no ``SetCameraInfo`` upload here:
``sensor_msgs/CameraInfo`` distortion models have no slot for the OCamCalib
polynomial, so results are persisted as ``calib_results.txt`` instead.
"""

from __future__ import annotations

from queue import Queue
import threading
from typing import List, Optional, Sequence, Tuple

import cv2
import cv_bridge
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
import sensor_msgs.msg

from .frames import BufferQueue, DEFAULT_RATE_HZ, FrameConsumerThread
from ..engine.detection import mirror_horizontal

__all__ = [
    "BufferQueue",
    "CalibrationSubscriberNode",
    "DEFAULT_RATE_HZ",
    "FrameConsumerThread",
    "SpinThread",
    "image_topics",
    "split_ros_args",
]


class SpinThread(threading.Thread):
    """Run ``rclpy.spin(node)`` in the background; the web server owns the main thread."""

    def __init__(self, node: Node):
        super().__init__(name="rclpy-spin", daemon=True)
        self.node = node

    def run(self):
        try:
            rclpy.spin(self.node)
        except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
            pass
        except rclpy.exceptions.InvalidHandle:
            pass


class CalibrationSubscriberNode(Node):
    """Subscribe to a sensor_msgs/Image topic and queue grayscale frames."""

    def __init__(
        self,
        raw_queue: Queue,
        preview_queue: Queue,
        image_topic: Optional[str] = "image",
        max_dimension: Optional[int] = None,
        mirror: bool = False,
    ):
        super().__init__("uvdar_cameracalibrator")
        self.raw_queue = raw_queue
        self.preview_queue = preview_queue
        self.max_dimension = int(max_dimension) if max_dimension else None
        # Flip incoming frames left-right. Applied in mkgray(), before the
        # frame reaches either queue, so the preview, the detection and the
        # stored sample all describe the same view.
        self.mirror = bool(mirror)
        self.bridge = cv_bridge.CvBridge()
        self._sub = None
        if image_topic:
            self.subscribe(image_topic)

    def subscribe(self, image_topic: str) -> str:
        """(Re)subscribe to ``image_topic``; returns the resolved topic name."""
        if self._sub is not None:
            self.destroy_subscription(self._sub)
        # Sensor-data QoS (BEST_EFFORT) matches both BEST_EFFORT and RELIABLE
        # publishers. A plain depth int means RELIABLE, which silently fails to
        # match the BEST_EFFORT drivers most cameras use -- no frames, no error.
        self._sub = self.create_subscription(
            sensor_msgs.msg.Image, image_topic, self._on_image,
            qos_profile_sensor_data,
        )
        self.get_logger().info(f"Subscribed to {self._sub.topic_name}")
        return self._sub.topic_name

    def unsubscribe(self) -> None:
        """Stop receiving images until the next ``subscribe``."""
        if self._sub is not None:
            self.destroy_subscription(self._sub)
            self._sub = None

    @property
    def resolved_topic(self) -> str:
        return self._sub.topic_name if self._sub is not None else "image"

    def set_mirror(self, enabled: bool) -> None:
        """
        Turn the left-right flip of incoming frames on or off, at runtime.

        Read by ``mkgray`` on the ROS callback thread; a bool assignment is
        atomic under the GIL, so no lock is needed. Frames already in flight
        keep the orientation they arrived with -- the next frame defines the
        new one.
        """
        enabled = bool(enabled)
        if enabled == self.mirror:
            return
        self.mirror = enabled
        self.get_logger().info(
            f"Incoming frames are now {'mirrored' if enabled else 'not mirrored'}"
        )

    def _on_image(self, msg: sensor_msgs.msg.Image) -> None:
        try:
            gray = self.mkgray(msg)
        except Exception as exc:
            self.get_logger().warning(f"Could not convert image message: {exc}")
            return
        # preview_queue is unthrottled so the live view stays responsive
        # regardless of detection cost or --rate_hz; raw_queue feeds the
        # throttled FrameConsumerThread as before.
        self.preview_queue.put(gray)
        self.raw_queue.put(gray)

    def mkgray(self, msg: sensor_msgs.msg.Image) -> np.ndarray:
        """
        Convert an Image message into an 8-bit 1-channel monochrome image.

        Ported from upstream camera_calibration's ``Calibrator.mkgray`` --
        handles 16-bit and floating-point encodings robustly, not just mono8.
        If ``max_dimension`` is set, uniformly downscales (same factor on
        both axes, so aspect ratio -- and therefore calibration geometry --
        is preserved) so the longer side doesn't exceed it, reducing
        detection cost on high-resolution cameras.

        If ``mirror`` is set, the frame is flipped left-right before it is
        returned, so a driver that delivers a mirrored image is handled the
        same way everywhere downstream.
        """
        # as cv_bridge automatically scales, we need to remove that behavior
        if self.bridge.encoding_to_dtype_with_channels(msg.encoding)[0] in ["uint16", "int16"]:
            mono16 = self.bridge.imgmsg_to_cv2(msg, "16UC1")
            gray = np.array(np.clip(mono16, 0, 255), dtype=np.uint8)
        elif "FC1" in msg.encoding:
            # floating point image handling
            img = self.bridge.imgmsg_to_cv2(msg, "passthrough")
            _, max_val, _, _ = cv2.minMaxLoc(img)
            if max_val > 0:
                scale = 255.0 / max_val
                gray = (img * scale).astype(np.uint8)
            else:
                gray = img.astype(np.uint8)
        else:
            gray = self.bridge.imgmsg_to_cv2(msg, "mono8")

        if self.max_dimension is not None:
            height, width = gray.shape[:2]
            longest = max(height, width)
            if longest > self.max_dimension:
                scale = self.max_dimension / float(longest)
                new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
                gray = cv2.resize(gray, new_size, interpolation=cv2.INTER_AREA)

        if self.mirror:
            # Flip before the frame reaches the queues: the preview, the
            # detection and the stored sample must all describe the same
            # view, and a uniform resize commutes with the flip, so doing
            # it last is cheapest.
            gray = mirror_horizontal(gray)

        return gray


def image_topics(node: Node) -> List[str]:
    """Every ``sensor_msgs/Image`` topic currently visible in the ROS graph."""
    return sorted(
        name for name, types in node.get_topic_names_and_types()
        if "sensor_msgs/msg/Image" in types
    )


def split_ros_args(argv: Sequence[str]) -> Tuple[List[str], Optional[List[str]]]:
    """
    Split argv into (app args, args for rclpy.init).

    Everything from ``--ros-args`` on goes to rclpy, and bare ``name:=value``
    remap tokens are accepted anywhere (upstream cameracalibrator style).
    """
    argv = list(argv)
    ros_args: List[str] = []
    if "--ros-args" in argv:
        i = argv.index("--ros-args")
        ros_args = argv[i:]
        argv = argv[:i]

    app_args: List[str] = []
    remaps: List[str] = []
    for arg in argv:
        if ":=" in arg and not arg.startswith("-"):
            remaps.append(arg)
        else:
            app_args.append(arg)

    if remaps:
        if not ros_args:
            ros_args = ["--ros-args"]
        for remap in remaps:
            ros_args += ["-r", remap]

    return app_args, (ros_args if ros_args else None)
