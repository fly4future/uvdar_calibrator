"""Check that the live node hands on frames exactly as the driver delivers them.

"Mirror image" is display only (see ``test/test_mirror.py``): uvdar runs on the
driver's image, so the frames that reach detection and the solve must never be
flipped. This drives the actual ROS node.

Run: PYTHONPATH=.:$PYTHONPATH python test/test_live_mirror.py
"""

from pathlib import Path
import inspect
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
import sensor_msgs.msg  # noqa: E402

from uvdar_calibrator.apps.live_node import (  # noqa: E402
    BufferQueue,
    CalibrationSubscriberNode,
)


def _image_msg(array: np.ndarray) -> sensor_msgs.msg.Image:
    """A mono8 Image message carrying ``array``."""
    msg = sensor_msgs.msg.Image()
    msg.height, msg.width = array.shape[:2]
    msg.encoding = "mono8"
    msg.is_bigendian = 0
    msg.step = array.shape[1]
    msg.data = array.tobytes()
    return msg


def test_live_node_never_flips_frames():
    """The node has no mirror switch and keeps the frame's orientation."""
    params = inspect.signature(CalibrationSubscriberNode.__init__).parameters
    assert "mirror" not in params, "the live node can still mirror frames"
    assert not hasattr(CalibrationSubscriberNode, "set_mirror")

    rclpy.init()
    node = None
    try:
        node = CalibrationSubscriberNode(
            BufferQueue(maxsize=1), BufferQueue(maxsize=1), image_topic="image",
        )
        frame = np.zeros((4, 6), dtype=np.uint8)
        frame[:, 0] = 255
        gray = node.mkgray(_image_msg(frame))
        assert np.array_equal(gray, frame), "the frame was changed"
    finally:
        if node is not None:
            node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass
    print("ok: the live node hands on the frames as delivered")


if __name__ == "__main__":
    test_live_node_never_flips_frames()
    print("all checks passed")
