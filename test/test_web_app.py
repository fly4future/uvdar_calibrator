"""
The web app end to end over HTTP, without ROS.

Frames from ``example_images/`` are pushed straight into the session's
queues (where the ROS subscriber would put them), and everything else is the
real thing: the HTTP server, the session, the consumer thread and the solver.
Covers what the page relies on: the state JSON, the image stream, every
action's success and refusal, and that a calibration can be computed,
exported and downloaded.

Run: python3 test/test_web_app.py
"""

from http.client import HTTPConnection
import json
from pathlib import Path
import sys
import tempfile
import threading
import time

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uvdar_calibrator.apps import web_app  # noqa: E402
from uvdar_calibrator.engine.detection import find_image_files  # noqa: E402

IMAGE_DIR = Path(__file__).resolve().parents[1] / "example_images"


class _Source:
    """Stands in for the ROS subscriber node."""

    def subscribe(self, topic):
        return topic if topic.startswith("/") else "/" + topic

    def unsubscribe(self):
        pass


class _Server:
    def __init__(self, output_dir):
        args = web_app.build_arg_parser().parse_args([
            "--output_dir", output_dir, "--rate_hz", "0", "--min_db_size", "10",
        ])
        self.session = web_app.build_session(args)
        self.app = web_app.WebApp(self.session, cameras=None, stream_fps=20)
        self.server = web_app.make_server(self.app, "127.0.0.1", 0)
        self.port = self.server.server_address[1]
        self.session.start()
        self.session.attach_source(_Source())
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def request(self, method, path, body=None):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=30)
        payload = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json"} if payload else {}
        conn.request(method, path, body=payload, headers=headers)
        response = conn.getresponse()
        data = response.read()
        conn.close()
        return response.status, response.getheader("Content-Type", ""), data

    def get_json(self, path):
        status, _ctype, data = self.request("GET", path)
        return status, json.loads(data)

    def post(self, path, body=None):
        status, _ctype, data = self.request("POST", path, body or {})
        return status, json.loads(data)

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.session.stop()


def _feed(server, frames, want_samples, timeout=120.0):
    """Push frames until ``want_samples`` are accepted (or every frame was seen)."""
    session = server.session
    deadline = time.monotonic() + timeout
    for frame in frames:
        session.preview_queue.put(frame)
        session.raw_queue.put(frame)
        # Wait for the consumer to take it, so no frame is overwritten unseen.
        while not session.raw_queue.empty() and time.monotonic() < deadline:
            time.sleep(0.01)
        if len(session.calibrator.db) >= want_samples:
            break
    time.sleep(0.5)  # let the result pump catch up


def test_web_app_flow():
    frames = [cv2.imread(f, cv2.IMREAD_GRAYSCALE) for f in find_image_files(str(IMAGE_DIR))]
    assert frames, f"no example images in {IMAGE_DIR}"

    with tempfile.TemporaryDirectory() as tmp:
        server = _Server(tmp)
        try:
            # The page and its assets.
            status, ctype, body = server.request("GET", "/")
            assert status == 200 and "text/html" in ctype and b"/static/app.js" in body
            for asset in ("app.js", "style.css"):
                status, _ctype, _body = server.request("GET", f"/static/{asset}")
                assert status == 200, asset
            status, _ctype, _body = server.request("GET", "/static/../session.py")
            assert status == 404, "a path outside static/ was served"

            # Before any camera: a placeholder image, capture refused.
            status, ctype, jpeg = server.request("GET", "/frame.jpg")
            assert status == 200 and ctype == "image/jpeg" and jpeg[:2] == b"\xff\xd8"
            status, data = server.post("/api/capture", {"running": True})
            assert status == 400 and "camera" in data["error"], data

            status, data = server.post("/api/capture", {"running": True, "topic": "image"})
            assert status == 200, data
            _feed(server, frames, want_samples=12)

            status, state = server.get_json("/api/state")
            assert status == 200
            assert state["capture"]["topic"] == "/image", state["capture"]
            n = state["capture"]["accepted"]
            assert n >= 3, f"only {n} samples accepted"
            assert len(state["samples"]) == n
            names = [p["name"] for p in state["readiness"]["progress"]]
            assert names == ["X", "Y", "Size", "Skew"], names
            assert "log" not in state, "the page no longer shows a sample log"

            # The stream starts with a JPEG part.
            conn = HTTPConnection("127.0.0.1", server.port, timeout=10)
            conn.request("GET", "/stream.mjpg")
            response = conn.getresponse()
            assert "multipart/x-mixed-replace" in response.getheader("Content-Type")
            head = response.read(400)
            conn.close()
            assert b"Content-Type: image/jpeg" in head, head[:100]

            # Refusals carry a message (and a confirm flag where asked for).
            status, data = server.post("/api/settings/board",
                                       {"n_sq_x": 0, "n_sq_y": 4, "spacing_mm": 50})
            assert status == 400 and "unchanged" in data["error"], data
            status, data = server.post("/api/settings/pattern", {"pattern": "nope"})
            assert status == 400, data
            status, data = server.post("/api/export", {})
            assert status == 400 and "CALIBRATE" in data["error"], data
            status, data = server.post("/api/nope", {})
            assert status == 404, data

            # Browsing and deleting one sample.
            status, _data = server.post("/api/view", {"index": 0})
            assert status == 200
            _status, state = server.get_json("/api/state")
            assert state["view"]["mode"] == "sample" and state["view"]["index"] == 0
            status, data = server.post("/api/samples/delete", {"index": 0})
            assert status == 200, data
            _status, state = server.get_json("/api/state")
            assert state["capture"]["accepted"] == n - 1

            # Not ready, so CALIBRATE asks first; then solve with force.
            if not state["readiness"]["goodenough"]:
                status, data = server.post("/api/calibrate", {})
                assert status == 409 and data["confirm"] is True, data
            status, data = server.post("/api/calibrate", {"force": True})
            assert status == 200, data
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                _status, state = server.get_json("/api/state")
                if not state["calibration"]["solving"]:
                    break
                time.sleep(0.5)
            cal = state["calibration"]
            assert cal["error"] is None and cal["calibrated"], cal
            assert cal["summary"]["avg_err"] < 1.0, cal["summary"]
            assert state["capture"]["running"] is False, "capture kept running during the solve"

            # The mirror is display only: switching it keeps samples and model.
            status, data = server.post("/api/settings/mirror", {"mirror": False})
            assert status == 200, data
            _status, state = server.get_json("/api/state")
            assert state["capture"]["accepted"] == n - 1, state["capture"]
            assert state["calibration"]["calibrated"], "the mirror dropped the calibration"
            status, data = server.post("/api/settings/mirror", {"mirror": True})
            assert status == 200, data

            status, data = server.post("/api/view", {"forward_view": True})
            assert status == 200, data
            status, ctype, jpeg = server.request("GET", "/frame.jpg")
            assert status == 200 and jpeg[:2] == b"\xff\xd8"

            _status, data = server.get_json("/api/plots")
            assert [p["title"] for p in data["plots"]] == [
                "Reprojection", "Error analysis", "Projection function", "Extrinsics",
            ], data
            # Every plot carries a description to print under it.
            for plot in data["plots"]:
                assert isinstance(plot["description"], str) and plot["description"], plot
            # One large reprojection view per sample, rendered on demand.
            samples = data["samples"]
            assert len(samples) == len(server.session.calibrator.db), samples
            status, ctype, png = server.request("GET", samples[-1]["url"])
            assert status == 200 and ctype == "image/png" and png[:4] == b"\x89PNG"
            status, _ctype, _body = server.request("GET", "/api/plots/sample/999.png")
            assert status == 400, status
            status, ctype, png = server.request("GET", data["plots"][0]["url"])
            assert status == 200 and ctype == "image/png" and png[:4] == b"\x89PNG"

            status, data = server.post("/api/export", {"filename": "../escape.txt"})
            assert status == 400, data
            status, data = server.post("/api/export", {"filename": "rig_a"})
            assert status == 200 and data["name"] == "rig_a.txt", data
            assert (Path(tmp) / "rig_a.txt").is_file()
            status, ctype, text = server.request("GET", "/files/rig_a.txt")
            assert status == 200 and b"#polynomial coefficients" in text, text[:200]
            lines = [line for line in text.decode().splitlines() if line]
            assert sum(not line.startswith("#") for line in lines) == 5, text
            assert f"#samples: {n - 1} " in text.decode(), text  # one was deleted
            status, _ctype, _text = server.request("GET", "/files/..%2Fetc%2Fpasswd")
            assert status == 400
            print(
                f"ok: web flow -- {n} samples, solved at "
                f"{cal['summary']['avg_err']:.3f} px, plots, export and download"
            )
        finally:
            server.close()


def test_new_camera_on_the_same_topic_starts_over():
    """Two cameras of one family publish on one topic; samples must not carry over."""
    import numpy as np

    from uvdar_calibrator.engine.calibrator import Sample

    with tempfile.TemporaryDirectory() as tmp:
        server = _Server(tmp)
        try:
            session = server.session
            session.set_topic("/cam/image_raw", camera_id="a", new_source=True)
            cal = session.calibrator
            cal.image_size = (960, 600)
            cal.db.append(Sample(
                params=[0.3, 0.3, 0.2, 0.0], image=np.zeros((600, 960), np.uint8),
                corners=np.zeros((cal.board.n_points, 2)), image_path="a",
            ))
            session.set_topic("/cam/image_raw", camera_id="a")
            assert len(cal.db) == 1, "re-subscribing the same camera dropped its samples"
            session.set_topic("/cam/image_raw", camera_id="a", new_source=True)
            assert len(cal.db) == 1, "restarting the same camera dropped its samples"
            # Stopping the camera forgets the topic but keeps the samples,
            # and starting it again continues them.
            session.release_topic()
            state = session.snapshot()
            assert state["capture"]["topic"] == "" and not state["capture"]["running"]
            assert len(cal.db) == 1, "stopping the camera dropped its samples"
            session.set_topic("/cam/image_raw", camera_id="a", new_source=True)
            assert len(cal.db) == 1, "starting the stopped camera again dropped its samples"

            session.set_topic("/cam/image_raw", camera_id="b", new_source=True)
            assert not cal.db, "the previous camera's samples survived"
            assert cal.image_size is None, "the previous camera's image size survived"
            assert session.snapshot()["calibration"]["default_name"] == "calib_results_b.txt"

            # A bare topic has no camera to name the file after: not camera b.
            session.set_topic("/other/image_raw")
            assert session.snapshot()["calibration"]["default_name"] == "calib_results.txt"
        finally:
            server.close()
    print("ok: another camera starts a new sample set, even on the same topic; a restart keeps it")


if __name__ == "__main__":
    test_new_camera_on_the_same_topic_starts_over()
    test_web_app_flow()
    print("all checks passed")
