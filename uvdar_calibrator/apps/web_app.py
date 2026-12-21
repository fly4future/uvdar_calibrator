"""
The calibrator's web app: the Docker images' entry point.

One process serves the whole workflow to a browser, so the robot needs
neither a monitor nor a keyboard (and no X forwarding)::

    python3 -m uvdar_calibrator.apps.web_app            # then open http://<robot>:8080

It starts the zenoh router and a ROS 2 node, offers the detected cameras
(starting the only one right away), runs the chosen camera's driver in a
detached tmux session, and serves the live calibration: the camera image with
the detected grid and the "put the grid here" box as an MJPEG stream, the
readiness bars, coverage map and frame counts as JSON polled by the page, and
CALIBRATE / diagnostic plots / export as plain requests. The result is saved
on the robot (the output directory) and downloaded by the browser.

The page and its controls live in ``apps/static/``; all calibration behavior
lives in :class:`~uvdar_calibrator.apps.session.CalibrationSession` and the
engine, never in the HTTP layer.
"""

from __future__ import annotations

import argparse
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from typing import List, Optional, Sequence
from urllib.parse import parse_qs, unquote, urlparse

from . import camera_wizard as cw
from .frames import DEFAULT_RATE_HZ
from .session import CalibrationSession, SessionError
from ..diagnostics.descriptions import PLOT_DESCRIPTIONS
from ..engine import coverage
from ..engine.board import LedGridBoard
from ..engine.calibrator import Calibrator, CalibratorConfig
from ..engine.detection import PATTERNS, PREVIEW_DIR_NAME

STATIC_DIR = Path(__file__).resolve().parent / "static"

DEFAULT_PORT = 8080
DEFAULT_STREAM_FPS = 10.0
# A live session has no natural stopping point, so without a cap accepted
# samples' full-resolution images would accumulate unbounded over a
# long-running capture. Generous headroom over what a real calibration needs
# (a few dozen at most) while still bounding memory growth.
DEFAULT_MAX_ACCEPTED_SAMPLES = 300


# ---------------------------------------------------------------------------
# Background processes: the zenoh router and the camera driver
# ---------------------------------------------------------------------------


class RouterProcess:
    """``rmw_zenohd``, which every ROS node in the container talks through."""

    def __init__(self):
        self.proc: Optional[subprocess.Popen] = None
        self.lines: deque = deque(maxlen=200)

    def start(self, port: int = 7447, wait_s: float = 10.0) -> None:
        """Start the router and wait until it accepts connections.

        A node that comes up first only warns and connects later, but its
        first discovery is then delayed, so the wait is worth a few seconds.
        """
        if shutil.which("ros2") is None:
            self.lines.append("ros2 not found; not starting the zenoh router")
            return
        self.proc = subprocess.Popen(
            ["ros2", "run", "rmw_zenoh_cpp", "rmw_zenohd"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            start_new_session=True,
        )
        threading.Thread(target=self._read, name="zenohd-log", daemon=True).start()
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline and self.proc.poll() is None:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    return
            except OSError:
                time.sleep(0.2)

    def _read(self) -> None:
        for line in self.proc.stdout:
            self.lines.append(line.rstrip())
        self.lines.append(f"(router exited with {self.proc.wait()})")

    def stop(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        try:
            os.killpg(self.proc.pid, signal.SIGINT)
            self.proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except OSError:
                pass

    def log(self) -> str:
        return "\n".join(self.lines)


class CameraManager:
    """The detected cameras and the one whose driver is running."""

    def __init__(self, session: CalibrationSession, repo_root: Path, suffix: str = "front"):
        self.session = session
        self.config_root = Path(repo_root) / "config"
        self.suffix = suffix
        self.detections = None
        self.active: Optional[dict] = None
        self.message = "Looking for cameras..."
        self.busy = False
        self._lock = threading.Lock()

    def scan(self) -> None:
        with self._lock:
            self.busy = True
            try:
                self.detections = cw.detect_cameras(
                    sysfs_root=os.environ.get("SYSFS_ROOT", cw.DEFAULT_SYSFS_ROOT),
                    dt_prefix=os.environ.get("FIRMWARE_DT_PREFIX", cw.DEFAULT_DT_PREFIX),
                )
            finally:
                self.busy = False
            if self.active is None:
                count = sum(len(d.devices) for d in self.detections.values())
                self.message = (
                    f"{count} camera(s) found." if count
                    else "No camera detected. Connect one and scan again, or enter "
                         "its identifier."
                )

    def autostart(self, camera: str = "auto", device: Optional[str] = None) -> None:
        """Start the camera if the choice is unique; otherwise leave it to the user."""
        self.scan()
        found, reason = cw.choose_camera(self.detections, camera, device)
        if found is None:
            if device or camera != "auto":
                self.message = f"Could not start the requested camera: {reason}."
            # Otherwise scan() already says how many there are to choose from.
            return
        self.start(found.kind, found.identifier, self.suffix)

    def start(self, kind: str, identifier: str, suffix: Optional[str] = None) -> str:
        identifier = (identifier or "").strip()
        if kind not in ("libcamera", "basler"):
            raise SessionError(f"Unknown camera type '{kind}'.")
        if not identifier:
            raise SessionError("The camera identifier cannot be empty.")
        suffix = (suffix or self.suffix or "front").strip()
        if not suffix.replace("_", "").isalnum():
            raise SessionError("The topic suffix may contain only letters, digits and '_'.")
        with self._lock:
            self.busy = True
            try:
                known = self.detections[kind].devices if self.detections else []
                device = next(
                    (d for d in known if d.identifier == identifier),
                    cw.CameraDevice(kind, identifier, identifier),
                )
                self.message = f"Starting the {kind} driver for {device.label}..."
                prepared = cw.prepare_camera(self.config_root, device, suffix=suffix)
                try:
                    cw.start_session(prepared)
                except RuntimeError as exc:
                    self.active = None
                    self.message = str(exc)
                    raise SessionError(str(exc)) from exc
                self.active = {
                    "kind": kind, "identifier": identifier, "label": device.label,
                    "topic": prepared.topic,
                    "detected": any(d.identifier == identifier for d in known),
                }
            finally:
                self.busy = False
        self.session.set_topic(prepared.topic, camera_id=identifier, new_source=True)
        self.session.set_capture(True)
        # The top bar already names the running camera; the dialog needs no
        # message for it.
        self.message = ""
        return f"{kind} camera {device.label} running; publishing {prepared.topic}."

    def stop(self) -> str:
        with self._lock:
            cw.stop_session()
            self.active = None
            self.message = "Camera driver stopped."
        self.session.set_capture(False)
        self.session.release_topic()
        return self.message

    def snapshot(self) -> dict:
        detections = []
        for kind, det in (self.detections or {}).items():
            detections.append({
                "kind": kind,
                "error": det.error,
                "devices": [
                    {"identifier": d.identifier, "label": d.label, "detail": d.detail}
                    for d in det.devices
                ],
            })
        return {
            "detections": detections,
            "scanned": self.detections is not None,
            "active": self.active,
            "driver_running": bool(self.active) and cw.session_running(),
            "message": self.message,
            "busy": self.busy,
            "suffix": self.suffix,
        }


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


class WebApp:
    """What the request handlers need, in one place."""

    def __init__(
        self,
        session: CalibrationSession,
        cameras: Optional[CameraManager] = None,
        router: Optional[RouterProcess] = None,
        stream_fps: float = DEFAULT_STREAM_FPS,
    ):
        self.session = session
        self.cameras = cameras
        self.router = router
        self.stream_fps = float(stream_fps)
        self.node = None
        self.ros_error: Optional[str] = None
        self.server: Optional[ThreadingHTTPServer] = None
        self.quit_requested = threading.Event()

    def topics(self) -> List[str]:
        if self.node is None:
            return []
        from .live_node import image_topics

        return image_topics(self.node)

    def request_quit(self) -> None:
        self.quit_requested.set()
        if self.server is not None:
            threading.Thread(target=self.server.shutdown, daemon=True).start()


class Handler(BaseHTTPRequestHandler):
    """Routes requests to :class:`WebApp`; holds no state of its own."""

    protocol_version = "HTTP/1.1"
    server_version = "uvdar_calibrator"
    app: WebApp  # set on a subclass by make_server

    def log_message(self, format, *args):  # noqa: A002 - BaseHTTPRequestHandler API
        pass  # one line per 0.5 s poll would bury everything else in the log

    # -- helpers --------------------------------------------------------

    def _send(self, status, body: bytes, content_type: str, headers=None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, data, status=HTTPStatus.OK) -> None:
        self._send(status, json.dumps(data).encode("utf-8"), "application/json")

    def _error(self, message: str, status=HTTPStatus.BAD_REQUEST, **extra) -> None:
        self._json({"ok": False, "error": message, **extra}, status)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        data = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        return data

    # -- GET ------------------------------------------------------------

    def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler API
        url = urlparse(self.path)
        query = parse_qs(url.query)
        path = url.path
        app = self.app
        try:
            if path == "/" or path == "/index.html":
                return self._static("index.html")
            if path.startswith("/static/"):
                return self._static(path[len("/static/"):])
            if path == "/api/state":
                return self._state(query)
            if path == "/stream.mjpg":
                return self._stream()
            if path == "/frame.jpg":
                _version, jpeg = app.session.render_jpeg()
                return self._send(HTTPStatus.OK, jpeg, "image/jpeg")
            if path == "/api/topics":
                return self._json({"topics": app.topics()})
            if path == "/api/logs":
                return self._logs()
            if path == "/api/plots":
                figures = app.session.plots()
                cid = app.session.calibration_id
                return self._json({
                    "plots": [
                        {
                            "title": title,
                            "url": f"/api/plots/{i}.png?c={cid}",
                            "description": PLOT_DESCRIPTIONS.get(title),
                        }
                        for i, (title, _png) in enumerate(figures)
                    ],
                    # One large view per sample, rendered when first asked for.
                    "samples": [
                        {
                            "label": str(i + 1),
                            "url": f"/api/plots/sample/{i}.png?c={cid}",
                            "error": err,
                        }
                        for i, err in enumerate(app.session.reprojection_errors())
                    ],
                })
            if path.startswith("/api/plots/sample/") and path.endswith(".png"):
                try:
                    index = int(path[len("/api/plots/sample/"):-len(".png")])
                except ValueError:
                    return self._error("No such sample.", HTTPStatus.NOT_FOUND)
                png = app.session.reprojection_sample_png(index)
                return self._send(HTTPStatus.OK, png, "image/png")
            if path.startswith("/api/plots/") and path.endswith(".png"):
                figures = app.session.plots()
                index = int(path[len("/api/plots/"):-len(".png")])
                if not 0 <= index < len(figures):
                    return self._error("No such plot.", HTTPStatus.NOT_FOUND)
                return self._send(HTTPStatus.OK, figures[index][1], "image/png")
            if path.startswith("/files/"):
                name = unquote(path[len("/files/"):])
                data = app.session.exported_file(name).read_bytes()
                return self._send(
                    HTTPStatus.OK, data, "text/plain; charset=utf-8",
                    {"Content-Disposition": f'attachment; filename="{name}"'},
                )
            return self._error("Not found.", HTTPStatus.NOT_FOUND)
        except SessionError as exc:
            return self._error(str(exc), exc.status)
        except (BrokenPipeError, ConnectionResetError):
            return None
        except Exception as exc:  # noqa: BLE001 - answer, rather than drop the connection
            traceback.print_exc()
            return self._error(
                f"Internal error: {type(exc).__name__}: {exc}",
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def _static(self, name: str) -> None:
        path = (STATIC_DIR / name).resolve()
        if STATIC_DIR.resolve() not in path.parents or not path.is_file():
            return self._error("Not found.", HTTPStatus.NOT_FOUND)
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type.endswith("javascript"):
            content_type += "; charset=utf-8"
        return self._send(HTTPStatus.OK, path.read_bytes(), content_type)

    def _state(self, query) -> None:
        app = self.app
        state = app.session.snapshot()
        state["cameras"] = app.cameras.snapshot() if app.cameras else None
        state["ros"] = {"ready": app.node is not None, "error": app.ros_error}
        self._json(state)

    def _logs(self) -> None:
        app = self.app
        parts = []
        if app.cameras is not None:
            parts.append(cw.session_log())
        if app.router is not None:
            parts.append("===== zenoh router =====\n" + app.router.log())
        if app.ros_error:
            parts.append("===== ROS =====\n" + app.ros_error)
        self._send(
            HTTPStatus.OK, "\n\n".join(parts).encode("utf-8"), "text/plain; charset=utf-8",
        )

    def _stream(self) -> None:
        """
        MJPEG: a new part whenever the image changes, at most ``stream_fps``.

        Each connection renders nothing itself beyond the session's shared
        per-version cache, so several open browsers cost one render. A slow
        link paces itself: the next frame is only taken once the previous one
        has been written, and frames in between are skipped.
        """
        app = self.app
        session = app.session
        self.close_connection = True
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        min_period = 1.0 / app.stream_fps if app.stream_fps > 0 else 0.0
        seen = -1
        last_sent = 0.0
        try:
            self.wfile.write(b"--frame\r\n")
            while not session.stopped and not app.quit_requested.is_set():
                # The timeout re-sends the current image now and then, which
                # is also how a closed browser tab is noticed.
                session.wait_for_view(seen, timeout=2.0)
                delay = last_sent + min_period - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                seen, jpeg = session.render_jpeg()
                self.wfile.write(
                    b"Content-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n--frame\r\n"
                )
                self.wfile.flush()
                last_sent = time.monotonic()
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            pass

    # -- POST -----------------------------------------------------------

    def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler API
        path = urlparse(self.path).path
        try:
            body = self._body()
        except ValueError as exc:
            return self._error(f"Bad request: {exc}")
        action = self._ACTIONS.get(path)
        if action is None:
            return self._error("Not found.", HTTPStatus.NOT_FOUND)
        try:
            result = action(self.app, body)
        except SessionError as exc:
            confirm = exc.status == HTTPStatus.CONFLICT
            return self._error(str(exc), exc.status, confirm=confirm)
        except (KeyError, TypeError, ValueError) as exc:
            return self._error(f"Bad request: {exc}")
        except Exception as exc:  # noqa: BLE001 - answer, rather than drop the connection
            traceback.print_exc()
            return self._error(
                f"Internal error: {type(exc).__name__}: {exc}",
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
        if isinstance(result, dict):
            return self._json({"ok": True, **result})
        return self._json({"ok": True, "message": result or ""})

    _ACTIONS = {
        "/api/capture": lambda app, b: app.session.set_capture(
            bool(b["running"]), b.get("topic")),
        "/api/settings/board": lambda app, b: app.session.set_board(
            b["n_sq_x"], b["n_sq_y"], b["spacing_mm"]),
        "/api/settings/pattern": lambda app, b: app.session.set_pattern(b["pattern"]),
        "/api/settings/mirror": lambda app, b: app.session.set_mirror(bool(b["mirror"])),
        "/api/view": lambda app, b: app.session.set_view(
            mode=b.get("mode"), step=b.get("step"), index=b.get("index"),
            forward_view=b.get("forward_view"), hfov=b.get("hfov")),
        "/api/samples/delete": lambda app, b: app.session.delete_sample(b.get("index")),
        "/api/samples/clear": lambda app, b: app.session.clear_samples(),
        "/api/calibrate": lambda app, b: app.session.calibrate(force=bool(b.get("force"))),
        "/api/export": lambda app, b: app.session.export(b.get("filename")),
        "/api/cameras/scan": lambda app, b: _require_cameras(app).scan(),
        "/api/cameras/start": lambda app, b: _require_cameras(app).start(
            b["kind"], b["identifier"], b.get("suffix")),
        "/api/cameras/stop": lambda app, b: _require_cameras(app).stop(),
        "/api/quit": lambda app, b: app.request_quit(),
    }


def _require_cameras(app: WebApp) -> CameraManager:
    if app.cameras is None:
        raise SessionError("Camera management is off (started with --topic).")
    return app.cameras


def make_server(app: WebApp, host: str, port: int) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"app": app})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    app.server = server
    return server


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------


def start_ros(app: WebApp, ros_args, max_dimension: Optional[int]) -> None:
    """Bring up rclpy and the subscriber node; failures are shown on the page."""
    try:
        import rclpy

        from .live_node import CalibrationSubscriberNode, SpinThread

        rclpy.init(args=ros_args)
        node = CalibrationSubscriberNode(
            app.session.raw_queue, app.session.preview_queue,
            image_topic=None, max_dimension=max_dimension,
        )
        SpinThread(node).start()
        app.session.attach_source(node)
        app.node = node
    except Exception as exc:  # noqa: BLE001 - report anything, keep serving
        app.ros_error = f"ROS 2 could not start: {exc}"
        print(app.ros_error, file=sys.stderr)


def stop_ros(app: WebApp) -> None:
    if app.node is None:
        return
    try:
        import rclpy

        app.node.destroy_node()
        rclpy.shutdown()
    except Exception:  # noqa: BLE001 - best effort on the way out
        pass


def _local_addresses() -> List[str]:
    addresses = []
    try:
        out = subprocess.run(
            ["hostname", "-I"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, timeout=2, check=False,
        ).stdout
        addresses = [a for a in out.split() if "." in a and not a.startswith("172.17.")]
    except (OSError, subprocess.SubprocessError):
        pass
    return addresses or [socket.gethostname()]


def _default_output_dir() -> str:
    env = os.environ.get("OUTPUT_DIR")
    if env:
        return env
    if Path(cw.DEFAULT_OUTPUT_DIR).is_dir():
        return cw.DEFAULT_OUTPUT_DIR
    return "calibration_output"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python3 -m uvdar_calibrator.apps.web_app",
        description=(
            "Web app for OCamCalib-style calibration of a UV camera against an "
            "LED grid. Open http://<robot>:PORT in a browser."
        ),
    )
    g = p.add_argument_group("web server")
    g.add_argument("--host", default="0.0.0.0",
                   help="Address to listen on. Default: all interfaces.")
    g.add_argument("--port", type=int, default=DEFAULT_PORT,
                   help=f"Port to listen on. Default: {DEFAULT_PORT}.")
    g.add_argument("--stream_fps", type=float, default=DEFAULT_STREAM_FPS,
                   help=(
                       "Most camera images per second sent to each browser. Lower "
                       f"it on a slow link. Default: {DEFAULT_STREAM_FPS:g}."
                   ))
    g.add_argument("--stream_max_width", type=int, default=1280,
                   help="Downscale the streamed image to this width. Default: 1280.")

    g = p.add_argument_group("camera")
    g.add_argument("--camera", choices=("auto", "libcamera", "basler"), default="auto",
                   help="Camera family to start. Default: auto (the only one found).")
    g.add_argument("--device", default=None,
                   help=(
                       "Camera to start: serial number (Basler) or device-tree path "
                       "(libcamera). Also configures a camera the probe cannot see."
                   ))
    g.add_argument("--suffix", default="front",
                   help="libcamera image-topic suffix. Default: front.")
    g.add_argument("--no-autostart", dest="autostart", action="store_false",
                   help="Do not start a camera on launch, even if only one is found.")
    g.add_argument("--topic", default=None,
                   help=(
                       "Calibrate from this image topic instead of starting a camera "
                       "driver (the camera is already publishing)."
                   ))
    g.add_argument("--no-router", dest="router", action="store_false",
                   help="Do not start a zenoh router (one is already running).")
    g.add_argument("--repo-root", default=None,
                   help="Repository root holding config/ (default: detected).")

    g = p.add_argument_group("calibration")
    g.add_argument("--n_sq_x", type=int, default=6,
                   help="Squares along x direction. Default: 6.")
    g.add_argument("--n_sq_y", type=int, default=4,
                   help="Squares along y direction. Default: 4.")
    g.add_argument("--spacing_mm", type=float, default=50.0,
                   help="Grid spacing in millimeters. Default: 50.")
    g.add_argument("--pattern", choices=PATTERNS, default=PATTERNS[0],
                   help=(
                       "Calibration target: the UV LED grid, or a printed "
                       "checkerboard whose inner corners match the grid size. "
                       f"Can be switched on the page. Default: {PATTERNS[0]}."
                   ))
    g.add_argument("--taylor_order", type=int, default=4,
                   help="Polynomial degree. Default: 4.")
    g.add_argument("--refine", action=argparse.BooleanOptionalAction, default=True,
                   help=(
                       "Finish each solve with a nonlinear refinement of the "
                       "board poses, center, affine terms and polynomial "
                       "(OCamCalib's Calibration Refinement). Default: on."
                   ))
    g.add_argument("--output_dir", default=None,
                   help=(
                       "Folder for calib_results*.txt and previews. Default: "
                       "$OUTPUT_DIR, else /calibration_output if it exists, else "
                       "./calibration_output."
                   ))
    g.add_argument("--rate_hz", type=float, default=DEFAULT_RATE_HZ,
                   help=(
                       "Maximum frame-processing rate. Frames arriving faster are "
                       "dropped before detection; consecutive live frames are "
                       f"near-duplicates anyway. Default: {DEFAULT_RATE_HZ}."
                   ))
    g.add_argument("--fov_radius_frac", type=float, default=None,
                   help=(
                       "Radius of the camera's usable image circle, as a fraction of "
                       "min(width, height)/2, centered on the frame. Default: the "
                       "full rectangular frame is usable."
                   ))
    g.add_argument("--max_dimension", type=int, default=None,
                   help=(
                       "Downscale incoming frames (uniformly) so the longer side "
                       "doesn't exceed this many pixels, before detection. Default: "
                       "no downscaling."
                   ))
    g.add_argument("--max_accepted_samples", type=int,
                   default=DEFAULT_MAX_ACCEPTED_SAMPLES,
                   help=(
                       "Hard cap on accepted samples, bounding memory over a long "
                       f"capture. Default: {DEFAULT_MAX_ACCEPTED_SAMPLES}."
                   ))
    g.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True,
                   help=(
                       "Show the camera image mirrored (flipped left-right) on the "
                       "page, so moving the target in front of the camera feels "
                       "natural. Display only: detection, calibration and the "
                       "exported file always use the image as the camera delivers "
                       "it. Can be switched on the page. Default: on."
                   ))
    g.add_argument("--sample_threshold", type=float,
                   default=coverage.DEFAULT_SAMPLE_THRESHOLD,
                   help=(
                       "Minimum range-normalized L1 distance in [x, y, size, skew] "
                       "between a candidate and every accepted sample. Default: "
                       f"{coverage.DEFAULT_SAMPLE_THRESHOLD}."
                   ))
    g.add_argument("--param_ranges", type=float, nargs=4,
                   metavar=("X", "Y", "SIZE", "SKEW"), default=None,
                   help=(
                       "Per-axis span the accepted samples must cover for each "
                       "readiness bar to reach 100%%. SIZE especially is rig-dependent. "
                       "Default: "
                       f"{' '.join(str(v) for v in coverage.DEFAULT_PARAM_RANGES)}."
                   ))
    g.add_argument("--min_db_size", type=int, default=coverage.DEFAULT_MIN_DB_SIZE,
                   help=(
                       "Minimum accepted samples before calibration is ready, ANDed "
                       f"with full range coverage. Default: {coverage.DEFAULT_MIN_DB_SIZE}."
                   ))
    return p


def build_session(args: argparse.Namespace) -> CalibrationSession:
    output_dir = args.output_dir or _default_output_dir()
    board = LedGridBoard(n_sq_x=args.n_sq_x, n_sq_y=args.n_sq_y, spacing_mm=args.spacing_mm)
    config_kwargs = {}
    if args.param_ranges is not None:
        config_kwargs["param_ranges"] = tuple(args.param_ranges)
    config = CalibratorConfig(
        taylor_order=args.taylor_order,
        pattern=args.pattern,
        preview_dir=str(Path(output_dir) / PREVIEW_DIR_NAME),
        # A live stream produces an endless supply of detected-but-rejected
        # near-duplicates; only write preview files for accepted samples.
        save_previews_for_rejected=False,
        fov_radius_frac=args.fov_radius_frac,
        max_accepted_samples=args.max_accepted_samples,
        sample_threshold=args.sample_threshold,
        min_db_size=args.min_db_size,
        refine=args.refine,
        **config_kwargs,
    )
    return CalibrationSession(
        Calibrator(board, config),
        rate_hz=args.rate_hz,
        output_dir=output_dir,
        mirror=args.mirror,
        stream_max_width=args.stream_max_width,
        on_file_written=lambda _path: cw.fix_output_ownership(Path(output_dir)),
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    from .live_node import split_ros_args

    app_args, ros_args = split_ros_args(sys.argv[1:] if argv is None else argv)
    args = build_arg_parser().parse_args(app_args)
    repo_root = Path(args.repo_root) if args.repo_root else cw.default_repo_root()

    # Every ROS process here talks through zenoh: the driver sessions export
    # the same, and rclpy reads it when it loads the middleware.
    os.environ.setdefault("RMW_IMPLEMENTATION", "rmw_zenoh_cpp")

    session = build_session(args)
    router = None
    if args.router and os.environ["RMW_IMPLEMENTATION"] == "rmw_zenoh_cpp":
        router = RouterProcess()
        router.start()
    cameras = None if args.topic else CameraManager(session, repo_root, suffix=args.suffix)
    app = WebApp(session, cameras=cameras, router=router, stream_fps=args.stream_fps)

    try:
        server = make_server(app, args.host, args.port)
    except OSError as exc:
        print(f"ERROR: cannot listen on {args.host}:{args.port}: {exc}", file=sys.stderr)
        if router is not None:
            router.stop()
        return 1

    def _terminate(_signum, _frame):
        app.request_quit()

    signal.signal(signal.SIGTERM, _terminate)
    signal.signal(signal.SIGINT, _terminate)

    session.start()
    start_ros(app, ros_args, args.max_dimension)

    def _first_source():
        try:
            if args.topic:
                session.set_capture(True, args.topic)
            elif cameras is not None and args.autostart:
                cameras.autostart(args.camera, args.device)
            elif cameras is not None:
                cameras.scan()
        except SessionError as exc:
            if cameras is not None:
                cameras.message = str(exc)
            print(f"Camera start failed: {exc}", file=sys.stderr)

    threading.Thread(target=_first_source, name="camera-autostart", daemon=True).start()

    urls = ", ".join(f"http://{a}:{args.port}" for a in _local_addresses())
    print(f"UVDAR calibrator running. Open {urls} in a browser.", flush=True)
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        print("Shutting down...", flush=True)
        server.server_close()
        if cameras is not None:
            cw.stop_session()
        session.stop()
        stop_ros(app)
        if router is not None:
            router.stop()
        cw.fix_output_ownership(session.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
