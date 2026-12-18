"""Camera setup: find the cameras, fill a camera's config, run its driver.

Used by the web app (:mod:`uvdar_calibrator.apps.web_app`), which offers the
detected cameras in the browser; also usable standalone to see what is
attached::

    python -m uvdar_calibrator.apps.camera_wizard --list

The per-camera templates under ``config/<type>/`` stay the source of truth
for driver parameters; this module only decides *which* camera is being
configured and fills the values a template cannot know: the serial number,
the device-tree path and the image-topic suffix. The driver then runs in a
detached tmux session (``tmux -L f4f attach -t uvdar_calibrator`` inside the
container to look at it), whose output the web app shows.

Detection is deliberately conservative. It can identify a *device* and its
driver, never the lens in front of it, so when the choice is not unique
:func:`choose_camera` refuses instead of guessing and the user picks --
calibrating the wrong camera leaves no visible trace except a model that is
subtly wrong.
"""

from dataclasses import dataclass
from pathlib import Path
import argparse
import os
import re
import shutil
import subprocess
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

DEFAULT_SYSFS_ROOT = "/sys"
DEFAULT_DT_PREFIX = "/sys/firmware/devicetree"
DEFAULT_OUTPUT_DIR = "/calibration_output"

#: The detached tmux session the camera driver runs in.
TMUX_SOCKET = "f4f"
TMUX_SESSION = "uvdar_calibrator"

# Placeholder the libcamera session template uses; the wizard substitutes it.
_PLACEHOLDER_SUFFIX = "__DRIVER_SUFFIX__"


@dataclass(frozen=True)
class CameraDevice:
    """One physical camera found on this machine."""

    kind: str
    identifier: str
    label: str
    detail: str = ""


@dataclass
class Detection:
    """What one camera family's probe found (and why it found nothing)."""

    kind: str
    devices: List[CameraDevice]
    error: Optional[str] = None


@dataclass(frozen=True)
class PreparedCamera:
    """Generated configs for one camera, plus the topic its driver publishes."""

    kind: str
    camera_id: str
    config_dir: Path
    driver_config: Path
    calib_config: Optional[Path]
    session: Path
    topic: str


@dataclass(frozen=True)
class _DtNode:
    """A device-tree node seen through one of the sysfs views."""

    cls: str
    dev: str
    path: str
    compat: str


# ---------------------------------------------------------------------------
# libcamera: sensors are the device-tree nodes that appear both as an i2c
# client (the sensor chip) and as a media/video node (its v4l2 subdev).
# ---------------------------------------------------------------------------


def _scan_dt_nodes(sysfs_root: str, dt_prefix: str) -> List[_DtNode]:
    """Collect device-tree nodes visible through sysfs, without resolving models."""
    root = Path(sysfs_root)
    prefix = str(Path(dt_prefix).resolve())
    entries: List[_DtNode] = []
    seen = set()
    patterns = (
        ("bus/i2c/devices/*", "i2c"),
        ("class/video4linux/*", "media"),
        ("class/media/*", "media"),
    )
    for pattern, cls in patterns:
        for dev in sorted(root.glob(pattern)):
            node = None
            for candidate in (dev / "of_node", dev / "device" / "of_node"):
                if candidate.is_symlink():
                    node = candidate
                    break
            if node is None:
                continue
            target = str(node.resolve())
            if not target.startswith(prefix + os.sep):
                continue
            path = target[len(prefix):]
            compat = ""
            try:
                raw = (node / "compatible").read_bytes()
                compat = raw.replace(b"\0", b" ").decode("utf-8", "replace").strip()
            except OSError:
                pass
            key = (cls, dev.name, path)
            if key in seen:
                continue
            seen.add(key)
            entries.append(_DtNode(cls, dev.name, path, compat))
    return entries


def _sensor_devices(entries: Sequence[_DtNode]) -> List[Tuple[str, str, str]]:
    """Reduce sysfs entries to sensors; falls back to every node when none pair up."""
    sensors = [
        node for node in entries
        if node.cls == "i2c" and any(
            other.path == node.path and other.cls == "media" for other in entries
        )
    ]
    if not sensors:
        sensors = list(entries)
    unique = {(node.dev, node.path, node.compat) for node in sensors}
    return sorted(unique)


def list_libcamera_devices(
    sysfs_root: str = DEFAULT_SYSFS_ROOT,
    dt_prefix: str = DEFAULT_DT_PREFIX,
) -> List[CameraDevice]:
    """Find libcamera sensors via the kernel device tree."""
    devices: Dict[str, CameraDevice] = {}
    for dev, path, compat in _sensor_devices(_scan_dt_nodes(sysfs_root, dt_prefix)):
        if path in devices:
            continue
        detail = f"sysfs {dev}" + (f" [{compat}]" if compat else "")
        devices[path] = CameraDevice("libcamera", path, path, detail)
    return list(devices.values())


# ---------------------------------------------------------------------------
# Basler: the serial number is the stable identity, and pypylon knows how to
# enumerate devices without opening them.
# ---------------------------------------------------------------------------


def _pypylon_enumerate() -> List[Tuple[str, str, str]]:
    """Return ``(serial, model, user_id)`` for every camera pypylon can see."""
    from pypylon import pylon

    rows = []
    for dev in pylon.TlFactory.GetInstance().EnumerateDevices():
        user = dev.GetUserDefinedName() if dev.IsUserDefinedNameAvailable() else ""
        rows.append((dev.GetSerialNumber(), dev.GetModelName(), user))
    return rows


def list_basler_devices(
    enumerate_fn: Optional[Callable[[], Sequence[Tuple[str, str, str]]]] = None,
) -> Tuple[List[CameraDevice], Optional[str]]:
    """Find Basler cameras, returning ``(devices, error_reason)``."""
    if enumerate_fn is None:
        enumerate_fn = _pypylon_enumerate
    try:
        rows = list(enumerate_fn())
    except ImportError as exc:
        return [], f"pypylon is not installed ({exc})"
    except Exception as exc:  # noqa: BLE001 - the SDK raises its own types
        return [], str(exc) or exc.__class__.__name__

    devices = []
    for row in rows:
        serial, model, user = (list(row) + ["", "", ""])[:3]
        if not serial:
            continue
        label = f"{serial} {model}".strip()
        if user:
            label += f" (user id: {user})"
        devices.append(CameraDevice("basler", serial, label))
    return devices, None


# ---------------------------------------------------------------------------
# Detection and selection
# ---------------------------------------------------------------------------


def detect_cameras(
    sysfs_root: str = DEFAULT_SYSFS_ROOT,
    dt_prefix: str = DEFAULT_DT_PREFIX,
    basler_enumerate_fn: Optional[Callable[[], Sequence[Tuple[str, str, str]]]] = None,
) -> Dict[str, Detection]:
    """Probe every known camera family. Probing never modifies anything."""
    basler_devices, basler_error = list_basler_devices(basler_enumerate_fn)
    return {
        "libcamera": Detection("libcamera", list_libcamera_devices(sysfs_root, dt_prefix)),
        "basler": Detection("basler", basler_devices, basler_error),
    }


def resolve_kind(
    detections: Dict[str, Detection], requested: str = "auto",
) -> Tuple[Optional[str], Optional[str]]:
    """Pick the camera family; returns ``(kind, error)`` (``None`` means "ask")."""
    if requested and requested != "auto":
        if requested not in detections:
            known = ", ".join(sorted(detections))
            return None, f"unknown camera type '{requested}' (known: {known})"
        return requested, None

    kinds = [kind for kind, det in detections.items() if det.devices]
    if len(kinds) == 1:
        return kinds[0], None
    if len(kinds) > 1:
        return None, (
            f"cameras of more than one type detected ({', '.join(sorted(kinds))}); "
            "pass --camera"
        )
    return None, None


def resolve_device(
    kind: str,
    devices: Sequence[CameraDevice],
    requested: Optional[str],
    allow_unlisted: bool = False,
) -> Tuple[Optional[CameraDevice], Optional[str]]:
    """Pick one device; returns ``(device, error)`` (``None`` means "ask")."""
    if requested:
        for device in devices:
            if device.identifier == requested:
                return device, None
        if allow_unlisted:
            return CameraDevice(kind, requested, requested), None
        found = ", ".join(device.identifier for device in devices) or "none"
        return None, f"no {kind} camera with identifier '{requested}' (found: {found})"

    if len(devices) == 1:
        return devices[0], None
    if len(devices) > 1:
        return None, f"{len(devices)} {kind} cameras detected; pass --device <identifier>"
    return None, None


def kind_for_device(
    detections: Dict[str, Detection], identifier: str,
) -> Optional[str]:
    """Camera family that lists ``identifier``; ``None`` if none or several.

    Lets an explicit device select the family ("auto" with a serial), which is
    what somebody who knows the serial and has two camera kinds plugged in
    expects. It is not a guess: the identifier belongs to exactly one family.
    """
    kinds = [
        kind for kind, det in detections.items()
        if any(device.identifier == identifier for device in det.devices)
    ]
    return kinds[0] if len(kinds) == 1 else None


# ---------------------------------------------------------------------------
# Config materialisation (same files the tmuxinator sessions read)
# ---------------------------------------------------------------------------


def _copy_template(path: Path) -> None:
    template = path.with_name(path.name + ".template")
    if not template.is_file():
        raise FileNotFoundError(f"template not found: {template}")
    shutil.copyfile(template, path)


def _set_yaml_value(path: Path, key: str, value: str) -> None:
    """Replace the value of the first ``key:`` line, keeping indentation/comment."""
    pattern = re.compile(
        r"^(?P<pre>\s*" + re.escape(key) + r"\s*:\s*)"
        r"(?P<val>\"[^\"]*\"|'[^']*'|[^\s#]+)(?P<post>.*)$"
    )
    lines = path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        match = pattern.match(line)
        if match:
            lines[index] = match.group("pre") + value + match.group("post")
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return
    raise KeyError(f"key '{key}' not found in {path}")


def _get_yaml_value(path: Path, key: str) -> str:
    """Read a scalar ``key:`` value, stripping quotes and trailing comments."""
    pattern = re.compile(r"^\s*" + re.escape(key) + r"\s*:\s*(?P<rest>.*)$")
    for line in path.read_text(encoding="utf-8").splitlines():
        match = pattern.match(line)
        if not match:
            continue
        value = match.group("rest").split("#", 1)[0].strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        return value
    return ""


def _fill_session(path: Path, replacements: Dict[str, str]) -> None:
    text = path.read_text(encoding="utf-8")
    for placeholder, value in replacements.items():
        if placeholder not in text:
            raise KeyError(f"placeholder {placeholder} not found in {path}")
        text = text.replace(placeholder, value)
    path.write_text(text, encoding="utf-8")


def libcamera_image_topic(suffix: str) -> str:
    """Topic ``mrs_libcamera_driver`` publishes for ``uav_name:=uvdar_calibrator``."""
    return f"/uvdar_calibrator/rpi_camera_{suffix}/image_raw"


def prepare_libcamera(
    config_root: Path, device: CameraDevice, suffix: str = "front",
) -> PreparedCamera:
    """Write the libcamera driver + calibration + session configs."""
    config_dir = Path(config_root) / "libcamera"
    custom_cfg = config_dir / "camera_custom_config.yaml"
    calib_cfg = config_dir / "camera_calib.yaml"
    session = config_dir / "session.yaml"

    _copy_template(custom_cfg)
    _copy_template(calib_cfg)
    _copy_template(session)

    topic = libcamera_image_topic(suffix)
    _set_yaml_value(custom_cfg, "camera_name", f'"{device.identifier}"')
    _set_yaml_value(calib_cfg, "camera_name", device.identifier)
    _fill_session(session, {_PLACEHOLDER_SUFFIX: suffix})
    return PreparedCamera(
        "libcamera", device.identifier, config_dir, custom_cfg, calib_cfg, session, topic,
    )


def prepare_basler(config_root: Path, device: CameraDevice) -> PreparedCamera:
    """Write the Basler driver + session configs."""
    config_dir = Path(config_root) / "basler"
    camera_cfg = config_dir / "camera.yaml"
    session = config_dir / "session.yaml"

    _copy_template(camera_cfg)
    _copy_template(session)

    _set_yaml_value(camera_cfg, "device_user_id", '""')
    _set_yaml_value(camera_cfg, "device_serial_number", f'"{device.identifier}"')

    camera_id = _get_yaml_value(camera_cfg, "camera_id") or "uvdar_calibrator"
    node_name = _get_yaml_value(camera_cfg, "node_name") or "camera"
    topic = f"/{camera_id}/{node_name}/image_raw"
    return PreparedCamera(
        "basler", device.identifier, config_dir, camera_cfg, None, session, topic,
    )


# ---------------------------------------------------------------------------
# Selection without prompting
# ---------------------------------------------------------------------------


def choose_camera(
    detections: Dict[str, Detection],
    camera: str = "auto",
    device: Optional[str] = None,
) -> Tuple[Optional[CameraDevice], Optional[str]]:
    """
    Pick the camera to configure, or say why the choice is not unique.

    Returns ``(device, None)`` or ``(None, reason)``. An explicit ``device``
    may name a camera the probe cannot see (a GigE Basler without host
    networking) and, with ``camera`` left on auto, selects the family that
    lists it.
    """
    requested_kind = camera or "auto"
    if device and requested_kind == "auto":
        requested_kind = kind_for_device(detections, device) or requested_kind

    kind, error = resolve_kind(detections, requested_kind)
    if kind is None:
        return None, error or "no cameras detected"

    found, error = resolve_device(
        kind, detections[kind].devices, device, allow_unlisted=bool(device),
    )
    if found is None:
        return None, error or (
            f"no {kind} camera detected; connect the camera or enter its identifier"
        )
    if not found.identifier:
        return None, "the camera identifier cannot be empty"
    return found, None


def prepare_camera(
    config_root: Path, device: CameraDevice, suffix: str = "front",
) -> PreparedCamera:
    """Write the configs for ``device`` from its family's templates."""
    if device.kind == "libcamera":
        return prepare_libcamera(config_root, device, suffix=suffix)
    if device.kind == "basler":
        return prepare_basler(config_root, device)
    raise ValueError(f"unknown camera type '{device.kind}'")


def format_detections(detections: Dict[str, Detection]) -> str:
    """Human-readable summary of a probe result."""
    lines = ["Detected cameras:"]
    for kind, det in detections.items():
        if det.devices:
            for device in det.devices:
                detail = f"  ({device.detail})" if device.detail else ""
                lines.append(f"  {kind}: {device.label}{detail}")
        else:
            reason = f"  ({det.error})" if det.error else ""
            lines.append(f"  {kind}: none detected{reason}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The driver session
# ---------------------------------------------------------------------------


def _tmux(*args: str, timeout: float = 10.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["tmux", "-L", TMUX_SOCKET, *args],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        timeout=timeout, check=False,
    )


def stop_session() -> None:
    """Kill the driver session, if any (stopping the camera driver)."""
    try:
        _tmux("kill-session", "-t", TMUX_SESSION)
    except (OSError, subprocess.SubprocessError):
        pass


def session_running() -> bool:
    try:
        return _tmux("has-session", "-t", TMUX_SESSION).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def start_session(prepared: PreparedCamera) -> None:
    """
    Start ``prepared``'s driver in a fresh detached tmux session.

    Raises ``RuntimeError`` with tmuxinator's own message if it fails. The
    session files expect to run from ``config/`` (they refer to
    ``$PWD/<type>/...``).
    """
    stop_session()
    try:
        done = subprocess.run(
            ["tmuxinator", "start", "-p", str(prepared.session), "--no-attach"],
            cwd=str(prepared.config_dir.parent),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            timeout=60, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"could not run tmuxinator: {exc}") from exc
    if done.returncode != 0 or not session_running():
        raise RuntimeError(
            "the camera driver session did not start: "
            + (done.stdout.strip() or f"tmuxinator exited with {done.returncode}")
        )


def session_log(lines: int = 200) -> str:
    """The recent output of every window of the driver session."""
    try:
        listed = _tmux("list-windows", "-t", TMUX_SESSION, "-F", "#{window_name}")
    except (OSError, subprocess.SubprocessError) as exc:
        return f"(tmux unavailable: {exc})"
    if listed.returncode != 0:
        return "(the camera driver is not running)"
    parts = []
    for name in listed.stdout.split():
        pane = _tmux(
            "capture-pane", "-p", "-J", "-S", f"-{int(lines)}",
            "-t", f"{TMUX_SESSION}:{name}",
        )
        text = pane.stdout.rstrip() if pane.returncode == 0 else pane.stderr.strip()
        parts.append(f"===== {name} =====\n{text}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Files written as root
# ---------------------------------------------------------------------------


def _env_id(name: str, fallback: int) -> int:
    """Integer value of an environment variable, or ``fallback``."""
    raw = os.environ.get(name, "").strip()
    try:
        return int(raw) if raw else fallback
    except ValueError:
        return fallback


def fix_output_ownership(output_dir: Optional[Path] = None) -> None:
    """Hand root-created files to the host user (containers run as root).

    The container is root because it needs device access, so anything
    written into the mounted output directory is root-owned on the host.
    ``HOST_UID``/``HOST_GID`` say who it belongs to; without them the owner
    of the mounted directory is used. A no-op anywhere but Linux, where this
    problem exists.
    """
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        return
    target = Path(output_dir or os.environ.get("OUTPUT_DIR", DEFAULT_OUTPUT_DIR))
    try:
        stat_result = target.stat()
    except OSError:
        return
    uid = _env_id("HOST_UID", stat_result.st_uid)
    gid = _env_id("HOST_GID", stat_result.st_gid)
    if uid == 0:
        return
    for path in (target, *target.rglob("*")):
        try:
            if path.lstat().st_uid != 0:
                continue
            os.chown(path, uid, gid, follow_symlinks=False)
        except OSError:
            continue


def default_repo_root() -> Path:
    """The checkout holding ``config/`` (source tree first, then the cwd)."""
    candidates = [Path(__file__).resolve().parents[2], Path.cwd()]
    for candidate in candidates:
        if (candidate / "config").is_dir():
            return candidate
    return candidates[0]


def main(argv: Optional[Sequence[str]] = None) -> int:
    """List the attached cameras; choosing one happens in the web app."""
    parser = argparse.ArgumentParser(
        prog="python3 -m uvdar_calibrator.apps.camera_wizard",
        description="List the cameras the calibrator can see.",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="Print the detected cameras and exit (the default).",
    )
    parser.parse_args(argv)
    detections = detect_cameras(
        sysfs_root=os.environ.get("SYSFS_ROOT", DEFAULT_SYSFS_ROOT),
        dt_prefix=os.environ.get("FIRMWARE_DT_PREFIX", DEFAULT_DT_PREFIX),
    )
    print(format_detections(detections))
    return 0


if __name__ == "__main__":
    sys.exit(main())
