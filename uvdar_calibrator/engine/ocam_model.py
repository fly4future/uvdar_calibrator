"""
OCamCalib (Scaramuzza) omnidirectional camera model and solver math.

Faithful, minimally refactored port of the MATLAB toolbox
ctu-mrs/OCamCalib_UVDAR (itself a UV-LED-grid fork of Scaramuzza's
OCamCalib). This module is pure math over ``(Xt, Yt, Xp_abs, Yp_abs,
xc, yc, ...)`` arrays -- it has no knowledge of "samples", "goodness",
or GUI state, exactly like ``cv2.calibrateCamera`` is pure math with no
knowledge of why those particular corners were chosen.

Conventions (load-bearing -- do not "fix"):

- ``ima_proc`` holds MATLAB-style **1-based** image numbers; ``idx()``
  converts to a 0-based Python/numpy index wherever an array is touched.
- Detected marker points are stored ``[row, col]`` (``Xp_abs`` = row,
  ``Yp_abs`` = col) -- the reverse of OpenCV's usual ``[x, y]``.
- Board points ``Xt``/``Yt`` are generated x-major, y-minor (outer loop
  over x, inner loop over y).
- No module-level matplotlib import: ``plot_RR``'s optional diagnostic
  plot (dead in this codebase -- the sole caller always passes
  ``figure_number=0``) imports matplotlib lazily so this module has no
  hard plotting dependency, matching "pure math" above.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
except Exception:
    cv2 = None


# -----------------------------------------------------------------------------
# Data structure
# -----------------------------------------------------------------------------

@dataclass
class OCamModel:
    xc: float
    yc: float
    width: int
    height: int
    c: float = 1.0
    d: float = 0.0
    e: float = 0.0
    ss: Optional[np.ndarray] = None
    invpol: Optional[np.ndarray] = None


#: Relative singular-value cutoff for the linear solves in plot_RR and
#: omni_find_parameters_fun. Their systems mix pixel and millimetre terms up to
#: rho^4 and are badly conditioned (condition number ~6e12 on example_images/).
#: MATLAB's default pinv cutoff, max(size) * eps (~3.6e-13 there), discards a
#: singular value the solution needs: run on the same samples, the original
#: toolbox then lands 3 px off-center at 8.8 px mean error, against 0.23 px
#: with this cutoff (numpy's default, pinned here so a library change cannot
#: move it).
PINV_RCOND = 1e-15


def idx(i: int) -> int:
    """Convert MATLAB-style 1-based image number to Python index."""
    return int(i) - 1


def _as_col(v: np.ndarray) -> np.ndarray:
    return np.asarray(v, dtype=float).reshape(-1, 1)


# -----------------------------------------------------------------------------
# Projection functions
# -----------------------------------------------------------------------------

def _solve_poly_root_per_sample(
    poly_coef: np.ndarray,
    m: np.ndarray,
    max_real_root: Optional[float] = None,
    pick_min_on_multiple: bool = False,
) -> np.ndarray:
    """
    Shared root-finding core for omni3d2pixel and invFUN.

    For each sample ``m[j]``, shifts ``poly_coef``'s second-to-last
    coefficient by ``m[j]`` and solves for real, positive roots -- the
    companion-matrix eigenvalues ``np.roots`` uses, for all samples in one
    batched call.
    Returns NaN for a sample with no unique accepted root (checked via
    ``np.isfinite``/``np.isnan`` by every caller, so NaN is the correct
    "unresolved" sentinel regardless of caller).

    omni3d2pixel and invFUN genuinely disagree on two points, verified
    against synthetic test data (single-root, multi-root, and
    radius-bounded cases) before this was extracted, so both are explicit
    parameters rather than a shared default -- unifying them silently
    would be a behavior change, not a refactor:

    - invFUN additionally bounds accepted roots to ``(0, max_real_root)``;
      omni3d2pixel has no such bound (``max_real_root=None``).
    - When multiple valid roots exist for a sample, omni3d2pixel picks
      the smallest (``pick_min_on_multiple=True``); invFUN leaves that
      sample unresolved instead of guessing (``pick_min_on_multiple=False``).
    """
    m = np.asarray(m, dtype=float)
    poly = np.tile(np.asarray(poly_coef, dtype=float), (m.size, 1))
    poly[:, -2] -= m

    # The companion matrix np.roots builds, for every sample at once. The
    # fitted polynomial's leading and constant terms are never exactly zero,
    # so np.roots' zero stripping never applies.
    degree = poly.shape[1] - 1
    companion = np.zeros((m.size, degree, degree))
    companion[:, 0, :] = -poly[:, 1:] / poly[:, :1]
    companion[:, np.arange(1, degree), np.arange(degree - 1)] = 1.0
    all_roots = np.linalg.eigvals(companion)

    real = np.real(all_roots)
    mask = (np.abs(np.imag(all_roots)) < 1e-9) & (real > 0)
    if max_real_root is not None:
        mask &= real < max_real_root

    count = mask.sum(axis=1)
    smallest = np.where(mask, real, np.inf).min(axis=1, initial=np.inf)
    keep = (count == 1) | ((count > 1) & pick_min_on_multiple)
    return np.where(keep, smallest, np.nan)


def omni3d2pixel(
    ss: Sequence[float],
    xx: np.ndarray,
    width: int,
    height: int,
) -> Tuple[np.ndarray, np.ndarray]:
    xx = np.asarray(xx, dtype=float).copy()
    ss = np.asarray(ss, dtype=float).ravel()

    ind0 = np.where((xx[0, :] == 0) & (xx[1, :] == 0))[0]

    if ind0.size:
        xx[0, ind0] = np.finfo(float).eps
        xx[1, ind0] = np.finfo(float).eps

    denom = np.sqrt(xx[0, :] ** 2 + xx[1, :] ** 2)
    m = xx[2, :] / denom

    poly_coef = ss[::-1].copy()

    rho = _solve_poly_root_per_sample(poly_coef, m, pick_min_on_multiple=True)

    x = xx[0, :] / denom * rho
    y = xx[1, :] / denom * rho

    return x, y


def world2cam(M: np.ndarray, ocam_model: OCamModel) -> np.ndarray:
    x, y = omni3d2pixel(
        ocam_model.ss,
        M,
        ocam_model.width,
        ocam_model.height,
    )

    m = np.empty((2, len(x)), dtype=float)

    m[0, :] = x * ocam_model.c + y * ocam_model.d + ocam_model.xc
    m[1, :] = x * ocam_model.e + y + ocam_model.yc

    return m


def getpoint(ss: Sequence[float], m: np.ndarray) -> np.ndarray:
    ss = np.asarray(ss, dtype=float).ravel()
    rho = np.sqrt(m[0, :] ** 2 + m[1, :] ** 2)

    return np.vstack(
        [
            m[0, :],
            m[1, :],
            np.polyval(ss[::-1], rho),
        ]
    )


def cam2world(m: np.ndarray, ocam_model: OCamModel) -> np.ndarray:
    m = np.asarray(m, dtype=float)

    if m.ndim == 1:
        m = m.reshape(2, 1)

    n_points = m.shape[1]

    A = np.array(
        [
            [ocam_model.c, ocam_model.d],
            [ocam_model.e, 1.0],
        ],
        dtype=float,
    )

    T = np.array(
        [
            [ocam_model.xc],
            [ocam_model.yc],
        ],
        dtype=float,
    ) @ np.ones((1, n_points))

    mp = np.linalg.inv(A) @ (m - T)

    M = getpoint(ocam_model.ss, mp)

    norms = np.linalg.norm(M, axis=0)
    norms[norms == 0] = 1.0

    return M / norms


#: Defaults for the GUI's forward-facing perspective view. Hardcoded on
#: purpose (GUI-only visualization with no effect on calibration results);
#: if adjustability is ever needed, expose these as Tk controls.
DEFAULT_FORWARD_VIEW_GRID = (120, 90)  # (grid_w, grid_h)

#: Horizontal FOV of the rectilinear forward view. A rectilinear projection
#: sends a ray at 90 deg off-axis to infinity, and content magnification goes
#: as 1/tan(hfov/2), so a wide value crushes the pattern into the middle: this
#: lens's border rays reach 125 deg, and at 160 deg the LED grid renders at
#: 0.18x. 90 deg keeps the pattern legible, which is the whole point of the
#: view. Tuning knob: raise toward ~110 to trade magnification for rim, at the
#: cost of black corners the round image circle cannot fill.
DEFAULT_FORWARD_VIEW_HFOV_DEG = 90.0


def build_forward_view_maps(
    ocam_model: OCamModel,
    hfov_deg: float = DEFAULT_FORWARD_VIEW_HFOV_DEG,
    out_width: Optional[int] = None,
    out_height: Optional[int] = None,
    grid_size: Tuple[int, int] = DEFAULT_FORWARD_VIEW_GRID,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a ``cv2.remap`` LUT for a forward-facing perspective view.

    This is a calibration *sanity check*: straight lines in the world are
    bowed by the fisheye and must come out straight here. On this rig the LED
    grid's per-line collinearity error drops 0.725 px -> 0.157 px through this
    mapping (``test/test_forward_view.py``).

    ponytail: a rectilinear projection cannot represent rays at or past 90 deg
    from the axis, so a fisheye's outer rim is always cropped -- no ``hfov_deg``
    shows the whole frame, and a wide one only shrinks the pattern you are
    trying to inspect. Showing everything needs a different projection
    (e.g. equirectangular), which would not straighten lines and so would not
    serve this check.

    The view is centred on the model's own optical axis (the ray that
    ``(xc, yc)`` back-projects
    to via :func:`cam2world` -- never an assumed ``[0, 0, +/-1]``, since
    the sign of ``ss[0]`` decides the hemisphere). Because ``world2cam``'s
    root-finding is per-point (not vectorized), the maps are computed on a
    coarse ``grid_size`` grid and upsampled with ``cv2.resize`` -- an
    acceptable approximation for a visualization LUT that is never used
    for calibration math.

    Returns ``(map_x, map_y)`` float32 arrays of shape
    ``(out_height, out_width)`` in the ``cv2.remap`` convention
    (``map_x`` = source column, ``map_y`` = source row). Pixels whose rays
    the model cannot project hold the out-of-bounds sentinel ``-1``; remap
    with ``borderMode=cv2.BORDER_CONSTANT, borderValue=0`` so they render
    black.
    """
    if out_width is None:
        out_width = int(ocam_model.width)
    if out_height is None:
        out_height = int(ocam_model.height)

    # Forward direction and image-axis directions derived from the model
    # itself: back-project the center pixel and one pixel stepped along
    # each image axis. Building "right"/"down" from the model (instead of
    # crossing fwd with an arbitrary world axis) keeps the rendered view's
    # orientation locked to the raw image -- a fixed reference axis flips
    # the view left/right when ss[0] < 0 puts fwd at [0, 0, -1].
    eps = 1.0  # pixel step for the finite-difference directions
    probes = cam2world(
        np.array(
            [
                [ocam_model.xc, ocam_model.xc, ocam_model.xc + eps],
                [ocam_model.yc, ocam_model.yc + eps, ocam_model.yc],
            ],
            dtype=float,
        ),
        ocam_model,
    )
    fwd = probes[:, 0] / np.linalg.norm(probes[:, 0])

    # Scene direction of increasing source column ("right" in the raw
    # image), orthogonalized against fwd.
    right = probes[:, 1] - fwd
    right = right - float(np.dot(right, fwd)) * fwd
    right = right / np.linalg.norm(right)

    # Scene direction of increasing source row ("down"): take the exact
    # cross-product normal, signed to match the finite-difference probe.
    down_probe = probes[:, 2] - fwd
    down = np.cross(fwd, right)
    if float(np.dot(down, down_probe)) < 0:
        down = -down

    # Pinhole-normalized ray offsets. Fitted to the image's own rays by
    # default; with an explicit hfov the vertical FOV is derived to preserve
    # the output aspect ratio.
    grid_w, grid_h = grid_size
    half_u = math.tan(math.radians(hfov_deg) / 2.0)
    half_v = half_u * out_height / out_width
    u = np.linspace(-half_u, half_u, grid_w)
    v = np.linspace(-half_v, half_v, grid_h)
    uu, vv = np.meshgrid(u, v)

    # world2cam is scale-invariant, so the rays need no normalization.
    rays = (
        fwd[:, None]
        + right[:, None] * uu.ravel()[None, :]
        + down[:, None] * vv.ravel()[None, :]
    )
    m = world2cam(rays, ocam_model)  # m[0, :] = row, m[1, :] = col

    rows = m[0, :].reshape(grid_h, grid_w)
    cols = m[1, :].reshape(grid_h, grid_w)
    # Out-of-image coordinates count as invalid, not just non-finite ones: the
    # view's corners combine the extreme horizontal and vertical rays, a
    # direction the round source image has no pixels for. Without this, remap
    # silently samples the border colour there instead of blanking.
    with np.errstate(invalid="ignore"):
        inside = (
            (rows >= 0) & (rows <= ocam_model.height - 1)
            & (cols >= 0) & (cols <= ocam_model.width - 1)
        )
    invalid = ~(np.isfinite(rows) & np.isfinite(cols) & inside)
    rows = np.where(invalid, -1.0, rows).astype(np.float32)
    cols = np.where(invalid, -1.0, cols).astype(np.float32)

    map_x = cv2.resize(cols, (out_width, out_height), interpolation=cv2.INTER_LINEAR)
    map_y = cv2.resize(rows, (out_width, out_height), interpolation=cv2.INTER_LINEAR)

    # Upsample the invalid mask alongside the maps: near the valid/invalid
    # boundary, linear interpolation can blend a -1 sentinel with a valid
    # neighbor into a coordinate that lands back inside the image and
    # samples garbage. Blank any pixel that is mostly invalid instead.
    invalid_frac = cv2.resize(
        invalid.astype(np.float32),
        (out_width, out_height),
        interpolation=cv2.INTER_LINEAR,
    )
    blank = invalid_frac > 0.5
    map_x[blank] = -1.0
    map_y[blank] = -1.0

    return map_x, map_y


# -----------------------------------------------------------------------------
# Calibration solver
# -----------------------------------------------------------------------------

def plot_RR(
    RR: np.ndarray,
    Xt: np.ndarray,
    Yt: np.ndarray,
    Xpt: np.ndarray,
    Ypt: np.ndarray,
    figure_number: int = 0,
) -> int:
    """
    Select the correct candidate solution among RR[:, :, i] and return its
    index. Despite the name, this is solver math (a least-squares solve
    per candidate, picking the one with a consistent sign), not a plotting
    function -- plotting is an optional diagnostic side effect, only run
    when figure_number > 0 (matplotlib is imported lazily below so this
    module has no hard plotting dependency for the always-used, math-only
    path; the sole caller in this codebase always passes figure_number=0).
    """
    selected = 0

    for i in range(RR.shape[2]):
        RRdef = RR[:, :, i]

        R11, R21, R31 = RRdef[0, 0], RRdef[1, 0], RRdef[2, 0]
        R12, R22, R32 = RRdef[0, 1], RRdef[1, 1], RRdef[2, 1]
        T1, T2 = RRdef[0, 2], RRdef[1, 2]

        MA = R21 * Xt + R22 * Yt + T2
        MB = Ypt * (R31 * Xt + R32 * Yt)

        MC = R11 * Xt + R12 * Yt + T1
        MD = Xpt * (R31 * Xt + R32 * Yt)

        rho = np.sqrt(Xpt ** 2 + Ypt ** 2)
        rho2 = Xpt ** 2 + Ypt ** 2

        PP1 = np.vstack(
            [
                np.hstack([MA, MA * rho, MA * rho2]),
                np.hstack([MC, MC * rho, MC * rho2]),
            ]
        )

        PP = np.hstack(
            [
                PP1,
                np.vstack([-Ypt, -Xpt]),
            ]
        )

        QQ = np.vstack([MB, MD])

        s = np.linalg.pinv(PP, rcond=PINV_RCOND) @ QQ
        ss = s[:3].ravel()

        if figure_number > 0:
            import matplotlib.pyplot as plt

            x = np.arange(0, 621)
            plt.figure(figure_number)
            plt.subplot(1, RR.shape[2], i + 1)
            plt.plot(x, np.polyval(ss[::-1], x))
            plt.grid(True)
            plt.axis("equal")

        if ss[-1] >= 0:
            selected = i

    return selected


def calibrate(
    Xt: np.ndarray,
    Yt: np.ndarray,
    Xp_abs: np.ndarray,
    Yp_abs: np.ndarray,
    xc: float,
    yc: float,
    taylor_order_default: int,
    ima_proc: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray]:
    Xt = _as_col(Xt)
    Yt = _as_col(Yt)

    Xp = np.asarray(Xp_abs, dtype=float) - xc
    Yp = np.asarray(Yp_abs, dtype=float) - yc

    n_ima = Xp.shape[2]

    RRfin = np.zeros((3, 3, n_ima), dtype=float)

    for kk in ima_proc:
        k = idx(kk)

        Ypt = _as_col(Yp[:, 0, k])
        Xpt = _as_col(Xp[:, 0, k])

        A = np.hstack(
            [
                Xt * Ypt,
                Yt * Ypt,
                -Xt * Xpt,
                -Yt * Xpt,
                Ypt,
                -Xpt,
            ]
        )

        _, _, Vt = np.linalg.svd(A, full_matrices=False)
        V = Vt.T

        R11, R12, R21, R22, T1, T2 = V[:, -1]

        AA = ((R11 * R12) + (R21 * R22)) ** 2
        BB = R11 ** 2 + R21 ** 2
        CC = R12 ** 2 + R22 ** 2

        roots = np.roots([1.0, CC - BB, -AA])

        R32_2 = np.real(
            roots[
                (np.abs(np.imag(roots)) < 1e-9)
                & (np.real(roots) >= 0)
            ]
        )

        R31_list = []
        R32_list = []

        for val in R32_2:
            for sg in (1.0, -1.0):
                sqrt_val = sg * math.sqrt(max(val, 0.0))

                R32_list.append(sqrt_val)

                if abs(val) < 1e-12:
                    tmp = math.sqrt(max(CC - BB, 0.0))

                    R31_list.append(tmp)
                    R31_list.append(-tmp)

                    R32_list.append(sqrt_val)
                else:
                    R31_list.append(
                        -(R11 * R12 + R21 * R22) / sqrt_val
                    )

        if not R31_list:
            return np.array(0), np.array(0)

        candidates = []

        for r31, r32 in zip(R31_list, R32_list):
            for sg in (1.0, -1.0):
                Lb = 1.0 / math.sqrt(R11 ** 2 + R21 ** 2 + r31 ** 2)

                candidates.append(
                    sg
                    * Lb
                    * np.array(
                        [
                            [R11, R12, T1],
                            [R21, R22, T2],
                            [r31, r32, 0.0],
                        ]
                    )
                )

        RR = np.stack(candidates, axis=2)

        first = np.array([Xpt[0, 0], Ypt[0, 0]])

        distances = [
            np.linalg.norm(RR[:2, 2, c] - first)
            for c in range(RR.shape[2])
        ]

        min_ind = int(np.argmin(distances))

        RR1 = []

        for c in range(RR.shape[2]):
            if (
                np.sign(RR[0, 2, c]) == np.sign(RR[0, 2, min_ind])
                and np.sign(RR[1, 2, c]) == np.sign(RR[1, 2, min_ind])
            ):
                RR1.append(RR[:, :, c])

        if not RR1:
            return np.array(0), np.array(0)

        RR1 = np.stack(RR1, axis=2)

        nm = plot_RR(RR1, Xt, Yt, Xpt, Ypt, 0)

        RRfin[:, :, k] = RR1[:, :, nm]

    RRfin, ss = omni_find_parameters_fun(
        Xt,
        Yt,
        Xp_abs,
        Yp_abs,
        xc,
        yc,
        RRfin,
        taylor_order_default,
        ima_proc,
    )

    return RRfin, ss


def omni_find_parameters_fun(
    Xt: np.ndarray,
    Yt: np.ndarray,
    Xp_abs: np.ndarray,
    Yp_abs: np.ndarray,
    xc: float,
    yc: float,
    RRfin: np.ndarray,
    taylor_order: int,
    ima_proc: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray]:
    Xp = np.asarray(Xp_abs, dtype=float) - xc
    Yp = np.asarray(Yp_abs, dtype=float) - yc

    Xt = _as_col(Xt)
    Yt = _as_col(Yt)

    min_order = 4
    max_order = int(taylor_order)

    orders = [max_order] if max_order <= min_order else list(range(min_order, max_order + 1))

    last_s = None
    last_ss = None

    for order in orders:
        PP = np.empty((0, 0))
        QQ_parts = []
        count = 0

        for i in ima_proc:
            count += 1
            k = idx(i)

            RRdef = RRfin[:, :, k]

            R11, R21, R31 = RRdef[0, 0], RRdef[1, 0], RRdef[2, 0]
            R12, R22, R32 = RRdef[0, 1], RRdef[1, 1], RRdef[2, 1]
            T1, T2 = RRdef[0, 2], RRdef[1, 2]

            Xpt = _as_col(Xp[:, 0, k])
            Ypt = _as_col(Yp[:, 0, k])

            MA = R21 * Xt + R22 * Yt + T2
            MB = Ypt * (R31 * Xt + R32 * Yt)

            MC = R11 * Xt + R12 * Yt + T1
            MD = Xpt * (R31 * Xt + R32 * Yt)

            PP1 = np.vstack([MA, MC])

            rho_base = np.sqrt(Xpt ** 2 + Ypt ** 2)

            for j in range(2, order + 1):
                rho = rho_base ** j
                PP1 = np.hstack(
                    [
                        PP1,
                        np.vstack([MA * rho, MC * rho]),
                    ]
                )

            if PP.size == 0:
                PP = np.hstack(
                    [
                        PP1,
                        np.vstack([-Ypt, -Xpt]),
                    ]
                )
            else:
                top = np.hstack(
                    [
                        PP,
                        np.zeros((PP.shape[0], 1)),
                    ]
                )

                bottom = np.hstack(
                    [
                        PP1,
                        np.zeros((PP1.shape[0], count - 1)),
                        np.vstack([-Ypt, -Xpt]),
                    ]
                )

                PP = np.vstack([top, bottom])

            QQ_parts.append(np.vstack([MB, MD]))

        QQ = np.vstack(QQ_parts)

        s = np.linalg.pinv(PP, rcond=PINV_RCOND) @ QQ

        last_s = s.ravel()
        last_ss = last_s[:order]

    s = last_s
    ss_raw = last_ss

    count = 0

    for j in ima_proc:
        count += 1
        k = idx(j)

        RRfin[2, 2, k] = s[len(ss_raw) + count - 1]

    ss = np.concatenate([[ss_raw[0]], [0.0], ss_raw[1:]])

    return RRfin, ss


# -----------------------------------------------------------------------------
# Reprojection, center search, refinement
# -----------------------------------------------------------------------------

def reprojectpoints(
    ocam_model: OCamModel,
    RRfin: np.ndarray,
    ima_proc: Sequence[int],
    Xt: np.ndarray,
    Yt: np.ndarray,
    Xp_abs: np.ndarray,
    Yp_abs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    err = []
    stderr = []
    MSE = 0.0

    for i in ima_proc:
        k = idx(i)

        xx = RRfin[:, :, k] @ np.vstack(
            [
                np.asarray(Xt).ravel(),
                np.asarray(Yt).ravel(),
                np.ones(np.asarray(Xt).size),
            ]
        )

        # Through the affine terms, as reprojectpoints_adv.m does after a
        # refinement; before one they are 1, 0, 0 and this is the plain
        # reprojectpoints.m formula.
        m = world2cam(xx, ocam_model)
        sq = (Xp_abs[:, 0, k] - m[0, :]) ** 2 + (Yp_abs[:, 0, k] - m[1, :]) ** 2
        stt = np.sqrt(sq)

        err.append(float(np.nanmean(stt)))
        stderr.append(float(np.nanstd(stt)))

        MSE += float(np.nansum(sq))

    err = np.asarray(err)
    stderr = np.asarray(stderr)

    print("\nAverage reprojection error computed for each chessboard [pixels]:\n")

    for e, s in zip(err, stderr):
        print(f" {e:3.2f} ± {s:3.2f}")

    avg = float(np.nanmean(err))

    print(f"\nAverage error [pixels]\n\n {avg:f}")
    print(f"\nSum of squared errors\n\n {MSE:f}")

    return err, stderr, MSE


def reprojectPoints_fun(
    Xt,
    Yt,
    Xp_abs,
    Yp_abs,
    xc,
    yc,
    RRfin,
    ss,
    ima_proc,
    width,
    height,
) -> float:
    MSE = 0.0

    Xt = _as_col(Xt)
    Yt = _as_col(Yt)

    for i in ima_proc:
        k = idx(i)

        xx = RRfin[:, :, k] @ np.vstack(
            [
                Xt.ravel(),
                Yt.ravel(),
                np.ones(Xt.size),
            ]
        )

        xp, yp = omni3d2pixel(ss, xx, width, height)

        if np.isnan(xp).any() or np.isnan(yp).any():
            return float("nan")

        MSE += float(
            np.sum(
                (Xp_abs[:, 0, k] - xc - xp) ** 2
                + (Yp_abs[:, 0, k] - yc - yp) ** 2
            )
        )

    return MSE


# lowercase alias used in earlier code
reprojectpoints_fun = reprojectPoints_fun


def _matlab_colon(start: float, step: float, stop: float) -> np.ndarray:
    """MATLAB's ``start:step:stop`` (inclusive end, with its rounding slack)."""
    n = int(np.floor((stop - start) / step + 1e-10)) + 1
    return start + step * np.arange(n)


def findcenter(
    ocam_model: OCamModel,
    Xt: np.ndarray,
    Yt: np.ndarray,
    Xp_abs: np.ndarray,
    Yp_abs: np.ndarray,
    taylor_order: int,
    ima_proc: Sequence[int],
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """
    OCamCalib's center search: nine rounds of a shrinking 6 x 6 grid.

    Does NOT mutate ``ocam_model`` -- returns ``(xc, yc, ss, RRfin)`` for
    the caller (Calibrator.cal_fromcorners) to commit, so one place owns the
    model's state.
    """
    print("\nComputing center coordinates.\n")

    pxc = ocam_model.xc
    pyc = ocam_model.yc
    cur_xc = pxc
    cur_yc = pyc

    width = ocam_model.width
    height = ocam_model.height

    regwidth = width / 2.0
    regheight = height / 2.0

    yceil = 5
    xceil = 5

    xregstart = pxc - (regheight / 2.0)
    xregstop = pxc + (regheight / 2.0)

    yregstart = pyc - (regwidth / 2.0)
    yregstop = pyc + (regwidth / 2.0)

    print("Iteration ", end="", flush=True)

    for glc in range(1, 10):
        xs = _matlab_colon(xregstart, (xregstop - xregstart) / xceil, xregstop + 1.0 / xceil)
        ys = _matlab_colon(yregstart, (yregstop - yregstart) / yceil, yregstop + 1.0 / yceil)

        xreg, yreg = np.meshgrid(xs, ys, indexing="ij")

        MSEA = np.full(xreg.shape, np.inf)

        for ic in range(xreg.shape[0]):
            for jc in range(xreg.shape[1]):
                xc = float(xreg[ic, jc])
                yc = float(yreg[ic, jc])

                RRfin, ss = calibrate(
                    Xt,
                    Yt,
                    Xp_abs,
                    Yp_abs,
                    xc,
                    yc,
                    taylor_order,
                    ima_proc,
                )

                if np.isscalar(RRfin) or np.size(RRfin) == 1:
                    continue

                MSE = reprojectpoints_fun(
                    Xt,
                    Yt,
                    Xp_abs,
                    Yp_abs,
                    xc,
                    yc,
                    RRfin,
                    ss,
                    ima_proc,
                    width,
                    height,
                )

                if not np.isnan(MSE):
                    MSEA[ic, jc] = MSE

        ind = np.unravel_index(np.argmin(MSEA), MSEA.shape)

        cur_xc = float(xreg[ind])
        cur_yc = float(yreg[ind])

        dx_reg = abs((xregstop - xregstart) / xceil)
        dy_reg = abs((yregstop - yregstart) / yceil)

        xregstart = cur_xc - dx_reg
        xregstop = cur_xc + dx_reg

        yregstart = cur_yc - dy_reg
        yregstop = cur_yc + dy_reg

        print(f"{glc}...", end="", flush=True)

    print("\n")

    RRfin, ss = calibrate(
        Xt,
        Yt,
        Xp_abs,
        Yp_abs,
        cur_xc,
        cur_yc,
        taylor_order,
        ima_proc,
    )

    ss = np.asarray(ss, dtype=float)

    # Diagnostic-only print, on a throwaway copy of the model.
    reprojectpoints(
        replace(ocam_model, xc=cur_xc, yc=cur_yc, ss=ss),
        RRfin, ima_proc, Xt, Yt, Xp_abs, Yp_abs,
    )

    print("xc =", cur_xc)
    print("yc =", cur_yc)

    return cur_xc, cur_yc, ss, RRfin


def recomp_corner_calib(
    ocam_model: OCamModel,
    images: Sequence[np.ndarray],
    Xp_abs: np.ndarray,
    Yp_abs: np.ndarray,
    ima_proc: Sequence[int],
    wintx: Optional[int] = None,
    winty: Optional[int] = None,
    min_movement_px: float = 0.05,
    max_movement_px: float = 8.0,
) -> None:
    """
    Refine detected image points near their current measured locations.

    Mutates ``Xp_abs``/``Yp_abs`` in place.

    Important safety rule:
        Never replace measured points with the model reprojection itself.

    The older Python version used the current model projection as the initial
    point and, if refinement failed, wrote the projected points into Xp_abs/Yp_abs.
    That can make reprojection error become exactly 0.000000, because the code is
    then comparing the model against points generated by the model. This function
    avoids that by starting from the existing measured points and keeping the
    original measured points whenever refinement is suspicious or unavailable.
    """
    if cv2 is None:
        print("OpenCV unavailable; keeping original detected points.")
        return

    if wintx is None:
        wintx = max(
            round(ocam_model.width / 128),
            round(ocam_model.height / 96),
        )

    if winty is None:
        winty = wintx

    wintx = int(round(wintx))
    winty = int(round(winty))

    print(f"Window size = {2 * wintx + 1}x{2 * winty + 1}")
    print("Safe corner refinement: refining from measured UV points, not model projections.")

    changed_total = 0
    kept_total = 0

    for kk in ima_proc:
        k = idx(kk)
        I = images[k].astype(np.uint8)  # noqa: E741 -- MATLAB port keeps upstream's name

        # OpenCV cornerSubPix expects points as [col, row]. Existing data stores
        # Xp_abs=row and Yp_abs=col.
        original_cv = np.vstack(
            [
                Yp_abs[:, 0, k],
                Xp_abs[:, 0, k],
            ]
        ).T.astype(np.float32)

        if wintx == 0 or winty == 0:
            print(f"  image {kk}: refinement window is zero; keeping original detected points")
            kept_total += original_cv.shape[0]
            continue

        try:
            term = (
                cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                40,
                1e-3,
            )

            refined = cv2.cornerSubPix(
                I,
                original_cv.reshape(-1, 1, 2),
                (winty, wintx),
                (-1, -1),
                term,
            ).reshape(-1, 2)

            movement = np.linalg.norm(refined - original_cv, axis=1)

            # If refinement barely moves every point, it is harmless but not useful.
            # If it moves points too far, it probably locked onto the wrong bright dot
            # or a bad gradient. In both cases, keep measured points.
            suspicious = (movement > max_movement_px) | ~np.isfinite(movement)
            usable = ~suspicious

            if not np.any(usable):
                print(f"  image {kk}: refinement rejected; keeping original detected points")
                kept_total += original_cv.shape[0]
                continue

            updated = original_cv.copy()
            updated[usable] = refined[usable]

            Yp_abs[:, 0, k] = updated[:, 0]
            Xp_abs[:, 0, k] = updated[:, 1]

            changed = int(np.sum((movement >= min_movement_px) & usable))
            kept = int(np.sum(~usable))
            changed_total += changed
            kept_total += kept

            print(
                f"  image {kk}: refined {changed}/{len(movement)} points "
                f"(median move={np.median(movement):.3f}px, max move={np.max(movement):.3f}px)"
            )

        except Exception as exc:
            print(
                f"  image {kk}: corner refinement failed ({exc}); "
                "keeping original detected points"
            )
            kept_total += original_cv.shape[0]

    print(
        f"Corners recomputed safely. Changed points: {changed_total}, "
        f"kept/rejected: {kept_total}\nDone"
    )


# -----------------------------------------------------------------------------
# Nonlinear refinement (OCamCalib's "Calibration Refinement")
# -----------------------------------------------------------------------------

def rodrigues_to_matrix(r: np.ndarray) -> np.ndarray:
    """Rotation vector -> rotation matrix (what MATLAB's rodrigues() returns)."""
    r = np.asarray(r, dtype=float).ravel()
    theta = float(np.linalg.norm(r))
    if theta < 1e-12:
        return np.eye(3)
    k = r / theta
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def matrix_to_rodrigues(R: np.ndarray) -> np.ndarray:
    """
    Rotation matrix -> rotation vector.

    Projects onto the nearest rotation first, as MATLAB's rodrigues() does
    (``R = U*V'`` from an SVD): the r1/r2 columns calibrate() solves for are
    only approximately orthonormal.
    """
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=float))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1.0, 1.0, -1.0]) @ Vt
    # Quaternion (Shepperd), stable for every angle including pi.
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s,
                      (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q = np.empty(4)
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    if q[0] < 0:
        q = -q
    v = q[1:]
    n = float(np.linalg.norm(v))
    if n < 1e-15:
        return np.zeros(3)
    return 2.0 * math.atan2(n, q[0]) * v / n


@dataclass
class RefinementResult:
    model: OCamModel
    RRfin: np.ndarray
    iterations: int
    rms_before: float
    rms_after: float


def refine_calibration(
    ocam_model: OCamModel,
    RRfin: np.ndarray,
    Xt: np.ndarray,
    Yt: np.ndarray,
    Xp_abs: np.ndarray,
    Yp_abs: np.ndarray,
    ima_proc: Sequence[int],
    max_iter: int = 100,
    tol: float = 1e-10,
) -> RefinementResult:
    """
    Refine poses and intrinsics together by nonlinear least squares.

    This is OCamCalib's "Calibration Refinement" button (optimizefunction.m
    with prova.m and prova3.m).

    Minimizes the same objective as the original -- the summed squared
    distance between every measured point and its reprojection through
    ``world2cam`` -- over the same parameters: every board pose (rotation
    vector + translation), the center (xc, yc), the affine terms (c, d, e)
    and the polynomial ``ss`` with its linear term held at 0, as OCamCalib
    requires.

    Three deliberate departures from optimizefunction.m, all toward a more
    accurate result:

    - It solves for all parameters jointly with one Levenberg-Marquardt,
      instead of alternating a pose pass and an intrinsic pass. The
      alternation converges to the same minimum only after many rounds, and
      the original never ran more than one: its loop compares ``MSE_new``,
      which it never updates, so the condition is ``|Inf - Inf| > tol``,
      false after the first pass.
    - ``e`` is tied to ``d``. Only their sum is observable: turning the
      affine matrix by a small angle and every pose the opposite way about
      the optical axis changes ``d - e`` and nothing else, and the polynomial
      absorbs the scale. The original leaves that direction free, so its
      result there is wherever the solver happens to stop; the symmetric
      form picks the one model with no extra twist of the image axes.
    - The residuals are the (row, col) differences rather than their
      Euclidean length. The sum of squares is identical, but the length is
      not differentiable at zero, which slows the solver down near the
      optimum.

    The Jacobian is numerical (central differences). Each pose affects only
    its own image's points, so perturbing the same pose parameter of every
    image at once yields all of their columns from one evaluation: one
    iteration costs 2 * (6 + intrinsics) projections, however many images.
    """
    Xt = np.asarray(Xt, dtype=float).ravel()
    Yt = np.asarray(Yt, dtype=float).ravel()
    ks = [idx(i) for i in ima_proc]
    n_img = len(ks)
    n_pts = Xt.size
    width, height = ocam_model.width, ocam_model.height

    meas_u = np.concatenate([Xp_abs[:, 0, k] for k in ks])
    meas_v = np.concatenate([Yp_abs[:, 0, k] for k in ks])
    measured = np.concatenate([meas_u, meas_v])
    valid = np.isfinite(measured)
    board = np.vstack([Xt, Yt, np.zeros_like(Xt)])

    ss0 = np.asarray(ocam_model.ss, dtype=float).ravel()
    free_ss = np.array([i for i in range(ss0.size) if i != 1])
    # Polynomial coefficients span ~15 orders of magnitude; solving for
    # their ratio to the starting value (as prova3.m does) keeps every
    # parameter of order one.
    ss_scale = np.where(ss0[free_ss] != 0, ss0[free_ss], 1.0)
    n_intr = 4 + free_ss.size  # xc, yc, c, d (= e), ss ratios

    def unpack_intrinsics(p):
        ss = ss0.copy()
        ss[free_ss] = p[4:n_intr] * ss_scale
        return p[0], p[1], p[2], p[3], p[3], ss

    def residuals(p):
        xc, yc, c, d, e, ss = unpack_intrinsics(p)
        poses = p[n_intr:].reshape(n_img, 6)
        pts = np.hstack([
            rodrigues_to_matrix(pose[:3]) @ board + pose[3:, None]
            for pose in poses
        ])
        x1, y1 = omni3d2pixel(ss, pts, width, height)
        res = np.concatenate([x1 * c + y1 * d + xc, x1 * e + y1 + yc]) - measured
        return res[valid]

    # The linear steps leave d = e = 0; a model refined before is already
    # symmetric. Anything else is projected onto the symmetric form.
    shear = 0.5 * (ocam_model.d + ocam_model.e)
    p0 = [ocam_model.xc, ocam_model.yc, ocam_model.c, shear]
    p0 = np.concatenate([p0, ss0[free_ss] / ss_scale])
    poses0 = []
    for k in ks:
        R = RRfin[:, :, k].copy()
        R[:, 2] = np.cross(R[:, 0], R[:, 1])
        poses0.append(np.concatenate([matrix_to_rodrigues(R), RRfin[:, 2, k]]))
    p = np.concatenate([p0, np.ravel(poses0)])

    # Rows of the (valid) residual vector that belong to each image.
    img_of_row = np.concatenate([np.repeat(np.arange(n_img), n_pts)] * 2)[valid]

    def jacobian(p):
        J = np.zeros((img_of_row.size, p.size))
        step = np.cbrt(np.finfo(float).eps) * np.maximum(np.abs(p), 1.0)

        for j in range(n_intr):
            dp = np.zeros_like(p)
            dp[j] = step[j]
            J[:, j] = (residuals(p + dp) - residuals(p - dp)) / (2 * step[j])

        for j in range(6):
            cols = n_intr + 6 * np.arange(n_img) + j
            dp = np.zeros_like(p)
            dp[cols] = step[cols]
            diff = (residuals(p + dp) - residuals(p - dp)) / (2 * step[cols][img_of_row])
            J[np.arange(img_of_row.size), cols[img_of_row]] = diff

        J[~np.isfinite(J)] = 0.0
        return J

    r = residuals(p)
    if not np.all(np.isfinite(r)):
        raise RuntimeError("Refinement needs every point to reproject; some do not.")
    cost = float(r @ r)
    rms_before = math.sqrt(cost / r.size)

    lam = 1e-3
    iterations = 0
    for iterations in range(1, max_iter + 1):
        J = jacobian(p)
        A = J.T @ J
        g = J.T @ r
        diag = np.maximum(np.diag(A), 1e-12)
        improved = False
        while lam < 1e16:
            try:
                delta = np.linalg.solve(A + lam * np.diag(diag), -g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            r_new = residuals(p + delta)
            cost_new = float(r_new @ r_new) if np.all(np.isfinite(r_new)) else np.inf
            if cost_new < cost:
                improved = True
                break
            lam *= 10.0
        if not improved:
            break
        p = p + delta
        r = r_new
        decrease = cost - cost_new
        cost = cost_new
        lam = max(lam / 10.0, 1e-12)
        if decrease <= tol * cost or np.max(np.abs(delta) / np.maximum(np.abs(p), 1.0)) <= tol:
            break

    xc, yc, c, d, e, ss = unpack_intrinsics(p)
    model = replace(ocam_model, xc=float(xc), yc=float(yc), c=float(c),
                    d=float(d), e=float(e), ss=ss, invpol=None)
    RR = np.array(RRfin, dtype=float, copy=True)
    for k, pose in zip(ks, p[n_intr:].reshape(n_img, 6)):
        R = rodrigues_to_matrix(pose[:3])
        RR[:, 0, k], RR[:, 1, k], RR[:, 2, k] = R[:, 0], R[:, 1], pose[3:]

    return RefinementResult(model, RR, iterations, rms_before, math.sqrt(cost / r.size))


# -----------------------------------------------------------------------------
# Inverse polynomial
# -----------------------------------------------------------------------------

def invFUN(
    ss: Sequence[float],
    theta: np.ndarray,
    radius: float,
) -> np.ndarray:
    m = np.tan(theta)

    ss = np.asarray(ss, dtype=float).ravel()
    poly_coef = ss[::-1].copy()

    # Sole caller (findinvpoly2) filters with np.isfinite, which excludes
    # NaN exactly the same way it excluded the old Inf sentinel -- pick_min
    # stays False, preserving "leave ambiguous multi-root samples
    # unresolved" (unlike omni3d2pixel, which picks the smallest root).
    return _solve_poly_root_per_sample(poly_coef, m, max_real_root=radius)


def findinvpoly2(
    ss: Sequence[float],
    radius: float,
    N: int,
):
    theta = np.arange(-np.pi / 2, 1.20 + 1e-12, 0.01)

    r = invFUN(ss, theta, radius)

    ind = np.isfinite(r)

    theta = theta[ind]
    r = r[ind]

    if len(theta) <= N:
        raise RuntimeError("Not enough valid points to compute inverse polynomial.")

    pol = np.polyfit(theta, r, N)
    err = np.abs(r - np.polyval(pol, theta))

    return pol, err, N


def findinvpoly(
    ss: Sequence[float],
    radius: float,
    N: Optional[int] = None,
):
    if N is None:
        maxerr = np.inf
        N = 1
        pol = None
        err = None

        while maxerr > 0.01:
            N += 1
            pol, err, _ = findinvpoly2(ss, radius, N)
            maxerr = np.max(err)

            if N > 30:
                break

        return pol, err, N

    return findinvpoly2(ss, radius, N)


# -----------------------------------------------------------------------------
# Save/export
# -----------------------------------------------------------------------------

def export_data(
    ocam_model: OCamModel,
    output_dir: str = ".",
    path: Optional[str] = None,
    info: Sequence[str] = (),
) -> Path:
    """
    Write the OCamCalib text results and return the path written.

    ``path`` names the file outright (the GUI asks the user for it); otherwise
    the name stays ``calib_results.txt`` under ``output_dir``. ``info`` lines
    go last, as comments: readers that expect OCamCalib's fixed line order
    have everything they need by then.
    """
    if ocam_model.invpol is None:
        radius = math.sqrt(
            (ocam_model.width / 2.0) ** 2
            + (ocam_model.height / 2.0) ** 2
        )

        ocam_model.invpol, _, _ = findinvpoly(ocam_model.ss, radius)

    out_path = Path(path) if path else Path(output_dir) / "calib_results.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f'Exporting ocam_model to "{out_path.name}"')

    with open(out_path, "w", encoding="utf-8") as fid:
        fid.write(
            "#polynomial coefficients for the DIRECT mapping function "
            "(ocam_model.ss in MATLAB). These are used by cam2world\n\n"
        )

        fid.write(f"{len(ocam_model.ss)} ")
        fid.write(" ".join(f"{v:e}" for v in ocam_model.ss))
        fid.write("\n\n")

        fid.write(
            "#polynomial coefficients for the inverse mapping function "
            "(ocam_model.invpol in MATLAB). These are used by world2cam\n\n"
        )

        fid.write(f"{len(ocam_model.invpol)} ")
        fid.write(" ".join(f"{v:f}" for v in ocam_model.invpol[::-1]))
        fid.write("\n\n")

        fid.write('#center: "row" and "column", starting from 0 (C convention)\n\n')
        fid.write(f"{ocam_model.xc:f} {ocam_model.yc:f}\n\n")

        fid.write('#affine parameters "c", "d", "e"\n\n')
        fid.write(f"{ocam_model.c:f} {ocam_model.d:f} {ocam_model.e:f}\n\n")

        fid.write('#image size: "height" and "width"\n\n')
        fid.write(f"{ocam_model.height:d} {ocam_model.width:d}\n\n")

        if info:
            fid.write("#calibration info, for diagnostics only\n\n")
            for line in info:
                # One comment per entry, whatever the text contains
                fid.write(f"#{' '.join(line.split())}\n")

    print(f"Exported {out_path}")
    return out_path.resolve()
