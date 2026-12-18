"""
Matplotlib diagnostics for a completed calibration.

Every function here draws into an ``Axes``/``Figure`` handed to it and shows
nothing: :func:`build_diagnostic_figures` assembles the four diagnostics as
plain :class:`matplotlib.figure.Figure` objects, and
the web app renders them to PNG, one tab each on the page. Pyplot is
deliberately not imported -- it is the global figure
manager, and going through it is what used to open one blocking window per
accepted sample (N + 3 windows to close by hand).

They operate on explicit arrays plus an
:class:`~uvdar_calibrator.engine.ocam_model.OCamModel` (no engine/GUI state).
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

from matplotlib.figure import Figure
import numpy as np

from ..engine.ocam_model import (
    idx,
    OCamModel,
    omni3d2pixel,
    world2cam,
)

COLORS = "brgkcm"


def draw_axes(
    ax,
    Xp_abs: np.ndarray,
    Yp_abs: np.ndarray,
    n_sq_y: int,
) -> None:
    Xp_abs = np.asarray(Xp_abs).reshape(-1)
    Yp_abs = np.asarray(Yp_abs).reshape(-1)

    xo_X = Xp_abs[0:: n_sq_y + 1]
    yo_X = Yp_abs[0:: n_sq_y + 1]

    xo_Y = Xp_abs[: n_sq_y + 1]
    yo_Y = Yp_abs[: n_sq_y + 1]

    ax.plot(yo_X, xo_X, "g-", linewidth=2)
    ax.plot(yo_Y, xo_Y, "g-", linewidth=2)

    if len(xo_X) < 2 or len(xo_Y) < 2:
        return

    delta = 40.0

    uX = np.array(
        [
            xo_X[1] - xo_X[0],
            yo_X[1] - yo_X[0],
            0.0,
        ]
    )

    uY = np.array(
        [
            xo_Y[1] - xo_Y[0],
            yo_Y[1] - yo_Y[0],
            0.0,
        ]
    )

    origin = np.array(
        [
            xo_X[0],
            yo_X[0],
            0.0,
        ]
    )

    def normed(v):
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    Xloc = normed(np.cross(uX, np.cross(uX, uY))) + normed(uX)
    Xloc = normed(Xloc) * delta + origin

    Yloc = normed(np.cross(np.cross(uX, uY), uY)) + normed(uY)
    Yloc = normed(Yloc) * delta + origin

    Oloc = normed(np.cross(np.cross(uX, uY), uY)) + normed(
        np.cross(uX, np.cross(uX, uY))
    )
    Oloc = normed(Oloc) * delta + origin

    ax.text(
        Xloc[1],
        Xloc[0],
        "X",
        color="g",
        fontsize=14,
        fontweight="bold",
    )

    ax.text(
        Yloc[1],
        Yloc[0],
        "Y",
        color="g",
        fontsize=14,
        fontweight="bold",
        ha="center",
    )

    ax.text(
        Oloc[1],
        Oloc[0],
        "O",
        color="g",
        fontsize=14,
        fontweight="bold",
    )


def _draw_reprojection_panel(
    ax,
    ocam_model: OCamModel,
    RRfin: np.ndarray,
    kk: int,
    Xt: np.ndarray,
    Yt: np.ndarray,
    Xp_abs: np.ndarray,
    Yp_abs: np.ndarray,
    image: Optional[np.ndarray],
    n_sq_y: int,
    markersize: Optional[float] = None,
) -> None:
    """One sample: its image, detected (+) and reprojected (o) points, the center."""
    k = idx(kk)
    if image is None:
        image = 255 * np.ones((ocam_model.height, ocam_model.width))

    xx = RRfin[:, :, k] @ np.vstack(
        [
            np.asarray(Xt).ravel(),
            np.asarray(Yt).ravel(),
            np.ones(np.asarray(Xt).size),
        ]
    )
    m = world2cam(xx, ocam_model)
    ms = {} if markersize is None else {"markersize": markersize}

    ax.imshow(image, cmap="gray")
    ax.plot(Yp_abs[:, 0, k], Xp_abs[:, 0, k], "r+", **ms)
    ax.plot(m[1, :], m[0, :], COLORS[(kk - 1) % 6] + "o", fillstyle="none", **ms)
    ax.plot(ocam_model.yc, ocam_model.xc, "ro", fillstyle="none", **ms)
    ax.axis([1, ocam_model.width, ocam_model.height, 1])
    ax.set_xticks([])
    ax.set_yticks([])
    draw_axes(ax, Xp_abs[:, 0, k], Yp_abs[:, 0, k], n_sq_y)


def draw_reprojection(
    fig: Figure,
    ocam_model: OCamModel,
    RRfin: np.ndarray,
    ima_proc: Sequence[int],
    Xt: np.ndarray,
    Yt: np.ndarray,
    Xp_abs: np.ndarray,
    Yp_abs: np.ndarray,
    images: Optional[Sequence[np.ndarray]] = None,
    n_sq_y: int = 4,
) -> None:
    """Draw one panel per accepted sample into a single figure's subplot grid."""
    if ocam_model.ss is None:
        print("Need to calibrate before showing image reprojection.")
        return

    ima_proc = list(ima_proc)
    n = len(ima_proc)
    if n == 0:
        return

    # Squarish grid: with 23 samples the panels are small, which is what the
    # per-sample figure (build_reprojection_sample_figure) is for.
    n_cols = int(math.ceil(math.sqrt(n)))
    n_rows = int(math.ceil(n / n_cols))

    for panel, kk in enumerate(ima_proc, start=1):
        k = idx(kk)
        ax = fig.add_subplot(n_rows, n_cols, panel)
        image = images[k] if images is not None and k < len(images) else None
        _draw_reprojection_panel(
            ax, ocam_model, RRfin, kk, Xt, Yt, Xp_abs, Yp_abs, image, n_sq_y,
        )
        ax.set_title(f"Image {kk}", fontsize=9)

    fig.suptitle("Image points (+) and reprojected grid points (o)")


def build_reprojection_sample_figure(
    ocam_model: OCamModel,
    RRfin: np.ndarray,
    kk: int,
    Xt: np.ndarray,
    Yt: np.ndarray,
    Xp_abs: np.ndarray,
    Yp_abs: np.ndarray,
    image: Optional[np.ndarray] = None,
    n_sq_y: int = 4,
    mean_error: Optional[float] = None,
) -> Figure:
    """
    One sample large: the whole image, and a close-up of the grid.

    The overview packs every sample into one figure, where the markers are
    too small to judge; here the right panel is cropped to the detected and
    reprojected points with a margin, and the markers are drawn larger.
    """
    k = idx(kk)
    fig = Figure(figsize=(14, 6), layout="constrained")
    whole = fig.add_subplot(1, 2, 1)
    close = fig.add_subplot(1, 2, 2)
    for ax, size in ((whole, None), (close, 12)):
        _draw_reprojection_panel(
            ax, ocam_model, RRfin, kk, Xt, Yt, Xp_abs, Yp_abs, image, n_sq_y,
            markersize=size,
        )

    rows = Xp_abs[:, 0, k]
    cols = Yp_abs[:, 0, k]
    r0, r1 = np.nanmin(rows), np.nanmax(rows)
    c0, c1 = np.nanmin(cols), np.nanmax(cols)
    margin = max(0.15 * max(r1 - r0, c1 - c0), 15.0)
    close.axis([c0 - margin, c1 + margin, r1 + margin, r0 - margin])
    whole.add_patch(_rectangle(c0 - margin, r0 - margin, c1 - c0 + 2 * margin,
                               r1 - r0 + 2 * margin))

    whole.set_title(f"Image {kk}: whole frame")
    close.set_title("Close-up of the grid")
    title = f"Sample {kk}: detected (+) and reprojected (o) points"
    if mean_error is not None:
        title += f" -- mean reprojection error {mean_error:.3f} px"
    fig.suptitle(title)
    return fig


def _rectangle(x, y, w, h):
    from matplotlib.patches import Rectangle

    return Rectangle((x, y), w, h, fill=False, edgecolor="yellow", linewidth=1)


def draw_error_analysis(
    ax,
    ocam_model: OCamModel,
    RRfin: np.ndarray,
    ima_proc: Sequence[int],
    Xt: np.ndarray,
    Yt: np.ndarray,
    Xp_abs: np.ndarray,
    Yp_abs: np.ndarray,
) -> None:
    err = []
    stderr = []
    MSE = 0.0

    if (
        ocam_model.c is None
        and ocam_model.d is None
        and ocam_model.e is None
    ):
        ocam_model.c = 1.0
        ocam_model.d = 0.0
        ocam_model.e = 0.0

    for i in ima_proc:
        k = idx(i)

        xx = RRfin[:, :, k] @ np.vstack(
            [
                np.asarray(Xt).ravel(),
                np.asarray(Yt).ravel(),
                np.ones(np.asarray(Xt).size),
            ]
        )

        xp1, yp1 = omni3d2pixel(
            ocam_model.ss,
            xx,
            ocam_model.width,
            ocam_model.height,
        )

        xp = (
            xp1 * ocam_model.c
            + yp1 * ocam_model.d
            + ocam_model.xc
        )

        yp = (
            xp1 * ocam_model.e
            + yp1
            + ocam_model.yc
        )

        sqerr = (Xp_abs[:, 0, k] - xp) ** 2 + (
            Yp_abs[:, 0, k] - yp
        ) ** 2

        err.append(float(np.nanmean(np.sqrt(sqerr))))
        stderr.append(float(np.nanstd(np.sqrt(sqerr))))

        MSE += float(np.nansum(sqerr))

        ax.plot(
            Xp_abs[:, 0, k] - xp,
            Yp_abs[:, 0, k] - yp,
            COLORS[(i - 1) % 6] + "+",
        )

    ax.grid(True)
    ax.set_title("Analyse error")
    ax.set_xlabel("X residual [pixels]")
    ax.set_ylabel("Y residual [pixels]")

    print("\nAverage reprojection error computed for each chessboard [pixels]:\n")

    for e, s in zip(err, stderr):
        print(f" {e:3.2f} ± {s:3.2f}")

    print(f"\nAverage error [pixels]\n\n {np.nanmean(err):f}")
    print(f"\nSum of squared errors\n\n {MSE:f}")

    print("ss =")
    print(ocam_model.ss)


def draw_projection_function(fig: Figure, ocam_model: OCamModel) -> None:
    ss = ocam_model.ss

    if ss is None:
        raise ValueError("Cannot plot calibration results because ocam_model.ss is empty.")

    rho = np.arange(
        0,
        int(np.floor(ocam_model.width / 2)) + 1,
        dtype=float,
    )

    f_rho = np.polyval(np.asarray(ss)[::-1], rho)

    angle_deg = np.degrees(np.arctan2(rho, -f_rho)) - 90.0

    ax1 = fig.add_subplot(2, 1, 1)
    ax1.plot(rho, f_rho)
    ax1.grid(True)
    ax1.axis("equal")
    ax1.set_xlabel("Distance 'rho' from the image center in pixels")
    ax1.set_ylabel("f(rho)")
    ax1.set_title("Forward projection function")

    ax2 = fig.add_subplot(2, 1, 2)
    ax2.plot(rho, angle_deg)
    ax2.grid(True)
    ax2.set_xlabel("Distance 'rho' from the image center in pixels")
    ax2.set_ylabel("Degrees")
    ax2.set_title("Angle of optical ray as a function of distance from circle center (pixels)")


def draw_extrinsics(
    ax,
    RRfin: np.ndarray,
    ima_proc: Sequence[int],
    Xt: np.ndarray,
    Yt: np.ndarray,
) -> None:
    """
    Draw every sample's board where it was, in the camera frame; ax must be 3d.

    A board point (X, Y, 0) sits at ``RRfin[:, :, k] @ [X, Y, 1]`` in the
    camera frame: RRfin holds the rotation's first two columns and the
    translation, as OCamCalib stores it.
    """
    X = np.asarray(Xt, dtype=float).ravel()
    Y = np.asarray(Yt, dtype=float).ravel()
    points = np.vstack([X, Y, np.ones_like(X)])
    x0, x1, y0, y1 = X.min(), X.max(), Y.min(), Y.max()
    outline = np.array([[x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], [1, 1, 1, 1, 1]])
    everything = [np.zeros((3, 1))]

    for i in ima_proc:
        k = idx(i)
        color = COLORS[(i - 1) % len(COLORS)]
        P = RRfin[:, :, k] @ points
        B = RRfin[:, :, k] @ outline
        ax.plot(B[0], B[1], B[2], color=color, linewidth=1)
        ax.scatter(P[0], P[1], P[2], color=color, s=3)
        c = P.mean(axis=1)
        ax.text(c[0], c[1], c[2], str(i), fontsize=8)
        everything.append(P)

    ax.scatter([0], [0], [0], marker="^", color="k", s=80)
    ax.text(0, 0, 0, "  camera", fontsize=9)

    # Equal scale on all axes, so the boards keep their shape.
    allp = np.hstack(everything)
    lo, hi = allp.min(axis=1), allp.max(axis=1)
    ax.set_box_aspect(np.maximum(hi - lo, 1e-6))

    ax.set_title("Board positions in the camera frame")
    ax.set_xlabel("X [mm]")
    ax.set_ylabel("Y [mm]")
    ax.set_zlabel("Z [mm]")


def build_diagnostic_figures(
    ocam_model: OCamModel,
    RRfin: np.ndarray,
    ima_proc: Sequence[int],
    Xt: np.ndarray,
    Yt: np.ndarray,
    Xp_abs: np.ndarray,
    Yp_abs: np.ndarray,
    images: Optional[Sequence[np.ndarray]] = None,
    n_sq_y: int = 4,
) -> List[Tuple[str, Figure]]:
    """
    Build the four diagnostics as ``(tab title, Figure)`` pairs.

    Nothing is shown; the web session renders each with ``savefig``. The
    layout engine is set per figure rather than calling ``tight_layout`` here,
    because that needs a renderer these figures do not have until a canvas is
    attached.
    """
    figures: List[Tuple[str, Figure]] = []

    fig_reproj = Figure(figsize=(11, 8))
    draw_reprojection(
        fig_reproj, ocam_model, RRfin, ima_proc, Xt, Yt, Xp_abs, Yp_abs,
        images=images, n_sq_y=n_sq_y,
    )
    figures.append(("Reprojection", fig_reproj))

    fig_err = Figure(figsize=(11, 8), layout="constrained")
    draw_error_analysis(
        fig_err.add_subplot(1, 1, 1),
        ocam_model, RRfin, ima_proc, Xt, Yt, Xp_abs, Yp_abs,
    )
    figures.append(("Error analysis", fig_err))

    fig_proj = Figure(figsize=(11, 8), layout="constrained")
    draw_projection_function(fig_proj, ocam_model)
    figures.append(("Projection function", fig_proj))

    fig_ext = Figure(figsize=(11, 8), layout="constrained")
    draw_extrinsics(
        fig_ext.add_subplot(1, 1, 1, projection="3d"),
        RRfin, ima_proc, Xt, Yt,
    )
    figures.append(("Extrinsics", fig_ext))

    return figures
