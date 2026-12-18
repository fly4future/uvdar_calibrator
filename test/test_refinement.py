"""Check the nonlinear refinement (ocam_model.refine_calibration).

Synthetic ground truth: the real UVDAR rig's polynomial, a center off the
image middle, and small affine terms (c, d, e), which the linear OCamCalib
steps cannot represent at all. Board views are projected through it, the
linear solve runs at the true center (the best it can do), and the result is
refined. Models are compared with the truth on rays, not on the training
points.

- Noise-free views: the refinement must recover the camera exactly.
- Views with 0.1 px noise: the truth is out of reach (noise moves the
  optimum), so the test checks that the refinement reaches *the* optimum --
  starting from the truth lands on the same model -- and that, where the
  views cover the image, it beats the linear pipeline (center search +
  linear solve) by a wide margin. Over 12 random view sets that pipeline was
  2.08 px off the truth on average and the refined model 0.49 px, closer in
  every one; the center error fell from 2.0 to 0.4 px.
- An asymmetric shear (d != e) is a turn of the camera about its own axis:
  the refinement must still reproduce the camera up to that turn.

Run: python3 test/test_refinement.py
"""

import contextlib
from dataclasses import replace
import io
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uvdar_calibrator.engine.ocam_model import (  # noqa: E402
    calibrate,
    findcenter,
    matrix_to_rodrigues,
    OCamModel,
    refine_calibration,
    reprojectpoints,
    rodrigues_to_matrix,
    world2cam,
)

TRUTH = OCamModel(
    xc=281.3,
    yc=502.7,
    width=960,
    height=600,
    c=1.0015,
    # Only d + e is observable (d - e is a turn of the camera about its
    # axis, which the board poses absorb), so the truth is in the symmetric
    # form the refinement solves for.
    d=0.0012,
    e=0.0012,
    ss=np.array([-4.707577e02, 0.0, 1.726291e-03, -3.575386e-06, 7.742914e-09]),
)
NOISE_PX = 0.1
N_COLS, N_ROWS, SPACING_MM = 7, 5, 50.0  # the 6x4-square board's point grid


def _views(truth=TRUTH, noise_px=NOISE_PX, n_views=20, seed=3):
    # x-major, y-minor, as the Calibrator generates them
    Xt = np.repeat(np.arange(N_COLS), N_ROWS) * SPACING_MM
    Yt = np.tile(np.arange(N_ROWS), N_COLS) * SPACING_MM
    pts = np.vstack([Xt, Yt, np.zeros_like(Xt)])
    rng = np.random.default_rng(seed)
    Xp, Yp = [], []
    while len(Xp) < n_views:
        R = rodrigues_to_matrix(rng.normal(0, 0.35, 3))
        t = np.array([rng.uniform(-450, 150), rng.uniform(-650, 350), rng.uniform(-1300, -500)])
        m = world2cam(R @ pts + t[:, None], truth)
        if not np.all(np.isfinite(m)):
            continue
        if m[0].min() < 5 or m[0].max() > truth.height - 5:
            continue
        if m[1].min() < 5 or m[1].max() > truth.width - 5:
            continue
        m = m + rng.normal(0, noise_px, m.shape)
        Xp.append(m[0])
        Yp.append(m[1])
    Xp_abs = np.stack(Xp, axis=1)[:, None, :]
    Yp_abs = np.stack(Yp, axis=1)[:, None, :]
    return Xt, Yt, Xp_abs, Yp_abs, list(range(1, n_views + 1))


def _solve(truth, views):
    Xt, Yt, Xp_abs, Yp_abs, ima = views
    with contextlib.redirect_stdout(io.StringIO()):
        RR, ss = calibrate(Xt, Yt, Xp_abs, Yp_abs, truth.xc, truth.yc, 4, ima)
    linear = OCamModel(xc=truth.xc, yc=truth.yc, width=truth.width,
                       height=truth.height, ss=np.asarray(ss))
    return linear, RR, refine_calibration(linear, RR, Xt, Yt, Xp_abs, Yp_abs, ima)


def _image_error(model, truth=TRUTH, turn=0.0, max_rho=None):
    """
    Return the mean/max pixel distance of ``model`` from ``truth``.

    Measured over rays across the image, or those landing within ``max_rho``
    of the center. ``turn`` rotates the rays fed to ``model`` about the
    optical axis.
    """
    theta = np.radians(np.linspace(0, 95, 60))
    phi = np.radians(np.arange(0, 360, 6))
    T, P = np.meshgrid(theta, phi)
    rays = np.vstack([
        np.sin(T).ravel() * np.cos(P).ravel(),
        np.sin(T).ravel() * np.sin(P).ravel(),
        -np.cos(T).ravel(),
    ])
    a = world2cam(rays, truth)
    cs, sn = np.cos(turn), np.sin(turn)
    b = world2cam(np.array([[cs, -sn, 0], [sn, cs, 0], [0, 0, 1]]) @ rays, model)
    inside = (
        np.all(np.isfinite(a), axis=0) & np.all(np.isfinite(b), axis=0)
        & (a[0] >= 0) & (a[0] < truth.height) & (a[1] >= 0) & (a[1] < truth.width)
    )
    if max_rho is not None:
        inside &= np.hypot(a[0] - truth.xc, a[1] - truth.yc) <= max_rho
    d = np.hypot(*(a - b)[:, inside])
    return float(d.mean()), float(d.max())


def test_rodrigues_round_trip():
    rng = np.random.default_rng(0)
    for r in list(rng.normal(0, 1.0, (50, 3))) + [np.zeros(3), np.array([np.pi - 1e-9, 0, 0])]:
        R = rodrigues_to_matrix(r)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.allclose(rodrigues_to_matrix(matrix_to_rodrigues(R)), R, atol=1e-9)


def test_noise_free_views_recover_the_camera():
    linear, _, res = _solve(TRUTH, _views(noise_px=0.0))
    lin_mean, _ = _image_error(linear)
    mean, worst = _image_error(res.model)
    print(f"  noise-free: linear {lin_mean:.3f} px mean off the truth, "
          f"refined {mean:.5f} px mean / {worst:.5f} px max")
    assert res.rms_after < 1e-4, res.rms_after
    assert worst < 1e-3, worst
    assert abs(res.model.c - TRUTH.c) < 1e-6 and abs(res.model.d - TRUTH.d) < 1e-6
    assert res.model.d == res.model.e


def test_noisy_views_reach_the_optimum():
    Xt, Yt, Xp_abs, Yp_abs, ima = _views()
    # The linear pipeline as Calibrator.cal_fromcorners runs it.
    start = OCamModel(xc=TRUTH.height / 2, yc=TRUTH.width / 2,
                      width=TRUTH.width, height=TRUTH.height)
    with contextlib.redirect_stdout(io.StringIO()):
        xc, yc, _, _ = findcenter(start, Xt, Yt, Xp_abs, Yp_abs, 4, ima)
        RR, ss = calibrate(Xt, Yt, Xp_abs, Yp_abs, xc, yc, 4, ima)
    linear = replace(start, xc=xc, yc=yc, ss=np.asarray(ss))
    res = refine_calibration(linear, RR, Xt, Yt, Xp_abs, Yp_abs, ima)

    # The residual comes down to the noise floor...
    assert res.rms_after < 1.1 * NOISE_PX, res.rms_after
    # ...at the least-squares optimum: starting from the true camera lands
    # on the same model.
    from_truth = refine_calibration(TRUTH, RR, Xt, Yt, Xp_abs, Yp_abs, ima)
    assert abs(from_truth.rms_after - res.rms_after) < 1e-6
    same, _ = _image_error(res.model, from_truth.model)
    assert same < 1e-3, same

    # Where the views cover the image, far closer to the truth than linear.
    covered = float(np.nanmax(np.hypot(Xp_abs - TRUTH.xc, Yp_abs - TRUTH.yc)))
    lin_mean, _ = _image_error(linear, max_rho=covered)
    ref_mean, ref_max = _image_error(res.model, max_rho=covered)
    lin_center = np.hypot(linear.xc - TRUTH.xc, linear.yc - TRUTH.yc)
    ref_center = np.hypot(res.model.xc - TRUTH.xc, res.model.yc - TRUTH.yc)
    print(f"  0.1 px noise, within {covered:.0f} px of the center: linear "
          f"{lin_mean:.3f} px mean, refined {ref_mean:.3f} px mean / {ref_max:.3f} px max; "
          f"center {lin_center:.2f} -> {ref_center:.2f} px off "
          f"({res.iterations} iterations, RMS {res.rms_before:.3f} -> {res.rms_after:.3f})")
    assert ref_mean < lin_mean / 2, (ref_mean, lin_mean)
    assert ref_center < lin_center / 2, (ref_center, lin_center)

    # reprojectpoints reports through the affine terms, so it agrees with
    # the solver's own residual.
    with contextlib.redirect_stdout(io.StringIO()):
        _, _, mse = reprojectpoints(res.model, res.RRfin, ima, Xt, Yt, Xp_abs, Yp_abs)
    n = Xp_abs.shape[0] * Xp_abs.shape[2]
    assert abs(np.sqrt(mse / (2 * n)) - res.rms_after) < 1e-9


def test_asymmetric_shear_is_a_turn_of_the_camera():
    truth = replace(TRUTH, d=0.0012, e=-0.0009)
    _, _, res = _solve(truth, _views(truth, noise_px=0.0))
    assert res.rms_after < 1e-4, res.rms_after
    assert res.model.d == res.model.e
    turns = np.radians(np.linspace(-0.2, 0.2, 401))
    best = min(turns, key=lambda a: _image_error(res.model, truth, a)[0])
    mean, worst = _image_error(res.model, truth, best)
    print(f"  asymmetric shear: {mean:.5f} px mean / {worst:.5f} px max "
          f"after a {np.degrees(best):+.3f} deg turn")
    assert worst < 0.01, worst


if __name__ == "__main__":
    test_rodrigues_round_trip()
    test_noise_free_views_recover_the_camera()
    test_noisy_views_reach_the_optimum()
    test_asymmetric_shear_is_a_turn_of_the_camera()
    print("all checks passed")
