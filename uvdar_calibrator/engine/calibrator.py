"""
GUI-agnostic calibration engine.

``Calibrator`` mirrors the shape of ROS image_pipeline's
``Calibrator``/``MonoCalibrator``: a small engine class holding the
accepted-sample database (``db``), readiness (``goodenough``) and
calibration state, with ``handle_frame`` as the direct analogue of ROS's
``handle_msg`` -- one photo == one "frame". The OCamCalib solver math lives
in :mod:`uvdar_calibrator.engine.ocam_model`; sample selection lives in
:mod:`uvdar_calibrator.engine.coverage`.

Behavioral note (intentional change from the old single-file tool): images
that are too similar to an already-accepted sample are *rejected* rather
than used unconditionally, so the accepted sample count for a folder is
typically lower than the number of successfully-detected images.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from . import coverage
from .board import LedGridBoard
from .detection import PATTERN_LED_GRID, get_corners, save_detected_marker_preview
from .ocam_model import (
    calibrate,
    export_data,
    findcenter,
    OCamModel,
    recomp_corner_calib,
    refine_calibration,
    reprojectpoints,
)


@dataclass
class Sample:
    """One accepted calibration view."""

    params: List[float]            # [p_x, p_y, p_size, skew]
    image: np.ndarray              # grayscale image
    corners: np.ndarray            # (n_points, 2) [row, col], flat x-major/y-minor
    image_path: str
    # Bin-classification metric for this view. A pure function of corners,
    # board and image_size, none of which change after acceptance -- so it is
    # computed once here rather than re-swept out of the whole db by every
    # consumer that wants the bin report.
    metric: Optional[dict] = None


@dataclass
class FrameResult:
    """Outcome of feeding one photo to Calibrator.handle_frame."""

    image_path: str
    detected: bool                             # markers found at all
    accepted: bool                             # added to the sample db
    reason: str                                # human-readable feedback line
    params: Optional[List[float]] = None       # [p_x, p_y, p_size, skew] if detected
    similar_to: Optional[int] = None           # 1-based index of nearest db sample if rejected
    sample_number: Optional[int] = None        # 1-based db index if accepted
    corners: Optional[np.ndarray] = None       # detected points [row, col] if detected
    progress: List[Tuple[str, float, float, float]] = field(default_factory=list)
    goodenough: bool = False


@dataclass
class CalibratorConfig:
    """
    Non-board Calibrator settings: solver + sample-selection tuning, plus
    the live-camera lens property (fov_radius_frac).

    Bundled into one object so callers pass it around as a single value
    instead of re-declaring each field as a separate parameter at every
    hop. Board geometry (n_sq_x/n_sq_y/spacing_mm) is deliberately NOT
    here -- it already has its own home in LedGridBoard.
    """

    taylor_order: int = 4
    preview_dir: Optional[str] = None
    # Which target get_corners looks for: detection.PATTERN_LED_GRID or
    # detection.PATTERN_CHESSBOARD.
    pattern: str = PATTERN_LED_GRID
    sample_threshold: float = coverage.DEFAULT_SAMPLE_THRESHOLD
    param_ranges: Tuple[float, float, float, float] = coverage.DEFAULT_PARAM_RANGES
    min_db_size: int = coverage.DEFAULT_MIN_DB_SIZE
    save_previews_for_rejected: bool = True
    # Fraction of min(width, height)/2 covered by the camera's usable (e.g.
    # fisheye) image circle, assumed centered on the frame. None (default)
    # means "use the full rectangular frame" -- see coverage.get_parameters'
    # valid_region for why this matters.
    fov_radius_frac: Optional[float] = None
    # Hard cap on len(db): once reached, further frames are rejected rather
    # than appended, so accepted samples' full-resolution images (retained
    # for diagnostic plots and sample browsing) can't grow unbounded over a
    # long-running session. None (default) means no cap; live_node.py sets
    # a real default. Unrelated to min_db_size, which is a *readiness*
    # threshold, not a retention limit.
    max_accepted_samples: Optional[int] = None
    # Finish the solve with ocam_model.refine_calibration (OCamCalib's
    # "Calibration Refinement"): nonlinear least squares over the poses and
    # every intrinsic, which the linear steps only approximate.
    refine: bool = True


class Calibrator:
    """Incremental sample collection + OCamCalib solve over accepted samples."""

    def __init__(self, board: LedGridBoard, config: Optional[CalibratorConfig] = None):
        config = config or CalibratorConfig()
        self.board = board
        self.taylor_order = int(config.taylor_order)
        if self.taylor_order < 4:
            # ocam_model.omni_find_parameters_fun hardcodes min_order=4; a
            # lower value here doesn't error there, it silently produces a
            # truncated ss polynomial with degraded accuracy. Enforced once,
            # here, since this is the shared construction point for the CLI,
            # live node, and GUI (whose Spinbox(from_=4) already prevents
            # this in practice, but shouldn't be the only thing that does).
            raise ValueError(
                f"taylor_order must be >= 4 (got {self.taylor_order}); "
                "the solver's omni_find_parameters_fun hardcodes a minimum order of 4."
            )
        self.preview_dir = Path(config.preview_dir) if config.preview_dir else None
        self.pattern = config.pattern
        # The live node sets this False so a camera stream full of rejected
        # near-duplicates doesn't flood the preview directory with files.
        self.save_previews_for_rejected = bool(config.save_previews_for_rejected)
        self.sample_threshold = float(config.sample_threshold)
        self.param_ranges = tuple(config.param_ranges)
        self.min_db_size = int(config.min_db_size)
        self.fov_radius_frac = (
            float(config.fov_radius_frac) if config.fov_radius_frac is not None else None
        )
        self.max_accepted_samples = (
            int(config.max_accepted_samples) if config.max_accepted_samples is not None else None
        )
        self.refine = bool(config.refine)

        self.db: List[Sample] = []
        self.goodenough = False
        self.calibrated = False
        self.image_size: Optional[Tuple[int, int]] = None  # (width, height)

        self.last_ocam_model: Optional[OCamModel] = None
        self.RRfin: Optional[np.ndarray] = None
        self.reprojection_err: Optional[np.ndarray] = None
        self.reprojection_stderr: Optional[np.ndarray] = None
        self.reprojection_mse: Optional[float] = None
        self.solve_info: List[str] = []

    @property
    def board(self) -> LedGridBoard:
        return self._board

    @board.setter
    def board(self, board: LedGridBoard) -> None:
        """
        Replace the target geometry and rebuild the world point grid.

        ``Xt``/``Yt`` are derived from the board, so they must follow every
        swap: a live session can change the grid between captures, and a stale
        world grid makes the solver combine arrays from two different point
        counts (a numpy broadcast error, not a meaningful calibration
        failure). Any previously solved model is stale under the new geometry.
        """
        self._board = board
        self._rebuild_world_points()
        self.calibrated = False

    def _rebuild_world_points(self) -> None:
        # Board/world coordinates in millimeters, x-major/y-minor
        # (MATLAB/OCamCalib indexing; must match detector point order).
        Xt = []
        Yt = []
        for x in range(self._board.n_sq_x + 1):
            for y in range(self._board.n_sq_y + 1):
                Xt.append(x * self._board.spacing_mm)
                Yt.append(y * self._board.spacing_mm)
        self.Xt = np.asarray(Xt, dtype=float).reshape(-1, 1)
        self.Yt = np.asarray(Yt, dtype=float).reshape(-1, 1)

    # ------------------------------------------------------------------
    # Sample collection
    # ------------------------------------------------------------------

    def db_params(self) -> List[List[float]]:
        return [s.params for s in self.db]

    def _build_metric(self, corners, image_path: str) -> Optional[dict]:
        """Bin-classification metric for one view, or None if unclassifiable."""
        return coverage.sample_metric(
            corners,
            self.board,
            self.image_size,
            label=Path(image_path).name or "<array>",
            valid_region=self.valid_region_px(),
        )

    def db_metrics(self) -> List[dict]:
        """Return cached per-sample metrics, skipping unclassifiable views."""
        return [s.metric for s in self.db if s.metric is not None]

    def valid_region_px(self) -> Optional[Tuple[float, float, float]]:
        """(cx, cy, radius) in pixels, or None for the full rectangular frame."""
        if self.fov_radius_frac is None or self.image_size is None:
            return None
        width, height = self.image_size
        cx, cy = width / 2.0, height / 2.0
        radius = self.fov_radius_frac * min(width, height) / 2.0
        return (cx, cy, radius)

    def handle_frame(self, image: np.ndarray, image_path: str = "") -> FrameResult:
        """
        Detect markers, decide accept/reject, update self.db.

        One image == one "frame" (analogue of ROS handle_msg).
        """
        name = Path(image_path).name if image_path else "<array>"

        height, width = image.shape[:2]
        if self.image_size is None:
            self.image_size = (int(width), int(height))
        elif self.image_size != (int(width), int(height)):
            return self._result(
                image_path,
                detected=False,
                accepted=False,
                reason=(
                    f"{name}: skipped -- image size {width}x{height} does not match "
                    f"first image {self.image_size[0]}x{self.image_size[1]}"
                ),
            )

        ok, corners, _ = get_corners(image, self.board, self.pattern)

        if not ok or corners is None:
            return self._result(
                image_path,
                detected=False,
                accepted=False,
                reason=f"{name}: no markers detected",
            )

        params = coverage.get_parameters(
            corners, self.board, self.image_size, valid_region=self.valid_region_px()
        )

        if not coverage.is_good_sample(
            params, self.db_params(), self.sample_threshold, self.param_ranges
        ):
            if self.preview_dir is not None and self.save_previews_for_rejected:
                self._save_preview(image, corners, image_path)
            distances = [
                coverage.param_distance(params, p, self.param_ranges)
                for p in self.db_params()
            ]
            nearest = int(np.argmin(distances)) + 1
            return self._result(
                image_path,
                detected=True,
                accepted=False,
                params=params,
                similar_to=nearest,
                corners=corners,
                reason=(
                    f"{name}: rejected -- too similar to sample {nearest} "
                    f"({Path(self.db[nearest - 1].image_path).name}, "
                    f"distance {min(distances):.3f} <= {self.sample_threshold})"
                ),
            )

        if self.max_accepted_samples is not None and len(self.db) >= self.max_accepted_samples:
            return self._result(
                image_path,
                detected=True,
                accepted=False,
                params=params,
                corners=corners,
                reason=(
                    f"{name}: rejected -- accepted-sample cap reached "
                    f"({self.max_accepted_samples}); not retaining more images"
                ),
            )

        if self.preview_dir is not None:
            self._save_preview(image, corners, image_path)

        self.db.append(
            Sample(
                params=params,
                image=image,
                corners=corners,
                image_path=image_path,
                metric=self._build_metric(corners, image_path),
            )
        )
        self.calibrated = False  # db changed; any previous solve is stale

        p_str = ", ".join(f"{v:.2f}" for v in params)
        return self._result(
            image_path,
            detected=True,
            accepted=True,
            params=params,
            corners=corners,
            sample_number=len(self.db),
            reason=f"{name}: added as sample {len(self.db)}, p=[{p_str}]",
        )

    def _result(
        self, image_path, detected, accepted, reason,
        params=None, similar_to=None, corners=None, sample_number=None,
    ) -> FrameResult:
        self.goodenough, progress = coverage.compute_goodenough(
            self.db_params(), self.param_ranges, self.min_db_size
        )
        return FrameResult(
            image_path=image_path,
            detected=detected,
            accepted=accepted,
            reason=reason,
            params=params,
            similar_to=similar_to,
            corners=corners,
            sample_number=sample_number,
            progress=progress,
            goodenough=self.goodenough,
        )

    def _save_preview(self, image, corners, image_path) -> None:
        try:
            self.preview_dir.mkdir(parents=True, exist_ok=True)
            stem = Path(image_path).stem if image_path else f"frame_{len(self.db) + 1}"

            preview_path = self.preview_dir / f"{stem}_detected.bmp"
            save_detected_marker_preview(image, corners, preview_path)

            debug_path = self.preview_dir / f"{stem}_points.txt"
            with open(debug_path, "w", encoding="utf-8") as f:
                f.write("index,row_px,col_px,Xt_mm,Yt_mm\n")
                for idx, (row, col) in enumerate(corners, start=1):
                    f.write(
                        f"{idx},{row:.6f},{col:.6f},"
                        f"{self.Xt[idx - 1, 0]:.6f},{self.Yt[idx - 1, 0]:.6f}\n"
                    )
        except Exception as exc:
            print(f"  preview save failed for {image_path}: {exc}")

    # ------------------------------------------------------------------
    # Calibration over the accepted db
    # ------------------------------------------------------------------

    def assemble(self):
        """Assemble solver arrays from the accepted samples only."""
        n = len(self.db)
        n_points = self.board.n_points

        for k, sample in enumerate(self.db, start=1):
            if len(sample.corners) != n_points:
                raise RuntimeError(
                    f"sample {k} has {len(sample.corners)} points but the "
                    f"board expects {n_points}; the sample set and board "
                    "geometry disagree -- clear the samples or restore the "
                    "previous grid"
                )

        Xp_abs = np.full((n_points, 1, n), np.nan, dtype=float)
        Yp_abs = np.full((n_points, 1, n), np.nan, dtype=float)

        for k, sample in enumerate(self.db):
            Xp_abs[:, 0, k] = sample.corners[:, 0]
            Yp_abs[:, 0, k] = sample.corners[:, 1]

        ima_proc = list(range(1, n + 1))  # MATLAB-style 1-based sample numbers

        return Xp_abs, Yp_abs, ima_proc

    def cal_fromcorners(
        self,
        refine_corners: bool = False,
    ) -> OCamModel:
        """
        Run the OCamCalib solve over self.db and set self.calibrated.

        Steps mirror the original workflow: initial calibration -> find
        center -> optional corner refinement -> final calibration ->
        nonlinear refinement (unless ``refine`` is off).
        """
        if not self.db:
            raise RuntimeError("No accepted samples. Feed images through handle_frame first.")

        if self.image_size is None:
            raise RuntimeError("Image size unknown; no frames were processed.")

        width, height = self.image_size
        Xp_abs, Yp_abs, ima_proc = self.assemble()

        # xc paired with height and yc with width looks backwards at a glance
        # (naive expectation: xc/width, yc/height) but is correct -- verified
        # by tracing the pairing through calibrate(), omni_find_parameters_fun,
        # and reprojectpoints, which all consistently treat "xc"/"X" as the
        # row axis. This matches assemble(): Xp_abs = corners[:, 0] is row
        # data (ranges over height), Yp_abs = corners[:, 1] is col data
        # (ranges over width). Do not "fix" this to xc=width/2.0 -- that
        # would silently break calibration, not correct it.
        model = OCamModel(
            xc=height / 2.0,
            yc=width / 2.0,
            width=int(width),
            height=int(height),
            c=1.0,
            d=0.0,
            e=0.0,
        )

        print("\nStep 3: Initial calibration")
        RRfin, ss = calibrate(
            self.Xt, self.Yt, Xp_abs, Yp_abs,
            model.xc, model.yc, self.taylor_order, ima_proc,
        )
        if np.isscalar(RRfin) or np.size(RRfin) == 1:
            raise RuntimeError("Calibration failed while computing extrinsics.")

        # model is owned exclusively by this method from here on: every
        # field is assigned here, at an explicit point, never mutated
        # inside a helper -- findcenter returns (xc, yc, ss, RRfin) instead
        # of mutating the model it's given.
        model.ss = np.asarray(ss, dtype=float)
        reprojectpoints(model, RRfin, ima_proc, self.Xt, self.Yt, Xp_abs, Yp_abs)
        print("ss =")
        print(model.ss)

        print("\nStep 4: Find center")
        model.xc, model.yc, model.ss, RRfin = findcenter(
            model, self.Xt, self.Yt, Xp_abs, Yp_abs, self.taylor_order, ima_proc
        )

        if refine_corners:
            print("\nStep 5: Calibration refinement / recompute corners")
            recomp_corner_calib(
                model, [s.image for s in self.db], Xp_abs, Yp_abs, ima_proc
            )
        else:
            print("\nStep 5: Skipping corner recomputation for UV dot pattern")
            print(
                "Reason: UV-dot extraction already gives measured marker centers; "
                "recomputing corners is optional."
            )

        print("\nStep 5b: Final calibration after center finding")
        RRfin, ss = calibrate(
            self.Xt, self.Yt, Xp_abs, Yp_abs,
            model.xc, model.yc, self.taylor_order, ima_proc,
        )
        if np.isscalar(RRfin) or np.size(RRfin) == 1:
            raise RuntimeError("Final calibration failed while computing extrinsics.")

        model.ss = np.asarray(ss, dtype=float)
        err, stderr, mse = reprojectpoints(
            model, RRfin, ima_proc, self.Xt, self.Yt, Xp_abs, Yp_abs
        )
        print("ss =")
        print(model.ss)

        refinement = "off"
        if self.refine:
            print("\nStep 6: Nonlinear refinement of poses and intrinsics")
            try:
                refined = refine_calibration(
                    model, RRfin, self.Xt, self.Yt, Xp_abs, Yp_abs, ima_proc
                )
            except (RuntimeError, np.linalg.LinAlgError) as exc:
                refinement = f"FAILED ({exc})"
                print(f"Refinement skipped ({exc}); keeping the linear solution.")
            else:
                refinement = "ok"
                print(
                    f"{refined.iterations} iteration(s), RMS residual "
                    f"{refined.rms_before:.4f} -> {refined.rms_after:.4f} px"
                )
                model, RRfin = refined.model, refined.RRfin
                err, stderr, mse = reprojectpoints(
                    model, RRfin, ima_proc, self.Xt, self.Yt, Xp_abs, Yp_abs
                )
                print(f"ss =\n{model.ss}\ncenter = {model.xc:.4f}, {model.yc:.4f}")
                print(f"affine c, d, e = {model.c:.6f}, {model.d:.6f}, {model.e:.6f}")

        self.last_ocam_model = model
        self.RRfin = RRfin
        self.reprojection_err = err
        self.reprojection_stderr = stderr
        self.reprojection_mse = float(mse)
        self.solve_info = self._describe_solve(refinement)
        self.calibrated = True

        return model

    # ------------------------------------------------------------------
    # Reporting / persistence
    # ------------------------------------------------------------------

    def _describe_solve(self, refinement: str) -> List[str]:
        """
        Summarize the solve that just finished, for the exported file.

        Taken at solve time, since the samples can change before the export.
        """
        board = self.board
        ready, progress = coverage.compute_goodenough(
            self.db_params(), self.param_ranges, self.min_db_size
        )
        covered = ", ".join(f"{name} {100 * p:.0f} %" for name, _, _, p in progress)
        model = self.last_ocam_model
        points = np.vstack([s.corners for s in self.db])
        furthest = np.max(np.hypot(points[:, 0] - model.xc, points[:, 1] - model.yc))
        return [
            f"date: {datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}",
            f"target: {self.pattern}, {board.n_sq_x}x{board.n_sq_y} squares, "
            f"{board.spacing_mm:g} mm",
            f"samples: {len(self.db)} (ready: {'yes' if ready else 'no'})",
            f"coverage: {covered}",
            f"reprojection error: mean {np.nanmean(self.reprojection_err):.3f} px, "
            f"worst sample {np.nanmax(self.reprojection_err):.3f} px",
            f"furthest point from center: {furthest:.0f} px",
            f"refinement: {refinement}, order {self.taylor_order}",
        ]

    def report(self) -> str:
        """
        Render the text report.

        Readiness progress + supplementary bin hints (+ reprojection error
        once calibrated).
        """
        goodenough, progress = coverage.compute_goodenough(
            self.db_params(), self.param_ranges, self.min_db_size
        )
        lines = [coverage.format_progress(progress, goodenough, len(self.db))]

        metrics = self.db_metrics()
        if metrics:
            lines.append("")
            lines.append(coverage.format_bin_coverage(coverage.compute_bin_coverage(metrics)))

        if self.calibrated and self.last_ocam_model is not None:
            avg = float(np.nanmean(self.reprojection_err))
            lines.append("")
            lines.append(
                f"Calibrated: avg reprojection error {avg:.3f} px, "
                f"center=({self.last_ocam_model.xc:.2f}, {self.last_ocam_model.yc:.2f})"
            )

        return "\n".join(lines)

    def export_txt(
        self, output_dir: str = ".", path: Optional[str] = None, camera: str = ""
    ) -> Optional[Path]:
        """
        Export the OCamCalib text results; return where they landed.

        ``camera`` says which camera it was, for the info at the end of the file.
        """
        if not self.calibrated:
            print("\nNo calibration data available. You must first calibrate your camera.\n")
            return None

        # Set in the published Docker image, see the Dockerfile
        version = os.environ.get("UVDAR_CALIBRATOR_VERSION") or "dev"
        commit = os.environ.get("UVDAR_CALIBRATOR_COMMIT") or "unknown"
        info = [
            f"calibrator: {version} ({commit[:7]})",
            f"camera: {camera or 'unknown'}",
            *self.solve_info,
        ]
        written = export_data(
            self.last_ocam_model, output_dir=output_dir, path=path, info=info
        )
        print("done")
        return written
