"""Stage 4 - FoundationPose tracking.

Wraps NVIDIA's foundation-pose-inference-library: one `register` call on a frame
where the tool's mask is known, then `track` on every following frame. If the
tracked pose drifts away from where the markers say the tool is, the tracker is
re-registered at the next frame that has a mask.

Poses are tool frame -> camera, like every other stage.
Run inside the environment made by third_party/setup_foundationpose.sh.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import geometry as geo


@dataclass
class FoundationPoseConfig:
    refine_iterations_register: int = 5
    refine_iterations_track: int = 2
    # Re-register when FoundationPose and the marker pose disagree by more than this.
    max_drift_m: float = 0.03
    max_drift_deg: float = 45.0


@dataclass
class TrackResult:
    T_cam_tool: np.ndarray       # (N, 4, 4), NaN where there is no estimate
    registered: np.ndarray       # (N,) bool, True on frames that were (re)registered
    register_scores: list[float]
    seconds_per_frame: float     # a typical track call (median)
    # A typical registration: it scores hundreds of pose hypotheses, so it costs
    # hundreds of track calls. The first one also builds the TensorRT engines if
    # they are not cached yet; the median leaves that out.
    seconds_per_registration: float = float("nan")


def _environment(name: str) -> str:
    if name not in os.environ:
        raise RuntimeError(f"{name} is not set; run `source third_party/env.sh` first")
    return os.environ[name]


class FoundationPoseTracker:
    def __init__(self, mesh_path: Path, image_size: tuple[int, int], config: FoundationPoseConfig):
        from foundation_pose_nvidia import Estimator, EstimatorOptions, RuntimeConfig
        from foundation_pose_nvidia import RgbdFrame as FpFrame
        self._FpFrame = FpFrame
        self.config = config
        options = EstimatorOptions(
            cad_path=Path(mesh_path),
            refine_model_path=Path(_environment("FP_REFINE_MODEL")),
            score_model_path=Path(_environment("FP_SCORE_MODEL")),
            engine_cache_dir=Path(_environment("FP_ENGINE_CACHE")),
            mesh_unit_scale=1.0)
        width, height = image_size
        runtime = RuntimeConfig(
            max_image_width=width, max_image_height=height,
            n_refine_iters=config.refine_iterations_register,
            n_track_iters=config.refine_iterations_track)
        self._estimator = Estimator(options, runtime)

    def close(self):
        self._estimator.close()

    def _frame(self, frame, mask=None):
        return self._FpFrame(
            np.ascontiguousarray(frame.rgb), np.ascontiguousarray(frame.depth_m, np.float32),
            frame.K.astype(np.float32), mask)

    def run(self, frames, masks: dict[int, np.ndarray], reference: dict[int, np.ndarray],
            n_frames: int, progress=None) -> TrackResult:
        """`masks`: frame index -> tool mask, wherever one is available.
        `reference`: frame index -> marker-based pose, used only to notice drift."""
        poses = np.full((n_frames, 4, 4), np.nan)
        registered = np.zeros(n_frames, bool)
        scores, track_s, register_s, tracking = [], [], [], False
        for frame in frames:
            i = frame.index
            if not tracking:
                if i not in masks:
                    continue                                   # wait for a frame with a mask
                result = self._estimator.register(self._frame(frame, masks[i]))
                scores.append(float(result.score))
                registered[i] = tracking = True
            else:
                result = self._estimator.track(self._frame(frame))
            poses[i] = result.pose
            (register_s if registered[i] else track_s).append(result.elapsed_s)
            if i in reference and self._drifted(poses[i], reference[i]):
                tracking = False                               # re-register on the next masked frame
            if progress:
                progress(i)
        return TrackResult(poses, registered, scores,
                           float(np.median(track_s)) if track_s else float("nan"),
                           float(np.median(register_s)) if register_s else float("nan"))

    def _drifted(self, pose, reference) -> bool:
        offset = np.linalg.norm(pose[:3, 3] - reference[:3, 3])
        angle = geo.rotation_angle_deg(pose[:3, :3].T @ reference[:3, :3])
        return offset > self.config.max_drift_m or angle > self.config.max_drift_deg
