"""Stage 5 - FoundationPose tracking.

FoundationPose is a neural pose estimator: given a mesh of an object and an RGB-D frame it
returns the object's pose. It has two networks: one refines a pose it is given, one scores
how well a pose fits the image.

Wraps NVIDIA's foundation-pose-inference-library, with one call we added to it
(`refine_poses`, third_party/refine_poses.patch): refine poses of our choosing
and let the library's score network rank the results.

Refining only reaches a pose close to where it starts: about a quarter of the
object's size sideways. After dropped frames the tool has moved further than
that, so every frame is refined from several starting poses:

    previous    the pose found in the last frame
    predicted   that pose moved on at the tool's last velocity, over the real time since then
    marker      the fiducial pose of this frame, when there is one
    shifted     without a marker pose: the previous pose moved sideways, in 8 directions

and the result the score network ranks highest is kept.

A registration (a search over all orientations, some hundred times slower) is
needed only to start, and again after the track is lost. Lost means the depth
sensor sees past the place where the tool is said to be, or, in a frame that has
a mask of the tool, that most of the tool is said to be outside that mask.

Poses are tool frame -> camera, like every other stage.
Run inside the environment made by third_party/setup_foundationpose.sh.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import geometry as geo

# What a frame's pose came from; `TrackResult.start` holds an index into this.
STARTS = ("registered", "previous", "predicted", "marker", "shifted")


@dataclass
class FoundationPoseConfig:
    """Settings of the tracker."""
    refine_iterations_register: int = 5   # refinement steps per pose when registering
    refine_iterations_track: int = 2      # ...and per starting pose when tracking


@dataclass
class TrackResult:
    """What the tracker found, for the N frames of a recording."""
    T_cam_tool: np.ndarray       # (N, 4, 4), NaN where there is no estimate
    registered: np.ndarray       # (N,) bool, True on frames that were (re)registered
    seconds_per_frame: float     # a typical tracked frame (median): all its starts refined and scored
    # A typical registration: it scores hundreds of pose hypotheses. The first one also builds
    # the networks for this GPU (TensorRT engines) if they are not cached yet; the median leaves that out.
    seconds_per_registration: float
    start: np.ndarray            # (N,) which start won, as an index into STARTS; -1 where there is no estimate
    score: np.ndarray            # (N,) score of the kept pose; only comparable within one frame


def _environment(name: str) -> str:
    """An environment variable set by third_party/env.sh."""
    if name not in os.environ:
        raise RuntimeError(f"{name} is not set; run `source third_party/env.sh` first")
    return os.environ[name]


def _predict(earlier, latest, time_s: float) -> np.ndarray:
    """The pose at `time_s` if the tool kept the velocity it had between two
    (time, pose) samples. Uses real timestamps, so dropped frames are accounted for."""
    (t0, T0), (t1, T1) = earlier, latest
    ahead = (time_s - t1) / (t1 - t0)
    turn = Rotation.from_matrix(T1[:3, :3] @ T0[:3, :3].T).as_rotvec()
    return geo.make_pose(Rotation.from_rotvec(ahead * turn).as_matrix() @ T1[:3, :3],
                         T1[:3, 3] + ahead * (T1[:3, 3] - T0[:3, 3]))


class FoundationPoseTracker:
    """Tracks one tool, given as a mesh, through the frames of a recording."""

    def __init__(self, mesh_path: Path, image_size: tuple[int, int], config: FoundationPoseConfig):
        """Load the mesh and the networks. `image_size` is (width, height)."""
        import trimesh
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

        # The mesh's bounding sphere, in the tool frame.
        self._vertices = vertices = np.asarray(trimesh.load(mesh_path, process=False).vertices)
        self._centre = (vertices.min(0) + vertices.max(0)) / 2
        self._radius = float(np.linalg.norm(vertices - self._centre, axis=1).max())
        # The networks look at a square window this far to each side of the pose. A start
        # shifted by that much covers the tool positions the previous pose cannot reach.
        reach = self._estimator.config.crop_ratio * self._radius
        self._shifts = [reach * np.array([x, y, 0.0]) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y]

    def close(self):
        """Free the GPU memory."""
        self._estimator.close()

    def _frame(self, frame, mask=None):
        """Our RGB-D frame in the library's format."""
        return self._FpFrame(
            np.ascontiguousarray(frame.rgb), np.ascontiguousarray(frame.depth_m, np.float32),
            frame.K.astype(np.float32), mask)

    def run(self, frames, masks: dict[int, np.ndarray], n_frames: int,
            marker_poses: dict[int, np.ndarray] | None = None, progress=None) -> TrackResult:
        """Track the tool through `frames`.

        `masks`: frame index -> tool mask, wherever one is available (needed to register, and used
        to check the track: see `_off_mask`).
        `marker_poses`: frame index -> pose from fiducials, offered as one more start.
        Leave it out for a tool without fiducials."""
        marker_poses = marker_poses or {}
        poses = np.full((n_frames, 4, 4), np.nan)
        start, score = np.full(n_frames, -1), np.full(n_frames, np.nan)
        track_s, register_s = [], []
        recent = []                                            # (time, pose) of the last tracked frames, newest last
        checked = 0                                            # first frame since the track was last checked on a mask
        for frame in frames:
            i = frame.index
            if recent:
                kinds, candidates = self._starts(recent, frame.time_s, marker_poses.get(i))
                refined, scores, elapsed = self._estimator.refine_poses(
                    self._frame(frame), np.stack(candidates), n_refine=self.config.refine_iterations_track)
                best = int(np.argmax(scores))
                pose, start[i], score[i] = refined[best], STARTS.index(kinds[best]), scores[best]
                track_s.append(elapsed)
                if i in masks and self._off_mask(pose, frame.K, masks[i]):
                    # Lost since the last check: those poses go, and the tool is registered again right here.
                    recent, poses[checked:i], start[checked:i], score[checked:i] = [], np.nan, -1, np.nan
            if not recent:
                if i not in masks:
                    continue                                   # nothing to track yet: wait for a frame with a mask
                result = self._estimator.register(self._frame(frame, masks[i]))
                pose, start[i], score[i] = np.asarray(result.pose, float), 0, result.score
                register_s.append(result.elapsed_s)
            if self._seen_through(pose, frame):
                recent, start[i], score[i] = [], -1, np.nan    # lost: register again at the next frame with a mask
            else:
                poses[i] = pose
                recent = (recent + [(frame.time_s, pose)])[-2:]
            if i in masks:
                checked = i + 1
            if progress:
                progress(i)
        return TrackResult(poses, start == 0, float(np.median(track_s)) if track_s else float("nan"),
                           float(np.median(register_s)) if register_s else float("nan"), start, score)

    def _starts(self, recent, time_s: float, marker_pose) -> tuple[list[str], list[np.ndarray]]:
        """The starting poses to try in a frame, and what each one is (see the module docstring)."""
        previous = recent[-1][1]
        kinds, poses = ["previous"], [previous]
        if len(recent) == 2:
            kinds, poses = kinds + ["predicted"], poses + [_predict(*recent, time_s)]
        if marker_pose is not None:
            return kinds + ["marker"], poses + [marker_pose]
        shifted = [geo.make_pose(previous[:3, :3], previous[:3, 3] + shift) for shift in self._shifts]
        return kinds + ["shifted"] * len(shifted), poses + shifted

    def _off_mask(self, pose: np.ndarray, K: np.ndarray, mask: np.ndarray) -> bool:
        """True if the tool cannot be where `pose` puts it because its mask is elsewhere: more than half
        of the mesh's corners fall outside the mask."""
        pixels = np.round(geo.project(self._vertices, K, pose)).astype(int)
        inside = (pixels >= 0).all(1) & (pixels < mask.shape[::-1]).all(1)
        return (mask[pixels[inside, 1], pixels[inside, 0]] > 0).sum() < len(pixels) / 2

    def _seen_through(self, pose: np.ndarray, frame) -> bool:
        """True if the tool cannot be where `pose` puts it: the depth sensor, looking at the
        tool's centre, measures something behind the whole tool (or the centre is not in view).
        Something nearer only means the tool is hidden, which is not a reason to give up."""
        centre = geo.transform(pose, self._centre)
        if centre[2] <= 0:
            return True
        u, v = np.round(geo.project(centre, frame.K)).astype(int)
        height, width = frame.depth_m.shape
        if not (0 <= u < width and 0 <= v < height):
            return True
        return frame.depth_m[v, u] > centre[2] + self._radius
