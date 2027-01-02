"""Step 1 - the tool as the motion capture system saw it.

A motion capture file (.c3d) holds, per sample (120 a second here), the 3D position of every reflective
sphere ("marker") it could see, in its own room frame ("mocap frame"). The markers glued to the tool
belong to one rigid body, named in the file. This module turns them into a pose of that body per sample:

    marker_model   where each marker sits on the body, in a frame fixed to the body
    fit_poses      the body pose per sample: the rotation and shift that put the model on the seen markers
    RigidBody      the result, and the pose at any time in between samples

Body frame (called the "tool" frame in the saved file): origin at the centre of the markers that are seen
most of the time, axes along the directions in which those markers are spread most, second most, least.
It is fixed to the tool but otherwise arbitrary; the tip is a point in it (tip.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import ezc3d
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from pose import geometry as geo

MIN_MARKERS = 4        # a pose needs 3 markers; with 4 one wrongly labelled marker still shows as a misfit
MAX_GAP_S = 0.1        # poses are interpolated across at most 0.1 s without a mocap pose (12 samples at 120 Hz):
#                        a hand moving at 0.1 m/s and stopping within the gap bends the path by about 1 mm
MODEL_ROUNDS = 4       # rounds of averaging in `marker_model`; the model stops changing after 2-3
MODEL_SAMPLES = 4000   # samples the model is averaged over: bounds the run time, noise is averaged out long before
MODEL_MIN_SEEN = 20    # a marker gets a place in the model only if seen in 20 of those samples
OUTLIER_FACTOR = 5.0   # a marker further from the model than 5 x the typical misfit is left out of a pose
SPEED_STEP_S = 1 / 60  # speed is the distance moved over +-1/60 s: two mocap samples either side at 120 Hz
_METRES = {"mm": 1e-3, "cm": 1e-2, "m": 1.0}


def rigid_fit(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rotation R (3, 3) and shift t (3,) that best put points `source` (N, 3) on `target` (N, 3):
    least squares over R @ source + t - target (the Kabsch method)."""
    centre_s, centre_t = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((source - centre_s).T @ (target - centre_t))
    flip = np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))])       # keeps R a rotation, not a mirror image
    R = vt.T @ flip @ u.T
    return R, centre_t - R @ centre_s


def read_markers(path: str, body: str) -> tuple[np.ndarray, float, list[str]]:
    """The markers of rigid body `body` in a .c3d file: positions (S, M, 3) in metres in the mocap frame
    (NaN where a marker was not seen), samples per second, and the M marker names."""
    c3d = ezc3d.c3d(path)
    point = c3d["parameters"]["POINT"]
    labels, block = list(point["LABELS"]["value"]), 2
    while f"LABELS{block}" in point:                     # the format stores long name lists in several blocks
        labels += list(point[f"LABELS{block}"]["value"])
        block += 1
    mine = [i for i, label in enumerate(labels) if label.startswith(body + ":")]
    if not mine:
        raise ValueError(f"no markers of rigid body {body!r} in {path}; it has {sorted(set(labels))[:20]}")
    positions = np.transpose(c3d["data"]["points"][:3, mine], (2, 1, 0)) * _METRES[point["UNITS"]["value"][0]]
    return positions, float(point["RATE"]["value"][0]), [labels[i] for i in mine]


def marker_model(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where each marker sits on the body: (M, 3) in the body frame (NaN for a marker hardly ever seen), and
    (M,) bool "core" = the markers seen at least half as often as the most seen one. `positions`: (S, M, 3).

    The samples that show all core markers are laid on top of each other and averaged, a few times over
    (generalised Procrustes); markers seen less often are averaged from the samples that have them."""
    seen = ~np.isnan(positions[..., 0])
    core = seen.mean(0) > 0.5 * seen.mean(0).max()
    full = np.nonzero(seen[:, core].all(1))[0]
    full = full[:: max(1, len(full) // MODEL_SAMPLES)]
    model = np.where(core[:, None], positions[full[0]], np.nan)
    for _ in range(MODEL_ROUNDS):
        total, count = np.zeros_like(model), np.zeros(len(model))
        for i in full:
            R, t = rigid_fit(positions[i, core], model[core])
            total[seen[i]] += (positions[i] @ R.T + t)[seen[i]]
            count[seen[i]] += 1
        model = np.where(count[:, None] >= MODEL_MIN_SEEN, total / np.maximum(count, 1)[:, None], np.nan)
    centre = model[core].mean(0)
    axes = np.linalg.svd(model[core] - centre)[2]        # rows: directions of most, second most, least spread
    if np.linalg.det(axes) < 0:
        axes[2] *= -1                                    # right-handed
    return (model - centre) @ axes.T, core


def fit_poses(positions: np.ndarray, model: np.ndarray, core: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """The body pose per sample: `T_mocap_body` (S, 4, 4), NaN where fewer than `MIN_MARKERS` markers fit,
    how many markers each pose used (S,), and the median misfit of a marker in metres.

    A first pass on the core markers measures the typical misfit. In the second pass every seen marker is
    used, and the worst one is left out, one at a time, while it is off by more than `OUTLIER_FACTOR` x typical."""
    def misfit(i, use):
        """Pose of sample i from the markers `use`, and how far each of them is from the model."""
        R, t = rigid_fit(model[use], positions[i, use])
        return R, t, np.linalg.norm(model[use] @ R.T + t - positions[i, use], axis=1)

    seen = ~np.isnan(positions[..., 0]) & ~np.isnan(model[:, 0])
    typical = np.median(np.concatenate([misfit(i, use)[2] for i, use in enumerate(seen & core) if use.sum() >= 3]))
    poses, used = np.full((len(positions), 4, 4), np.nan), np.zeros(len(positions), int)
    for i, use in enumerate(seen.copy()):
        if use.sum() < 3:
            continue
        R, t, error = misfit(i, use)
        while use.sum() > MIN_MARKERS and error.max() > OUTLIER_FACTOR * typical:
            use[np.nonzero(use)[0][np.argmax(error)]] = False
            R, t, error = misfit(i, use)
        if use.sum() >= MIN_MARKERS and error.max() <= OUTLIER_FACTOR * typical:
            poses[i], used[i] = geo.make_pose(R, t), use.sum()
    return poses, used, float(typical)


@dataclass
class RigidBody:
    """The tool's motion capture body over one recording."""
    rate_hz: float               # mocap samples per second
    labels: list[str]            # (M) marker names
    model_m: np.ndarray          # (M, 3) markers in the body frame, metres
    core: np.ndarray             # (M,) bool, markers seen most of the time
    T_mocap_body: np.ndarray     # (S, 4, 4) body pose per sample, NaN where it has none
    markers_used: np.ndarray     # (S,) markers behind each pose, 0 = no pose

    def __post_init__(self):
        """Prepare the interpolation between the samples that have a pose."""
        have = np.nonzero(geo.has_pose(self.T_mocap_body))[0]
        self._times, self._used = have / self.rate_hz, self.markers_used[have]
        self._positions = self.T_mocap_body[have, :3, 3]
        self._rotations = Slerp(self._times, Rotation.from_matrix(self.T_mocap_body[have, :3, :3]))

    @property
    def size_m(self) -> float:
        """Size of the tool's marker set: the largest distance of a core marker from their centre."""
        return float(np.linalg.norm(self.model_m[self.core], axis=1).max())

    @property
    def centre_m(self) -> np.ndarray:
        """(3,) mean position of the body over the recording, in the mocap frame: the middle of the workspace."""
        return self._positions.mean(0)

    def pose_at(self, time_s) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The body pose at mocap times `time_s` (N,), seconds since the first sample, between the two nearest
        samples that have a pose (position along the straight line, rotation along the shortest turn).
        Returns `T_mocap_body` (N, 4, 4), the time between those two samples (N,) (1 / rate when none is
        missing) and the smaller of their marker counts (N,). Outside the recording: NaN, infinity, 0."""
        time_s, times = np.atleast_1d(np.asarray(time_s, float)), self._times
        inside = (time_s >= times[0]) & (time_s <= times[-1])
        clipped = np.clip(time_s, times[0], times[-1])
        after = np.clip(np.searchsorted(times, clipped, side="right"), 1, len(times) - 1)
        step = times[after] - times[after - 1]
        weight = ((clipped - times[after - 1]) / step)[:, None]
        poses = np.tile(np.eye(4), (len(time_s), 1, 1))
        poses[:, :3, :3] = self._rotations(clipped).as_matrix()
        poses[:, :3, 3] = (1 - weight) * self._positions[after - 1] + weight * self._positions[after]
        poses[~inside] = np.nan
        used = np.minimum(self._used[after - 1], self._used[after])
        return poses, np.where(inside, step, np.inf), np.where(inside, used, 0)

    def speed_at(self, time_s) -> np.ndarray:
        """Speed of the body origin at mocap times `time_s` (N,), metres per second."""
        before, after = (self.pose_at(np.asarray(time_s) + step)[0][:, :3, 3] for step in (-SPEED_STEP_S, SPEED_STEP_S))
        return np.linalg.norm(after - before, axis=1) / (2 * SPEED_STEP_S)


def load_body(path: str, body: str) -> RigidBody:
    """Read rigid body `body` from the .c3d file at `path` and fit its pose in every sample."""
    positions, rate, labels = read_markers(path, body)
    model, core = marker_model(positions)
    poses, used, typical = fit_poses(positions, model, core)
    print(f"  {len(positions)} samples at {rate:.0f} Hz, {len(labels)} markers ({int(core.sum())} seen most of the "
          f"time), pose in {np.mean(used > 0) * 100:.1f} % of the samples, marker misfit {typical * 1e3:.2f} mm "
          f"(median)")
    return RigidBody(rate, labels, model, core, poses, used)
