"""Stage 7 - the tip trajectory in the canvas frame.

Turns tool poses from any estimator into what a policy needs: where the tip is on
the canvas, how the tool is tilted, and whether it is touching. Also puts per-frame values on
the camera's own timeline, which has the frames the recorder dropped (`camera_timeline`).

Canvas frame (see canvas.py): x right, y up, z out of the clay, metres.

Tip frame: fixed to the tool, origin at the tip, z along the tool from the cube
towards the tip, x the cube axis most square to the tool (made exactly square),
y = z cross x. `T_canvas_tip` is this frame in the canvas frame, so its rotation
is the tip's full orientation: columns 0-2 are the tip frame's x, y, z axes in
canvas coordinates. Tilt and heading describe only its z axis; the rotation also
holds how the tool is rolled about its own axis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from . import geometry as geo

SMOOTH_WINDOW = 5    # frames in the median filter behind `tip_smooth`: 1/6 s at 30 frames a second (chosen by hand)


@dataclass
class Trajectory:
    """One estimator's tool and tip, per frame, in the canvas frame. NaN where the tool was not found."""
    time_s: np.ndarray           # (N,)
    frame_number: np.ndarray     # (N,) camera frame counter (gaps = dropped frames)
    valid: np.ndarray            # (N,) bool, False where the tool was not found
    T_canvas_tool: np.ndarray    # (N, 4, 4) tool pose in the canvas frame
    T_canvas_tip: np.ndarray     # (N, 4, 4) tip frame in the canvas frame: tip position and orientation
    tip_quat_xyzw: np.ndarray    # (N, 4) its rotation as a unit quaternion (x, y, z, w), no sign flips over time
    tip: np.ndarray              # (N, 3) tip position in the canvas frame, metres
    tip_smooth: np.ndarray       # (N, 3) same, median-filtered over time
    tilt_deg: np.ndarray         # (N,) angle between the tool and the canvas normal
    heading_deg: np.ndarray      # (N,) direction the tool points along the canvas: 0 = +x, 90 = +y
    contact: np.ndarray          # (N,) bool, tip within the contact band of the surface

    def as_arrays(self) -> dict[str, np.ndarray]:
        """The fields under the names they are saved with in trajectory_<estimator>.npz."""
        return {"time_s": self.time_s, "frame_number": self.frame_number, "valid": self.valid,
                "T_canvas_tool": self.T_canvas_tool, "T_canvas_tip": self.T_canvas_tip,
                "tip_quat_xyzw": self.tip_quat_xyzw, "tip_m": self.tip, "tip_smooth_m": self.tip_smooth,
                "tilt_deg": self.tilt_deg, "heading_deg": self.heading_deg, "contact": self.contact}


def camera_timeline(time_s: np.ndarray, frame_number: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every frame the camera took, also the ones the recorder dropped. The camera numbers its frames, so a
    jump in `frame_number` (N,) tells how many are missing; their times lie evenly between the times of the
    recorded frames on either side. Returns, for all M frames: time (M,), frame number (M,), and whether
    the frame was recorded (M,) bool, N of them True."""
    numbers = np.arange(frame_number[0], frame_number[-1] + 1)
    return np.interp(numbers, frame_number, time_s), numbers, np.isin(numbers, frame_number)


def on_timeline(values: np.ndarray, recorded: np.ndarray, fill: float = np.nan) -> np.ndarray:
    """Per-frame `values` (N, ...) of the recorded frames, put on the camera's timeline (M, ...): `fill` in
    the dropped frames. For whole numbers (an action number per frame), a dropped frame gets the value of the
    recorded frames before and after it if they agree, else `fill`."""
    out = np.full((len(recorded),) + values.shape[1:], fill, values.dtype)
    out[recorded] = values
    if np.issubdtype(values.dtype, np.integer):
        before, after = np.cumsum(recorded) - 1, len(values) - np.cumsum(recorded[::-1])[::-1]
        out = np.where(values[before] == values[np.minimum(after, len(values) - 1)], values[before], out)
    return out


def _rolling_median(values: np.ndarray, valid: np.ndarray, window: int) -> np.ndarray:
    """Median over a centred window of valid samples; NaN where nothing is valid."""
    out = np.full_like(values, np.nan)
    half = window // 2
    for i in np.nonzero(valid)[0]:
        lo, hi = max(0, i - half), min(len(values), i + half + 1)
        out[i] = np.median(values[lo:hi][valid[lo:hi]], 0)
    return out


def tip_frame(tip_in_tool: np.ndarray) -> np.ndarray:
    """The tip frame in the tool frame, `T_tool_tip` (see the module docstring)."""
    z = tip_in_tool / np.linalg.norm(tip_in_tool)
    x = np.eye(3)[np.argmin(np.abs(z))]
    x = x - (x @ z) * z
    x /= np.linalg.norm(x)
    return geo.make_pose(np.stack([x, np.cross(z, x), z], 1), tip_in_tool)


def _continuous(quaternions: np.ndarray) -> np.ndarray:
    """q and -q are the same rotation; pick signs so neighbouring samples stay close."""
    out = quaternions.copy()
    for i in range(1, len(out)):
        if out[i] @ out[i - 1] < 0:
            out[i] = -out[i]
    return out


def tip_poses(T_canvas_tool: np.ndarray, tip_in_tool: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The tip frame per frame, for (N, 4, 4) tool poses and the tip (3,) in the tool frame:
    `T_canvas_tip` (N, 4, 4) and its rotation as quaternions (N, 4), (x, y, z, w). NaN stays NaN."""
    valid = geo.has_pose(T_canvas_tool)
    T_canvas_tip = np.full_like(T_canvas_tool, np.nan)
    T_canvas_tip[valid] = T_canvas_tool[valid] @ tip_frame(tip_in_tool)
    quaternion = np.full((len(valid), 4), np.nan)
    if valid.any():
        quaternion[valid] = _continuous(Rotation.from_matrix(T_canvas_tip[valid][:, :3, :3]).as_quat())
    return T_canvas_tip, quaternion


def build_trajectory(T_canvas_tool: np.ndarray, tip_in_tool: np.ndarray, time_s: np.ndarray,
                     frame_number: np.ndarray, contact_band_m: float) -> Trajectory:
    """Everything in `Trajectory` from (N, 4, 4) tool poses in the canvas frame (NaN where
    missing) and the tip (3,) in the tool frame. Contact = the smoothed tip is lower than
    `contact_band_m` above the surface."""
    valid = geo.has_pose(T_canvas_tool)
    tip = np.full((len(valid), 3), np.nan)
    tip[valid] = np.einsum("nij,j->ni", T_canvas_tool[valid], np.append(tip_in_tool, 1.0))[:, :3]
    tip_smooth = _rolling_median(tip, valid, SMOOTH_WINDOW)
    T_canvas_tip, quaternion = tip_poses(T_canvas_tool, tip_in_tool)

    # Tool direction: from the cube towards the tip, in the canvas frame.
    direction = tip_in_tool / np.linalg.norm(tip_in_tool)
    pointing = np.einsum("nij,j->ni", T_canvas_tool[valid][:, :3, :3], direction)
    tilt, heading = np.full(len(valid), np.nan), np.full(len(valid), np.nan)
    tilt[valid] = np.degrees(np.arccos(np.clip(-pointing[:, 2], -1, 1)))   # 0 = straight into the clay
    heading[valid] = np.degrees(np.arctan2(pointing[:, 1], pointing[:, 0]))  # along the canvas: 0 = +x, 90 = +y

    contact = np.zeros(len(valid), bool)
    contact[valid] = tip_smooth[valid][:, 2] < contact_band_m
    return Trajectory(time_s, frame_number, valid, T_canvas_tool, T_canvas_tip, quaternion,
                      tip, tip_smooth, tilt, heading, contact)


def at_frames(sample_s: np.ndarray, values: np.ndarray, frame_s: np.ndarray) -> np.ndarray:
    """A signal sampled at its own times (`sample_s` (K,) in increasing order, `values` (K, ...)), brought to the camera
    frames: per frame time in `frame_s` (M,), the mean of the signal over one frame interval centred on it,
    the signal taken as straight lines between its samples. For a sensor much faster than the camera this
    averages its samples (picking single ones would alias the noise); for a slower one, or across a gap, it
    interpolates. NaN only where the interval reaches before the first or after the last sample."""
    half = np.median(np.diff(frame_s)) / 2
    flat = values.reshape(len(values), -1).astype(float)
    steps = np.diff(sample_s)[:, None] * (flat[1:] + flat[:-1]) / 2
    area = np.concatenate([np.zeros_like(flat[:1]), np.cumsum(steps, axis=0)])       # integral up to each sample

    def integral(time_s: np.ndarray) -> np.ndarray:
        """The integral of the signal from its first sample up to each of `time_s` (NaN outside the samples)."""
        before = np.clip(np.searchsorted(sample_s, time_s, side="right") - 1, 0, len(sample_s) - 1)
        here = np.stack([np.interp(time_s, sample_s, column, left=np.nan, right=np.nan) for column in flat.T], 1)
        return area[before] + (time_s - sample_s[before])[:, None] * (flat[before] + here) / 2

    mean = (integral(frame_s + half) - integral(frame_s - half)) / (2 * half)
    return mean.reshape(len(frame_s), *values.shape[1:])


def smoothed_arrays(smoothed, time_s: np.ndarray, frame_number: np.ndarray, recorded: np.ndarray,
                    action: np.ndarray, mark_distance_mm: np.ndarray) -> tuple[dict, dict]:
    """The fields of trajectory_smoothed.npz from the smoother's result (`smoother.Smoothed`), which has
    one row per camera frame (M of them, see `camera_timeline`). `action` (M,): the action being drawn, 0 = none;
    `mark_distance_mm` (M,): how far the tip is from that action's marks.
    Returns (fields with one row per frame, fields that hold once for the recording)."""
    T_canvas_tip, quaternion = tip_poses(smoothed.T_canvas_tool, smoothed.tip_in_tool_m)
    known = geo.has_pose(smoothed.T_canvas_tool)          # frames between the first and last pose measurement
    tip_sigma = np.full(len(known), np.nan)
    tip_sigma[known] = np.sqrt(np.linalg.eigvalsh(smoothed.tip_cov[known])[:, -1])      # largest axis, 1 sigma
    per_frame = dict(time_s=time_s, frame_number=frame_number, observed=recorded,
                     T_canvas_tip=T_canvas_tip, tip_m=smoothed.tip_m, tip_quat_xyzw=quaternion, tip_sigma_m=tip_sigma,
                     tip_cov=smoothed.tip_cov, contact_probability=smoothed.contact, action=action,
                     mark_distance_mm=mark_distance_mm, T_canvas_tool=smoothed.T_canvas_tool,
                     **{f"weight_{name}": weight for name, weight in smoothed.weights.items()})
    once = dict(tip_in_tool_m=smoothed.tip_in_tool_m, tool_length_m=np.linalg.norm(smoothed.tip_in_tool_m),
                surface_tilt=smoothed.surface_tilt, surface_centre_m=smoothed.surface_centre_m)
    return per_frame, once
