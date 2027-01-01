"""Stage 5 - the tip trajectory in the canvas frame.

Turns tool poses from any estimator into what a policy needs: where the tip is on
the canvas, how the tool is tilted, and whether it is touching.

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


@dataclass
class Trajectory:
    source: str                  # which estimator produced the tool poses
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
        return {"time_s": self.time_s, "frame_number": self.frame_number, "valid": self.valid,
                "T_canvas_tool": self.T_canvas_tool, "T_canvas_tip": self.T_canvas_tip,
                "tip_quat_xyzw": self.tip_quat_xyzw, "tip_m": self.tip, "tip_smooth_m": self.tip_smooth,
                "tilt_deg": self.tilt_deg, "heading_deg": self.heading_deg, "contact": self.contact}


def _rolling_median(values: np.ndarray, valid: np.ndarray, window: int) -> np.ndarray:
    """Median over a centred window of valid samples; NaN where nothing is valid."""
    out = np.full_like(values, np.nan)
    half = window // 2
    for i in np.nonzero(valid)[0]:
        lo, hi = max(0, i - half), min(len(values), i + half + 1)
        out[i] = np.median(values[lo:hi][valid[lo:hi]], 0)
    return out


def tip_frame(tip_in_tool: np.ndarray) -> np.ndarray:
    """The tip frame in the tool frame (see the module docstring)."""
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


def build_trajectory(source: str, T_cam_tool: np.ndarray, T_canvas_cam: np.ndarray,
                     tip_in_tool: np.ndarray, time_s: np.ndarray, frame_number: np.ndarray,
                     contact_band_m: float, smooth_window: int = 5) -> Trajectory:
    valid = ~np.isnan(T_cam_tool[:, 0, 0])
    T_canvas_tool = np.full_like(T_cam_tool, np.nan)
    T_canvas_tool[valid] = T_canvas_cam @ T_cam_tool[valid]

    tip = np.full((len(valid), 3), np.nan)
    tip[valid] = np.einsum("nij,j->ni", T_canvas_tool[valid], np.append(tip_in_tool, 1.0))[:, :3]
    tip_smooth = _rolling_median(tip, valid, smooth_window)
    T_canvas_tip = np.full_like(T_cam_tool, np.nan)
    T_canvas_tip[valid] = T_canvas_tool[valid] @ tip_frame(tip_in_tool)
    quaternion = np.full((len(valid), 4), np.nan)
    if valid.any():
        quaternion[valid] = _continuous(Rotation.from_matrix(T_canvas_tip[valid][:, :3, :3]).as_quat())

    # Tool direction: from the cube towards the tip, in the canvas frame.
    direction = tip_in_tool / np.linalg.norm(tip_in_tool)
    tilt = np.full(len(valid), np.nan)
    pointing = np.einsum("nij,j->ni", T_canvas_tool[valid][:, :3, :3], direction)
    tilt[valid] = np.degrees(np.arccos(np.clip(-pointing[:, 2], -1, 1)))   # 0 = straight into the clay
    heading = np.full(len(valid), np.nan)
    heading[valid] = np.degrees(np.arctan2(pointing[:, 1], pointing[:, 0]))  # along the canvas: 0 = +x, 90 = +y

    contact = np.zeros(len(valid), bool)
    contact[valid] = tip_smooth[valid][:, 2] < contact_band_m
    return Trajectory(source, time_s, frame_number, valid, T_canvas_tool, T_canvas_tip, quaternion,
                      tip, tip_smooth, tilt, heading, contact)
