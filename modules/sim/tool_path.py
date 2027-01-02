"""From the smoothed trajectory to what drives the clay: the carving tip poses, and the tip's shape.

Nothing here is set per recording: the plate width, the cut depth, how the plate is turned and the
colour of carved clay are all measured from the recording itself.

`track` is the smoothed trajectory (pose/trajectory_smoothed.npz: one row per camera frame, also the
dropped ones) and `actions` the detected marks (pose/actions.npz), both written by modules/pose/run_pose_pipeline.py.
"""

from __future__ import annotations

import cv2
import numpy as np

from pose import geometry as geo
from sim.clay import Plate

CONTACT = 0.5              # contact probability above which the smoother says the tip is carving: the likelier of the two
THICKNESS_M = 0.001        # of the plate; not known and not measurable here. The groove's width does not depend on it
ACROSS_M, STEP_M = 0.008, 0.0001   # profiles across a mark: 8 mm to each side (clean clay at both ends), 1/10 pixel steps
MOVING_M_S = 0.01          # slower than this the direction of motion is noise (1/3 mm per frame)


def carving_frames(track) -> np.ndarray:
    """(N,) True in the frames where the trajectory says the tip is in the clay, over the whole recording,
    also in the frames the recorder dropped: the tool carved in them all the same.
    (Not the action detector's time windows: those open late and cut off the start of every mark.)"""
    return np.nan_to_num(track["contact_probability"]) > CONTACT


def carving_path(track, cut_depth_m: float) -> np.ndarray:
    """Tip poses (N, 4, 4) to drive a clay model with, NaN in the frames where the tool is away.

    While carving the tip is put exactly one cut depth under the surface: its estimated height is far
    too noisy to carve with (several mm, more than the cut is deep). Position along the canvas and
    orientation are the estimated ones. The clay model joins consecutive carving frames by a straight
    line, so a groove is whole, not a row of dots."""
    path = track["T_canvas_tip"].copy()
    path[:, 2, 3] = -cut_depth_m
    path[~carving_frames(track)] = np.nan
    return path


def mark_core_width_m(first_rgb, last_rgb, K, T_cam_canvas, actions) -> float:
    """Width [m] of the groove itself, without the torn edges the mark detector includes, from the camera's
    first and last image (`K`: camera matrix, `T_cam_canvas`: canvas pose in the camera frame).

    Across each mark, the colour change between the first and the last frame is a bump. The bumps along
    the middle of a mark are lined up on their peaks and their median taken; the width is where that
    is above half its height. Returns the median over the recording's marks."""
    change = np.abs(last_rgb.astype(np.float32) - first_rgb).mean(-1)
    across = np.arange(-ACROSS_M, ACROSS_M + STEP_M / 2, STEP_M)
    half, widths = len(across) // 4, []
    for index in range(1, len(actions["centre_mm"]) + 1):
        rows, cols = np.nonzero(actions["action_map"] == index)
        points = np.stack([cols, rows], 1) * actions["map_mm_per_px"] / 1e3
        centre = points.mean(0)
        axis = np.linalg.svd(points - centre, full_matrices=False)[2][0]                 # the mark's direction
        along = np.arange(*np.percentile((points - centre) @ axis, [15, 85]), 5 * STEP_M)    # its middle, away from the ends
        grid = centre + along[:, None, None] * axis + across[None, :, None] * np.array([-axis[1], axis[0]])
        pixels = geo.project(np.dstack([grid, np.zeros(grid.shape[:2])]), K, T_cam_canvas).astype(np.float32)
        profiles = cv2.remap(change, pixels[..., 0], pixels[..., 1], cv2.INTER_LINEAR)
        peaks = cv2.GaussianBlur(profiles, (11, 1), 0)[:, half:-half].argmax(1)         # 1 mm blur; peak looked for in the middle half
        bump = np.median([profile[peak:peak + 2 * half + 1] for profile, peak in zip(profiles, peaks)], 0)
        bump -= np.median(np.r_[bump[:10], bump[-10:]])                                 # the two ends are clean clay
        above = np.nonzero(bump > bump.max() / 2)[0]
        widths.append((above[-1] - above[0] + 1) * STEP_M)
    return float(np.median(widths))


def plate_angle_rad(track) -> float:
    """How the plate is turned about the tool axis [rad]: it is taken to be broadside to the direction the
    tip moves in while carving (median over the carving frames, in the tip frame)."""
    velocity = np.gradient(track["T_canvas_tip"][:, :3, 3], track["time_s"], axis=0)
    moving = carving_frames(track) & (np.linalg.norm(velocity[:, :2], axis=1) > MOVING_M_S)
    in_tip = np.einsum("nji,nj->ni", track["T_canvas_tip"][moving, :3, :3], velocity[moving])
    heading = np.arctan2(in_tip[:, 1], in_tip[:, 0])     # up and down actions are the same line: average the doubled angle
    return float(0.5 * np.arctan2(np.median(np.sin(2 * heading)), np.median(np.cos(2 * heading))) + np.pi / 2)


def measure(recording, canvas, track, actions) -> dict:
    """The tip, the cut and the colour of carved clay, from one recording: `plate` (clay.Plate),
    `cut_depth_m` (median over the marks of the depth camera's reading; per mark it is noise) and
    `groove_tint` (colour of a mark relative to clean clay, per RGB channel)."""
    plate = Plate(mark_core_width_m(recording.frame(0).rgb, recording.frame(len(recording) - 1).rgb, recording.K,
                                    canvas.T_cam_canvas, actions), THICKNESS_M, plate_angle_rad(track))
    mark = actions["action_map"] > 0
    clean, finished = actions["canvas_clean_rgb"].astype(float), actions["canvas_finished_rgb"].astype(float)
    finished -= np.median((finished - clean)[~mark], 0)               # match the exposure of the two pictures
    return dict(plate=plate, cut_depth_m=float(np.median(-actions["cut_depth_mm"])) / 1e3,
                groove_tint=np.median(finished[mark] / clean[mark], 0))
