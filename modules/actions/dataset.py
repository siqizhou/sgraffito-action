"""One learning sample per action, read back from what the pipeline saved. Everything needed is in one
file, pose/actions.npz: a dictionary of arrays, with each action's tool motion under "action_<index>/<field>".

    from actions.dataset import load_actions
    samples = load_actions("data/trial1/pose")            # list, in drawing order
    samples[0]["tip_m"]                                   # (frames, 3) tip path of the first action

Everything is in the canvas frame: origin at the bottom-left board marker on the
clay surface, x right, y up, z out of the clay. Images and maps are indexed
[y, x] from that origin, one cell = `map_mm_per_px`.

A sample holds:

    what the canvas looked like     canvas_before_rgb, canvas_after_rgb, mark (this action's pixels)
    what the tool did, per frame    time_s, frame_number, observed, T_canvas_tip, tip_m, tip_quat_xyzw,
                                    T_canvas_tool, contact_probability, tip_sigma_m, tip_cov, mark_distance_mm
                                    (the smoothed trajectory, one row per frame the camera took; `observed` is
                                    False where the recorder dropped the frame and the pose is filled in)
                                    (mark_distance_mm: tip to this action's marks along the canvas; small = aligned)
                                    (T_canvas_tip / tip_quat_xyzw: the tip's orientation, see pose/trajectory.py)
    forces, if a sensor was recorded  sensor_<k>/force_N, sensor_<k>/torque_Nm: force and torque of sensor k, one
                                    row per frame like the poses (same time_s), each the mean of the sensor's
                                    signal over that frame's interval (interpolated across gaps); in the
                                    sensor's own frame; NaN only before the sensor started or after it stopped
    summary                         index, start_s, end_s, centre_mm, extent_mm, cut_depth_mm, groove_height_mm,
                                    surface_height_mm, tip_distance_mm, tip_distance_max_mm, estimators_disagree,
                                    tip_in_tool_m
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

PER_FRAME = ("time_s", "frame_number", "observed", "T_canvas_tip", "tip_m", "tip_quat_xyzw", "T_canvas_tool",
             "contact_probability", "tip_sigma_m", "tip_cov", "mark_distance_mm")      # of the smoothed trajectory
PER_ACTION = ("index", "start_frame", "end_frame", "start_s", "end_s", "centre_mm", "extent_mm", "cut_depth_mm",
              "groove_height_mm", "surface_height_mm", "tip_distance_mm", "tip_distance_max_mm", "estimators_disagree")


def canvas_state(clean_rgb: np.ndarray, finished_rgb: np.ndarray, action_map: np.ndarray,
                 actions_done: int, grow_px: int = 4) -> np.ndarray:
    """The canvas with only the first `actions_done` actions on it, without the hand.

    Built from the two hand-free images: the clean canvas, with the finished canvas
    pasted in around the marks of the actions already drawn."""
    clean = clean_rgb.astype(np.float32)
    clean += np.median(finished_rgb.astype(np.float32) - clean, axis=(0, 1))     # match the exposure
    drawn = ((action_map > 0) & (action_map <= actions_done)).astype(np.uint8)
    drawn = cv2.dilate(drawn, np.ones((2 * grow_px + 1,) * 2, np.uint8)).astype(bool)
    return np.where(drawn[..., None], finished_rgb, np.clip(clean, 0, 255)).astype(np.uint8)


def load_actions(pose_dir: str) -> list[dict]:
    """Samples for every action, from `pose_dir`/actions.npz alone."""
    actions = np.load(Path(pose_dir) / "actions.npz")
    samples = []
    for i, index in enumerate(actions["index"]):
        sample = {name: actions[name][i] for name in PER_ACTION}
        sample.update({name: actions[f"action_{index:02d}/{name}"] for name in PER_FRAME})
        sample.update({key.split("/", 1)[1]: actions[key] for key in actions.files
                       if key.startswith(f"action_{index:02d}/sensor_")})
        before, after = (canvas_state(actions["canvas_clean_rgb"], actions["canvas_finished_rgb"],
                                      actions["action_map"], done) for done in (index - 1, index))
        sample.update(canvas_before_rgb=before, canvas_after_rgb=after, mark=actions["action_map"] == index,
                      map_mm_per_px=actions["map_mm_per_px"], tip_in_tool_m=actions["tip_in_tool_m"])
        samples.append(sample)
    return samples
