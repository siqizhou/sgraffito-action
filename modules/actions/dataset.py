"""One learning sample per action, read back from what the pipeline saved. Everything needed is in one
file, pose/actions.npz: a dictionary of arrays, with each action's tool motion under "action_<index>/<field>".

    from actions.dataset import load_actions
    samples = load_actions("data/trial1/pose")            # list, in drawing order
    samples[0]["T_canvas_tip"]                            # (frames, 4, 4) tip poses of the first action

Everything is in the canvas frame: origin at the bottom-left board marker on the
clay surface, x right, y up, z out of the clay. Images and maps are indexed
[y, x] from that origin, one cell = `map_mm_per_px`.

A sample holds:

    what the canvas looked like     canvas_before_rgb, canvas_after_rgb, footprint (true on the pixels this
                                    action carved)
    what the tool did, per frame    time_s, frame_number, frame_index, T_canvas_tip, contact_probability,
                                    tip_pose_cov
                                    (the smoothed trajectory, one row per frame the camera took; frame_index is
                                    the frame's row among the recorded frames, and -1 where the recorder
                                    dropped the frame and the pose is filled in)
                                    (T_canvas_tip: the tip's pose, its position is T_canvas_tip[:, :3, 3];
                                    tip_pose_cov: (frames, 6, 6) uncertainty of that pose, for a small motion
                                    written in the tip frame: rotation about x, y, z (rad), then shift (m))
    forces, if a sensor was recorded  force_N, torque_Nm: force and torque of the sensor, one
                                    row per frame like the poses (same time_s), each the mean of the sensor's
                                    signal over that frame's interval (interpolated across gaps); in the
                                    sensor's own frame; NaN only before the sensor started or after it stopped
    summary                         footprint_centre_mm (x, y: mean of the footprint's pixels), footprint_box_mm (the box
                                    that encloses the footprint: x min, x max, y min, y max),
                                    depth_mm (how far the groove is below the clay beside it: positive = below;
                                    from the depth camera, not usable yet: most values come out negative)
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

PER_FRAME = ("time_s", "frame_number", "frame_index", "T_canvas_tip", "contact_probability", "tip_pose_cov")                                                           # of the smoothed trajectory
FORCE_TORQUE = ("force_N", "torque_Nm")                       # of the force/torque sensor, if one was recorded
PER_ACTION = ("footprint_centre_mm", "footprint_box_mm", "depth_mm")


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
    """Samples for every action in drawing order, from `pose_dir`/actions.npz alone: entry i of the list is
    action i + 1 (the keys "action_<i + 1>/..." of the file, and the value i + 1 of `action_map`)."""
    actions = np.load(Path(pose_dir) / "actions.npz")
    samples = []
    for i in range(len(actions["depth_mm"])):
        index = i + 1
        sample = {name: actions[name][i] for name in PER_ACTION}
        sample.update({name: actions[f"action_{index:02d}/{name}"] for name in PER_FRAME})
        sample.update({name: actions[f"action_{index:02d}/{name}"] for name in FORCE_TORQUE
                       if f"action_{index:02d}/{name}" in actions.files})
        before, after = (canvas_state(actions["canvas_clean_rgb"], actions["canvas_finished_rgb"],
                                      actions["action_map"], done) for done in (index - 1, index))
        sample.update(canvas_before_rgb=before, canvas_after_rgb=after, footprint=actions["action_map"] == index,
                      map_mm_per_px=actions["map_mm_per_px"])
        samples.append(sample)
    return samples
