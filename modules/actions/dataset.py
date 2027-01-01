"""One learning sample per action, read back from what the pipeline saved.

    from actions.dataset import load_actions
    samples = load_actions("data/trial1/pose")            # list, in drawing order
    samples[0]["tip_m"]                                   # (frames, 3) tip path of the first action

Everything is in the canvas frame: origin at the bottom-left board marker on the
clay surface, x right, y up, z out of the clay. Images and maps are indexed
[y, x] from that origin, one cell = `map_mm_per_px`.

A sample holds:

    what the canvas looked like     canvas_before_rgb, canvas_after_rgb, mark (this action's pixels)
    what the tool did, per frame    time_s, tip_m, tip_smooth_m, T_canvas_tip, tip_quat_xyzw, T_canvas_tool,
                                    tilt_deg, heading_deg, contact, valid, mark_distance_mm
                                    (mark_distance_mm: tip to this action's marks along the canvas; small = aligned)
                                    (T_canvas_tip / tip_quat_xyzw: the tip's orientation, see pose/trajectory.py)
    summary                         index, start_s, end_s, centre_mm, extent_mm, cut_depth_mm, groove_height_mm,
                                    surface_height_mm, tip_distance_mm, tip_distance_max_mm, estimators_disagree
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

PER_FRAME = ("time_s", "frame_number", "valid", "T_canvas_tool", "T_canvas_tip", "tip_quat_xyzw", "tip_m",
             "tip_smooth_m", "tilt_deg", "heading_deg", "contact", "mark_distance_mm")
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


def load_actions(pose_dir: str, estimator: str = "foundation_pose") -> list[dict]:
    """Samples for every action, with the tool motion taken from one estimator ("markers" or "foundation_pose")."""
    pose_dir = Path(pose_dir)
    actions = np.load(pose_dir / "actions.npz")
    trajectory = np.load(pose_dir / f"trajectory_{estimator}.npz")
    samples = []
    for i, index in enumerate(actions["index"]):
        frames = slice(int(actions["start_frame"][i]), int(actions["end_frame"][i]) + 1)
        sample = {name: actions[name][i] for name in PER_ACTION}
        sample.update({name: trajectory[name][frames] for name in PER_FRAME})
        before, after = (canvas_state(actions["canvas_clean_rgb"], actions["canvas_finished_rgb"],
                                      actions["action_map"], done) for done in (index - 1, index))
        sample.update(canvas_before_rgb=before, canvas_after_rgb=after, mark=actions["action_map"] == index,
                      map_mm_per_px=actions["map_mm_per_px"], estimator=estimator)
        samples.append(sample)
    return samples
