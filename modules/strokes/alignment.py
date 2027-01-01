"""Put the tip path on the marks it drew.

The marks on the canvas are where the tip really was, seen directly by the camera.
The tip path is the tool pose times one point fixed in the tool frame, the tip, and
a few millimetres of error in that point move the whole path off its marks.

So the tip is refitted here: the point of the tool frame whose path, while each
stroke is drawn, lies on that stroke's marks and on the clay surface. Three numbers
for the whole recording, fitted on all strokes at once; no stroke is moved on its own.

Each estimator gets its own tip, because each has its own small bias in where it
puts the tool frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from pose import geometry as geo


@dataclass
class AlignmentConfig:
    """Settings of the tip refit."""
    max_distance_mm: float = 8.0   # distances count up to this much, so stray frames do not steer the fit
    height_weight: float = 0.5     # weight of "the tip is on the surface" against "the tip is on its marks"
    min_frames: int = 30           # with fewer stroke frames than this the tip is left as it is
    restart_mm: float = 3.0        # the search also starts this far to each side of the first guess


@dataclass
class TipAlignment:
    """The result of `align_tip`."""
    tip: np.ndarray                # (3,) refitted tip in the tool frame, metres
    shift_mm: np.ndarray           # (3,) how far it moved from the first guess, tool frame
    before_mm: float               # median distance from the path to its marks, with the first guess
    after_mm: float                # ...and with the refitted tip
    frames: int                    # stroke frames the fit used


def mark_distance(tip: np.ndarray, stroke_id: np.ndarray, marks: dict[int, np.ndarray]) -> np.ndarray:
    """Per frame: distance along the canvas from the tip to the marks of the stroke
    being drawn, millimetres. NaN between strokes and where there is no tip.
    `tip`: (N, 3) metres, canvas frame. `stroke_id`: (N,) stroke per frame, 0 = none.
    `marks`: per stroke, its mark pixels in millimetres (`marks.mark_points`)."""
    distance = np.full(len(tip), np.nan)
    for index, points in marks.items():
        frames = np.nonzero((stroke_id == index) & np.isfinite(tip[:, 0]))[0]
        if len(frames) and len(points):
            distance[frames] = cKDTree(points).query(tip[frames, :2] * 1e3)[0]
    return distance


def align_tip(T_canvas_tool: np.ndarray, stroke_id: np.ndarray, marks: dict[int, np.ndarray],
              tip: np.ndarray, config: AlignmentConfig | None = None) -> TipAlignment:
    """Refit the tip (see the module docstring). `T_canvas_tool`: (N, 4, 4) tool poses, NaN
    where there is none. `stroke_id`, `marks`: as in `mark_distance`. `tip`: (3,) the first
    guess, metres, tool frame."""
    config = config or AlignmentConfig()
    valid = geo.has_pose(T_canvas_tool)
    per_stroke = []
    for index, points in marks.items():
        frames = valid & (stroke_id == index)
        if frames.sum() >= 3 and len(points) >= 3:
            per_stroke.append((T_canvas_tool[frames], points, cKDTree(points)))
    used = sum(len(poses) for poses, _, _ in per_stroke)

    def distances(candidate):
        """Path to marks, marks to path, and tip height, over all strokes, in millimetres."""
        to_marks, to_path, height = [], [], []
        for poses, points, tree in per_stroke:
            path = (poses[:, :3, :3] @ candidate + poses[:, :3, 3]) * 1e3
            to_marks.append(tree.query(path[:, :2])[0])
            to_path.append(cKDTree(path[:, :2]).query(points)[0])
            height.append(np.abs(path[:, 2]))
        return np.concatenate(to_marks), np.concatenate(to_path), np.concatenate(height)

    def cost(candidate):
        """One number to make small: the three mean distances, each capped so far-off frames count less."""
        to_marks, to_path, height = (np.minimum(d, config.max_distance_mm).mean() for d in distances(candidate))
        return to_marks + to_path + config.height_weight * height

    if used < config.min_frames:
        return TipAlignment(tip, np.zeros(3), np.nan, np.nan, used)
    # Nelder-Mead: a search that needs no derivatives (the cost has kinks). It finds the nearest
    # low point only, so it is run from several starts and the lowest result is kept.
    starts = [tip] + [tip + sign * config.restart_mm * 1e-3 * axis for axis in np.eye(3) for sign in (1, -1)]
    best = min((minimize(cost, start, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-4, "maxiter": 800})
                for start in starts), key=lambda result: result.fun)
    return TipAlignment(best.x, (best.x - tip) * 1e3, float(np.median(distances(tip)[0])),
                        float(np.median(distances(best.x)[0])), used)
