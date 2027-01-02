"""Step 5 - where the tool tip is on the motion capture body.

The tip carries no marker and the camera never sees it (the hand covers it). But it leaves marks: the tip is
the one point of the body frame whose path, while it is at the clay surface, lies on the carved marks.
`carved_marks` finds the marks as what got darker between the start and the end of the recording;
`fit_tip` finds the point.

The tip is therefore fitted to the marks: the distance from its contact path to the marks says how
consistent the result is, not how accurate (for that, see check.py).
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from pose import geometry as geo

CONTACT_BAND_M = 0.002         # "at the surface": within 2 mm of the clay plane (groove depth plus plane error)
MAP_M_PER_PX = 0.0005          # front view of the canvas at 0.5 mm per pixel: a groove is 4-6 pixels wide
CLEAR_FRACTION = 10            # the clean / finished canvas is looked for in the first / last tenth of the recording
MARK_SIGMAS = 6.0              # a mark pixel got darker by 6 x the spread of the change over the whole canvas
MIN_MARK_M2 = 10e-6            # a mark covers at least 10 mm^2; smaller is a crumb or noise
EDGE_PX = 5                    # marks touching the edge of the view are the board markers or a hand, not carving
MAX_DISTANCE_M = 0.010         # distances count up to 10 mm, so a stray stretch of path does not steer the fit
MIN_CONTACT_FRAMES = 30        # a candidate tip with fewer frames at the surface is not a tip
MIN_MARK_PX = 200              # fewer mark pixels than this (50 mm^2): nothing was carved, no tip can be fitted
COST_MARKS, COST_POSES = 3000, 1500    # mark points / poses used where the cost is computed often: bounds the run time
# First guess, by trying a grid: a hand tool's tip is 6-25 cm from its markers, roughly along the direction in
# which the markers are spread least (the body's z axis, either way), and within 4 cm of that line.
GRID_ALONG_M = np.arange(0.06, 0.2501, 0.005)
GRID_ACROSS_M = np.arange(-0.04, 0.0401, 0.01)
RESTART_M = 0.003              # the fine search also starts 3 mm to each side of the first guess


def carved_marks(recording, canvas, foreground_px: np.ndarray) -> np.ndarray:
    """(P, 2) positions of the carved mark pixels on the canvas, metres, canvas frame.
    `foreground_px` (N,): how much hand and tool each recorded frame shows (`camera_scan.Scan`); the frames
    with the least, near the start and near the end, are the clean and the finished canvas."""
    columns, rows = int(canvas.width_m / MAP_M_PER_PX), int(canvas.height_m / MAP_M_PER_PX)
    x, y = np.meshgrid(np.arange(columns) * MAP_M_PER_PX, np.arange(rows) * MAP_M_PER_PX)
    pixels = geo.project(np.stack([x, y, np.zeros_like(x)], -1), recording.K, canvas.T_cam_canvas).astype(np.float32)

    def front_view(index):
        """The canvas of frame `index` seen from the front, grey, (rows, columns) with row 0 at y = 0."""
        rgb = cv2.remap(recording.frame(int(index)).rgb, pixels[..., 0], pixels[..., 1], cv2.INTER_LINEAR)
        return rgb.astype(np.float32).mean(2)

    part = len(recording) // CLEAR_FRACTION
    clean = int(np.argmin(foreground_px[:part]))
    finished = len(recording) - part + int(np.argmin(foreground_px[-part:]))
    darker = cv2.GaussianBlur(front_view(clean) - front_view(finished), (0, 0), 1.0)     # 1 px: pixel noise only
    darker -= np.median(darker)
    mask = (darker > MARK_SIGMAS * 1.4826 * np.median(np.abs(darker))).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, label, stats, _ = cv2.connectedComponentsWithStats(mask)
    left, top, width, height, area = stats.T
    marks = (area > MIN_MARK_M2 / MAP_M_PER_PX ** 2) & (left > EDGE_PX) & (top > EDGE_PX) \
        & (left + width < columns - EDGE_PX) & (top + height < rows - EDGE_PX)
    marks[0] = False                                      # component 0 is everything that is not a mark
    mark_rows, mark_columns = np.nonzero(marks[label])
    print(f"  {int(marks.sum())} marks between frames {clean} and {finished}, "
          f"{len(mark_rows) * (MAP_M_PER_PX * 1e3) ** 2:.0f} mm^2")
    return np.stack([mark_columns, mark_rows], 1) * MAP_M_PER_PX


def contact_distances(tip: np.ndarray, T_canvas_body: np.ndarray, marks: np.ndarray, tree: cKDTree):
    """For a candidate `tip` (3,) in the body frame and body poses (N, 4, 4) in the canvas frame: the distance
    from each contact point of the tip path to the nearest mark (`tree` = cKDTree of all marks), and from each
    of `marks` (P, 2) to the nearest contact point, metres. None if the tip is hardly ever at the surface."""
    path = T_canvas_body[:, :3, :3] @ tip + T_canvas_body[:, :3, 3]
    contact = path[np.abs(path[:, 2]) < CONTACT_BAND_M, :2]
    if len(contact) < MIN_CONTACT_FRAMES:
        return None
    return tree.query(contact)[0], cKDTree(contact).query(marks)[0]


def fit_tip(T_canvas_body: np.ndarray, marks: np.ndarray) -> tuple[np.ndarray, float, int]:
    """The tip in the body frame (3,), metres, from body poses (N, 4, 4) in the canvas frame and the mark
    positions (P, 2) of `carved_marks`. Also returns the median distance from its contact path to the marks
    (metres) and the number of contact frames.

    Cost of a candidate: mean distance from contact path to marks plus mean distance from marks to contact
    path (so the path must lie on the marks and also cover them), each capped at `MAX_DISTANCE_M`. A grid
    gives the first guess; Nelder-Mead (a search that needs no derivatives; the cost has kinks) refines it."""
    if len(marks) < MIN_MARK_PX:
        raise RuntimeError("no carved marks found on the canvas: the tip cannot be placed")
    tree, some_marks = cKDTree(marks), marks[:: max(1, len(marks) // COST_MARKS)]

    def cost(tip, poses):
        """Millimetres; the worst possible value if the tip is hardly ever at the surface."""
        distances = contact_distances(tip, poses, some_marks, tree)
        if distances is None:
            return 2 * MAX_DISTANCE_M * 1e3
        return sum(np.minimum(d, MAX_DISTANCE_M).mean() for d in distances) * 1e3

    some_poses = T_canvas_body[:: max(1, len(T_canvas_body) // COST_POSES)]
    grid = [np.array([x, y, sign * z]) for sign in (1, -1) for z in GRID_ALONG_M for x in GRID_ACROSS_M
            for y in GRID_ACROSS_M]
    guess = grid[int(np.argmin([cost(tip, some_poses) for tip in grid]))]
    starts = [guess] + [guess + sign * RESTART_M * axis for axis in np.eye(3) for sign in (1, -1)]
    tip = min((minimize(cost, start, args=(T_canvas_body,), method="Nelder-Mead",
                        options={"xatol": 1e-5, "fatol": 1e-4, "maxiter": 1500}) for start in starts),
              key=lambda result: result.fun).x
    to_marks = contact_distances(tip, T_canvas_body, some_marks, tree)[0]
    return tip, float(np.median(to_marks)), len(to_marks)
