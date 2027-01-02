"""When each mark pixel was carved, from the canvas as the camera saw it frame by frame.

In every frame each mark pixel of the front view is in one of three states:

    hidden   the hand or the tool is in front of it, or near enough to change how it looks
    clean    seen, and it looks like the clay did before the first action
    marked   seen, and it is darker than that clay, as marks are

The tip carved a pixel after the last frame in which it was seen clean and before the first frame in
which it was seen marked. That interval, in seconds, is the result: it says when the tip was there
without using the tip estimate, and a pixel seen clean at some time cannot have been carved before.

What is hidden comes from the depth image: everything well above the canvas plane is hand or tool.
The depth camera is noisy on clay, so "well above" is measured on the clean canvas at the start of the
recording: a patch counts when it is higher than clay usually reads (`low`) and touches something higher
than clay ever reads (`high`). The finger tips, the lower end of the tool and their shadows are too low
for that test, so pixels near the patch are hidden as well. How near is measured too: on clay that
never gets a mark, every "marked" look is a mistake, and the margin is the distance from the patch at
which such mistakes have become rare (`TimingConfig.false_marked`).

"Darker" is against the clay around the pixel (`marks._darkness`), because the camera changes its exposure
when the hand comes into view; the strip next to the hand (`ActionConfig.cover_margin_mm`) is left out of
"around", or the bright skin would make the clay beside it look dark.

The dark tip of the tool looks like a mark, so an interval can close a moment before the tip is there.
`widen` allows for that: it is applied by whoever uses the intervals, with the width of the tip.

Assumption, as in marks.py: the first frames show the canvas with no hand or tool in front of it.
The frames that show the finished canvas are looked for (`last_clear_frames`).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .depth import height_map
from .marks import ActionConfig, ActionResult, _darkness, front_view_homography


@dataclass
class TimingConfig:
    """Settings of the carving times. The mark detector's own settings (marks.ActionConfig) are reused
    for what a mark looks like: front-view scale, surround, reference frames, mark_sigmas, cover_margin_mm."""
    clay_percentiles: tuple[float, float] = (95.0, 99.9)   # `low`, `high`: clean clay reads lower this often
    false_marked: float = 0.01     # pixels are used where clean clay looks marked less often than this


@dataclass
class CarvingTimes:
    """The result of `carving_times`."""
    interval_s: dict[int, np.ndarray]   # per action, (n, 2): last seen clean, first seen marked; rows as `mark_points`
    margin_mm: float                    # pixels this close to the hand or tool count as hidden
    height_mm: tuple[float, float]      # `low`, `high` above the canvas plane
    false_marked: np.ndarray            # (d,) share of clean clay that looks marked, d mm from the hand or tool


def above_canvas(height_mm: np.ndarray, low: float, high: float) -> np.ndarray:
    """True where the hand or the tool is: patches higher than `low` that hold a pixel higher than `high`
    (hysteresis thresholding). `height_mm`: front view of the height above the canvas, NaN = no reading."""
    above = np.nan_to_num(height_mm, nan=-np.inf) > low
    _, labels = cv2.connectedComponents(above.astype(np.uint8))
    return above & np.isin(labels, np.unique(labels[above & (height_mm > high)]))


def front_view(recording, index: int, canvas, homography, size) -> tuple[np.ndarray, np.ndarray]:
    """One frame in the front view: the colour image, and the height above the canvas plane in
    millimetres (NaN = no depth reading)."""
    frame = recording.frame(index)
    normal, origin = canvas.T_cam_canvas[:3, 2], canvas.T_cam_canvas[:3, 3]
    depth = np.where(frame.depth_m > 0, frame.depth_m, np.nan)
    return (cv2.warpPerspective(frame.rgb, homography, size, flags=cv2.INTER_AREA),
            height_map(depth, frame.K, (normal, -normal @ origin), homography, size))


def last_clear_frames(recording, canvas, config: TimingConfig | None = None,
                      marks: ActionConfig | None = None) -> list[int]:
    """The frames that show the finished canvas: the last `ActionConfig.reference_frames` frames of the
    recording with no hand or tool in front of the canvas (a recording may end with the hand still in view).
    A hand stays where it is from one frame to the next and depth noise does not, so what counts is the
    area `above_canvas` finds in a frame and in the frame before it as well. How much of that is still noise
    is measured on the first frames, which show the clean canvas: a frame is clear if it has no more than
    the worst of those."""
    config, marks = config or TimingConfig(), marks or ActionConfig()
    n, k, border = len(recording), marks.reference_frames, int(round(marks.border_mm / marks.mm_per_px))
    homography, size = front_view_homography(canvas, recording.K, marks.mm_per_px)
    height = lambda i: front_view(recording, i, canvas, homography, size)[1][border:-border, border:-border]
    low, high = np.nanpercentile(np.stack([height(i) for i in range(k)]), config.clay_percentiles)
    stays = lambda i: int((above_canvas(height(i), low, high) & above_canvas(height(i - 1), low, high)).sum())
    noise = max(stays(i) for i in range(1, k))
    clear = []
    for i in range(n - 1, k - 1, -1):
        if stays(i) <= noise:
            clear.append(i)
            if len(clear) == k:
                break
    return clear[::-1]


def change_interval(state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel, the frames (last seen clean, first seen marked) around its change from clean to marked.
    `state`: (frames, pixels), -1 clean, +1 marked, 0 hidden. The change is where the running sum of the
    states is lowest (it falls while the pixel is clean and rises once it is marked), so a few wrong
    looks on either side do not move it. -1 = never seen clean before, frames = never seen marked after."""
    n = len(state)
    total = np.cumsum(state, 0, dtype=np.int32)
    change = n - np.argmax((total == total.min(0))[::-1], 0)            # the frame after the last lowest point
    frame = np.arange(n)[:, None]
    clean = np.where((state < 0) & (frame < change), frame, -1).max(0)
    marked = np.where((state > 0) & (frame > clean), frame, n).min(0)
    return clean, marked


def widen(interval_s: np.ndarray, points: np.ndarray, radius: float) -> np.ndarray:
    """The interval of every point, (n, 2) seconds, widened to hold the intervals of all points within
    `radius` of it. The camera cannot tell the dark tool tip from the mark it leaves, so a point turning
    dark only says that the tip has come within about its own width; use that width as `radius`.
    `points`: (n, 2) positions in the unit of `radius`."""
    near = cKDTree(points).query_ball_point(points, radius)
    return np.array([[interval_s[members, 0].min(), interval_s[members, 1].max()] for members in near])


def carving_times(recording, canvas, actions: ActionResult, config: TimingConfig | None = None,
                  marks: ActionConfig | None = None) -> CarvingTimes:
    """The interval in which each mark pixel of each action was carved (see the module docstring)."""
    config, marks = config or TimingConfig(), marks or ActionConfig()
    n, k, px = len(recording), marks.reference_frames, 1 / marks.mm_per_px
    homography, size = front_view_homography(canvas, recording.K, marks.mm_per_px, actions.mark_mask.shape[::-1])
    view = lambda i: front_view(recording, i, canvas, homography, size)
    surround = marks.surround_mm * px

    # The clean canvas: how dark the clay is, how much that varies from frame to frame, how high it reads.
    colour, height = zip(*(view(i) for i in range(k)))
    dark = np.stack([_darkness(image, surround) for image in colour])
    clean = dark.mean(0)
    noise = 1.4826 * np.median(np.abs(dark - clean))                    # spread of one frame, measured robustly (MAD)
    border = int(round(marks.border_mm * px))
    low, high = np.nanpercentile(np.stack(height)[:, border:-border, border:-border], config.clay_percentiles)

    rows, cols = np.nonzero(actions.action_map > 0)
    side = 2 * int(round(surround)) + 1
    clay = cv2.dilate(actions.mark_mask.astype(np.uint8), np.ones((side, side), np.uint8)) == 0   # never gets a mark
    clay[:border] = clay[-border:] = clay[:, :border] = clay[:, -border:] = False
    reach = int(np.hypot(*size)) + 1
    looks, mistakes = np.zeros(reach), np.zeros(reach)                  # of clean clay, per mm from the hand or tool
    darker, distance = np.empty((n, len(rows)), np.float16), np.empty((n, len(rows)), np.float16)
    for i in range(n):
        colour, height = view(i)
        hand = above_canvas(height, low, high)
        away = cv2.distanceTransform((~hand).astype(np.uint8), cv2.DIST_L2, 3) * marks.mm_per_px if hand.any() \
            else np.full(hand.shape, float(reach - 1), np.float32)
        dark = _darkness(colour, surround, away > marks.cover_margin_mm)    # against clay, not against the hand
        is_marked = dark - clean > marks.mark_sigmas * noise
        darker[i], distance[i] = is_marked[rows, cols], away[rows, cols]
        if hand.any():
            ring = away[clay].astype(int)
            looks += np.bincount(ring, minlength=reach)
            mistakes += np.bincount(ring, is_marked[clay], reach)
    rate = mistakes / np.maximum(looks, 1)
    margin = float(np.argmax(rate <= config.false_marked))              # the nearest distance where mistakes are rare

    state = np.where(distance <= margin, 0, np.where(darker > 0, 1, -1)).astype(np.int8)
    clean_frame, marked_frame = change_interval(state)
    times = recording.times_s
    interval = np.stack([times[np.maximum(clean_frame, 0)], times[np.minimum(marked_frame, n - 1)]], 1)
    action = actions.action_map[rows, cols]
    return CarvingTimes({s.index: interval[action == s.index] for s in actions.actions}, margin,
                        (float(low), float(high)), rate)
