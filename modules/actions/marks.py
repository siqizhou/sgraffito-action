"""Detect actions from the marks that appear on the canvas.

Idea: a cut leaves a mark that is darker than the clay around it and stays there.
Compare the clean canvas at the start of the recording with the finished canvas
at the end to find the mark pixels, then go through the frames to find when each
of those pixels turned from clay into mark. The count of marks present (the
"mark level") climbs while an action is being drawn and stays flat in between,
so each climb is one action.

Steps:

    1 front view    warp the canvas to a flat image, 1 px = 1 mm
    2 mark pixels   darker in the finished canvas than in the clean one
    3 onset         per mark pixel, the first frame where it looks like a mark
    4 actions       the time intervals in which the mark level climbs

Assumptions: the camera does not move, and the first frames show the canvas with
no hand or tool in front of it. The frames that show the finished canvas are
given (`timing.last_clear_frames` finds them). Actions are told apart by the
pause between them, not by their shape, so they may cross or touch.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from pose import geometry as geo


@dataclass
class ActionConfig:
    """Settings of the action detector."""
    mm_per_px: float = 1.0
    reference_frames: int = 20     # frames averaged for the clean canvas (the first ones) and the finished canvas
    surround_mm: float = 8.0       # a mark is darker than the clay within about this distance
    mark_sigmas: float = 5.0       # mark pixel: darkening above this many times the image noise
    timing_sigmas: float = 10.0    # only these clearly marked pixels are used for timing
    cover_threshold: float = 10.0  # color change (0-255) that means a hand, tool or its shadow covers the pixel
    cover_margin_mm: float = 6.0   # also distrust pixels this close to a covered one
    too_dark: float = 1.5          # ...and pixels darker than the finished mark by this many times its contrast
    onset_slack_frames: float = 3.0  # a pixel is a mark once it has looked like one for about this many frames
    border_mm: float = 12.0        # ignore this margin of the canvas (board edge, markers)
    growth_window_s: float = 0.2   # the mark level's growth is measured over this long
    min_growth_px_per_s: float = 40.0  # drawing: mark pixels appear faster than this
    merge_gap_s: float = 0.3       # pauses shorter than this do not split an action
    same_mark_gap_s: float = 2.0   # ...nor do pauses up to this long, if drawing resumes on the same mark
    same_mark_mm: float = 1.0      # "the same mark": connected to the part already drawn, bridging gaps this small
    trim_percent: float = 5.0      # an action runs from this share of its pixels having appeared to 100 minus it
    min_action_px: int = 50        # a climb of fewer mark pixels is a speck, not an action


@dataclass
class MarkOnsets:
    """Steps 1-3: the mark pixels of the finished canvas and when each appeared."""
    marks: np.ndarray        # front view, True on mark pixels
    rows: np.ndarray         # the clearly marked pixels used for timing...
    cols: np.ndarray
    onset: np.ndarray        # ...and the first frame in which each looks like a mark
    clean_rgb: np.ndarray    # front view of the canvas before the first action...
    finished_rgb: np.ndarray  # ...and after the last


@dataclass
class Action:
    """One action: when it was drawn and where its mark is."""
    index: int               # 1-based, in drawing order
    start_frame: int         # paired-frame indices, inclusive
    end_frame: int
    start_s: float
    end_s: float
    centre_mm: tuple[float, float]   # (x, y) in the canvas frame
    extent_mm: tuple[float, float, float, float]  # x min, x max, y min, y max
    pixels: int              # mark pixels that appeared during the action


@dataclass
class ActionResult:
    """The result of `detect_actions`."""
    actions: list[Action]
    action_id: np.ndarray    # per frame: index of the action being drawn, 0 if none
    mark_level: np.ndarray   # per frame: mark pixels that have appeared so far
    mark_pixels: int         # all mark pixels in the finished canvas
    mark_mask: np.ndarray = field(repr=False, default=None)  # front view, True on marks
    action_map: np.ndarray = field(repr=False, default=None)  # front view, action index on its mark pixels, else 0
    clean_rgb: np.ndarray = field(repr=False, default=None)     # front view of the canvas before the first action
    finished_rgb: np.ndarray = field(repr=False, default=None)  # ...and after the last


def front_view_homography(canvas, K: np.ndarray, mm_per_px: float,
                          size: tuple[int, int] | None = None) -> tuple[np.ndarray, tuple[int, int]]:
    """Homography (the 3x3 matrix that maps one view of a plane to another) from camera
    pixels to a front view of the canvas (x right, y up), and the view's (width, height) in
    pixels. The canvas corners land on the view's corner pixels.
    `size` (width, height) makes the view line up with a map that already exists."""
    width, height = size or (int(round(canvas.width_m * 1e3 / mm_per_px)),
                             int(round(canvas.height_m * 1e3 / mm_per_px)))
    source = geo.project(canvas.corners_m(), K, canvas.T_cam_canvas).astype(np.float32)
    target = np.array([[0, height - 1], [width - 1, height - 1], [width - 1, 0], [0, 0]], np.float32)
    return cv2.getPerspectiveTransform(source, target), (width, height)


def map_mm_per_px(canvas, shape: tuple[int, int]) -> tuple[float, float]:
    """Millimetres per pixel (along x, along y) of a front-view map of `shape` (rows, columns)."""
    return canvas.width_m * 1e3 / (shape[1] - 1), canvas.height_m * 1e3 / (shape[0] - 1)


def mark_points(actions: ActionResult, canvas) -> dict[int, np.ndarray]:
    """Per action: (n, 2) positions of its mark pixels in the canvas frame, millimetres."""
    rows = actions.action_map.shape[0]
    mm_x, mm_y = map_mm_per_px(canvas, actions.action_map.shape)
    points = {}
    for action in actions.actions:
        r, c = np.nonzero(actions.action_map == action.index)
        points[action.index] = np.stack([c * mm_x, (rows - 1 - r) * mm_y], 1)
    return points


def _darkness(rgb: np.ndarray, surround_px: float, seen: np.ndarray | None = None) -> np.ndarray:
    """How much darker each pixel is than its surroundings. Unaffected by exposure changes and soft shadows.
    `seen`: if given, only the pixels where it is True count as surroundings (not a hand next to the pixel)."""
    brightness = cv2.GaussianBlur(rgb.astype(np.float32).mean(2), (0, 0), 1.0)
    if seen is None:
        return cv2.GaussianBlur(brightness, (0, 0), surround_px) - brightness
    weight = seen.astype(np.float32)
    return (cv2.GaussianBlur(brightness * weight, (0, 0), surround_px)
            / np.maximum(cv2.GaussianBlur(weight, (0, 0), surround_px), 1e-3) - brightness)


def _smooth(rgb: np.ndarray) -> np.ndarray:
    """Blurred color image, so single-pixel noise does not count as a color change."""
    return cv2.GaussianBlur(rgb.astype(np.float32), (0, 0), 3)


def detect_actions(recording, canvas, finished: list[int], config: ActionConfig | None = None) -> ActionResult:
    """All actions of a recording (steps 1-4 of the module docstring). `finished`: the frames that show
    the finished canvas."""
    config = config or ActionConfig()
    return actions_from_onsets(mark_onsets(recording, canvas, finished, config), recording.times_s, config)


def mark_onsets(recording, canvas, finished: list[int], config: ActionConfig) -> MarkOnsets:
    """Steps 1-3: the mark pixels, and the frame in which each clearly marked one appeared."""
    n = len(recording)
    H, size = front_view_homography(canvas, recording.K, config.mm_per_px)
    px = lambda mm: mm / config.mm_per_px
    view = lambda i: cv2.warpPerspective(recording.frame(i).rgb, H, size, flags=cv2.INTER_AREA)
    darkness = lambda image: _darkness(image, px(config.surround_mm))

    # 2. Mark pixels: darker in the finished canvas than in the clean one.
    k = config.reference_frames
    clean_views = [view(i) for i in range(k)]
    clean = np.mean([darkness(v) for v in clean_views], 0)
    finished_views = [view(i) for i in finished]
    finished = np.mean([darkness(v) for v in finished_views], 0)
    finished_color = _smooth(np.mean(finished_views, 0))
    gain = finished - clean
    noise = float(1.4826 * np.median(np.abs(gain - np.median(gain))))       # image noise, measured robustly (MAD)
    marks = cv2.morphologyEx((gain > config.mark_sigmas * noise).astype(np.uint8), cv2.MORPH_OPEN,
                             np.ones((2, 2), np.uint8))       # opening removes single-pixel specks
    border = int(round(px(config.border_mm)))
    marks[:border] = marks[-border:] = 0
    marks[:, :border] = marks[:, -border:] = 0
    marks = marks.astype(bool)

    # 3. Onset of each clearly marked pixel. Per frame it scores as clay (-) or mark (+), 0 while covered.
    #    The running total of that score falls while the pixel is clay and rises for good once it is a mark.
    rows, cols = np.nonzero(marks & (gain > config.timing_sigmas * noise))
    contrast = gain[rows, cols]
    halfway = clean[rows, cols] + contrast / 2
    total = np.zeros((n, len(rows)), np.float32)
    running = np.zeros(len(rows), np.float32)
    margin = 2 * int(round(px(config.cover_margin_mm))) + 1
    cover_kernel = np.ones((margin, margin), np.uint8)
    for i in range(n):
        image = view(i)
        covered = (np.abs(_smooth(image) - finished_color).max(2) > config.cover_threshold).astype(np.uint8)
        covered = cv2.dilate(covered, cover_kernel).astype(bool)[rows, cols]
        # Evidence is capped at "as dark as the finished mark": anything much darker is a shadow or an
        # edge of the hand, which says nothing about the clay underneath.
        evidence = darkness(image)[rows, cols] - halfway
        covered |= evidence > config.too_dark * contrast
        running += np.where(covered, 0, np.clip(evidence, -contrast / 2, contrast / 2))
        total[i] = running
    # The onset is the last frame where the total is still near its lowest point. "Near" forgives brief
    # dark moments before the cut (the edge of a finger, the tool's shadow) that would otherwise date it early.
    near_lowest = total <= total.min(0) + config.onset_slack_frames * contrast / 2
    onset = np.minimum(n - np.argmax(near_lowest[::-1], 0), n - 1)
    as_image = lambda views: np.mean(views, 0).round().astype(np.uint8)
    return MarkOnsets(marks, rows, cols, onset, as_image(clean_views), as_image(finished_views))


def actions_from_onsets(onsets: MarkOnsets, times: np.ndarray, config: ActionConfig) -> ActionResult:
    """Step 4: group the mark pixels into actions by when they appeared. `times`: (N,) frame times, seconds."""
    marks, rows, cols, onset = onsets.marks, onsets.rows, onsets.cols, onsets.onset
    n, height = len(times), marks.shape[0]

    # Intervals where mark pixels appear quickly, i.e. the mark level climbs.
    mark_level = np.searchsorted(np.sort(onset), np.arange(n), side="right")
    half = config.growth_window_s / 2
    before = np.searchsorted(times, times - half, side="left")
    after = np.searchsorted(times, times + half, side="right") - 1
    growth = ((mark_level[after] - mark_level[np.maximum(before - 1, 0)])
              / np.maximum(times[after] - times[before], half))
    drawing = growth > config.min_growth_px_per_s
    edges = np.flatnonzero(np.diff(np.r_[False, drawing, False]))
    intervals = [[int(a), int(b) - 1] for a, b in zip(edges[::2], edges[1::2])]
    # Which connected mark each timing pixel sits on, to recognise drawing that resumes on the same mark.
    reach = 2 * int(round(config.same_mark_mm / config.mm_per_px)) + 1
    _, mark_labels = cv2.connectedComponents(
        cv2.morphologyEx(marks.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((reach, reach), np.uint8)))
    mark_of_pixel = mark_labels[rows, cols]

    def main_mark(interval) -> int:
        """The connected mark on which most pixels appeared during a [first, last] frame interval."""
        member = (onset >= interval[0]) & (onset <= interval[1])
        return int(np.bincount(mark_of_pixel[member]).argmax()) if member.any() else -1

    merged = []
    for interval in intervals:
        gap = times[interval[0]] - times[merged[-1][1]] if merged else np.inf
        same_mark = gap < config.same_mark_gap_s and main_mark(interval) == main_mark(merged[-1])
        if gap < config.merge_gap_s or same_mark:
            merged[-1][1] = interval[1]
        else:
            merged.append(interval)
    found = []
    for start, end in merged:
        # An action's pixels appeared during it, on the mark it drew: a pixel of another mark that is first seen
        # in the same interval (it was hidden, or slow to darken) is not this action's.
        member = (onset >= start) & (onset <= end) & (mark_of_pixel == main_mark((start, end)))
        if member.sum() < config.min_action_px:
            continue
        # Trim the slow tails: keep the span in which the middle of the action's pixels appeared.
        start, end = (int(v) for v in np.percentile(onset[member], [config.trim_percent, 100 - config.trim_percent]))
        x_mm = cols[member] * config.mm_per_px
        y_mm = (height - 1 - rows[member]) * config.mm_per_px
        found.append((member, dict(
            start_frame=start, end_frame=end, start_s=float(times[start]), end_s=float(times[end]),
            centre_mm=(float(np.median(x_mm)), float(np.median(y_mm))),
            extent_mm=tuple(float(v) for v in (*np.percentile(x_mm, [2, 98]), *np.percentile(y_mm, [2, 98]))),
            pixels=int(member.sum()))))
    found.sort(key=lambda item: item[1]["start_frame"])
    actions = [Action(index=i + 1, **fields) for i, (_, fields) in enumerate(found)]

    action_id = np.zeros(n, int)
    action_map = np.zeros(marks.shape, np.int16)
    for action, (member, _) in zip(actions, found):
        action_id[action.start_frame:action.end_frame + 1] = action.index
        action_map[rows[member], cols[member]] = action.index
    return ActionResult(actions, action_id, mark_level, int(marks.sum()), marks, action_map,
                        onsets.clean_rgb, onsets.finished_rgb)
