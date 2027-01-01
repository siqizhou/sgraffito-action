"""The render against the video: the canvas a trajectory would carve, compared with the canvas the camera saw.

    render    the front view of the canvas, with every pixel the tip has swept over while carving, and when.
              The tip is a flat plate fixed in the tool (`plate_directions`), as wide as the marks are
              (measured per recording, `grooves.mark_lines`).
    video     per pixel of the same front view, until when the camera saw it clean and from when it saw it
              marked (timing.py: the hand and the tool are masked by depth; clay never loses a mark, so a
              pixel seen clean at some time was clean at all times before, and one seen marked stays marked).
    residual  at any frame time, both ways:
              missed contact   a pixel is seen marked, and the render has not carved it yet
              false contact    a pixel is rendered carved, and it is seen clean then or later

Everything is on the grid of `StrokeResult.stroke_map` (row 0 = top of the canvas); times in seconds.
"""

from __future__ import annotations

import numpy as np

from .marks import StrokeConfig, StrokeResult, map_mm_per_px, mark_points
from .timing import CarvingTimes, widen

STEP_MM = 0.25      # the swept plate is drawn as points this far apart: a quarter of a pixel


def plate_directions(T_canvas_tool: np.ndarray, tip_m: np.ndarray, carving: np.ndarray) -> np.ndarray:
    """Per frame, (n, 2) the direction of the plate's edge on the canvas. The plate is fixed in the tool and
    held across the stroke; which direction of the tool frame that is, is measured: the direction in which
    the tip moves while carving, seen from the tool (the main axis of those moves), turned into the canvas
    frame with each frame's pose and rotated a quarter turn in the canvas plane.
    `T_canvas_tool`: (n, 4, 4) and `tip_m`: (n, 3), NaN where unknown; `carving`: (n,) bool."""
    R, both = np.nan_to_num(T_canvas_tool[:, :3, :3]), carving[:-1] & carving[1:]
    move_in_tool = np.einsum("nji,nj->ni", R[:-1][both], np.diff(tip_m, axis=0)[both] * [1, 1, 0])
    along = R @ np.linalg.svd(move_in_tool, full_matrices=False)[2][0]
    across = np.stack([-along[:, 1], along[:, 0]], 1)
    return across / np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-9)


def render(tip_xy_mm: np.ndarray, times: np.ndarray, carving: np.ndarray, plate: np.ndarray, width_mm: float,
           shape: tuple[int, int], mm_per_px: tuple[float, float]) -> np.ndarray:
    """The carved canvas: per pixel of the front view (`shape`: rows, columns), the time at which the plate
    first sweeps over its centre; infinity if it never does. The plate (`plate_directions`, `width_mm` wide,
    centred on the tip) carves on the way from one frame to the next when both are carving.
    `tip_xy_mm`: (n, 2); `times`, `carving`: (n,)."""
    offsets = np.linspace(-width_mm / 2, width_mm / 2, int(np.ceil(width_mm / STEP_MM)) + 1)
    points, when = [], []
    for k in np.nonzero(carving[:-1] & carving[1:])[0]:
        share = np.linspace(0, 1, int(np.ceil(np.linalg.norm(tip_xy_mm[k + 1] - tip_xy_mm[k]) / STEP_MM)) + 1)[:, None]
        centre = tip_xy_mm[k] + share * (tip_xy_mm[k + 1] - tip_xy_mm[k])
        edge = plate[k] + share * (plate[k + 1] * np.sign(plate[k] @ plate[k + 1]) - plate[k])
        points.append((centre[:, None] + offsets[None, :, None] * edge[:, None]).reshape(-1, 2))
        when.append(np.repeat(times[k] + share[:, 0] * (times[k + 1] - times[k]), len(offsets)))
    carved = np.full(shape, np.inf)
    if points:
        grid = np.concatenate(points) / mm_per_px                     # in pixels: column, row counted from the bottom
        cell = np.round(grid).astype(int)
        keep = (np.abs(grid - cell).max(1) * max(mm_per_px) <= STEP_MM / np.sqrt(2)) \
            & (cell >= 0).all(1) & (cell[:, 0] < shape[1]) & (cell[:, 1] < shape[0])      # at a pixel's centre
        np.minimum.at(carved, (shape[0] - 1 - cell[keep, 1], cell[keep, 0]), np.concatenate(when)[keep])
    return carved


def seen(strokes: StrokeResult, carved: CarvingTimes, canvas, width_mm: float,
         config: StrokeConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The video: per pixel of the front view, the time it was last seen clean and the time it was first
    seen marked.
        marks of a stroke   their interval from timing.py, widened by the tip's width (`timing.widen`)
        other marks         fainter mark pixels, which timing.py does not date: not judged
        clay                clean for ever: (infinity, infinity)
        the canvas border   not judged: (minus infinity, infinity)"""
    config = config or StrokeConfig()
    clean, marked = np.full(strokes.stroke_map.shape, np.inf), np.full(strokes.stroke_map.shape, np.inf)
    clean[strokes.mark_mask] = -np.inf
    points = mark_points(strokes, canvas)
    for index, interval in carved.interval_s.items():
        if len(interval):
            clean[strokes.stroke_map == index], marked[strokes.stroke_map == index] = \
                widen(interval, points[index], width_mm).T
    border = int(round(config.border_mm / config.mm_per_px))
    inside = np.zeros(clean.shape, bool)
    inside[border:-border, border:-border] = True
    return np.where(inside, clean, -np.inf), np.where(inside, marked, np.inf)


def residual(carved_s: np.ndarray, clean_s: np.ndarray, marked_s: np.ndarray,
             time: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The render against the video at one `time`, two bool maps: missed contact (seen marked by then, not
    yet carved in the render) and false contact (carved in the render by then, seen clean then or later).
    Without `time`: the same over the whole recording, i.e. at the time each pixel was seen."""
    if time is None:
        return marked_s < carved_s, carved_s < clean_s
    return (marked_s <= time) & (carved_s > time), (carved_s <= time) & (time <= clean_s)


def pixel_mm(strokes: StrokeResult, canvas) -> np.ndarray:
    """(rows, columns, 2) canvas position of every pixel of the front view, millimetres."""
    rows, columns = strokes.stroke_map.shape
    mm_x, mm_y = map_mm_per_px(canvas, strokes.stroke_map.shape)
    return np.stack(np.broadcast_arrays(np.arange(columns) * mm_x, (rows - 1 - np.arange(rows))[:, None] * mm_y), 2)
