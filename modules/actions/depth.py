"""Height of the canvas above its base, and how deep each action was cut.

The base is the board the clay sits on: the plane through the three board
markers. Depth images are turned into a front-view height map above that plane
(1 px = 1 mm, same grid as the marks), once for the clean canvas at the start of
the recording and once for the finished canvas at the end.

An action's cut depth is how far its groove sits below the clay right next to it,
in the finished canvas, minus the same measurement on the clean canvas (which
removes any unevenness that was there before the cut).

The depth sensor is the limit here: `cut_noise_mm` says how large a cut depth
has to be before it means anything.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from pose import geometry as geo
from pose.rgbd import over_frames

from .marks import ActionResult, front_view_homography


@dataclass
class DepthConfig:
    """Settings of the depth measurement."""
    reference_frames: int = 20   # depth frames combined for the clean canvas (the first ones)
    marker_disc: float = 0.35    # base plane: depth pixels within this share of a marker's side from its centre
    beside_mm: tuple[float, float] = (3.0, 8.0)  # "the clay next to an action": this far from its mark pixels
    smooth_mm: float = 1.0       # blur applied to the saved height maps


@dataclass
class ActionDepth:
    """The result of `measure_depth`. Heights are above the base plane, millimetres."""
    cut_mm: np.ndarray           # per action: depth of the groove below the neighbouring clay
    floor_mm: np.ndarray         # per action: height of the groove above the base
    surface_mm: np.ndarray       # per action: height of the neighbouring clay above the base
    cut_noise_mm: float          # spread of `cut_mm` expected from sensor noise alone
    clay_thickness_mm: float     # median height of the clean canvas above the base
    base_tilt_deg: float         # angle between the base plane and the clay surface
    height_clean_mm: np.ndarray = field(repr=False, default=None)     # front view, NaN where unknown
    height_finished_mm: np.ndarray = field(repr=False, default=None)


def _median_depth(recording, indices) -> np.ndarray:
    """Per-pixel median depth over some frames, NaN where there is never a reading."""
    return over_frames(np.nanmedian, recording.depth_stack(indices))


def base_plane(canvas, depth_m: np.ndarray, K: np.ndarray, marker_disc: float) -> tuple[np.ndarray, float]:
    """Plane through the three board markers: (normal towards the camera, offset), n.p + offset = 0."""
    points = []
    for marker_id, centre in canvas.marker_centres_px.items():
        u, v = np.round(centre).astype(int)
        side_px = canvas.marker_sides_m[marker_id] * K[0, 0] / np.nanmedian(depth_m[v - 2:v + 3, u - 2:u + 3])
        r = max(2, int(marker_disc * side_px))
        us, vs = np.meshgrid(np.arange(u - r, u + r + 1), np.arange(v - r, v + r + 1))
        keep = ((us - u) ** 2 + (vs - v) ** 2 <= r * r) & np.isfinite(depth_m[vs, us])
        points.append(geo.backproject(np.stack([us[keep], vs[keep]], -1), depth_m[vs[keep], us[keep]], K))
    normal, offset, _ = geo.fit_plane(np.concatenate(points), inlier_m=0.004)
    return normal, offset


def height_map(depth_m: np.ndarray, K: np.ndarray, plane, homography, size) -> np.ndarray:
    """Front-view image of height above a plane (normal, offset), in millimetres, from a depth
    image. `homography`, `size`: the front view (`marks.front_view_homography`)."""
    height = geo.height_above_plane(depth_m, K, *plane)
    return cv2.warpPerspective((height * 1e3).astype(np.float32), homography, size,
                               flags=cv2.INTER_NEAREST, borderValue=np.nan)


def _median(values: np.ndarray) -> float:
    """Median of the values that are known (not NaN); NaN if none is."""
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else np.nan


def measure_depth(recording, canvas, actions: ActionResult, finished: list[int],
                  config: DepthConfig | None = None) -> ActionDepth:
    """Height maps of the clean and the finished canvas, and each action's cut depth (see the module docstring).
    `finished`: the frames that show the finished canvas (`timing.last_clear_frames`)."""
    config = config or DepthConfig()
    K, k = recording.K, config.reference_frames
    mm_per_px = canvas.width_m * 1e3 / actions.mark_mask.shape[1]
    homography, size = front_view_homography(canvas, K, mm_per_px, actions.mark_mask.shape[::-1])
    depth_clean, depth_finished = _median_depth(recording, range(k)), _median_depth(recording, finished)
    plane = base_plane(canvas, depth_finished, K, config.marker_disc)
    clean = height_map(depth_clean, K, plane, homography, size)
    finished = height_map(depth_finished, K, plane, homography, size)

    # Per action: groove = its mark pixels, neighbouring clay = a band beside them that holds no marks.
    def grown(mask, mm):
        """The mask with everything within `mm` of it added."""
        side = 2 * int(round(mm / mm_per_px)) + 1
        return cv2.dilate(mask.astype(np.uint8), np.ones((side, side), np.uint8)) > 0

    any_mark = grown(actions.mark_mask, config.beside_mm[0])
    cut, floor, surface, before = [], [], [], []
    for action in actions.actions:
        groove = actions.action_map == action.index
        beside = grown(groove, config.beside_mm[1]) & ~any_mark
        floor.append(_median(finished[groove]))
        surface.append(_median(finished[beside]))
        before.append(_median(clean[beside]) - _median(clean[groove]))   # "groove" before it was cut: noise
        cut.append(surface[-1] - floor[-1] - before[-1])
    cut, before = np.array(cut), np.array(before)

    blur = lambda image: cv2.GaussianBlur(image, (0, 0), config.smooth_mm / mm_per_px) if config.smooth_mm else image
    tilt = np.degrees(np.arccos(min(1.0, abs(float(plane[0] @ canvas.T_cam_canvas[:3, 2])))))
    return ActionDepth(cut_mm=cut, floor_mm=np.array(floor), surface_mm=np.array(surface),
                       cut_noise_mm=float(np.sqrt(2) * np.nanstd(before)) if len(before) > 1 else np.nan,
                       clay_thickness_mm=_median(clean), base_tilt_deg=float(tilt),
                       height_clean_mm=blur(clean), height_finished_mm=blur(finished))
