"""Stage 1 - the canvas frame.

Finds the clay surface and gives it a metric coordinate frame:

    origin  marker `origin_marker`, dropped onto the clay surface
    x       along the board towards `x_marker`   (right in the image)
    y       along the board towards `y_marker`   (up in the image)
    z       out of the clay, towards the camera  (z < 0 means cut into the clay)

The camera does not move during a recording, so the canvas is measured once from
a background depth image accumulated over many frames. Scale comes only from the
depth sensor; no marker size is assumed.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import cv2
import numpy as np

from . import geometry as geo
from .config import CanvasConfig
from .markers import MarkerDetector
from .rgbd import RgbdRecording


@dataclass
class Canvas:
    T_cam_canvas: np.ndarray       # canvas frame -> camera frame
    width_m: float                 # origin marker -> x marker
    height_m: float                # origin marker -> y marker
    surface_rms_m: float           # clay roughness + depth noise about the plane
    marker_step_m: float           # how far the marker plane sits behind the clay
    marker_sides_m: dict[int, float]
    marker_centres_px: dict[int, np.ndarray]
    camera_motion_px: float        # worst marker-centre jitter; ~0 for a static camera
    surface_depth_m: np.ndarray    # (H, W) depth of the clay with hand and tool removed (0 = unknown)

    @property
    def T_canvas_cam(self) -> np.ndarray:
        return geo.invert_pose(self.T_cam_canvas)

    def outline_px(self, K: np.ndarray) -> np.ndarray:
        """Image outline of the marker rectangle on the clay surface, for drawing."""
        w, h = self.width_m, self.height_m
        corners = np.array([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]], float)
        return geo.project(geo.transform(self.T_cam_canvas, corners), K)


def depth_stack(recording: RgbdRecording, n_frames: int) -> np.ndarray:
    """(N, H, W) depth of evenly spaced frames, NaN where there is no reading."""
    indices = np.linspace(0, len(recording) - 1, min(n_frames, len(recording))).astype(int)
    stack = np.stack([recording.frame(i).depth_m for i in indices])
    stack[stack == 0] = np.nan
    return stack


def _nan_reduce(function, stack, *args) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN pixels -> 0
        return np.nan_to_num(function(stack, *args, axis=0)).astype(np.float32)


def background_depth(stack: np.ndarray, percentile: float) -> np.ndarray:
    """Depth of the static scene: per-pixel high percentile over time (0 = unknown)."""
    return _nan_reduce(np.nanpercentile, stack, percentile)


def surface_depth(stack: np.ndarray, K: np.ndarray, normal, offset, band_m: float) -> np.ndarray:
    """Per-pixel median over time of the readings within `band_m` of a plane.

    This removes the hand and tool, which pass in front of the canvas."""
    h, w = stack.shape[1:]
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    along_normal = geo.pixel_rays(np.stack([u, v], -1), K) @ normal    # distance = z * this + offset
    near = np.abs(stack * along_normal + offset) < band_m
    return _nan_reduce(np.nanmedian, np.where(near, stack, np.nan))


def _polygon_points(polygon_px, depth_m, K, max_depth_m=3.0) -> np.ndarray:
    """Camera-frame points of the valid depth pixels inside an image polygon."""
    mask = np.zeros(depth_m.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.round(polygon_px).astype(np.int32), 1)
    vs, us = np.nonzero((mask > 0) & (depth_m > 0) & (depth_m < max_depth_m))
    return geo.backproject(np.stack([us, vs], -1), depth_m[vs, us], K)


def estimate_canvas(recording: RgbdRecording, detector: MarkerDetector, config: CanvasConfig) -> Canvas:
    K = recording.K
    ids = (config.origin_marker, config.x_marker, config.y_marker)

    # 1. Marker corners in the image, averaged over time (also checks the camera is static).
    indices = np.linspace(0, len(recording) - 1, config.background_frames).astype(int)
    seen = {i: [] for i in ids}
    for index in indices:
        frame = recording.frame(index)
        for obs in detector.detect(frame.rgb, frame.depth_m, K):
            if obs.marker_id in seen:
                seen[obs.marker_id].append(obs.corners_px)
    missing = [i for i in ids if len(seen[i]) < 5]
    if missing:
        raise RuntimeError(f"canvas markers {missing} were not found; check CanvasConfig")
    corners_px = {i: np.median(seen[i], 0) for i in ids}
    jitter = max(float(np.std(np.array(seen[i]).mean(1), 0).max()) for i in ids)

    stack = depth_stack(recording, config.background_frames)
    background = background_depth(stack, config.background_percentile)

    # 2. One plane through all three markers (they are far apart, so its tilt is
    #    well determined), then the metric marker corners on that plane.
    marker_points = np.concatenate([_polygon_points(corners_px[i], background, K) for i in ids])
    m_normal, m_offset, _ = geo.fit_plane(marker_points, inlier_m=0.004)
    corners_m = {i: geo.intersect_rays_with_plane(geo.pixel_rays(corners_px[i], K), m_normal, m_offset)
                 for i in ids}
    centres = {i: corners_m[i].mean(0) for i in ids}
    sides = {i: float(np.linalg.norm(corners_m[i] - np.roll(corners_m[i], -1, 0), axis=1).mean())
             for i in ids}

    # 3. The clay surface: a plane fitted inside the marker rectangle.
    origin, x_end, y_end = (centres[i] for i in ids)
    rectangle = np.array([origin, x_end, x_end + y_end - origin, y_end])
    inner = rectangle.mean(0) + (1 - 2 * config.surface_margin) * (rectangle - rectangle.mean(0))
    inner_px = geo.project(inner, K)
    rough_normal, rough_offset, _ = geo.fit_plane(_polygon_points(inner_px, background, K), inlier_m=0.004)
    surface = surface_depth(stack, K, rough_normal, rough_offset, config.surface_band_m)
    normal, offset, rms = geo.fit_plane(_polygon_points(inner_px, surface, K), inlier_m=config.surface_band_m)

    # 4. Axes: z = surface normal, x = origin->x_marker flattened into the surface.
    def onto_surface(point):
        return point - (normal @ point + offset) * normal

    origin_s = onto_surface(origin)
    x_axis = onto_surface(x_end) - origin_s
    width = float(np.linalg.norm(x_axis))
    x_axis /= width
    y_axis = np.cross(normal, x_axis)
    height = float((onto_surface(y_end) - origin_s) @ y_axis)
    if height < 0:
        raise RuntimeError("y_marker is on the wrong side of the x axis; swap x_marker and y_marker")

    return Canvas(
        T_cam_canvas=geo.make_pose(np.stack([x_axis, y_axis, normal], 1), origin_s),
        width_m=width, height_m=height, surface_rms_m=rms,
        marker_step_m=float(normal @ origin + offset) * -1,
        marker_sides_m=sides,
        marker_centres_px={i: corners_px[i].mean(0) for i in ids},
        camera_motion_px=jitter,
        surface_depth_m=surface,
    )
