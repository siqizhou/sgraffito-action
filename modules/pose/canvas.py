"""Stage 2 - the canvas frame.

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

from dataclasses import dataclass

import cv2
import numpy as np

from . import geometry as geo
from .config import CanvasConfig
from .markers import MarkerDetector
from .rgbd import RgbdRecording, over_frames

MIN_SIGHTINGS = 5                # a board marker must be found in this many of the sampled frames (chosen by hand)
MAX_DEPTH_M = 3.0                # readings beyond are not the board (it lies 0.41-0.81 m away in trials 1-2)
FIRST_PLANE_INLIER_M = 0.004     # the plane through the markers and the first clay plane accept 4 mm (chosen by hand)

@dataclass
class Canvas:
    """The clay surface of one recording and its coordinate frame."""
    T_cam_canvas: np.ndarray       # canvas frame -> camera frame
    width_m: float                 # origin marker -> x marker
    height_m: float                # origin marker -> y marker
    surface_rms_m: float           # clay roughness + depth noise about the plane
    marker_step_m: float           # how far the marker plane sits behind the clay
    marker_sides_m: dict[int, float]            # per board marker: its printed side, measured
    marker_centres_px: dict[int, np.ndarray]    # per board marker: its centre in the image
    camera_motion_px: float        # worst marker-centre jitter; ~0 for a static camera
    surface_depth_m: np.ndarray    # (H, W) depth of the clay with hand and tool removed (0 = unknown)

    @property
    def T_canvas_cam(self) -> np.ndarray:
        """Camera frame -> canvas frame."""
        return geo.invert_pose(self.T_cam_canvas)

    def corners_m(self) -> np.ndarray:
        """(4, 3) corners of the marker rectangle on the clay surface, in the canvas frame,
        from the origin counter-clockwise."""
        right, top = self.width_m, self.height_m
        return np.array([[0, 0, 0], [right, 0, 0], [right, top, 0], [0, top, 0]], float)

    def outline_px(self, K: np.ndarray) -> np.ndarray:
        """Image outline of the marker rectangle on the clay surface, for drawing."""
        return geo.project(self.corners_m(), K, self.T_cam_canvas)


def _unknown_as_zero(depth_m: np.ndarray) -> np.ndarray:
    """Depth image with NaN (no reading) written as 0, the way the camera stores it."""
    return np.nan_to_num(depth_m).astype(np.float32)


def _surface_depth(stack: np.ndarray, K: np.ndarray, normal: np.ndarray, offset: float,
                   band_m: float) -> np.ndarray:
    """(H, W) per-pixel median over time of the readings of a depth stack (N, H, W) that lie within `band_m`
    of a plane (0 = unknown). This removes the hand and tool, which pass in front of the canvas."""
    near = np.abs(geo.height_above_plane(stack, K, normal, offset)) < band_m
    return _unknown_as_zero(over_frames(np.nanmedian, np.where(near, stack, np.nan)))


def _polygon_points(polygon_px: np.ndarray, depth_m: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Camera-frame points (P, 3) of the depth pixels with a reading inside an image polygon (corners in pixels)."""
    mask = np.zeros(depth_m.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.round(polygon_px).astype(np.int32), 1)
    vs, us = np.nonzero((mask > 0) & (depth_m > 0) & (depth_m < MAX_DEPTH_M))
    return geo.backproject(np.stack([us, vs], -1), depth_m[vs, us], K)


def estimate_canvas(recording: RgbdRecording, detector: MarkerDetector, config: CanvasConfig) -> Canvas:
    """Measure the canvas of a recording from evenly spaced frames (see the module docstring)."""
    K = recording.K
    ids = (config.origin_marker, config.x_marker, config.y_marker)

    # 1. Marker corners in the image, averaged over time (also checks the camera is static).
    indices = np.linspace(0, len(recording) - 1, min(config.background_frames, len(recording))).astype(int)
    seen = {i: [] for i in ids}
    for index in indices:
        frame = recording.frame(index)
        for obs in detector.detect(frame.rgb, frame.depth_m, K):
            if obs.marker_id in seen:
                seen[obs.marker_id].append(obs.corners_px)
    missing = [i for i in ids if len(seen[i]) < MIN_SIGHTINGS]
    if missing:
        raise RuntimeError(f"canvas markers {missing} were not found; check CanvasConfig")
    corners_px = {i: np.median(seen[i], 0) for i in ids}
    jitter = max(float(np.std(np.array(seen[i]).mean(1), 0).max()) for i in ids)

    # The static scene: the hand and tool are in front of it, so a high percentile of each pixel's depth.
    stack = recording.depth_stack(indices)
    background = _unknown_as_zero(over_frames(np.nanpercentile, stack, config.background_percentile))

    # 2. One plane through all three markers (they are far apart, so its tilt is
    #    well determined), then the metric marker corners on that plane.
    marker_points = np.concatenate([_polygon_points(corners_px[i], background, K) for i in ids])
    m_normal, m_offset, _ = geo.fit_plane(marker_points, inlier_m=FIRST_PLANE_INLIER_M)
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
    # A first plane from the background gives the band that holds clay; the median of the
    # readings inside that band is the clay without hand and tool, and the final plane is fitted to it.
    rough_normal, rough_offset, _ = geo.fit_plane(_polygon_points(inner_px, background, K),
                                                  inlier_m=FIRST_PLANE_INLIER_M)
    surface = _surface_depth(stack, K, rough_normal, rough_offset, config.surface_band_m)
    normal, offset, rms = geo.fit_plane(_polygon_points(inner_px, surface, K), inlier_m=config.surface_band_m)

    # 4. Axes: z = surface normal, x = origin->x_marker flattened into the surface.
    def onto_surface(point):
        """The point of the clay plane nearest to `point`."""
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
        marker_step_m=-float(normal @ origin + offset),
        marker_sides_m=sides,
        marker_centres_px={i: corners_px[i].mean(0) for i in ids},
        camera_motion_px=jitter,
        surface_depth_m=surface,
    )
