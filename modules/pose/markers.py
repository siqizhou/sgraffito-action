"""Stage 1 - fiducial markers measured in 3D.

Fiducial markers are the printed black-and-white squares (ArUco) on the board and on
the tool's cube. They are found in the color image; their metric size and position come from
the depth sensor, not from an assumed printed size: a plane is fitted to the depth
pixels inside each marker and the four corner rays are intersected with it.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import geometry as geo


@dataclass
class MarkerObservation:
    """One marker seen in one frame."""
    marker_id: int
    corners_px: np.ndarray   # (4, 2) clockwise from the marker's top-left
    corners_m: np.ndarray    # (4, 3) camera frame, metres
    normal: np.ndarray       # (3,) unit normal of the marker face, towards the camera

    @property
    def centre_m(self) -> np.ndarray:
        """Centre of the marker in the camera frame, metres."""
        return self.corners_m.mean(0)


class MarkerDetector:
    """Finds markers of one dictionary (a family of patterns) and measures them with depth."""

    def __init__(self, dictionary: str = "DICT_4X4_50", min_depth_pixels: int = 40,
                 depth_range_m: tuple[float, float] = (0.05, 2.0)):
        """A marker is measured only if at least `min_depth_pixels` of its pixels have a
        depth reading inside `depth_range_m`."""
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)), parameters)
        self.min_depth_pixels = min_depth_pixels
        self.depth_range_m = depth_range_m

    def detect(self, rgb: np.ndarray, depth_m: np.ndarray, K: np.ndarray) -> list[MarkerObservation]:
        """Every marker of one frame that could be measured in 3D."""
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        corners, ids, _ = self._detector.detectMarkers(gray)
        observations = []
        for quad, marker_id in zip(corners, [] if ids is None else ids.ravel()):
            observation = self._measure(int(marker_id), quad.reshape(4, 2), depth_m, K)
            if observation is not None:
                observations.append(observation)
        return observations

    def _measure(self, marker_id, corners_px, depth_m, K) -> MarkerObservation | None:
        """One marker's corners in 3D: where its corner rays meet the plane fitted to its depth
        pixels. None if the depth on the marker is too sparse to fit a plane."""
        # Depth pixels inside the marker, shrunk a little to stay off its edges.
        centre = corners_px.mean(0)
        inner = (centre + 0.85 * (corners_px - centre)).astype(np.int32)
        x, y, w, h = cv2.boundingRect(inner)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(mask, inner - [x, y], 1)
        patch = depth_m[y:y + h, x:x + w]
        if patch.shape != mask.shape:
            return None
        valid = (mask > 0) & (patch > self.depth_range_m[0]) & (patch < self.depth_range_m[1])
        if valid.sum() < self.min_depth_pixels:
            return None
        vs, us = np.nonzero(valid)
        points = geo.backproject(np.stack([us + x, vs + y], -1), patch[valid], K)
        # Drop gross depth outliers before the fit (background seen through holes).
        points = points[np.abs(points[:, 2] - np.median(points[:, 2])) < 0.03]
        try:
            normal, offset, _ = geo.fit_plane(points)
        except (ValueError, np.linalg.LinAlgError):
            return None
        corners_m = geo.intersect_rays_with_plane(geo.pixel_rays(corners_px, K), normal, offset)
        return MarkerObservation(marker_id, corners_px, corners_m, normal)
