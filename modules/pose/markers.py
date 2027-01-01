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

# A marker is measured only where the depth sensor gives enough to fit a plane. These are round numbers chosen
# by hand for this camera and scene; no test behind them was recorded.
MIN_DEPTH_PIXELS = 40            # depth readings needed inside a marker (its plane has 3 unknowns)
DEPTH_RANGE_M = (0.05, 2.0)      # readings outside are not the scene (markers lie 0.26-0.62 m away in trials 1-2)
INNER_FRACTION = 0.85            # use the marker shrunk to this size, to stay off its edges
MAX_DEPTH_SPREAD_M = 0.03        # drop readings this far from the marker's median depth: a 15-25 mm marker
#                                  cannot span that much, so they are background seen past it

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

    def __init__(self, dictionary: str = "DICT_4X4_50"):
        """`dictionary`: OpenCV's name of the marker family. Corners are refined to a fraction of a pixel."""
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)), parameters)

    def detect(self, rgb: np.ndarray, depth_m: np.ndarray, K: np.ndarray) -> list[MarkerObservation]:
        """Every marker of one frame that could be measured in 3D. `rgb` (H, W, 3) and `depth_m` (H, W,
        metres, 0 = no reading) are on the same pixel grid, with intrinsics `K`."""
        corners, ids, _ = self._detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        measured = [_measure(int(marker_id), quad.reshape(4, 2), depth_m, K)
                    for quad, marker_id in zip(corners, [] if ids is None else ids.ravel())]
        return [observation for observation in measured if observation is not None]


def _measure(marker_id: int, corners_px: np.ndarray, depth_m: np.ndarray, K: np.ndarray) -> MarkerObservation | None:
    """One marker's corners in 3D: where its corner rays meet the plane fitted to its depth
    pixels. None if the depth on the marker is too sparse to fit a plane."""
    # Depth pixels inside the marker, shrunk a little to stay off its edges.
    centre = corners_px.mean(0)
    inner = (centre + INNER_FRACTION * (corners_px - centre)).astype(np.int32)
    x, y, w, h = cv2.boundingRect(inner)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, inner - [x, y], 1)
    patch = depth_m[y:y + h, x:x + w]
    if patch.shape != mask.shape:                    # the marker is partly outside the image
        return None
    valid = (mask > 0) & (patch > DEPTH_RANGE_M[0]) & (patch < DEPTH_RANGE_M[1])
    if valid.sum() < MIN_DEPTH_PIXELS:
        return None
    vs, us = np.nonzero(valid)
    points = geo.backproject(np.stack([us + x, vs + y], -1), patch[valid], K)
    points = points[np.abs(points[:, 2] - np.median(points[:, 2])) < MAX_DEPTH_SPREAD_M]
    try:
        normal, offset, _ = geo.fit_plane(points)
    except (ValueError, np.linalg.LinAlgError):
        return None
    corners_m = geo.intersect_rays_with_plane(geo.pixel_rays(corners_px, K), normal, offset)
    return MarkerObservation(marker_id, corners_px, corners_m, normal)
