"""Small geometry helpers shared by the pipeline stages.

Conventions
-----------
* Points are (..., 3) arrays in metres. Camera frame: x right, y down, z forward.
* A pose ``T_a_b`` is a 4x4 matrix that takes a point from frame b to frame a:
  ``p_a = T_a_b @ p_b``. Where a stack of poses has no estimate, the whole matrix is NaN.
* ``K`` is the camera's 3x3 intrinsic matrix (focal lengths and image centre, in pixels).
* A plane is (normal, offset) with ``normal @ p + offset = 0``.
"""

from __future__ import annotations

import numpy as np


def backproject(pixels: np.ndarray, depth_m: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Pixels (..., 2) with depths (...) -> camera-frame points (..., 3)."""
    pixels = np.asarray(pixels, float)
    x = (pixels[..., 0] - K[0, 2]) / K[0, 0]
    y = (pixels[..., 1] - K[1, 2]) / K[1, 1]
    return np.stack([x, y, np.ones_like(x)], -1) * np.asarray(depth_m, float)[..., None]


def project(points: np.ndarray, K: np.ndarray, pose: np.ndarray | None = None) -> np.ndarray:
    """Points (..., 3) -> pixels (..., 2). The points are in the camera frame, or, with
    `pose` = ``T_cam_a``, in frame a."""
    points = np.asarray(points, float) if pose is None else transform(pose, points)
    z = points[..., 2:3]
    return points[..., :2] / z * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]


def pixel_rays(pixels: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Viewing rays (..., 3) with z = 1 for pixels (..., 2)."""
    return backproject(pixels, np.ones(np.shape(pixels)[:-1]), K)


def image_rays(shape: tuple[int, int], K: np.ndarray) -> np.ndarray:
    """Viewing rays (H, W, 3) with z = 1 for every pixel of an image of `shape` (H, W)."""
    u, v = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    return pixel_rays(np.stack([u, v], -1), K)


def height_above_plane(depth_m: np.ndarray, K: np.ndarray, normal: np.ndarray, offset: float) -> np.ndarray:
    """For depth images (..., H, W): how far the point seen by each pixel lies from a plane,
    in metres, positive on the side the normal points to."""
    return depth_m * (image_rays(depth_m.shape[-2:], K) @ normal) + offset


# RANSAC settings of `fit_plane`. 300 trials: a trial succeeds when its 3 points all lie on the plane; even if
# only half the points do, all 300 failing has a chance of (1 - 0.5^3)^300 = 4e-18. The trials are scored on
# at most 5000 points to bound the run time (the canvas has many more); the final fit uses all points.
RANSAC_TRIALS, RANSAC_SAMPLE = 300, 5000


def fit_plane(points: np.ndarray, inlier_m: float = 0.003):
    """Plane through points (N, 3) that ignores outliers: RANSAC (try planes through 3 random points,
    keep the one most points agree with), then least squares on the points that agree. A point agrees
    if it is within `inlier_m` of the plane (the default, 3 mm, is what the small flat markers are fitted
    with; chosen by hand). The random picks are seeded, so the same points always give the same plane.

    Returns (normal, offset, rms) with the normal pointing towards the camera (negative z).
    rms is the spread of the agreeing points about the plane."""
    points = np.asarray(points, float)
    if len(points) < 3:
        raise ValueError("need at least 3 points to fit a plane")
    rng = np.random.default_rng(0)
    sample = points[rng.choice(len(points), min(len(points), RANSAC_SAMPLE), replace=False)]
    best_count = -1
    for _ in range(RANSAC_TRIALS):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-12:                   # the three points lie on one line: no plane
            continue
        inliers = np.abs((sample - a) @ (normal / length)) < inlier_m
        if inliers.sum() > best_count:
            best_count, best = inliers.sum(), (a, normal / length)
    keep = np.abs((points - best[0]) @ best[1]) < inlier_m
    for _ in range(2):  # least squares, twice: the second time with the points the first fit agrees with
        centre = points[keep].mean(0)
        normal = np.linalg.svd(points[keep] - centre, full_matrices=False)[2][-1]
        keep = np.abs((points - centre) @ normal) < inlier_m
    if normal[2] > 0:
        normal = -normal
    rms = float(np.sqrt(np.mean(((points[keep] - centre) @ normal) ** 2)))
    return normal, float(-normal @ centre), rms


def intersect_rays_with_plane(rays: np.ndarray, normal: np.ndarray, offset: float) -> np.ndarray:
    """Points where rays from the camera centre meet the plane."""
    return rays * (-offset / (rays @ normal))[..., None]


def make_pose(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """4x4 pose from a 3x3 rotation and a translation (3,)."""
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, translation
    return pose


def invert_pose(pose: np.ndarray) -> np.ndarray:
    """``T_b_a`` from ``T_a_b``."""
    rotation, translation = pose[:3, :3], pose[:3, 3]
    return make_pose(rotation.T, -rotation.T @ translation)


def has_pose(poses: np.ndarray) -> np.ndarray:
    """For a stack of poses (N, 4, 4): (N,) True where there is an estimate (not NaN)."""
    return np.isfinite(poses[:, 0, 0])


def transform(pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 4x4 pose to points (..., 3)."""
    return np.asarray(points, float) @ pose[:3, :3].T + pose[:3, 3]


def rotation_angle_deg(rotation: np.ndarray) -> float:
    """Angle of a rotation matrix, in degrees."""
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))))
