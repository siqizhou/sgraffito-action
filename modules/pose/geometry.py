"""Small geometry helpers shared by the pipeline stages.

Conventions
-----------
* Points are (..., 3) arrays in metres. Camera frame: x right, y down, z forward.
* A pose ``T_a_b`` is a 4x4 matrix that takes a point from frame b to frame a:
  ``p_a = T_a_b @ p_b``.
"""

from __future__ import annotations

import numpy as np


def backproject(pixels: np.ndarray, depth_m: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Pixels (..., 2) with depths (...) -> camera-frame points (..., 3)."""
    pixels = np.asarray(pixels, float)
    x = (pixels[..., 0] - K[0, 2]) / K[0, 0]
    y = (pixels[..., 1] - K[1, 2]) / K[1, 1]
    return np.stack([x, y, np.ones_like(x)], -1) * np.asarray(depth_m, float)[..., None]


def project(points: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Camera-frame points (..., 3) -> pixels (..., 2)."""
    points = np.asarray(points, float)
    z = points[..., 2:3]
    return points[..., :2] / z * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]


def pixel_rays(pixels: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Viewing rays (..., 3) with z = 1 for pixels (..., 2)."""
    return backproject(pixels, np.ones(np.shape(pixels)[:-1]), K)


def fit_plane(points: np.ndarray, inlier_m: float = 0.003, trials: int = 300, seed: int = 0):
    """Robust plane through points: RANSAC, then least squares on the inliers.

    Returns (normal, offset, rms) with ``normal @ p + offset = 0`` and the normal
    pointing towards the camera (negative z). rms is over the final inliers."""
    points = np.asarray(points, float)
    if len(points) < 3:
        raise ValueError("need at least 3 points to fit a plane")
    rng = np.random.default_rng(seed)
    sample = points[rng.choice(len(points), min(len(points), 5000), replace=False)]
    best_count, keep = -1, None
    for _ in range(trials):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-12:
            continue
        inliers = np.abs((sample - a) @ (normal / length)) < inlier_m
        if inliers.sum() > best_count:
            best_count, best = inliers.sum(), (a, normal / length)
    keep = np.abs((points - best[0]) @ best[1]) < inlier_m
    for _ in range(2):  # polish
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


def rigid_fit(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Best rigid transform T (4x4) with ``target ~= T @ source`` (Kabsch)."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    cs, ct = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((target - ct).T @ (source - cs))
    d = np.sign(np.linalg.det(u @ vt))
    rotation = u @ np.diag([1, 1, d]) @ vt
    return make_pose(rotation, ct - rotation @ cs)


def make_pose(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, translation
    return pose


def invert_pose(pose: np.ndarray) -> np.ndarray:
    rotation, translation = pose[:3, :3], pose[:3, 3]
    return make_pose(rotation.T, -rotation.T @ translation)


def transform(pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 4x4 pose to points (..., 3)."""
    return np.asarray(points, float) @ pose[:3, :3].T + pose[:3, 3]


def rotation_angle_deg(rotation: np.ndarray) -> float:
    """Angle of a rotation matrix, in degrees."""
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))))
