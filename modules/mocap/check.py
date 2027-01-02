"""Step 6 - how accurate the motion capture trajectory is, measured on the recording itself.

`held_out` fits the calibration on one half of the session and tests it on the other half, whose sphere
detections the fit never saw; and it compares the two fits of a pair of halves with each other, which also
shows the error along the viewing direction (a camera sees that direction worst).
`overlay` draws the predicted spheres on camera images, to be looked at.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from pose import geometry as geo

from .calibration import Calibration, fit, predict
from .rigid_body import RigidBody

BLOCK_S = 30.0                 # the second pair of halves: alternate blocks of 30 s, long against one action
#                                (2-5 s) and short against a session, so both halves cover the whole session
CROP_PX, ZOOM = 170, 2         # overlay tiles: 340 px around the tool, shown at twice the size
TILES = 4                      # tiles per row of the overlay
FAST_SPACING = 7               # fast tiles: every 7th of the frames ranked by speed, so they are not neighbours


@dataclass
class Accuracy:
    """Measured errors of the trajectory. Medians unless said otherwise; the worse of the halves compared."""
    lateral_m: float               # across the image: held-out sphere centres, predicted against found
    depth_m: float                 # along the viewing direction: sphere centres of two independent fits
    depth_p95_m: float             # the same, 95th percentile
    rotation_deg: float            # orientation of the body: two independent fits


def held_out(body: RigidBody, calibration: Calibration, time_s: np.ndarray, found_px: np.ndarray, use: np.ndarray,
             K: np.ndarray) -> Accuracy:
    """Fit on half of the frames, test on the other half (see the module docstring). `time_s` (N,), `found_px`
    (N, M, 2) and `use` (N, M): the recorded frames, their detected sphere centres, and which detections the
    full calibration used."""
    with_spheres = use.any(1)
    halves = {"first half": time_s < np.median(time_s[with_spheres]), "even 30 s blocks": (time_s // BLOCK_S) % 2 == 0}
    lateral, depth, depth_p95, rotation = [], [], [], []
    for name, train in halves.items():
        views = []
        for part in (train, ~train):
            half = fit(body, time_s, found_px, use & part[:, None], calibration, K, fit_drift=True)
            centres, pixels, _, _ = predict(body, half, time_s, K)
            test = use & ~part[:, None]
            error_m = np.linalg.norm(found_px - pixels, axis=-1)[test] * centres[..., 2][test] / K[0, 0]
            lateral.append(np.median(error_m))
            R_cam_body = half.T_cam_mocap[:3, :3] @ body.pose_at(half.mocap_time(time_s))[0][with_spheres, :3, :3]
            views.append((centres[with_spheres][:, body.core], R_cam_body))
        apart = np.abs(views[0][0][..., 2] - views[1][0][..., 2])
        depth.append(np.median(apart))
        depth_p95.append(np.percentile(apart, 95))
        turn = Rotation.from_matrix(np.swapaxes(views[0][1], 1, 2) @ views[1][1]).magnitude()
        rotation.append(np.degrees(np.median(turn)))
        print(f"  {name} against the rest: held-out spheres {lateral[-2] * 1e3:.2f} / {lateral[-1] * 1e3:.2f} mm "
              f"across the image (median); the two fits differ by {depth[-1] * 1e3:.2f} mm along the viewing direction "
              f"(95 %: {depth_p95[-1] * 1e3:.2f} mm) and {rotation[-1]:.2f} deg")
    return Accuracy(float(max(lateral)), float(max(depth)), float(max(depth_p95)), float(max(rotation)))


def overlay(recording, body: RigidBody, calibration: Calibration, tip: np.ndarray) -> np.ndarray:
    """A sheet of camera images (RGB) with the spheres predicted from the motion capture drawn as green
    circles of the sphere's size, and a line from the body origin to the tip. Top row: the fastest frames
    (where a wrong clock offset would show); bottom row: frames spread evenly over the recording."""
    K, time_s = recording.K, recording.times_s
    centres, pixels, radius_px, _ = predict(body, calibration, time_s, K)
    T_cam_body = calibration.T_cam_mocap @ body.pose_at(calibration.mocap_time(time_s))[0]
    speed = body.speed_at(calibration.mocap_time(time_s))
    height, width = recording.frame(0).rgb.shape[:2]
    core = pixels[:, body.core]
    with np.errstate(invalid="ignore"):                       # NaN (no pose): not in view
        in_view = ((core > 0) & (core < [width, height])).all((1, 2))
    fast = np.argsort(-np.where(in_view, speed, -1))[::FAST_SPACING][:TILES]
    spread = np.nonzero(in_view)[0][np.linspace(0, in_view.sum() - 1, TILES + 2).astype(int)[1:-1]]
    tiles = []
    for i in (*fast, *spread):
        image = recording.frame(int(i)).rgb.copy()
        for (u, v), r in zip(pixels[i], radius_px[i]):
            if np.isfinite(u):
                cv2.circle(image, (int(round(u)), int(round(v))), int(round(r)), (0, 255, 0), 1, cv2.LINE_AA)
        origin, tip_px = geo.project(np.array([np.zeros(3), tip]), K, T_cam_body[i])
        if np.isfinite(tip_px).all() and np.abs(tip_px).max() < 4 * width:
            cv2.line(image, tuple(origin.astype(int)), tuple(tip_px.astype(int)), (255, 160, 0), 1, cv2.LINE_AA)
        left, top = (int(np.clip(c - CROP_PX, 0, size - 2 * CROP_PX))
                     for c, size in zip(np.nanmean(pixels[i], 0), (width, height)))
        tile = cv2.resize(image[top:top + 2 * CROP_PX, left:left + 2 * CROP_PX], None, fx=ZOOM, fy=ZOOM,
                          interpolation=cv2.INTER_CUBIC)
        cv2.putText(tile, f"frame {i}: {speed[i] * 1e3:.0f} mm/s", (8, 24), 0, 0.7, (255, 255, 0), 2)
        tiles.append(tile)
    return np.vstack([np.hstack(tiles[:TILES]), np.hstack(tiles[TILES:])])
