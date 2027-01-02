"""Step 2 - what the camera saw move, without knowing anything about the tool.

One pass over the recording gives, per recorded frame: how much the image changed since the frame before,
and where the things in front of the static scene (hand and tool) are in 3D. Step 3 lines these up with
the motion capture: the image changes when the mocap body moves (clock offset), and the foreground is
where the mocap body is (a first camera-from-mocap pose).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from pose import geometry as geo
from pose.rgbd import over_frames

BACKGROUND_FRAMES = 60         # evenly spaced frames for the static scene: the hand covers a pixel in few of them
BACKGROUND_PERCENTILE = 90     # the static scene is behind hand and tool: a high percentile of each pixel's depth
NOISE_FACTOR = 5.0             # foreground = nearer than the background by 5 x the depth noise ...
RANGE_FRACTION = 0.02          # ... plus 2 % of the distance (the depth error of a stereo camera grows with distance)
MIN_FOREGROUND_PX = 200        # fewer foreground pixels than this is speckle, not a hand (a hand is > 10,000)
MOTION_IMAGE = (320, 180)      # image size for the motion measure: coarse is enough, and fast
CLOCK_STEP_S = 1 / 30          # the clock offset is searched in steps of one camera frame
OTHER_PEAK_S = 1.0             # a second correlation peak counts as "another" if it is over 1 s away


@dataclass
class Scan:
    """Per recorded frame (N of them), and the static scene."""
    motion: np.ndarray             # (N,) mean change of the grey image since the frame before, grey levels
    foreground_m: np.ndarray       # (N, 3) centre of the foreground in the camera frame, NaN if there is none
    foreground_px: np.ndarray      # (N,) number of foreground pixels
    exposure_s: np.ndarray         # (N,) exposure time of the colour image
    background_m: np.ndarray       # (H, W) depth of the static scene, infinity where unknown
    depth_noise_m: float           # depth noise of the static scene (median over the image)
    image_noise: float             # noise of the colour image, grey levels


def image_noise(rgb: np.ndarray) -> float:
    """Noise of an image (H, W, 3) in grey levels, from its green channel: the Laplacian (each pixel minus its
    neighbours) is mostly noise, and sums 20 squared weights, hence the division by sqrt(20)."""
    laplacian = cv2.Laplacian(rgb[..., 1].astype(np.float32), cv2.CV_32F)
    return float(1.4826 * np.median(np.abs(laplacian)) / np.sqrt(20))      # 1.4826: median deviation -> sigma


def scan(recording, max_depth_m: float) -> Scan:
    """Pass once over `recording` (`pose.rgbd.RgbdRecording`). Foreground further than `max_depth_m` is ignored."""
    stack = recording.depth_stack(np.linspace(0, len(recording) - 1, BACKGROUND_FRAMES).astype(int))
    background = over_frames(np.nanpercentile, stack, BACKGROUND_PERCENTILE)
    noise = 1.4826 * over_frames(np.nanmedian, np.abs(stack - over_frames(np.nanmedian, stack)))
    sigma = float(np.nanmedian(noise))
    margin = (NOISE_FACTOR * np.maximum(np.nan_to_num(noise, nan=sigma), sigma)
              + RANGE_FRACTION * np.nan_to_num(background, nan=1.0))
    background = np.nan_to_num(background, nan=np.inf)
    rays = geo.image_rays(background.shape, recording.K)

    bag, n = recording.bag, len(recording)
    motion, centre, area, exposure = np.zeros(n), np.full((n, 3), np.nan), np.zeros(n), np.zeros(n)
    previous = None
    for i, (colour_index, depth_index) in enumerate(bag.pair_indices()):
        colour = bag.frame("color", colour_index)
        exposure[i] = float(colour.metadata["Actual Exposure"]) * 1e-6          # stored in microseconds
        grey = cv2.resize(cv2.cvtColor(colour.image, cv2.COLOR_RGB2GRAY), MOTION_IMAGE,
                          interpolation=cv2.INTER_AREA).astype(np.float32)
        if previous is not None:
            motion[i] = np.abs(grey - previous).mean()
        previous = grey
        depth = bag.frame("depth", depth_index).image.astype(np.float32) * np.float32(bag.depth_scale)
        front = (depth > 0) & (depth < background - margin) & (depth < max_depth_m)
        front = cv2.morphologyEx(front.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0   # no specks
        area[i] = front.sum()
        if area[i] > MIN_FOREGROUND_PX:
            centre[i] = (rays[front] * depth[front][:, None]).mean(0)
    middle = recording.frame(n // 2).rgb
    return Scan(motion, centre, area, exposure, background.astype(np.float32), sigma, image_noise(middle))


def coarse_clock_offset(time_s: np.ndarray, motion: np.ndarray, body) -> tuple[float, float, float]:
    """The clock offset to one camera frame: mocap time = camera time + offset. It is the shift at which
    "the image changes" (`motion` (N,) at camera times `time_s` (N,)) lines up best with "the body moves"
    (`rigid_body.RigidBody`). Returns (offset in s, correlation there, highest correlation elsewhere)."""
    def normalised(values):
        """Log of the values over their median (so a few fast moves do not dominate), zero mean, unit spread."""
        values = np.log1p(values / (np.median(values[values > 0]) + 1e-12))
        return (values - values.mean()) / values.std()

    grid = np.arange(0, time_s[-1], CLOCK_STEP_S)
    camera = normalised(np.interp(grid, time_s, motion))
    position = body.T_mocap_body[:, :3, 3]
    half = int(round(body.rate_hz * CLOCK_STEP_S / 2)) or 1                   # speed over one camera frame
    speed = np.zeros(len(position))
    speed[half:-half] = np.nan_to_num(np.linalg.norm(position[2 * half:] - position[:-2 * half], axis=1)
                                      / (2 * half / body.rate_hz))
    samples = np.arange(len(position)) / body.rate_hz
    mocap = normalised(np.interp(np.arange(0, samples[-1], CLOCK_STEP_S), samples, speed))
    correlation = np.correlate(mocap, camera, "full") / min(len(camera), len(mocap))
    offsets = (np.arange(len(correlation)) - (len(camera) - 1)) * CLOCK_STEP_S
    best = int(np.argmax(correlation))
    elsewhere = float(correlation[np.abs(offsets - offsets[best]) > OTHER_PEAK_S].max())
    return float(offsets[best]), float(correlation[best]), elsewhere
