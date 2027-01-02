"""Before stage 1 - registered RGB-D frames (colour and depth seen through one camera).

The recording stores color and depth with different intrinsics, and color has
lens distortion. Every later stage wants one ideal pinhole camera, so this module
resamples color onto the depth camera's pixel grid. Depth is never resampled.

After registration a frame has a single intrinsic matrix ``K`` (the depth
camera's), no distortion, and ``rgb[v, u]`` and ``depth_m[v, u]`` see the same ray.

The two streams share one optical centre on this camera (translation ~10 um), so
the mapping is a fixed per-pixel lookup that does not depend on depth.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np

from data_parser import RealSenseBag

from . import geometry as geo


@dataclass
class RgbdFrame:
    """One color image and the depth image taken with it, on the same pixel grid."""
    index: int            # position among the paired frames (0-based)
    frame_number: int     # camera frame counter; gaps mean dropped frames
    time_s: float         # camera time since the first paired frame
    rgb: np.ndarray       # (H, W, 3) uint8, registered to depth
    depth_m: np.ndarray   # (H, W) float32 metres, 0 = no reading
    K: np.ndarray         # (3, 3) intrinsics shared by rgb and depth


def over_frames(function, stack: np.ndarray, *args) -> np.ndarray:
    """Apply `function` (np.nanmedian, np.nanpercentile) over the frames of a depth stack
    (N, H, W) -> (H, W), NaN where a pixel has no reading in any frame."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # numpy warns about those all-NaN pixels
        return function(stack, *args, axis=0)


class RgbdRecording:
    """Paired, registered color+depth frames of one recording."""

    def __init__(self, path: str):
        """Open the recording at `path` (.db3) and pair its colour and depth frames by time."""
        self.bag = RealSenseBag(path)
        self.K = self.bag.camera_matrix("depth")            # (3, 3) intrinsics of every frame
        self._pairs = self.bag.pair_indices()
        self._depth_scale = np.float32(self.bag.depth_scale)     # metres per unit of the stored depth
        self._map_x, self._map_y = self._color_lookup()
        height, width = self.bag.stream_info("color")["height"], self.bag.stream_info("color")["width"]
        # (H, W) True where a pixel has colour: the colour camera sees a little less to the sides than the depth camera.
        self.has_colour = ((self._map_x >= 0) & (self._map_x <= width - 1)
                           & (self._map_y >= 0) & (self._map_y <= height - 1))
        depth_indices = [d for _, d in self._pairs]
        stamps = self.bag.timestamps_ms("depth")
        # (N,) camera time of every paired frame, seconds since the first.
        self.times_s = (stamps[depth_indices] - stamps[depth_indices[0]]) / 1e3
        self.start_s = stamps[depth_indices[0]] / 1e3            # camera time of the first paired frame, Unix epoch
        # (N,) camera frame counter of every paired frame; gaps mean dropped frames.
        self.frame_numbers = self.bag.frame_numbers("depth")[depth_indices]

    def __len__(self) -> int:
        """Number of paired frames."""
        return len(self._pairs)

    def frame(self, index: int) -> RgbdFrame:
        """The paired frame at `index`, colour resampled onto the depth camera's pixels."""
        color_index, depth_index = self._pairs[index]
        color = self.bag.frame("color", color_index).image
        depth = self.bag.frame("depth", depth_index).image
        return RgbdFrame(
            index=index, frame_number=int(self.frame_numbers[index]), time_s=float(self.times_s[index]),
            rgb=cv2.remap(color, self._map_x, self._map_y, cv2.INTER_LINEAR),
            depth_m=depth.astype(np.float32) * self._depth_scale, K=self.K)

    def frames(self, start: int = 0, stop: int | None = None, step: int = 1) -> Iterator[RgbdFrame]:
        """Paired frames one after another, like `range(start, stop, step)`."""
        for i in range(*slice(start, stop, step).indices(len(self))):
            yield self.frame(i)

    def depth_stack(self, indices) -> np.ndarray:
        """(len(indices), H, W) depth of the frames at `indices`, metres, NaN where there is no reading."""
        stack = np.stack([self.frame(i).depth_m for i in indices])
        stack[stack == 0] = np.nan
        return stack

    def _color_lookup(self) -> tuple[np.ndarray, np.ndarray]:
        """For every depth pixel, the color pixel that sees the same ray."""
        info = self.bag.stream_info("depth")
        color_info = self.bag.stream_info("color")
        K_color = self.bag.camera_matrix("color")
        R_depth_color, _ = self.bag.extrinsics("color")

        shape = (info["height"], info["width"])
        rays_color = geo.image_rays(shape, self.K).reshape(-1, 3) @ R_depth_color     # = (R_depth_color.T @ ray)
        ideal_px = geo.project(rays_color, K_color)      # where an ideal (distortion-free) colour camera sees the ray

        # RealSense "Inverse Brown-Conrady": ideal = brown(distorted). OpenCV's
        # undistortPoints solves distorted' = brown(x) for x, which is exactly the
        # distorted coordinate we need here.
        if "Inverse Brown" not in color_info["model"]:
            raise NotImplementedError(f"color distortion model {color_info['model']!r}")
        distorted = cv2.undistortPoints(
            ideal_px.astype(np.float32).reshape(-1, 1, 2), K_color, np.array(color_info["coeffs"])
        ).reshape(-1, 2)
        px = distorted * [K_color[0, 0], K_color[1, 1]] + [K_color[0, 2], K_color[1, 2]]
        px = px.reshape(shape + (2,)).astype(np.float32)
        return px[..., 0], px[..., 1]
