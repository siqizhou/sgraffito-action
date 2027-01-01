"""Stage 0 - registered RGB-D frames.

The recording stores color and depth with different intrinsics, and color has
lens distortion. Every later stage wants one ideal pinhole camera, so this module
resamples color onto the depth camera's pixel grid. Depth is never resampled.

After registration a frame has a single intrinsic matrix ``K`` (the depth
camera's), no distortion, and ``rgb[v, u]`` and ``depth_m[v, u]`` see the same ray.

The two streams share one optical centre on this camera (translation ~10 um), so
the mapping is a fixed per-pixel lookup that does not depend on depth.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_parser import RealSenseBag  # noqa: E402


@dataclass
class RgbdFrame:
    index: int            # position among the paired frames (0-based)
    frame_number: int     # camera frame counter; gaps mean dropped frames
    time_s: float         # camera time since the first paired frame
    rgb: np.ndarray       # (H, W, 3) uint8, registered to depth
    depth_m: np.ndarray   # (H, W) float32 metres, 0 = no reading
    K: np.ndarray         # (3, 3) intrinsics shared by rgb and depth


class RgbdRecording:
    """Paired, registered color+depth frames of one recording."""

    def __init__(self, path: str):
        self.bag = RealSenseBag(path)
        self.K = self.bag.camera_matrix("depth")
        self._pairs = self.bag.pair_indices()
        self._map_x, self._map_y = self._color_lookup()
        stamps = self.bag.timestamps_ms("depth")
        self._times = (stamps[[d for _, d in self._pairs]] - stamps[self._pairs[0][1]]) / 1e3
        self._numbers = self.bag.frame_numbers("depth")[[d for _, d in self._pairs]]

    def __len__(self) -> int:
        return len(self._pairs)

    @property
    def times_s(self) -> np.ndarray:
        return self._times

    @property
    def frame_numbers(self) -> np.ndarray:
        return self._numbers

    def frame(self, index: int) -> RgbdFrame:
        color_index, depth_index = self._pairs[index]
        color = self.bag.frame("color", color_index).image
        depth = self.bag.frame("depth", depth_index).image
        return RgbdFrame(
            index=index,
            frame_number=int(self._numbers[index]),
            time_s=float(self._times[index]),
            rgb=cv2.remap(color, self._map_x, self._map_y, cv2.INTER_LINEAR),
            depth_m=depth.astype(np.float32) * np.float32(self.bag.depth_scale),
            K=self.K,
        )

    def frames(self, start: int = 0, stop: int | None = None, step: int = 1) -> Iterator[RgbdFrame]:
        for i in range(*slice(start, stop, step).indices(len(self))):
            yield self.frame(i)

    def _color_lookup(self) -> tuple[np.ndarray, np.ndarray]:
        """For every depth pixel, the color pixel that sees the same ray."""
        info = self.bag.stream_info("depth")
        color_info = self.bag.stream_info("color")
        K_color = self.bag.camera_matrix("color")
        R_depth_color, _ = self.bag.extrinsics("color")

        u, v = np.meshgrid(np.arange(info["width"]), np.arange(info["height"]))
        rays_depth = np.stack([(u - self.K[0, 2]) / self.K[0, 0],
                               (v - self.K[1, 2]) / self.K[1, 1],
                               np.ones(u.shape)], -1).reshape(-1, 3)
        rays_color = rays_depth @ R_depth_color          # = (R_depth_color.T @ ray)
        ideal = rays_color[:, :2] / rays_color[:, 2:]
        ideal_px = ideal * [K_color[0, 0], K_color[1, 1]] + [K_color[0, 2], K_color[1, 2]]

        # RealSense "Inverse Brown-Conrady": ideal = brown(distorted). OpenCV's
        # undistortPoints solves distorted' = brown(x) for x, which is exactly the
        # distorted coordinate we need here.
        if "Inverse Brown" not in color_info["model"]:
            raise NotImplementedError(f"color distortion model {color_info['model']!r}")
        distorted = cv2.undistortPoints(
            ideal_px.astype(np.float32).reshape(-1, 1, 2), K_color, np.array(color_info["coeffs"])
        ).reshape(-1, 2)
        px = distorted * [K_color[0, 0], K_color[1, 1]] + [K_color[0, 2], K_color[1, 2]]
        px = px.reshape(u.shape + (2,)).astype(np.float32)
        return px[..., 0], px[..., 1]
