"""Build the one HTML page for a RealSense .db3 recording.

    python modules/data_parser/visualize.py data/trial1/Recording_1.db3

Writes <recording>.html next to the recording (or to --out). The page embeds
sampled color/depth frames and per-frame statistics; it needs no network.
Requires numpy and Pillow.

This command writes the recording part only. run_pose_pipeline.py writes the
same page with the tool-tip pose results added (it calls `overview` and
`write_page` from here).
"""

from __future__ import annotations

import argparse
import base64
import datetime
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

# Resolves both when this file is run directly and when modules/ is on the path.
from data_parser import RealSenseBag

# Colors for depth and height images: a blue ramp, light (near) -> dark (far), and grey for "no reading".
RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
         "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
NO_DEPTH = "#8a8a8a"
_SATURATED = 65535  # depth readings clipped at the 16-bit ceiling
# Size of what the page embeds (choices of appearance and file size).
IMAGE_WIDTH, DEPTH_WIDTH = 720, 480            # pixels: colour frames, depth frames
COLOR_QUALITY, DEPTH_QUALITY = 72, 85          # JPEG quality, 0-100


def hex_rgb(colour: str) -> tuple[int, int, int]:
    """'#rrggbb' -> (r, g, b), each 0-255."""
    return tuple(int(colour[i : i + 2], 16) for i in (1, 3, 5))


def ramp_lookup() -> np.ndarray:
    """(256, 3) uint8 table: the color of RAMP for a level 0-255."""
    stops = np.array([hex_rgb(c) for c in RAMP], float)
    pos = np.linspace(0, len(stops) - 1, 256)
    lut = np.stack([np.interp(pos, np.arange(len(stops)), stops[:, k]) for k in range(3)], 1)
    return lut.round().astype(np.uint8)


def _jpeg(array: np.ndarray, quality: int) -> str:
    """RGB image -> JPEG as base64 text, ready to embed in the page."""
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, "JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _dropped_per_second(numbers, seconds, n_bins) -> list[int]:
    """Frames missing from the camera's frame counter, counted per second of the recording."""
    bins = np.zeros(n_bins, int)
    np.add.at(bins, np.minimum(seconds[1:].astype(int), n_bins - 1), np.diff(numbers) - 1)
    return bins.tolist()


def overview(recording: str, n_frames: int = 120) -> dict:
    """Everything the page shows about the recording (path of the .db3 file) itself, as a JSON-ready dict.

    `viewer` holds `n_frames` evenly sampled frames; each entry's `i` is its position among the
    paired color+depth frames, and `pairs.t` gives the time (seconds) of every pair.
    """
    with RealSenseBag(recording) as bag:
        info = {s: bag.stream_info(s) for s in ("color", "depth")}
        numbers = {s: bag.frame_numbers(s) for s in ("color", "depth")}
        stamps = {s: bag.timestamps_ms(s) for s in ("color", "depth")}
        t0 = min(ts[0] for ts in stamps.values())
        duration = (max(ts[-1] for ts in stamps.values()) - t0) / 1e3
        seconds = {s: (stamps[s] - t0) / 1e3 for s in stamps}
        n_bins = math.ceil(duration)
        scale = bag.depth_scale

        # Depth statistics for every depth frame (on a pixel subsample).
        median_m, valid_pct = [], []
        for frame in bag.frames("depth"):
            z = frame.image[::8, ::8]
            valid = z[z > 0]
            valid_pct.append(round(100 * valid.size / z.size, 1))
            median_m.append(round(float(np.median(valid)) * scale, 3) if valid.size else None)

        # Evenly sampled color+depth pairs for the frame viewer.
        pairs = bag.pair_indices()
        picks = np.linspace(0, len(pairs) - 1, min(n_frames, len(pairs))).astype(int).tolist()
        h, w = info["depth"]["height"], info["depth"]["width"]
        depth_height = round(DEPTH_WIDTH * h / w)
        rows = np.linspace(0, h - 1, depth_height).astype(int)[:, None]
        cols = np.linspace(0, w - 1, DEPTH_WIDTH).astype(int)[None, :]
        depth_small = [bag.frame("depth", pairs[i][1]).image[rows, cols] for i in picks]
        pooled = np.concatenate([z[(z > 0) & (z < _SATURATED)] for z in depth_small]) * scale
        lo = math.floor(np.percentile(pooled, 1) * 10) / 10
        hi = math.ceil(np.percentile(pooled, 85) * 2) / 2
        lut, no_depth = ramp_lookup(), np.array(hex_rgb(NO_DEPTH), np.uint8)

        viewer = []
        for i, z in zip(picks, depth_small):
            ci, di = pairs[i]
            color = bag.frame("color", ci)
            size = (IMAGE_WIDTH, round(IMAGE_WIDTH * color.image.shape[0] / color.image.shape[1]))
            level = np.clip((z * scale - lo) / (hi - lo), 0, 1)
            shaded = lut[(level * 255).astype(np.uint8)]
            shaded[z == 0] = no_depth
            viewer.append({
                "i": i,
                "t": round(float(seconds["color"][ci]), 3),
                "n": color.frame_number,
                "median": median_m[di],
                "valid": valid_pct[di],
                "image": _jpeg(np.asarray(Image.fromarray(color.image).resize(size)), COLOR_QUALITY),
                "depth": _jpeg(shaded, DEPTH_QUALITY),
            })

        expected = {s: int(numbers[s][-1] - numbers[s][0] + 1) for s in numbers}
        device = bag.device_info
        return {
            "file": Path(recording).name,
            "device": f"{device.get('Name', 'RealSense')} · serial {device.get('Serial Number', '?')}"
                      f" · firmware {device.get('Firmware Version', '?')}",
            "start": datetime.datetime.fromtimestamp(t0 / 1e3).strftime("%Y-%m-%d %H:%M:%S"),
            "duration": round(duration, 2),
            "streams": {s: {
                "label": f"{info[s]['width']}×{info[s]['height']} {info[s]['encoding']} @ {info[s]['fps']} fps",
                "frames": len(numbers[s]),
                "expected": expected[s],
                "dropped": expected[s] - len(numbers[s]),
                "droppedPerSecond": _dropped_per_second(numbers[s], seconds[s], n_bins),
            } for s in numbers},
            "pairs": {"t": np.round(seconds["depth"][[di for _, di in pairs]], 3).tolist()},
            "depth": {
                "t": np.round(seconds["depth"], 3).tolist(),
                "median": median_m,
                "valid": valid_pct,
                "lo": lo, "hi": hi, "ramp": RAMP, "noDepth": NO_DEPTH,
            },
            "viewer": viewer,
            "pose": None,
        }


def write_page(data: dict, out_path: Path) -> Path:
    """Fill the HTML template with `data` (an `overview` dict, optionally with `pose` set)."""
    template = Path(__file__).with_name("visualize_template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    out_path.write_text(template.replace("__DATA__", payload), encoding="utf-8")
    return out_path


def build(recording: str, out: str | None = None, n_frames: int = 120) -> Path:
    """Write the recording-only page, next to the recording unless `out` is given."""
    out_path = Path(out) if out else Path(recording).with_suffix(".html")
    return write_page(overview(recording, n_frames), out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recording", help="path to the .db3 recording")
    parser.add_argument("--out", help="output HTML path (default: next to the recording)")
    parser.add_argument("--frames", type=int, default=120, help="frames in the viewer")
    args = parser.parse_args()
    path = build(args.recording, args.out, args.frames)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")
