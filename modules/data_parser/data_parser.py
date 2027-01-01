"""Light reader for RealSense recordings stored as rosbag2 SQLite (.db3) files.

A .db3 recording is a database of messages, each on a named topic (one topic for the
color images, one for their metadata, one per camera setting, ...). Messages are stored
in CDR, the binary format of ROS 2; the few message types needed are decoded here by hand.

Needs only the standard library and numpy (no ROS, no pyrealsense2).

    from data_parser import RealSenseBag

    bag = RealSenseBag("data/trial1/Recording_1.db3")
    print(bag.summary())
    for color, depth in bag.pairs():
        rgb = color.image                       # (H, W, 3) uint8
        metres = depth.image * bag.depth_scale  # (H, W) float
"""

from __future__ import annotations

import sqlite3
import struct
import sys
from dataclasses import dataclass
from typing import Iterator

import numpy as np

STREAMS = ("color", "depth")
_CDR_HEADER = 4  # bytes before the message content; numbers are aligned relative to the byte after it
_DTYPES = {  # ROS image encoding -> (dtype, channels)
    "rgb8": ("u1", 3),
    "bgr8": ("u1", 3),
    "rgba8": ("u1", 4),
    "bgra8": ("u1", 4),
    "mono8": ("u1", 1),
    "mono16": ("u2", 1),
    "16UC1": ("u2", 1),
}


@dataclass
class Frame:
    """One image of one stream, with what the camera recorded about it."""
    stream: str
    index: int  # position in the recording (0-based)
    frame_number: int  # camera frame counter; gaps mean dropped frames
    timestamp_ms: float  # camera timestamp, ms since the Unix epoch
    bag_time_s: float  # time since the start of the recording
    image: np.ndarray  # read-only; copy() before modifying
    metadata: dict[str, str]


def _read_string(buf: bytes, offset: int) -> tuple[str, int]:
    """A CDR string (length, then text) at `offset` -> (text, offset just after it)."""
    (n,) = struct.unpack_from("<I", buf, offset)
    start = offset + 4
    return buf[start : start + n].rstrip(b"\0").decode("utf-8", "replace"), start + n


def _align4(offset: int) -> int:
    """The next offset at which CDR stores a 4-byte number."""
    return _CDR_HEADER + (offset - _CDR_HEADER + 3) // 4 * 4


def _key_values(text: str) -> dict[str, str]:
    """'a=1;b=2' -> {'a': '1', 'b': '2'} (how the recorder writes metadata)."""
    return dict(kv.split("=", 1) for kv in text.split(";") if "=" in kv)


def _decode_image(buf: bytes) -> np.ndarray:
    """Decode a CDR-serialised sensor_msgs/msg/Image (the ROS image message) to an array."""
    _, off = _read_string(buf, _CDR_HEADER + 8)  # skip stamp, read frame_id
    off = _align4(off)
    height, width = struct.unpack_from("<II", buf, off)
    encoding, off = _read_string(buf, off + 8)
    big_endian = buf[off]
    off = _align4(off + 1)
    step, size = struct.unpack_from("<II", buf, off)
    if encoding not in _DTYPES:
        raise ValueError(f"unsupported image encoding: {encoding}")
    kind, channels = _DTYPES[encoding]
    dtype = np.dtype((">" if big_endian else "<") + kind)
    rows = np.frombuffer(buf, np.uint8, size, off + 8).reshape(height, step)
    image = rows[:, : width * channels * dtype.itemsize].view(dtype)
    return image.reshape(height, width, channels) if channels > 1 else image


class RealSenseBag:
    """One recording, opened read-only. Streams are "color" and "depth"."""

    def __init__(self, path: str, device: int = 0, sensor: int = 0):
        """Open the .db3 file at `path`; `device` and `sensor` pick the camera if there are several."""
        self.path = str(path)
        self._db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        self._topics = dict(self._db.execute("SELECT name, id FROM topics"))
        self._device = f"/device_{device}"
        self._sensor = f"{self._device}/sensor_{sensor}"
        self._index_cache: dict[str, list] = {}

    def close(self) -> None:
        """Close the file."""
        self._db.close()

    def __enter__(self) -> "RealSenseBag":
        """Lets `with RealSenseBag(path) as bag:` close the file at the end."""
        return self

    def __exit__(self, *exc) -> None:
        """Close the file when the `with` block ends."""
        self.close()

    # ---- static information -------------------------------------------------

    def _string(self, topic: str) -> str:
        """The text of the first message on a topic."""
        row = self._db.execute(
            "SELECT data FROM messages WHERE topic_id = ? LIMIT 1",
            (self._topics[topic],),
        ).fetchone()
        if row is None:
            raise KeyError(f"no message on {topic}")
        return _read_string(row[0], _CDR_HEADER)[0]

    def _stream_topic(self, stream: str) -> str:
        """The topic prefix under which a stream's messages are stored."""
        if stream not in STREAMS:
            raise ValueError(f"stream must be one of {STREAMS}, got {stream!r}")
        return f"{self._sensor}/{stream.capitalize()}_0"

    @property
    def device_info(self) -> dict[str, str]:
        """Camera name, serial number, firmware version, ..."""
        return _key_values(self._string(f"{self._device}/info"))

    @property
    def options(self) -> dict[str, float]:
        """Sensor options at record time, e.g. options['Depth_Units']."""
        prefix = f"{self._sensor}/option/"
        return {
            name[len(prefix) : -len("/value")]: float(self._string(name))
            for name in self._topics
            if name.startswith(prefix) and name.endswith("/value")
        }

    @property
    def depth_scale(self) -> float:
        """Metres per depth unit."""
        return self.options["Depth_Units"]

    def stream_info(self, stream: str) -> dict:
        """Resolution, fps, encoding, intrinsics (fx, fy, ppx, ppy) and distortion."""
        base = self._stream_topic(stream)
        info = _key_values(self._string(f"{base}/info"))
        cam = _key_values(self._string(f"{base}/camera_info"))
        return {
            "encoding": info["encoding"],
            "fps": int(info["fps"]),
            "width": int(cam["width"]),
            "height": int(cam["height"]),
            "fx": float(cam["fx"]),
            "fy": float(cam["fy"]),
            "ppx": float(cam["ppx"]),
            "ppy": float(cam["ppy"]),
            "model": cam["model"],
            "coeffs": [float(v) for v in cam["coeffs"].split(",")],
        }

    def camera_matrix(self, stream: str) -> np.ndarray:
        """The stream's 3x3 intrinsic matrix K (focal lengths and image centre, in pixels)."""
        i = self.stream_info(stream)
        return np.array([[i["fx"], 0, i["ppx"]], [0, i["fy"], i["ppy"]], [0, 0, 1]])

    def extrinsics(self, stream: str) -> tuple[np.ndarray, np.ndarray]:
        """(R, t) taking a point from this stream's frame to the reference (depth)
        frame: p_depth = R @ p_stream + t, translation in metres.

        librealsense stores the rotation column-major, hence the transpose."""
        tf = _key_values(self._string(f"{self._stream_topic(stream)}/tf/ref_0"))
        rotation = np.array(tf["rotation"].split(","), float).reshape(3, 3).T
        return rotation, np.array(tf["translation"].split(","), float)

    # ---- frames -------------------------------------------------------------

    def _index(self, stream: str) -> list:
        """Per frame: (image row id, bag timestamp ns, metadata dict)."""
        if stream not in self._index_cache:
            base = f"{self._stream_topic(stream)}/image"
            query = "SELECT {} FROM messages WHERE topic_id = ? ORDER BY timestamp, id"
            images = self._db.execute(
                query.format("id, timestamp"), (self._topics[f"{base}/data"],)
            ).fetchall()
            metas = self._db.execute(
                query.format("data"), (self._topics[f"{base}/metadata"],)
            ).fetchall()
            if len(images) != len(metas):
                raise ValueError(f"{stream}: {len(images)} images, {len(metas)} metadata")
            self._index_cache[stream] = [
                (row_id, ts, _key_values(_read_string(meta, _CDR_HEADER)[0]))
                for (row_id, ts), (meta,) in zip(images, metas)
            ]
        return self._index_cache[stream]

    def count(self, stream: str) -> int:
        """Number of frames in a stream."""
        return len(self._index(stream))

    def frame_numbers(self, stream: str) -> np.ndarray:
        """The camera's frame counter for every frame; gaps mean dropped frames."""
        return np.array([int(m["Frame number"]) for _, _, m in self._index(stream)])

    def timestamps_ms(self, stream: str) -> np.ndarray:
        """The camera's timestamp for every frame, ms since the Unix epoch."""
        return np.array([float(m["timestamp"]) for _, _, m in self._index(stream)])

    def frame(self, stream: str, index: int) -> Frame:
        """The frame at `index` of a stream (negative indices count from the end)."""
        row_id, bag_ns, meta = self._index(stream)[index]
        (blob,) = self._db.execute(
            "SELECT data FROM messages WHERE id = ?", (row_id,)
        ).fetchone()
        return Frame(
            stream=stream,
            index=index % self.count(stream),
            frame_number=int(meta["Frame number"]),
            timestamp_ms=float(meta["timestamp"]),
            bag_time_s=bag_ns * 1e-9,
            image=_decode_image(blob),
            metadata=meta,
        )

    def frames(self, stream: str, start: int = 0, stop: int | None = None,
               step: int = 1) -> Iterator[Frame]:
        """Frames of a stream one after another, like `range(start, stop, step)`."""
        for i in range(*slice(start, stop, step).indices(self.count(stream))):
            yield self.frame(stream, i)

    def pair_indices(self) -> list[tuple[int, int]]:
        """(color index, depth index) of frames captured together: the depth frame
        nearest in time to each color frame, if it is within half a frame period.

        Matched by timestamp, not frame number: the two streams' counters can start
        apart, which would pair every color frame with a depth frame from another time."""
        color, depth = self.timestamps_ms("color"), self.timestamps_ms("depth")
        if not len(color) or not len(depth):
            return []
        after = np.clip(np.searchsorted(depth, color), 1, len(depth) - 1)
        nearest = np.where(color - depth[after - 1] <= depth[after] - color, after - 1, after)
        tolerance = 500.0 / self.stream_info("depth")["fps"]
        return [(i, int(j)) for i, j in enumerate(nearest) if abs(color[i] - depth[j]) < tolerance]

    def pairs(self) -> Iterator[tuple[Frame, Frame]]:
        """Color and depth frames captured together, matched by timestamp."""
        for ci, di in self.pair_indices():
            yield self.frame("color", ci), self.frame("depth", di)

    # ---- overview -----------------------------------------------------------

    def summary(self) -> str:
        """A few lines of text about the recording: device, streams, dropped frames."""
        dev = self.device_info
        lines = [
            f"{self.path}",
            f"device: {dev.get('Name')}  serial {dev.get('Serial Number')}  "
            f"firmware {dev.get('Firmware Version')}",
        ]
        for stream in STREAMS:
            info, numbers = self.stream_info(stream), self.frame_numbers(stream)
            ts = self.timestamps_ms(stream)
            expected = int(numbers[-1] - numbers[0] + 1)
            lines.append(
                f"{stream}: {info['width']}x{info['height']} {info['encoding']} "
                f"@ {info['fps']} fps, {len(numbers)} frames over "
                f"{(ts[-1] - ts[0]) / 1e3:.2f} s, {expected - len(numbers)} dropped"
            )
        lines.append(f"paired color+depth frames: {len(self.pair_indices())}")
        lines.append(f"depth scale: {self.depth_scale} m/unit")
        return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python data_parser.py <recording.db3>")
    with RealSenseBag(sys.argv[1]) as bag:
        print(bag.summary())
