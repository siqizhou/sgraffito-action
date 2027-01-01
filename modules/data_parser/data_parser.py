"""Light reader for RealSense recordings stored as rosbag2 SQLite (.db3) files.

A .db3 recording is a database of messages, each on a named topic (one topic for the
color images, one for their metadata, one per camera setting, ...). Messages are stored
in CDR, the binary format of ROS 2; the few message types needed are decoded here by hand.

Needs only the standard library and numpy (no ROS, no pyrealsense2).

    from data_parser import RealSenseBag

    bag = RealSenseBag("data/trial1/Recording_1.db3")
    print(bag.summary())
    for color_index, depth_index in bag.pair_indices():
        rgb = bag.frame("color", color_index).image                        # (H, W, 3) uint8
        metres = bag.frame("depth", depth_index).image * bag.depth_scale   # (H, W) float

The same summary from the command line:  python modules/data_parser/data_parser.py <recording.db3>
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
# ROS image encoding -> (numpy number type, channels). The two the camera writes: colour and depth.
_DTYPES = {"rgb8": ("u1", 3), "mono16": ("u2", 1)}


@dataclass
class Frame:
    """One image of one stream, with what the camera recorded about it."""
    frame_number: int            # camera frame counter; gaps mean dropped frames
    timestamp_ms: float          # camera timestamp, ms since the Unix epoch
    image: np.ndarray            # color (H, W, 3) uint8 RGB; depth (H, W) uint16, in units of `depth_scale`
    #                              metres, 0 = no reading. Read-only: copy() before modifying
    metadata: dict[str, str]     # everything else the camera wrote for this frame, e.g. "Actual Exposure"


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

    def __init__(self, path: str):
        """Open the .db3 file at `path`."""
        self.path = str(path)
        self._db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        self._topics = dict(self._db.execute("SELECT name, id FROM topics"))    # topic name -> its id in the file
        self._device = "/device_0"                       # a recording holds one camera...
        self._sensor = f"{self._device}/sensor_0"        # ...with one sensor, which gives both streams
        self._index_cache: dict[str, list] = {}          # per stream, filled by `_index`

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
        query = "SELECT data FROM messages WHERE topic_id = ? LIMIT 1"
        row = self._db.execute(query, (self._topics[topic],)).fetchone()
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
        return {name[len(prefix) : -len("/value")]: float(self._string(name))
                for name in self._topics if name.startswith(prefix) and name.endswith("/value")}

    @property
    def depth_scale(self) -> float:
        """Metres per depth unit."""
        return self.options["Depth_Units"]

    def stream_info(self, stream: str) -> dict:
        """Resolution, fps (frames per second), encoding, intrinsics (focal lengths fx, fy and image centre
        ppx, ppy, in pixels) and lens distortion (`model` and its `coeffs`)."""
        base = self._stream_topic(stream)
        info = _key_values(self._string(f"{base}/info"))
        cam = _key_values(self._string(f"{base}/camera_info"))
        return {"encoding": info["encoding"], "fps": int(info["fps"]),
                "width": int(cam["width"]), "height": int(cam["height"]),
                "fx": float(cam["fx"]), "fy": float(cam["fy"]), "ppx": float(cam["ppx"]), "ppy": float(cam["ppy"]),
                "model": cam["model"], "coeffs": [float(v) for v in cam["coeffs"].split(",")]}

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
        """Per frame, in time order: (row of its image in the file, time it was written in ns, its metadata)."""
        if stream not in self._index_cache:
            base = f"{self._stream_topic(stream)}/image"
            query = "SELECT {} FROM messages WHERE topic_id = ? ORDER BY timestamp, id"
            images = self._db.execute(query.format("id, timestamp"), (self._topics[f"{base}/data"],)).fetchall()
            metas = self._db.execute(query.format("data"), (self._topics[f"{base}/metadata"],)).fetchall()
            if len(images) != len(metas):
                raise ValueError(f"{stream}: {len(images)} images, {len(metas)} metadata")
            self._index_cache[stream] = [(row_id, ts, _key_values(_read_string(meta, _CDR_HEADER)[0]))
                                         for (row_id, ts), (meta,) in zip(images, metas)]
        return self._index_cache[stream]

    def frame_numbers(self, stream: str) -> np.ndarray:
        """The camera's frame counter for every frame; gaps mean dropped frames."""
        return np.array([int(m["Frame number"]) for _, _, m in self._index(stream)])

    def timestamps_ms(self, stream: str) -> np.ndarray:
        """The camera's timestamp for every frame, ms since the Unix epoch."""
        return np.array([float(m["timestamp"]) for _, _, m in self._index(stream)])

    def frame(self, stream: str, index: int) -> Frame:
        """The frame at `index` (0-based, in time order) of a stream."""
        row_id, _, meta = self._index(stream)[index]
        (blob,) = self._db.execute("SELECT data FROM messages WHERE id = ?", (row_id,)).fetchone()
        return Frame(int(meta["Frame number"]), float(meta["timestamp"]), _decode_image(blob), meta)

    def frames(self, stream: str) -> Iterator[Frame]:
        """All frames of a stream, one after another."""
        for index in range(len(self._index(stream))):
            yield self.frame(stream, index)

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

    # ---- overview -----------------------------------------------------------

    def summary(self) -> str:
        """A few lines of text about the recording: device, streams, dropped frames."""
        dev = self.device_info
        lines = [f"{self.path}", f"device: {dev.get('Name')}  serial {dev.get('Serial Number')}  "
                                 f"firmware {dev.get('Firmware Version')}"]
        for stream in STREAMS:
            info, numbers, ts = self.stream_info(stream), self.frame_numbers(stream), self.timestamps_ms(stream)
            expected = int(numbers[-1] - numbers[0] + 1)
            lines.append(f"{stream}: {info['width']}x{info['height']} {info['encoding']} @ {info['fps']} fps, "
                         f"{len(numbers)} frames over {(ts[-1] - ts[0]) / 1e3:.2f} s, "
                         f"{expected - len(numbers)} dropped")
        lines.append(f"paired color+depth frames: {len(self.pair_indices())}")
        lines.append(f"depth scale: {self.depth_scale} m/unit")
        return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python data_parser.py <recording.db3>")
    with RealSenseBag(sys.argv[1]) as bag:
        print(bag.summary())
