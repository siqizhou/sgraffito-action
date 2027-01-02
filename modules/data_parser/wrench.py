"""Force/torque measurements from a rosbag2 SQLite (.db3) recording.

A force/torque sensor's ROS 2 driver (e.g. the one for Bota sensors) publishes each measurement as a
geometry_msgs/msg/WrenchStamped message: a time stamp, the name of the sensor's frame, a force (N) and
a torque (Nm), both in that frame. Recorded with `ros2 bag record -s sqlite3 <topic>`, they end up in a
.db3 file like the camera's. Every topic of that message type is read, whatever its name, so nothing has
to be set per sensor. Needs only the standard library and numpy (no ROS).

    from data_parser.wrench import read_wrenches
    for wrench in read_wrenches("data/trial4/force_torque.db3"):
        wrench.topic, wrench.stamp_s, wrench.force_N, wrench.torque_Nm

From the command line:  python modules/data_parser/wrench.py <recording.db3>
"""

from __future__ import annotations

import sqlite3
import struct
import sys
from dataclasses import dataclass

import numpy as np

WRENCH_TYPE = "geometry_msgs/msg/WrenchStamped"
_CDR_HEADER = 4     # bytes before the message content; numbers are aligned relative to the byte after it


@dataclass
class Wrenches:
    """All M measurements of one sensor (one topic), in the order of their time stamps."""
    topic: str
    frame_id: str              # name of the frame the force and torque are given in (the sensor's own)
    stamp_s: np.ndarray        # (M,) time the sensor's driver gave the measurement, s since the Unix epoch;
                               #      the recorder's time if the driver left its stamps at zero
    received_s: np.ndarray     # (M,) time the recorder stored the message, s since the Unix epoch
    force_N: np.ndarray        # (M, 3) force x, y, z
    torque_Nm: np.ndarray      # (M, 3) torque about x, y, z


def _decode(buf: bytes) -> tuple[float, str, tuple]:
    """One CDR-serialised WrenchStamped -> (stamp in s, frame_id, (fx, fy, fz, tx, ty, tz))."""
    seconds, nanoseconds, length = struct.unpack_from("<iII", buf, _CDR_HEADER)
    text = _CDR_HEADER + 12
    frame_id = buf[text : text + length].rstrip(b"\0").decode("utf-8", "replace")
    numbers = _CDR_HEADER + (text + length - _CDR_HEADER + 7) // 8 * 8          # 8-byte numbers start aligned
    return seconds + nanoseconds * 1e-9, frame_id, struct.unpack_from("<6d", buf, numbers)


def read_wrenches(path: str) -> list[Wrenches]:
    """The measurements of every force/torque topic in the .db3 file at `path`, sorted by topic name.
    An empty list if the file has none (e.g. a recording of the camera alone)."""
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    topics = db.execute("SELECT id, name FROM topics WHERE type = ? ORDER BY name", (WRENCH_TYPE,)).fetchall()
    found = []
    for topic_id, name in topics:
        rows = db.execute("SELECT timestamp, data FROM messages WHERE topic_id = ? ORDER BY timestamp, id",
                          (topic_id,)).fetchall()
        if not rows:
            continue
        decoded = [_decode(data) for _, data in rows]
        received = np.array([t for t, _ in rows]) * 1e-9
        stamps = np.array([d[0] for d in decoded])
        if not stamps.any():                                  # a driver that does not stamp its messages
            stamps = received
        order = np.argsort(stamps, kind="stable")             # messages can be stored slightly out of order
        values = np.array([d[2] for d in decoded])[order]
        found.append(Wrenches(topic=name, frame_id=decoded[0][1], stamp_s=stamps[order], received_s=received[order],
                              force_N=values[:, :3], torque_Nm=values[:, 3:]))
    db.close()
    return found


if __name__ == "__main__":
    for wrench in read_wrenches(sys.argv[1]):
        span = wrench.stamp_s[-1] - wrench.stamp_s[0]
        print(f"{wrench.topic} (frame {wrench.frame_id!r}): {len(wrench.stamp_s)} measurements over {span:.1f} s, "
              f"{(len(wrench.stamp_s) - 1) / span:.0f} per second; "
              f"largest force {np.abs(wrench.force_N).max():.1f} N, torque {np.abs(wrench.torque_Nm).max():.2f} Nm")
