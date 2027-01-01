"""Replay a recording next to a simulation driven by the smoothed tip trajectory.

    $FP_PYTHON modules/pose/replay.py data/trial1/Recording_1.db3     ->  data/trial1/pose/replay.mp4

Left: the camera image with the estimated tool drawn on it. Right: a rendering of
the same view from the estimate alone: the board as it was in the first frame, a stick for the tool, and
a groove drawn wherever the estimate says the tip was carving. If the estimate is
right, the two halves move together and the drawn grooves land on the real ones.
The tool is orange, its tip red while carving, and grey where the tip position is
uncertain (more than 2 mm, 1 sigma); nothing is carved in the simulation there.
The video runs in real time: where the camera dropped frames, the last one is held.
"""

from __future__ import annotations

import pickle
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[0] = str(Path(__file__).resolve().parents[1])
from pose import geometry as geo  # noqa: E402
from pose.rgbd import RgbdRecording  # noqa: E402

TOOL, UNSURE, CARVING, GROOVE = (255, 170, 0), (150, 150, 150), (255, 40, 40), (60, 40, 25)
BOARD_MARGIN_M = 0.04      # how far the board reaches beyond the canvas frame, which ends at the marker centres


def replay(recording_path: str, width: int = 640) -> Path:
    pose = Path(recording_path).parent / "pose"
    recording = RgbdRecording(recording_path)
    canvas = pickle.loads((pose / "cache" / "2_canvas.pkl").read_bytes())
    track = np.load(pose / "trajectory_smoothed.npz")
    K, T_cam_tip = recording.K, canvas.T_cam_canvas @ track["T_canvas_tip"]
    sure = np.nan_to_num(track["tip_sigma_m"], nan=1.0) < 0.002     # frames whose tip the smoother vouches for
    carving = (track["contact_probability"] > 0.5) & sure
    # The camera dropped frames, so each frame is held until the next one's timestamp: the video runs in real time.
    hold = np.diff(np.round(track["time_s"] * 30).astype(int), append=0).clip(1)

    # The scene before the tool arrives: the first frame, kept only on the board (the canvas and a margin
    # that takes in its markers). Grooves are drawn on it where the tip touches the clay (z = 0).
    shape = recording.frame(0).rgb.shape
    low, high = -BOARD_MARGIN_M, np.array([canvas.width_m, canvas.height_m]) + BOARD_MARGIN_M
    board_m = np.array([[low, low, 0], [high[0], low, 0], [high[0], high[1], 0], [low, high[1], 0]])
    board = cv2.fillPoly(np.zeros(shape[:2], np.uint8),
                         [geo.project(geo.transform(canvas.T_cam_canvas, board_m), K).round().astype(np.int32)], 1)
    scene = np.where(board[..., None] > 0, recording.frame(0).rgb, np.uint8(90))
    on_clay = lambda tip: tuple(int(v) for v in geo.project(
        geo.transform(canvas.T_cam_canvas, np.array([[tip[0], tip[1], 0.0]])), K)[0].round())

    def draw_tool(image, i):
        if np.isnan(T_cam_tip[i, 0, 0]):                # no estimate yet: nothing to draw
            return
        ends = geo.project(geo.transform(T_cam_tip[i], np.array([[0, 0, 0], [0, 0, -float(track["tool_length_m"])]])), K)
        tip, back = (tuple(int(v) for v in end) for end in ends.round())
        color = TOOL if sure[i] else UNSURE
        cv2.line(image, back, tip, color, 4, cv2.LINE_AA)
        cv2.circle(image, tip, 9, CARVING if carving[i] else color, 3, cv2.LINE_AA)

    size = (2 * width, round(width * shape[0] / shape[1]))
    out = pose / "replay.mp4"
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
         "-r", "30", "-i", "-", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    for frame in recording.frames():
        i = frame.index
        if i and carving[i] and carving[i - 1]:      # the simulated groove grows with the tip
            cv2.line(scene, on_clay(track["tip_m"][i - 1]), on_clay(track["tip_m"][i]), GROOVE, 4, cv2.LINE_AA)
        simulated = scene.copy()
        real = frame.rgb.copy()
        draw_tool(real, i)
        draw_tool(simulated, i)
        encoder.stdin.write(cv2.resize(np.hstack([real, simulated]), size, interpolation=cv2.INTER_AREA).tobytes() * hold[i])
    encoder.stdin.close()
    encoder.wait()
    return out


if __name__ == "__main__":
    print(f"wrote {replay(sys.argv[1])}")
