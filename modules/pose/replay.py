"""Replay a recording next to a simulation driven by the smoothed tip trajectory.

    $FP_PYTHON modules/pose/replay.py data/trial1/Recording_1.db3     ->  data/trial1/pose/replay.mp4

Left: the camera image with the estimated tool drawn on it. Right: a rendering of
the same view from the estimate alone: the board as it was in the first frame, a stick for the tool, and
a groove drawn wherever the estimate says the tip was carving. If the estimate is
right, the two halves move together and the drawn grooves land on the real ones.
The tool is orange, its tip red while carving, and grey where the tip position is
uncertain (more than 2 mm, 1 sigma); nothing is carved in the simulation there.
The video runs in real time: where the camera dropped frames, the last one is held.

Run the pipeline first (run_pose_pipeline.py); this reads its results. Needs ffmpeg.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[0] = str(Path(__file__).resolve().parents[1])
from pose import geometry as geo  # noqa: E402
from pose.cache import StageCache  # noqa: E402
from pose.rgbd import RgbdRecording  # noqa: E402

TOOL, UNSURE, CARVING, GROOVE = (255, 170, 0), (150, 150, 150), (255, 40, 40), (60, 40, 25)     # RGB
BOARD_MARGIN_M = 0.04      # how far the board reaches beyond the canvas frame, which ends at the marker centres
SURE_M = 0.002             # the tip is "sure" when its uncertainty (1 sigma) is below this
FPS = 30                   # frame rate of the camera and of the video


def frames_to_hold(time_s: np.ndarray, fps: int = FPS) -> np.ndarray:
    """How many video frames each recorded frame is shown for, so that the video runs in real time:
    1 normally, more where the camera dropped the frames that should have followed."""
    return np.diff(np.round(time_s * fps).astype(int), append=0).clip(1)


def replay(recording_path: str, width: int = 640) -> Path:
    """Write pose/replay.mp4 next to the recording, each half `width` pixels wide; returns its path."""
    out = Path(recording_path).parent / "pose"
    recording = RgbdRecording(recording_path)
    canvas = StageCache(recording_path).load("2_canvas")
    track = np.load(out / "trajectory_smoothed.npz")
    K, T_cam_tip, tip = recording.K, canvas.T_cam_canvas @ track["T_canvas_tip"], track["tip_m"]
    sure = np.nan_to_num(track["tip_sigma_m"], nan=1.0) < SURE_M    # frames whose tip the smoother vouches for
    carving = (track["contact_probability"] > 0.5) & sure
    hold = frames_to_hold(track["time_s"])
    tool = np.array([[0, 0, 0], [0, 0, -float(track["tool_length_m"])]])    # tip and back end, in the tip frame

    def pixel(point, T_cam_frame) -> tuple[int, int]:
        """A 3D point as a whole pixel, the way OpenCV's drawing functions want it."""
        return tuple(int(v) for v in geo.project(point, K, T_cam_frame).round())

    def draw_tool(image, i):
        """Draw the tool of frame i as a line with a circle at the tip (nothing where there is no estimate)."""
        if np.isnan(T_cam_tip[i, 0, 0]):
            return
        color = TOOL if sure[i] else UNSURE
        cv2.line(image, pixel(tool[1], T_cam_tip[i]), pixel(tool[0], T_cam_tip[i]), color, 4, cv2.LINE_AA)
        cv2.circle(image, pixel(tool[0], T_cam_tip[i]), 9, CARVING if carving[i] else color, 3, cv2.LINE_AA)

    # The scene before the tool arrives: the first frame, kept only on the board (the canvas and a margin
    # that takes in its markers). Grooves are drawn on it where the tip touches the clay (z = 0).
    first = recording.frame(0).rgb
    board_px = geo.project(canvas.corners_m(BOARD_MARGIN_M), K, canvas.T_cam_canvas).round().astype(np.int32)
    board = cv2.fillPoly(np.zeros(first.shape[:2], np.uint8), [board_px], 1)
    scene = np.where(board[..., None] > 0, first, np.uint8(90))

    size = (2 * width, round(width * first.shape[0] / first.shape[1]))
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
         "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p", str(out / "replay.mp4")], stdin=subprocess.PIPE)
    for frame in recording.frames():
        i = frame.index
        if i and carving[i] and carving[i - 1]:      # the simulated groove grows with the tip
            ends = [pixel([tip[j, 0], tip[j, 1], 0.0], canvas.T_cam_canvas) for j in (i - 1, i)]    # on the clay, z = 0
            cv2.line(scene, *ends, GROOVE, 4, cv2.LINE_AA)
        real, simulated = frame.rgb.copy(), scene.copy()
        draw_tool(real, i)
        draw_tool(simulated, i)
        both = cv2.resize(np.hstack([real, simulated]), size, interpolation=cv2.INTER_AREA)
        encoder.stdin.write(both.tobytes() * hold[i])
    encoder.stdin.close()
    encoder.wait()
    return out / "replay.mp4"


if __name__ == "__main__":
    print(f"wrote {replay(sys.argv[1])}")
