"""Replay a recording next to a simulation of it: the estimated tool carving simulated clay.

    source third_party/env_sim.sh
    $SIM_PYTHON modules/sim/replay.py data/trial1/Recording_1.db3                      -> data/trial1/pose/replay_physics.mp4
    $SIM_PYTHON modules/sim/replay.py data/trial1/Recording_1.db3 --clay heightfield   quick preview, no physics
    $SIM_PYTHON modules/sim/replay.py data/trial1/Recording_1.db3 --seconds 20 28      only that part of the recording

Left: the camera image with the estimated tool drawn on it. Right: a 3D scene rendered through the same
camera: the board as it looked in the first frame, the clay surface as the clay model left it, and the
tool. The tool is orange, its tip red while carving, and grey where the tip position is uncertain (more
than 2 mm, 1 sigma). If the estimate is right, the two halves move together and the simulated grooves
grow where and when the real ones do.

The video runs in real time. Where the recorder dropped frames the camera image stands still, but the
simulation goes on: the trajectory has an estimate for those moments too, and the tool carved in them.

The clay is simulated first, then rendered; the physics result is kept in <recording folder>/pose/cache/
because it takes long. Run modules/pose/run_pose_pipeline.py before this; it reads its results.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path[0] = str(Path(__file__).resolve().parents[1])
from pose import geometry as geo  # noqa: E402
from pose.cache import StageCache  # noqa: E402
from pose.rgbd import RgbdRecording  # noqa: E402
from sim.clay import carve, heights_over_time, new_clay  # noqa: E402
from sim.scene import Scene  # noqa: E402
from sim.tool_path import carving_frames, carving_path, measure  # noqa: E402

TOOL, UNSURE, CARVING = (255, 170, 0), (150, 150, 150), (255, 40, 40)     # RGB: tool, tool with an uncertain tip, carving tip
BOARD_MARGIN_M = 0.04      # how far the board reaches beyond the canvas frame, which ends at the marker centres
SURE_M = 0.002             # the tip is "sure" when its uncertainty (1 sigma) is below this (only colours the tool; about two camera pixels)
FPS = 30                   # frame rate of the camera and of the video
WIDTH_PX = 640             # width of each half of the video: half the camera's, enough to see a groove grow


def draw_tool(image: np.ndarray, K: np.ndarray, T_cam_tip: np.ndarray, length_m: float, color, tip_color):
    """Draw the tool on a camera image (RGB, changed in place) as a line `length_m` long with a circle at the
    tip; nothing where there is no estimate (NaN). `K`: camera matrix; `T_cam_tip`: tip pose in the camera frame."""
    if np.isnan(T_cam_tip[0, 0]):
        return
    back, tip = (tuple(int(v) for v in row) for row in geo.project([[0, 0, -length_m], [0, 0, 0]], K, T_cam_tip).round())
    cv2.line(image, back, tip, color, 4, cv2.LINE_AA)
    cv2.circle(image, tip, 9, tip_color, 3, cv2.LINE_AA)


def write_video(path, images, time_s: np.ndarray, width: int):
    """Write images (an iterable of RGB arrays, all one size) as a video `width` pixels wide that runs in
    real time: image k was taken at time_s[k] [s] and is shown until the next one is due."""
    hold = np.diff(np.round(time_s * FPS).astype(int), append=0).clip(1)      # video frames per image
    encoder = None
    for image, count in zip(images, hold):
        size = (width, round(width * image.shape[0] / image.shape[1]))
        encoder = encoder or subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
             "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
        encoder.stdin.write(cv2.resize(image, size, interpolation=cv2.INTER_AREA).tobytes() * count)
    encoder.stdin.close()
    encoder.wait()


def replay(recording_path: str, clay: str = "physics", out: str | None = None, seconds=None) -> Path:
    """Simulate and render one recording; returns the video's path. `clay` is "physics" or "heightfield";
    `out` is the video to write (default: <recording folder>/pose/replay_<clay>.mp4); `seconds` = (start, end)
    limits both the simulation and the video to that part of the recording."""
    folder = Path(recording_path).parent / "pose"
    out = Path(out or folder / f"replay_{clay}.mp4")
    recording, cache = RgbdRecording(recording_path), StageCache(recording_path)
    canvas, actions = cache.load("2_canvas"), np.load(folder / "actions.npz")
    # One row per frame the camera took, also the ones the recorder dropped (`observed` False, `frame_index` -1).
    track = np.load(folder / "trajectory_smoothed.npz")
    rows = range(*np.searchsorted(track["time_s"], seconds or (0, np.inf)))
    measured = measure(recording, canvas, track, actions)
    plate, cut_depth_m, length_m = measured["plate"], measured["cut_depth_m"], float(np.linalg.norm(track["tip_in_tool_m"]))
    path = carving_path(track, cut_depth_m)[rows.start:rows.stop]
    dropped = ~track["observed"][rows.start:rows.stop]
    print(f"plate {plate.width_m * 1e3:.1f} mm wide, turned {np.degrees(plate.angle_rad):.0f} deg; cut {cut_depth_m * 1e3:.1f} mm deep; "
          f"carving in {np.isfinite(path[:, 0, 0]).sum()} of {len(path)} frames ({np.isfinite(path[dropped, 0, 0]).sum()} of them in frames the recorder dropped)")

    def simulate() -> dict:
        """Run the clay model along the path."""
        return carve(new_clay(clay, canvas, BOARD_MARGIN_M, plate), path, track["time_s"][rows.start:rows.stop])

    # The physics result is kept under a name made from its inputs, so a new trajectory or tip is simulated afresh.
    began = time.time()
    inputs = hashlib.sha1(path.tobytes() + repr(plate).encode()).hexdigest()[:8]
    carved = cache.get(f"sim_physics_{inputs}", simulate) if clay == "physics" else simulate()
    print(f"{clay} clay ready after {time.time() - began:.1f} s")

    heights = heights_over_time(carved)
    untouched = (np.zeros(carved["shape"], np.float32), carved["cell_m"], carved["origin_m"])
    scene = Scene(recording.frame(0).rgb, recording.K, canvas, untouched, plate, length_m, measured["groove_tint"], cut_depth_m)
    T_cam_tip = canvas.T_cam_canvas @ track["T_canvas_tip"]
    position_cov = np.nan_to_num(track["tip_pose_cov"][:, 3:, 3:], nan=1.0)        # of the tip position, m^2
    sure = np.sqrt(np.linalg.eigvalsh(position_cov)[:, -1]) < SURE_M             # its largest axis, 1 sigma
    carving = carving_frames(track)
    shown = np.maximum.accumulate(track["frame_index"])      # the last frame recorded up to each row

    def side_by_side():
        """For each row: the camera image with the estimated tool drawn on it (where the frame was dropped,
        the last recorded one again), next to the rendered scene of that moment."""
        real = None
        for i in rows:
            height, changed = next(heights)
            if len(changed):
                scene.show(height, changed)
            color = TOOL if sure[i] else UNSURE
            tip_color = CARVING if carving[i] else color
            if track["observed"][i]:
                real = recording.frame(shown[i]).rgb.copy()
                draw_tool(real, recording.K, T_cam_tip[i], length_m, color, tip_color)
            elif real is None:                 # the part asked for starts in a gap
                real = recording.frame(shown[i]).rgb
            yield np.hstack([real, scene.render(track["T_canvas_tip"][i], color, tip_color)])

    began = time.time()
    write_video(out, side_by_side(), track["time_s"][rows.start:rows.stop], 2 * WIDTH_PX)
    print(f"rendered in {time.time() - began:.1f} s")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("recording", help="path of the .db3 recording")
    parser.add_argument("--clay", choices=["physics", "heightfield"], default="physics", help="clay model (default: physics)")
    parser.add_argument("--out", help="video to write (default: <recording folder>/pose/replay_<clay>.mp4)")
    parser.add_argument("--seconds", nargs=2, type=float, metavar=("START", "END"), help="only this part of the recording")
    args = parser.parse_args()
    print(f"wrote {replay(args.recording, args.clay, args.out, args.seconds)}")
