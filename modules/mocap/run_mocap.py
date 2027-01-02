"""The tool trajectory of one recording from motion capture: the reference a camera-only estimate is scored against.

    source third_party/env.sh
    $FP_PYTHON modules/mocap/run_mocap.py data/trial3/recording2_realsense.db3 data/trial3/recording2_mc.c3d \
        --body Robotic_Sgrafitto_Prop --sphere-diameter-mm 9.5

Needs: the recording, the motion capture file of the same session, the name of the tool's rigid body in
it, and the diameter of its reflective spheres (nominal is enough, it is measured again). Nothing else: the
camera-from-mocap pose, the clock offset and the sphere colour are found from the recording. No GPU.

Output, next to the recording (every field: README.md):

    pose/trajectory_motion_capture.npz            tool and tip pose in the canvas frame, one row per camera frame
    pose/trajectory_motion_capture_overlay.jpg    the spheres predicted from it, drawn on camera images: look at it
    pose/cache/mocap_*.pkl                        per-step results; delete a file to redo that step, or use --force

Steps:

    canvas         the canvas frame: stage 2 of the pose pipeline, the same cache file (pose/cache/2_canvas.pkl)
    1 body         the tool's markers -> the pose of its rigid body per mocap sample        rigid_body.py
    2 scan         the camera's view of "something moves" and "something is in front"       camera_scan.py
    3 coarse       clock offset to a frame, camera-from-mocap pose to a sphere radius,
                   sphere colour                                                           coarse.py, sphere_colour.py
    4 calibration  both fitted to the spheres located in every image                       calibration.py,
                                                                                           sphere_detect.py
    5 tip          the tip on the body, fitted so its contact path lies on the carved marks  tip.py
    6 check        accuracy: fit on half the session, test on the other half; overlay      check.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# Import from modules/ (not from this folder, whose file names could shadow other packages).
sys.path[0] = str(Path(__file__).resolve().parents[1])
from pose.cache import StageCache  # noqa: E402
from pose.config import PipelineConfig  # noqa: E402
from pose.markers import MarkerDetector  # noqa: E402
from pose.rgbd import RgbdRecording  # noqa: E402
from pose.run_pose_pipeline import stage_canvas  # noqa: E402
from pose.trajectory import camera_timeline, on_timeline, tip_poses  # noqa: E402
from mocap.calibration import calibrate  # noqa: E402
from mocap.camera_scan import coarse_clock_offset, scan  # noqa: E402
from mocap.check import held_out, overlay  # noqa: E402
from mocap.coarse import coarse_pose  # noqa: E402
from mocap.rigid_body import MAX_GAP_S, MIN_MARKERS, load_body  # noqa: E402
from mocap.sphere_detect import MIN_RADIUS_PX  # noqa: E402
from mocap.tip import CONTACT_BAND_M, carved_marks, fit_tip  # noqa: E402


def run(recording_path: str, c3d_path: str, body_name: str, sphere_diameter_m: float, force: bool = False,
        processes: int = 8) -> Path:
    """Run every step (see the module docstring) and return the path of trajectory_motion_capture.npz.
    `force`: compute the mocap steps again. `processes`: processor cores used to search the images."""
    out = Path(recording_path).parent / "pose"
    cache = StageCache(recording_path, force)
    recording = RgbdRecording(recording_path)
    K, radius = recording.K, sphere_diameter_m / 2
    print(f"{recording_path}: {len(recording)} recorded frames")
    config = PipelineConfig()
    canvas = stage_canvas(recording, MarkerDetector(config.marker_dictionary), config, StageCache(recording_path))

    print("1 body")
    body = cache.get("mocap_1_body", lambda: load_body(c3d_path, body_name))
    print("2 scan")
    # Hand and tool are looked for only where a sphere would still be `MIN_RADIUS_PX` large in the image.
    seen = cache.get("mocap_2_scan", lambda: scan(recording, K[0, 0] * radius / MIN_RADIUS_PX))
    print("3 coarse")

    def coarse():
        """Clock offset to a frame, then the first camera-from-mocap pose and the sphere colour."""
        offset, correlation, elsewhere = coarse_clock_offset(recording.times_s, seen.motion, body)
        print(f"  clock offset {offset:.3f} s (correlation {correlation:.2f}, next best {elsewhere:.2f})")
        return (offset, *coarse_pose(recording, seen, body, recording.times_s + offset, radius, processes))

    offset, first_pose, colour = cache.get("mocap_3_coarse", coarse)
    print("4 calibration")
    calibration, found, use = cache.get("mocap_4_calibration", lambda: calibrate(
        recording_path, recording, seen, body, first_pose, colour, offset, radius, processes))
    print(f"  mocap time = camera time + {calibration.time_offset_s:.4f} s, drift {calibration.time_drift * 1e3:.4f} "
          f"ms/s; {int(use.sum())} spheres in {int(use.any(1).sum())} frames, residual {calibration.residual_px:.2f} px "
          f"(median)")

    # The body pose for every frame the camera took, also the ones the recorder dropped: mocap has those too.
    times, numbers, recorded = camera_timeline(recording.times_s, recording.frame_numbers)
    T_mocap_body, gap, used = body.pose_at(calibration.mocap_time(times))
    valid = (gap < MAX_GAP_S) & (used >= MIN_MARKERS)
    T_canvas_body = canvas.T_canvas_cam @ calibration.T_cam_mocap @ T_mocap_body
    T_canvas_body[~valid] = np.nan

    print("5 tip")
    tip, mark_distance, contact_frames = cache.get("mocap_5_tip", lambda: fit_tip(
        T_canvas_body[recorded & valid], carved_marks(recording, canvas, seen.foreground_px)))
    print(f"  tip at {np.round(tip * 1e3, 1)} mm in the body frame; its contact path lies {mark_distance * 1e3:.2f} mm "
          f"(median) from the marks over {contact_frames} frames")
    print("6 check")
    accuracy = cache.get("mocap_6_check", lambda: held_out(body, calibration, recording.times_s, found.centre_px,
                                                           use, K))
    sheet = out / "trajectory_motion_capture_overlay.jpg"
    cv2.imwrite(str(sheet), overlay(recording, body, calibration, tip)[..., ::-1])

    T_canvas_tip = tip_poses(T_canvas_body, tip)[0]
    path = out / "trajectory_motion_capture.npz"
    np.savez(
        path,
        # One row per camera frame, as in trajectory_smoothed.npz ("tool" = the mocap body frame here).
        time_s=times, frame_number=numbers, observed=recorded,
        frame_index=on_timeline(np.arange(len(recording), dtype=float), recorded, -1).astype(int),
        T_canvas_tool=T_canvas_body, T_canvas_tip=T_canvas_tip, valid=valid, markers_used=used,
        # Once for the recording. Nothing is saved twice: the tip position is T_canvas_tip[:, :3, 3].
        tip_in_tool_m=tip, T_cam_mocap=calibration.T_cam_mocap,
        time_offset_s=calibration.time_offset_s, time_drift=calibration.time_drift,
        time_reference_s=calibration.time_reference_s,
        accuracy_lateral_m=accuracy.lateral_m, accuracy_depth_m=accuracy.depth_m,
        accuracy_depth_p95_m=accuracy.depth_p95_m, accuracy_rotation_deg=accuracy.rotation_deg,
        tip_mark_distance_m=mark_distance)
    contact = np.abs(T_canvas_tip[:, 2, 3]) < CONTACT_BAND_M
    print(f"wrote {path}: {len(times)} camera frames ({int((~recorded).sum())} dropped by the recorder), pose in "
          f"{int(valid.sum())}, tip at the surface in {int(contact.sum())}; accuracy {accuracy.lateral_m * 1e3:.2f} mm "
          f"across the image, {accuracy.depth_m * 1e3:.2f} mm along the viewing direction, "
          f"{accuracy.rotation_deg:.2f} deg")
    print(f"wrote {sheet}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", help="the camera recording (.db3)")
    parser.add_argument("mocap", help="the motion capture file of the same session (.c3d)")
    parser.add_argument("--body", required=True, help="name of the tool's rigid body in the .c3d file")
    parser.add_argument("--sphere-diameter-mm", type=float, required=True, help="diameter of its marker spheres")
    parser.add_argument("--force", action="store_true", help="recompute every mocap step")
    parser.add_argument("--processes", type=int, default=8, help="processor cores for the image search")
    args = parser.parse_args()
    run(args.recording, args.mocap, args.body, args.sphere_diameter_mm / 1e3, args.force, args.processes)
