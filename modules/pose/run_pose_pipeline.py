"""Tool-tip pose pipeline for one recording.

    source third_party/env.sh
    $FP_PYTHON modules/pose/run_pose_pipeline.py data/trial1/Recording_1.db3

Outputs, next to the recording:

    <recording>.html                  the one page: recording overview + pose results
    pose/trajectory_<estimator>.npz   tip position and orientation (`T_canvas_tip`, `tip_quat_xyzw`) and
                                      tool pose in the canvas frame, per frame,
                                      with `stroke` = which stroke is being drawn (0 = none) and
                                      `mark_distance_mm` = how far the tip is from that stroke's marks
    pose/trajectory_smoothed.npz      the one to use: every estimator, smooth motion and the canvas combined
                                      (pose/smoother.py). Per frame: `T_canvas_tip`, `tip_m`, `tip_quat_xyzw`,
                                      `contact_probability`, `tip_sigma_m` and `tip_cov` (uncertainty),
                                      `T_canvas_tool`; NaN before the first and after the last pose measurement.
                                      Once: `tip_in_tool_m`, `surface_tilt` (the clay is not exactly z = 0)
    pose/strokes.npz                  per stroke: time span, position, cut depth, estimator agreement;
                                      plus front-view maps of the canvas: image before and after,
                                      which stroke each mark belongs to, height above the marker plane

strokes/dataset.py reads these back as one learning sample per stroke.
    pose/cache/                       per-stage results; delete a file to redo that stage

Everything saved is in the canvas frame, in the units the field name says:

    origin   the bottom-left board marker, dropped onto the clay surface
    x, y     to the right and up the canvas;  z  out of the clay (z < 0 is cut in)
    maps     (canvas_*_rgb, height_*_mm, stroke_map) are indexed [y, x] from that origin, so
             row 0 is the bottom edge; one cell is `map_mm_per_px` (about 1 mm).
             Their values are heights above the marker plane, which lies
             `base_below_surface_mm` under the origin.

Stages:

    1 markers          fiducials in every frame, measured in 3D with depth
    2 canvas           the clay surface and its coordinate frame
    3 marker_cube      cube calibration and a marker-based tool pose per frame
    4 tool_model       tip + handle calibration, mesh for FoundationPose
    5 foundation_pose  FoundationPose register + track
    6 strokes          strokes, from the marks appearing on the canvas, and their depth
    7 trajectory       tip in the canvas frame, for both estimators, with the tip refitted to the marks
    8 page             the HTML page

Use --skip-foundation-pose to run the marker-only path (no GPU needed).
Use --calibration-from <other recording>.db3 to reuse that recording's marker-cube and tip
calibration (same physical tool) instead of calibrating again from this recording.
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

# Import from modules/ (not from this folder, whose file names could shadow other packages).
sys.path[0] = str(Path(__file__).resolve().parents[1])
from data_parser import visualize  # noqa: E402
from pose import geometry as geo  # noqa: E402
from pose.canvas import estimate_canvas  # noqa: E402
from pose.config import PipelineConfig  # noqa: E402
from pose.marker_cube import calibrate_cube  # noqa: E402
from pose.markers import MarkerDetector  # noqa: E402
from pose.rgbd import RgbdRecording  # noqa: E402
from pose.smoother import SmootherConfig, smooth  # noqa: E402
from pose.tool_model import ToolModel, build_mesh, calibrate_tip, measure_handle, silhouette  # noqa: E402
from pose.trajectory import _continuous, build_trajectory, tip_frame  # noqa: E402
from strokes import detect_strokes, estimator_agreement, measure_depth  # noqa: E402
from strokes.alignment import align_tip, mark_distance, mark_points  # noqa: E402


def cached(path: Path, compute, force: bool = False):
    """Load a stage result from `path`, or compute and save it."""
    if path.exists() and not force:
        print(f"  cached   {path.name}")
        return pickle.loads(path.read_bytes())
    start = time.time()
    result = compute()
    path.write_bytes(pickle.dumps(result))
    print(f"  computed {path.name} in {time.time() - start:.1f} s")
    return result


def run(recording_path: str, config: PipelineConfig, use_foundation_pose: bool = True,
        mesh_parts: str = "cube", force: bool = False, calibration_from: str | None = None) -> Path:
    out = Path(recording_path).parent / "pose"
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    # A tool calibrated on another recording: its cube (faces, sizes) and its tip.
    borrowed = Path(calibration_from).parent / "pose" / "cache" if calibration_from else None
    recording = RgbdRecording(recording_path)
    detector = MarkerDetector(config.marker_dictionary)
    K, n = recording.K, len(recording)
    print(f"{recording_path}: {n} paired frames")

    print("1 markers")
    observations = cached(cache / "1_markers.pkl", lambda: [
        detector.detect(f.rgb, f.depth_m, f.K) for f in recording.frames()], force)

    print("2 canvas")
    canvas = cached(cache / "2_canvas.pkl", lambda: estimate_canvas(recording, detector, config.canvas), force)
    print(f"  {canvas.width_m * 1e3:.1f} x {canvas.height_m * 1e3:.1f} mm between markers, "
          f"surface rms {canvas.surface_rms_m * 1e3:.2f} mm")

    print("3 marker cube" + (f" (calibration from {calibration_from})" if borrowed else ""))

    def marker_stage():
        if borrowed:
            cube = pickle.loads((borrowed / "3_marker_cube.pkl").read_bytes())[0]
        else:
            cube = calibrate_cube(observations, K, config.tool.marker_ids)
        poses, faces, previous = np.full((n, 4, 4), np.nan), np.zeros(n, int), None
        for i, frame_observations in enumerate(observations):
            result = cube.pose(frame_observations, K, previous)
            if result is not None:
                poses[i], faces[i] = result
                previous = poses[i]
        return cube, poses, faces

    cube, marker_poses, faces = cached(cache / "3_marker_cube.pkl", marker_stage, force)
    print(f"  marker {cube.marker_side_m * 1e3:.2f} mm, cube {cube.cube_side_m * 1e3:.2f} mm, "
          f"pose in {int((faces > 0).sum())}/{n} frames ({int((faces >= 2).sum())} with 2+ faces)")

    print("4 tool model")

    def tool_stage():
        if borrowed:
            return pickle.loads((borrowed / "4_tool_model.pkl").read_bytes())
        seen = faces > 0
        tip = calibrate_tip(canvas.T_canvas_cam @ marker_poses[seen], band_m=config.tool.contact_band_m)
        trusted = {int(i): marker_poses[i] for i in np.nonzero(faces >= 2)[0]}
        return ToolModel(cube, tip, measure_handle(recording, trusted))

    tool = cached(cache / "4_tool_model.pkl", tool_stage, force)
    mesh = build_mesh(tool, config.marker_dictionary, mesh_parts)
    mesh_path = cache / f"tool_{mesh_parts}.ply"
    mesh.write_ply(mesh_path)
    calibration = tool.tip_calibration
    print(f"  tip at {np.round(tool.tip * 1e3, 1)} mm in the tool frame "
          f"({calibration.contact_frames}/{calibration.frames} contact frames, "
          f"height rms {calibration.residual_rms_m * 1e3:.2f} mm); mesh -> {mesh_path.name}")

    estimates = {"markers": marker_poses}
    fp_result = None
    if use_foundation_pose:
        print("5 foundation pose")

        def fp_stage():
            from pose.foundation_pose import FoundationPoseConfig, FoundationPoseTracker
            shape = recording.frame(0).depth_m.shape
            # Masks (needed to register) come from frames where 2+ cube faces agree; every
            # marker pose is offered to the tracker as one of its starting poses.
            masks = {int(i): silhouette(mesh, marker_poses[i], K, shape) for i in np.nonzero(faces >= 2)[0]}
            starts = {int(i): marker_poses[i] for i in np.nonzero(faces >= 1)[0]}
            tracker = FoundationPoseTracker(mesh_path, (shape[1], shape[0]), FoundationPoseConfig())
            try:
                return tracker.run(recording.frames(), masks, n, starts,
                                   progress=lambda i: print(f"  frame {i}/{n}", end="\r") if i % 100 == 0 else None)
            finally:
                tracker.close()

        fp_result = cached(cache / f"5_foundation_pose_{mesh_parts}.pkl", fp_stage, force)
        estimates["foundation_pose"] = fp_result.T_cam_tool
        print(f"  {int((~np.isnan(fp_result.T_cam_tool[:, 0, 0])).sum())}/{n} frames, "
              f"{int(fp_result.registered.sum())} registrations at "
              f"{fp_result.seconds_per_registration:.1f} s each, "
              f"{fp_result.seconds_per_frame * 1e3:.1f} ms per tracked frame")
        from pose.foundation_pose import STARTS
        print("  pose kept from: " + ", ".join(f"{name} {int((fp_result.start == k).sum())}"
                                               for k, name in enumerate(STARTS)))

    print("6 strokes")

    def stroke_stage():
        found = detect_strokes(recording, canvas)
        return found, measure_depth(recording, canvas, found)

    strokes, depth = cached(cache / "6_strokes.pkl", stroke_stage, force)
    print(f"  {len(strokes.strokes)} strokes from {strokes.mark_pixels} mark pixels, "
          f"drawing in {int((strokes.stroke_id > 0).sum())}/{n} frames")
    print(f"  clay {depth.clay_thickness_mm:.1f} mm above the marker plane, cut depth "
          f"{np.nanmedian(depth.cut_mm):.1f} mm median (sensor noise {depth.cut_noise_mm:.1f} mm)")

    print("7 trajectory")
    trajectories, marks = {}, mark_points(strokes, canvas)
    for name, poses in estimates.items():
        # The tip of stage 4 only knows that the tip touches the surface. The marks say
        # where along the surface it was, so the tip is refitted to them, per estimator.
        rough = build_trajectory(name, poses, canvas.T_canvas_cam, tool.tip, recording.times_s,
                                 recording.frame_numbers, config.tool.contact_band_m)
        alignment = align_tip(rough.T_canvas_tool, strokes.stroke_id, strokes, canvas, tool.tip)
        trajectory = trajectories[name] = build_trajectory(
            name, poses, canvas.T_canvas_cam, alignment.tip, recording.times_s, recording.frame_numbers,
            config.tool.contact_band_m)
        np.savez(out / f"trajectory_{name}.npz", **trajectory.as_arrays(), stroke=strokes.stroke_id,
                 mark_distance_mm=mark_distance(trajectory.tip, strokes.stroke_id, marks),
                 tip_in_tool_m=alignment.tip, tip_shift_mm=alignment.shift_mm)
        print(f"  {name}: tip in {int(trajectory.valid.sum())}/{n} frames, "
              f"{int(trajectory.contact.sum())} in contact -> trajectory_{name}.npz")
        print(f"    tip refitted to the marks: moved {np.round(alignment.shift_mm, 1)} mm in the tool frame, "
              f"path to marks {alignment.before_mm:.1f} -> {alignment.after_mm:.1f} mm (median, "
              f"{alignment.frames} stroke frames)")

    # One estimate from all of it: every estimator's tool pose, smooth motion, and the canvas (pose/smoother.py).
    smoothed = smooth(recording.times_s, {name: t.T_canvas_tool for name, t in trajectories.items()},
                      strokes.stroke_id, marks, SmootherConfig(tip_in_tool_m=tool.tip))
    T_canvas_tip = smoothed.T_canvas_tool @ tip_frame(smoothed.tip_in_tool_m)
    known = np.isfinite(smoothed.tip_m[:, 0])            # frames between the first and last pose measurement
    quaternion, tip_sigma = np.full((n, 4), np.nan), np.full(n, np.nan)
    quaternion[known] = _continuous(Rotation.from_matrix(T_canvas_tip[known, :3, :3]).as_quat())
    tip_sigma[known] = np.sqrt(np.linalg.eigvalsh(smoothed.tip_cov[known])[:, -1])      # largest axis, 1 sigma
    np.savez(out / "trajectory_smoothed.npz", time_s=recording.times_s, frame_number=recording.frame_numbers,
             T_canvas_tip=T_canvas_tip, tip_m=smoothed.tip_m, tip_quat_xyzw=quaternion, tip_sigma_m=tip_sigma,
             tip_cov=smoothed.tip_cov, contact_probability=smoothed.contact, stroke=strokes.stroke_id,
             mark_distance_mm=mark_distance(smoothed.tip_m, strokes.stroke_id, marks),
             T_canvas_tool=smoothed.T_canvas_tool, tip_in_tool_m=smoothed.tip_in_tool_m,
             tool_length_m=np.linalg.norm(smoothed.tip_in_tool_m),
             surface_tilt=smoothed.params["surface_tilt"], surface_centre_m=smoothed.params["surface_centre_m"],
             **{f"weight_{name}": weight for name, weight in smoothed.weights.items()})
    print("  smoothed: " + ", ".join(f"{name} noise {sigma[1] * 1e3:.1f} mm / {np.degrees(sigma[0]):.1f} deg"
                                     for name, sigma in smoothed.params["sigma"].items())
          + f"; tip {np.round(smoothed.tip_in_tool_m * 1e3, 1)} mm; carving in "
          + f"{int((smoothed.contact > 0.5).sum())}/{n} frames -> trajectory_smoothed.npz")

    # Per stroke: do the estimators agree? (With one estimator there is nothing to compare.)
    tips = [trajectory.tip for trajectory in trajectories.values()]
    agreement = estimator_agreement(strokes, tips[0], tips[-1]) if len(tips) == 2 else None
    found = strokes.strokes
    np.savez_compressed(out / "strokes.npz",
             index=[s.index for s in found], start_frame=[s.start_frame for s in found],
             end_frame=[s.end_frame for s in found], start_s=[s.start_s for s in found], end_s=[s.end_s for s in found],
             centre_mm=[s.centre_mm for s in found], extent_mm=[s.extent_mm for s in found],
             cut_depth_mm=depth.cut_mm, cut_depth_noise_mm=depth.cut_noise_mm,
             groove_height_mm=depth.floor_mm, surface_height_mm=depth.surface_mm,
             tip_distance_mm=agreement.distance_mm if agreement else np.full(len(found), np.nan),
             tip_distance_max_mm=agreement.peak_mm if agreement else np.full(len(found), np.nan),
             estimators_disagree=agreement.flagged if agreement else np.zeros(len(found), bool),
             # Maps are stored bottom row first, so index [y, x] counts from the canvas origin.
             height_clean_mm=np.flipud(depth.height_clean_mm), height_finished_mm=np.flipud(depth.height_finished_mm),
             stroke_map=np.flipud(strokes.stroke_map),
             canvas_clean_rgb=np.flipud(strokes.clean_rgb), canvas_finished_rgb=np.flipud(strokes.finished_rgb),
             map_mm_per_px=[canvas.width_m * 1e3 / (strokes.stroke_map.shape[1] - 1),
                            canvas.height_m * 1e3 / (strokes.stroke_map.shape[0] - 1)],
             canvas_size_mm=[canvas.width_m * 1e3, canvas.height_m * 1e3],
             base_below_surface_mm=canvas.marker_step_m * 1e3,
             T_cam_canvas=canvas.T_cam_canvas, camera_matrix=K)
    if agreement:
        print(f"  strokes.npz: estimators disagree on {int(agreement.flagged.sum())}/{len(found)} strokes")

    print("8 page")
    from pose.report import pose_section
    page = cached(cache / "0_overview.pkl", lambda: visualize.overview(recording_path), force)
    page["pose"], images = pose_section(recording, canvas, tool, faces, trajectories, fp_result, mesh,
                                        strokes, depth, agreement,
                                        picks=[frame["i"] for frame in page["viewer"]])
    for frame, image in zip(page["viewer"], images):
        frame["image"] = image  # the same frame, with the pipeline's overlays drawn on it
    path = visualize.write_page(page, Path(recording_path).with_suffix(".html"))
    print(f"  wrote {path}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording")
    parser.add_argument("--skip-foundation-pose", action="store_true")
    parser.add_argument("--mesh", choices=("cube", "tool"), default="cube",
                        help="what FoundationPose tracks: the marker cube alone, or the whole tool")
    parser.add_argument("--force", action="store_true", help="recompute every stage")
    parser.add_argument("--calibration-from", metavar="RECORDING",
                        help="reuse the marker-cube and tip calibration of another recording of the same tool")
    args = parser.parse_args()
    run(args.recording, PipelineConfig(), not args.skip_foundation_pose, args.mesh, args.force,
        args.calibration_from)
