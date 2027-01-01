"""Tool-tip pose pipeline for one recording.

    source third_party/env.sh
    $FP_PYTHON modules/pose/run_pose_pipeline.py data/trial1/Recording_1.db3

Outputs, next to the recording (every field, the canvas frame and the units: README.md, "Outputs"):

    <recording>.html                  the one page: recording overview + pose results
    pose/trajectory_smoothed.npz      the trajectory to use: one estimator, smooth motion and the canvas combined;
                                      one row per frame the camera took, also the ones the recorder dropped
    pose/trajectory_<estimator>.npz   the tip per frame from one estimator alone
    pose/actions.npz                  per action: time span, position, cut depth; front-view maps of the canvas
    pose/cache/                       per-stage results (pose/cache.py); delete a file to redo that stage,
                                      or use --force to redo all of them

Stages:

    1 markers          fiducial markers (printed ArUco squares) in every frame, measured in 3D with depth
    2 canvas           the clay surface and its coordinate frame
    3 marker_cube      cube calibration and a marker-based tool pose per frame
    4 tool_model       tip + handle calibration, mesh for FoundationPose
    5 foundation_pose  a second tool pose per frame, from the FoundationPose network (needs the GPU)
    6 actions          actions, from the marks appearing on the canvas, their depth, and when each mark
                       pixel was carved (seen frame by frame, hand and tool masked by depth)
    7 trajectory       per estimator: tip refitted to the marks, tip in the canvas frame;
                       then the smoothed trajectory from the last estimator (pose/smoother.py);
                       then actions.npz
    8 page             the HTML page

FoundationPose always runs: the smoothed trajectory is built from its pose (needs the GPU).
Use --calibration-from <other recording>.db3 to reuse that recording's marker-cube and tip
calibration (same physical tool) instead of calibrating again from this recording.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Import from modules/ (not from this folder, whose file names could shadow other packages).
sys.path[0] = str(Path(__file__).resolve().parents[1])
from data_parser import visualize  # noqa: E402
from pose import geometry as geo  # noqa: E402
from pose.cache import StageCache  # noqa: E402
from pose.canvas import estimate_canvas  # noqa: E402
from pose.config import PipelineConfig  # noqa: E402
from pose.foundation_pose import STARTS, FoundationPoseConfig, FoundationPoseTracker  # noqa: E402
from pose.marker_cube import calibrate_cube  # noqa: E402
from pose.markers import MarkerDetector  # noqa: E402
from pose.report import pose_section  # noqa: E402
from pose.rgbd import RgbdRecording  # noqa: E402
from pose.smoother import smooth  # noqa: E402
from pose.tool_model import ToolModel, build_mesh, calibrate_tip, measure_handle, silhouette  # noqa: E402
from pose.trajectory import build_trajectory, camera_timeline, on_timeline, smoothed_arrays  # noqa: E402
from actions import (align_tip, carving_times, detect_actions, estimator_agreement, map_mm_per_px,  # noqa: E402
                     mark_distance, mark_points, measure_depth)
from actions.dataset import PER_FRAME  # noqa: E402


def run(recording_path: str, config: PipelineConfig, mesh_parts: str = "cube", force: bool = False,
        calibration_from: str | None = None) -> Path:
    """Run every stage on one recording (see the module docstring) and return the path of its HTML page.
    `mesh_parts`: what FoundationPose tracks, "cube" or "tool". `force`: recompute cached stages.
    `calibration_from`: another recording of the same tool, whose cube and tip calibration is reused."""
    out = Path(recording_path).parent / "pose"                   # the stage caches are in out / "cache"
    cache = StageCache(recording_path, force)
    recording = RgbdRecording(recording_path)
    detector = MarkerDetector(config.marker_dictionary)
    print(f"{recording_path}: {len(recording)} paired frames")

    observations = stage_markers(recording, detector, cache)
    canvas = stage_canvas(recording, detector, config, cache)
    cube, marker_poses, faces = stage_marker_cube(observations, recording.K, config, cache, calibration_from)
    tool, mesh, mesh_path = stage_tool_model(recording, canvas, cube, marker_poses, faces, config, cache,
                                             calibration_from, mesh_parts)
    fp_result = stage_foundation_pose(recording, mesh, mesh_path, marker_poses, faces, cache, mesh_parts)
    estimates = {"markers": marker_poses, "foundation_pose": fp_result.T_cam_tool}  # each (N, 4, 4) T_cam_tool
    actions, depth, carved = stage_actions(recording, canvas, cache)
    trajectories = stage_trajectory(recording, canvas, tool, estimates, actions, config, out)
    smoothed = stage_smoothed(recording, canvas, tool, trajectories, actions, carved, out)
    agreement = stage_actions_file(recording, canvas, trajectories, smoothed, actions, depth, out)
    return stage_page(recording_path, recording, canvas, tool, faces, estimates, trajectories, fp_result, mesh,
                      actions, depth, agreement, cache)


def stage_markers(recording, detector, cache) -> list:
    """Stage 1: per frame, the list of markers found in it (`markers.MarkerObservation`)."""
    print("1 markers")
    return cache.get("1_markers", lambda: [detector.detect(f.rgb, f.depth_m, f.K) for f in recording.frames()])


def stage_canvas(recording, detector, config, cache):
    """Stage 2: the clay surface and the canvas frame (`canvas.Canvas`)."""
    print("2 canvas")
    canvas = cache.get("2_canvas", lambda: estimate_canvas(recording, detector, config.canvas))
    print(f"  {canvas.width_m * 1e3:.1f} x {canvas.height_m * 1e3:.1f} mm between markers, "
          f"surface rms {canvas.surface_rms_m * 1e3:.2f} mm")
    return canvas


def stage_marker_cube(observations, K, config, cache, calibration_from):
    """Stage 3: the calibrated cube, the tool pose it gives in every frame, (N, 4, 4) `T_cam_tool`
    (NaN where no face is seen), and (N,) how many cube faces each pose used."""
    print("3 marker cube" + (f" (calibration from {calibration_from})" if calibration_from else ""))

    def compute():
        """Calibrate the cube (or take the other recording's), then find its pose in every frame."""
        if calibration_from:
            cube = StageCache(calibration_from).load("3_marker_cube")[0]
        else:
            cube = calibrate_cube(observations, K, config.tool.marker_ids)
        return (cube, *cube.poses(observations, K))

    cube, marker_poses, faces = cache.get("3_marker_cube", compute)
    print(f"  marker {cube.marker_side_m * 1e3:.2f} mm, cube {cube.cube_side_m * 1e3:.2f} mm, pose in "
          f"{int((faces > 0).sum())}/{len(faces)} frames ({int((faces >= 2).sum())} with 2+ faces)")
    return cube, marker_poses, faces


def stage_tool_model(recording, canvas, cube, marker_poses, faces, config, cache, calibration_from, mesh_parts):
    """Stage 4: where the tip and the handle are in the tool frame (`tool_model.ToolModel`), and a
    mesh of the tool for FoundationPose. Returns (tool, mesh, path of the saved mesh)."""
    print("4 tool model")

    def compute():
        """Calibrate the tip and measure the handle (or take the other recording's tool)."""
        if calibration_from:
            return StageCache(calibration_from).load("4_tool_model")
        tip = calibrate_tip(canvas.T_canvas_cam @ marker_poses[faces > 0], band_m=config.tool.contact_band_m)
        trusted = {int(i): marker_poses[i] for i in np.nonzero(faces >= 2)[0]}
        return ToolModel(cube, tip, measure_handle(recording, trusted))

    tool = cache.get("4_tool_model", compute)
    mesh = build_mesh(tool, config.marker_dictionary, mesh_parts)
    mesh_path = cache.folder / f"tool_{mesh_parts}.ply"
    mesh.write_ply(mesh_path)
    calibration = tool.tip_calibration
    print(f"  tip at {np.round(tool.tip * 1e3, 1)} mm in the tool frame "
          f"({calibration.contact_frames}/{calibration.frames} contact frames, "
          f"height rms {calibration.residual_rms_m * 1e3:.2f} mm); mesh -> {mesh_path.name}")
    return tool, mesh, mesh_path


def stage_foundation_pose(recording, mesh, mesh_path, marker_poses, faces, cache, mesh_parts):
    """Stage 5: the tool tracked by FoundationPose (`foundation_pose.TrackResult`)."""
    print("5 foundation pose")
    n = len(recording)

    def compute():
        """Track the tool through the whole recording."""
        shape = recording.frame(0).depth_m.shape
        # Masks (needed to register) come from frames where 2+ cube faces agree; every
        # marker pose is offered to the tracker as one of its starting poses.
        masks = {int(i): silhouette(mesh, marker_poses[i], recording.K, shape) for i in np.nonzero(faces >= 2)[0]}
        starts = {int(i): marker_poses[i] for i in np.nonzero(faces >= 1)[0]}
        tracker = FoundationPoseTracker(mesh_path, (shape[1], shape[0]), FoundationPoseConfig())
        try:
            return tracker.run(recording.frames(), masks, n, starts,
                               progress=lambda i: print(f"  frame {i}/{n}", end="\r") if i % 100 == 0 else None)
        finally:
            tracker.close()

    result = cache.get(f"5_foundation_pose_{mesh_parts}", compute)
    print(f"  {int(geo.has_pose(result.T_cam_tool).sum())}/{n} frames, "
          f"{int(result.registered.sum())} registrations at {result.seconds_per_registration:.1f} s each, "
          f"{result.seconds_per_frame * 1e3:.1f} ms per tracked frame")
    print("  pose kept from: " + ", ".join(f"{name} {int((result.start == k).sum())}" for k, name in enumerate(STARTS)))
    return result


def stage_actions(recording, canvas, cache):
    """Stage 6: the actions (`actions.ActionResult`), their depth (`actions.ActionDepth`), and when each
    mark pixel was carved (`actions.CarvingTimes`)."""
    print("6 actions")

    def compute():
        """Find the actions, then measure how deep each was cut."""
        found = detect_actions(recording, canvas)
        return found, measure_depth(recording, canvas, found)

    actions, depth = cache.get("6_actions", compute)
    print(f"  {len(actions.actions)} actions from {actions.mark_pixels} mark pixels, "
          f"drawing in {int((actions.action_id > 0).sum())}/{len(recording)} frames")
    print(f"  clay {depth.clay_thickness_mm:.1f} mm above the marker plane, cut depth "
          f"{np.nanmedian(depth.cut_mm):.1f} mm median (sensor noise {depth.cut_noise_mm:.1f} mm)")
    carved = cache.get("6_carving_times", lambda: carving_times(recording, canvas, actions))
    width = np.concatenate([np.diff(interval, axis=1)[:, 0] for interval in carved.interval_s.values()])
    print(f"  carving times: hand and tool are above {carved.height_mm[0]:.0f} mm, pixels within "
          f"{carved.margin_mm:.0f} mm of them are hidden; a mark pixel goes from seen clean to seen marked in "
          f"{np.median(width):.2f} s (median), {np.percentile(width, 90):.2f} s (90th percentile)")
    return actions, depth, carved


def stage_trajectory(recording, canvas, tool, estimates, actions, config, out: Path) -> dict:
    """Stage 7, per estimator: writes trajectory_<estimator>.npz into `out` and returns the trajectories
    (`trajectory.Trajectory`). `estimates`: per estimator, (N, 4, 4) tool poses in the camera frame."""
    print("7 trajectory")
    action_id, marks = actions.action_id, mark_points(actions, canvas)
    trajectories = {}
    for name, T_cam_tool in estimates.items():
        # The tip of stage 4 only knows that the tip touches the surface. The marks say
        # where along the surface it was, so the tip is refitted to them, per estimator.
        T_canvas_tool = canvas.T_canvas_cam @ T_cam_tool
        alignment = align_tip(T_canvas_tool, action_id, marks, tool.tip)
        trajectory = trajectories[name] = build_trajectory(T_canvas_tool, alignment.tip, recording.times_s,
                                                           recording.frame_numbers, config.tool.contact_band_m)
        np.savez(out / f"trajectory_{name}.npz", **trajectory.as_arrays(), action=action_id,
                 mark_distance_mm=mark_distance(trajectory.tip, action_id, marks),
                 tip_in_tool_m=alignment.tip, tip_shift_mm=alignment.shift_mm)
        print(f"  {name}: tip in {int(trajectory.valid.sum())}/{len(recording)} frames, "
              f"{int(trajectory.contact.sum())} in contact -> trajectory_{name}.npz")
        print(f"    tip refitted to the marks: moved {np.round(alignment.shift_mm, 1)} mm in the tool frame, "
              f"path to marks {alignment.before_mm:.1f} -> {alignment.after_mm:.1f} mm (median, "
              f"{alignment.frames} action frames)")
    return trajectories


def stage_smoothed(recording, canvas, tool, trajectories, actions, carved, out: Path) -> dict:
    """Stage 7, the trajectory to use: one estimate from FoundationPose's tool pose, smooth motion, and the
    canvas as it was seen frame by frame (pose/smoother.py).
    The estimators are not combined: they look at the same images, so their errors are not independent, and
    a tool without markers has the tracker alone. It is made for every frame the camera took:
    the ones the recorder dropped have no pose measurement, but the tool moved and carved in them all the
    same. Writes trajectory_smoothed.npz into `out` and returns its fields."""
    n, marks = len(recording), mark_points(actions, canvas)
    times, numbers, recorded = camera_timeline(recording.times_s, recording.frame_numbers)
    action_id = on_timeline(actions.action_id, recorded, 0)
    name = "foundation_pose"
    smoothed = smooth(times, {name: on_timeline(trajectories[name].T_canvas_tool, recorded)},
                      action_id, marks, carved.interval_s, tool.tip)
    per_frame, once = smoothed_arrays(smoothed, times, numbers, recorded, action_id,
                                      mark_distance(smoothed.tip_m, action_id, marks))
    # One row per camera frame, dropped ones included (`observed` False). Every other file of the pipeline has
    # one row per recorded frame: `frame_index` is that row, and actions.npz has each action's rows in this file.
    np.savez(out / "trajectory_smoothed.npz", **per_frame, **once,
             frame_index=on_timeline(np.arange(n, dtype=float), recorded, -1).astype(int))
    carving = smoothed.contact > 0.5
    print("  smoothed: " + ", ".join(f"{name} noise {sigma[1] * 1e3:.1f} mm / {np.degrees(sigma[0]):.1f} deg"
                                     for name, sigma in smoothed.noise.items())
          + f"; tip {np.round(smoothed.tip_in_tool_m * 1e3, 1)} mm; carving in "
          + f"{int(carving[recorded].sum())}/{n} recorded frames and "
          + f"{int(carving[~recorded].sum())}/{int((~recorded).sum())} dropped ones "
          + "-> trajectory_smoothed.npz")
    return {**per_frame, **once}


def stage_actions_file(recording, canvas, trajectories, smoothed, actions, depth, out: Path):
    """Stage 7, per action: writes actions.npz into `out`, everything needed to learn from: one entry per action,
    each action's part of the smoothed trajectory (`smoothed`: the fields of trajectory_smoothed.npz) under the
    keys "action_<index>/<field>" (actions differ in length, so each has its own arrays), and the front-view
    maps of the canvas. Returns how well the estimators agree per action (`actions.ActionAgreement`), or None when
    there is only one estimator and so nothing to compare."""
    found = actions.actions
    tips = [trajectory.tip for trajectory in trajectories.values()]
    agreement = estimator_agreement(actions, tips[0], tips[-1]) if len(tips) == 2 else None
    unknown = np.full(len(found), np.nan)
    row = np.flatnonzero(camera_timeline(recording.times_s, recording.frame_numbers)[2])  # of a recorded frame
    rows = {s.index: slice(row[s.start_frame], row[s.end_frame] + 1) for s in found}
    np.savez_compressed(
        out / "actions.npz",
        **{f"action_{index:02d}/{field}": smoothed[field][part]
           for index, part in rows.items() for field in PER_FRAME},
        tip_in_tool_m=smoothed["tip_in_tool_m"],
        index=[s.index for s in found], start_frame=[s.start_frame for s in found],
        end_frame=[s.end_frame for s in found],
        start_row=[row[s.start_frame] for s in found], end_row=[row[s.end_frame] for s in found], start_s=[s.start_s for s in found], end_s=[s.end_s for s in found],
        centre_mm=[s.centre_mm for s in found], extent_mm=[s.extent_mm for s in found],
        cut_depth_mm=depth.cut_mm, cut_depth_noise_mm=depth.cut_noise_mm,
        groove_height_mm=depth.floor_mm, surface_height_mm=depth.surface_mm,
        tip_distance_mm=agreement.distance_mm if agreement else unknown,
        tip_distance_max_mm=agreement.peak_mm if agreement else unknown,
        estimators_disagree=agreement.flagged if agreement else np.zeros(len(found), bool),
        # Maps are stored bottom row first, so index [y, x] counts from the canvas origin.
        height_clean_mm=np.flipud(depth.height_clean_mm), height_finished_mm=np.flipud(depth.height_finished_mm),
        action_map=np.flipud(actions.action_map),
        canvas_clean_rgb=np.flipud(actions.clean_rgb), canvas_finished_rgb=np.flipud(actions.finished_rgb),
        map_mm_per_px=map_mm_per_px(canvas, actions.action_map.shape),
        canvas_size_mm=[canvas.width_m * 1e3, canvas.height_m * 1e3],
        base_below_surface_mm=canvas.marker_step_m * 1e3,
        T_cam_canvas=canvas.T_cam_canvas, camera_matrix=recording.K)
    if agreement:
        print(f"  actions.npz: estimators disagree on {int(agreement.flagged.sum())}/{len(found)} actions")
    return agreement


def stage_page(recording_path, recording, canvas, tool, faces, estimates, trajectories, fp_result, mesh, actions,
               depth, agreement, cache) -> Path:
    """Stage 8: write the HTML page next to the recording and return its path."""
    print("8 page")
    page = cache.get("0_overview", lambda: visualize.overview(recording_path))
    page["pose"], images = pose_section(recording, canvas, tool, faces, estimates, trajectories, fp_result, mesh,
                                        actions, depth, agreement, picks=[frame["i"] for frame in page["viewer"]])
    for frame, image in zip(page["viewer"], images):
        frame["image"] = image  # the same frame, with the pipeline's overlays drawn on it
    path = visualize.write_page(page, Path(recording_path).with_suffix(".html"))
    print(f"  wrote {path}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording")
    parser.add_argument("--mesh", choices=("cube", "tool"), default="cube",
                        help="what FoundationPose tracks: the marker cube alone, or the whole tool")
    parser.add_argument("--force", action="store_true", help="recompute every stage")
    parser.add_argument("--calibration-from", metavar="RECORDING",
                        help="reuse the marker-cube and tip calibration of another recording of the same tool")
    args = parser.parse_args()
    run(args.recording, PipelineConfig(), args.mesh, args.force, args.calibration_from)
