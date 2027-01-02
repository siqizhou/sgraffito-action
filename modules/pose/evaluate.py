"""The smoother's fixed check: does the smoothed tip land on the marks, also on marks it was not shown?

    $FP_PYTHON modules/pose/evaluate.py data/trial1/Recording_1.db3 [more recordings]

Run the pipeline on each recording first; this reads its results and runs the smoother (pose/smoother.py)
1 + FOLDS times per recording, in parallel: once as the pipeline does, and once per fold with the marks of
every FOLDS-th action hidden from it. Per recording it prints:

    held-out distance   tip to the marks of its action (mm), on actions whose marks the fit did not see:
                        number of frames, median, 90th percentile, frames over 10 mm
    mark coverage       share of the mark pixels the carving path passes within 2 mm of: all pixels, and
                        the first 20 % of each mark (action starts); then the same per action, averaged,
                        when the action's marks were hidden
    pieces carved       the groove centre lines cut into pieces (actions/grooves.py): share the carving path
                        passes within 2 mm of, at any time, and "on time" = inside the interval in which the
                        canvas shows the piece being carved (actions/timing.py); then the same held out
    render vs video     the canvas the trajectory carves against the canvas the camera saw, pixel by pixel
                        and at the time each pixel was seen (actions/carved.py). Missed contact: seen marked,
                        not carved by then. False contact: carved, and seen clean afterwards. Each as an area
                        (mm2) and as a share of the mark area there: everywhere, in the first 15 mm of each
                        action, and for the actions carved mostly in recorded ("clear") or mostly in
                        dropped ("burst") camera frames
    carving steps       from one carving frame to the next: how far the tip moves sideways (across the mark
                        under it, mm) and the tip acceleration that takes (m/s2; from three carving frames in
                        a row): 99th percentile and largest. A tip cannot jump sideways while it is in the clay
    off the marks       share of carving frames more than 3 mm from every mark
    within 2 sigma      share of held-out contact frames whose distance to the marks (beyond half a mark
                        width) is within twice the uncertainty the smoother reports
    tip speed           99th percentile and peak, m/s (a jump in the trajectory shows as a high peak)
    run time            of one smoother fit, seconds (measured while the other fits run beside it)

The smoother estimates every frame the camera took, also those the recorder dropped (no pose measurement
there). The carving path runs through all of them; frames are counted among the recorded ones only.
Distances are measured on two sets of action-window frames. "fixed": the first estimator's own tip is
within 3 mm of the surface, which does not depend on the smoother, so results of different smoother
versions can be compared. "own": the smoother itself says carving. Both are split into frames within
0.5 s of a dropped camera frame ("burst") and the rest ("clear").
"""

from __future__ import annotations

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path[0] = str(Path(__file__).resolve().parents[1])
from pose.cache import StageCache  # noqa: E402
from pose.smoother import Smoothed, smooth  # noqa: E402
from pose.trajectory import on_timeline  # noqa: E402
from actions import map_mm_per_px, mark_distance, mark_points  # noqa: E402
from actions.carved import pixel_mm, plate_directions, render, residual, seen  # noqa: E402
from actions.grooves import mark_lines, pieces  # noqa: E402

FOLDS = 3                   # action i is hidden in fold i % FOLDS
NEAR_SURFACE_M = 0.003      # "fixed" contact: the first estimator's tip is this close to the surface
GROOVE_HALF_MM = 2.25       # half the mark width: the tip may be anywhere across the groove
REACH_MM = 2.0              # a mark pixel is covered if the carving path passes this close
OFF_MM = 3.0                # a carving frame is off the marks if no mark pixel is this close
BURST_S = 0.5               # a frame is "burst" if it is within this long of a dropped camera frame
START_MM = 15.0             # "the start of an action": this much of its mark, from the end that was carved first


def load(recording_path: str) -> dict:
    """What the smoother is given in stage 7 of the pipeline, read back from the pipeline's files, on the
    camera's timeline (dropped frames included); and what the measures need."""
    pose, cache = Path(recording_path).parent / "pose", StageCache(recording_path)
    smoothed = np.load(pose / "trajectory_smoothed.npz")
    names = ["foundation_pose"]                       # the one estimator the smoothed trajectory is built from
    tracks = {name: np.load(pose / f"trajectory_{name}.npz") for name in names}
    times, recorded = smoothed["time_s"], smoothed["frame_index"] >= 0
    actions, canvas, carved = cache.load("6_actions")[0], cache.load("2_canvas"), cache.load("6_carving_times")
    action_id = on_timeline(actions.action_id, recorded, 0)      # the detector's windows, as the smoother is given
    marks = mark_points(actions, canvas)
    grooves, groove_sigma = mark_lines(marks)
    width_mm = np.sqrt(12) * groove_sigma * 1e3           # of the marks, so of the plate that carved them
    recorded_s = times[recorded]
    gaps = recorded_s[1:][np.diff(recorded_s) > 1.5 * np.median(np.diff(times))]      # times just after dropped frames
    near_surface = np.abs(tracks[names[0]]["tip_smooth_m"][:, 2]) < NEAR_SURFACE_M
    return dict(times=times, action_id=action_id, recorded=recorded, tip_in_tool=cache.load("4_tool_model").tip,
                measurements={name: on_timeline(track["T_canvas_tool"], recorded) for name, track in tracks.items()},
                marks=marks, carved_s=carved.interval_s, pieces=pieces(grooves, carved.interval_s, groove_sigma),
                centre_mm=np.concatenate([groove.centre for groove in grooves.values()]) * 1e3,
                across=np.concatenate([groove.across for groove in grooves.values()]),
                burst=np.array([np.any(np.abs(gaps - t) < BURST_S) for t in times]),
                fixed=on_timeline(near_surface, recorded, False) & (action_id > 0), width_mm=width_mm,
                seen=seen(actions, carved, canvas, width_mm), mm_per_px=map_mm_per_px(canvas, actions.action_map.shape),
                regions=regions(marks, carved.interval_s, action_id, recorded, pixel_mm(actions, canvas)))


def carving_frames(tip: np.ndarray, contact: np.ndarray) -> np.ndarray:
    """(n,) bool: the frames that count as carving, i.e. carving is more likely than not and the tip is
    estimated. `tip`: (n, 3) metres, NaN where not estimated; `contact`: (n,) probability."""
    return (contact > 0.5) & np.isfinite(tip[:, 0])


def along_mark(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where each mark pixel is along its mark: (n,) its position along the mark's long direction, measured
    from the middle of the mark (mm), and that direction, (2,). `points`: (n, 2) mark pixels, mm."""
    axis = np.linalg.svd(points - points.mean(0), full_matrices=False)[2][0]
    return (points - points.mean(0)) @ axis, axis


def regions(marks, carved_s, action_id, recorded, pixels_mm) -> dict[str, np.ndarray]:
    """The parts of the canvas the render is judged on, each a bool map of the front view. A pixel belongs
    to the action of the mark pixel nearest to it. "first 15 mm": that mark pixel is within START_MM of the
    end of its mark that was carved first, along the mark. "burst actions": more than half of the camera
    frames of the action's time window were dropped; "clear actions": the others."""
    points, first, burst = [], [], []
    for index, mark in marks.items():
        if len(mark) >= 3:
            along = along_mark(mark)[0]
            if np.polyfit(along, carved_s[index][:, 1], 1)[0] < 0:
                along = -along                             # the mark was carved from its other end
            points.append(mark)
            first.append(along - along.min() < START_MM)
            burst.append(np.full(len(mark), np.mean(~recorded[action_id == index]) > 0.5))
    nearest = cKDTree(np.concatenate(points)).query(pixels_mm)[1]
    first, burst = np.concatenate(first)[nearest], np.concatenate(burst)[nearest]
    return {"all": np.ones(first.shape, bool), "first 15 mm": first, "clear actions": ~burst, "burst actions": burst}


def render_residual(tip: np.ndarray, contact: np.ndarray, T_canvas_tool: np.ndarray, times: np.ndarray,
                    data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The render of a trajectory against the video (actions/carved.py), maps of the front view: when the
    render carves each pixel, and the two residuals, missed contact and false contact.
    `tip`: (n, 3) metres; `contact`: (n,) probability; `T_canvas_tool`: (n, 4, 4); `times`: (n,) seconds."""
    carving = carving_frames(tip, contact)
    carved_s = render(tip[:, :2] * 1e3, times, carving, plate_directions(T_canvas_tool, tip, carving),
                      data["width_mm"], data["seen"][0].shape, data["mm_per_px"])
    return (carved_s, *residual(carved_s, *data["seen"]))


def print_residual(missed: np.ndarray, false: np.ndarray, data: dict) -> None:
    """Print the two residual maps as areas and as shares of the mark area, per region (`regions`)."""
    area, marked = np.prod(data["mm_per_px"]), np.isfinite(data["seen"][1])
    for name, wrong in (("missed", missed), ("false", false)):
        print(f"  render vs video    {name:6s} " + "  ".join(
            f"{region} {(wrong & part).sum() * area:.0f} mm2 {(wrong & part).sum() / (marked & part).sum():.3f}"
            for region, part in data["regions"].items()) + f"  (plate {data['width_mm']:.2f} mm)")


def carving_steps(tip: np.ndarray, contact: np.ndarray, times: np.ndarray, burst: np.ndarray, data: dict) -> dict:
    """Per split ("clear", "burst"; by the frame the step ends in), for every pair of carving frames in a
    row: the sideways part of the tip's step, mm (across the mark nearest to where the step starts), and,
    where the frame before is carving too, the tip acceleration over the three frames, m/s2.
    `tip`: (n, 3) metres; `contact`: (n,) probability; `times`: (n,) seconds; `burst`: (n,) bool."""
    on = carving_frames(tip, contact)
    pair, velocity = on[:-1] & on[1:], np.diff(tip, axis=0) / np.diff(times)[:, None]
    across = data["across"][cKDTree(data["centre_mm"]).query(np.nan_to_num(tip[:-1, :2]) * 1e3)[1]]
    sideways = np.abs((np.diff(tip[:, :2], axis=0) * across).sum(1)) * 1e3
    acceleration = np.linalg.norm(np.diff(velocity, axis=0), axis=1) / ((times[2:] - times[:-2]) / 2)
    return {name: (sideways[pair & split[1:]], acceleration[pair[:-1] & pair[1:] & split[2:]])
            for name, split in (("clear", ~burst), ("burst", burst))}


def print_steps(steps: dict) -> None:
    """Print `carving_steps`: per split, the 99th percentile and the largest of each."""
    for name, (sideways, acceleration) in steps.items():
        print(f"  carving steps      {name:5s}  sideways p99 {np.percentile(sideways, 99):5.2f}  "
              f"max {sideways.max():5.2f} mm"
              f"   acceleration p99 {np.percentile(acceleration, 99):6.1f}  max {acceleration.max():6.1f} m/s2"
              f"   ({len(sideways)} steps)")


def fit(job: tuple[str, int]) -> tuple[Smoothed, float]:
    """Run the smoother on a recording without the marks of fold `fold` (-1: with all marks).
    Returns its result and the seconds it took."""
    recording_path, fold = job
    data = load(recording_path)
    marks = {index: points for index, points in data["marks"].items() if index % FOLDS != fold}
    start = time.time()
    result = smooth(data["times"], data["measurements"], data["action_id"], marks, data["carved_s"],
                    data["tip_in_tool"])
    return result, time.time() - start


def coverage(tip: np.ndarray, contact: np.ndarray, data: dict) -> tuple[dict, dict, float]:
    """Per action, which of its mark pixels the carving path covers, and which pixels are in the first 20 %
    of the mark, counted along the mark in the direction it was drawn: two (pixels,) bool arrays. Per action,
    which pieces of its centre line the carving path covers at any time, and inside the piece's interval:
    two (pieces,) bool arrays. Also the share of carving frames that are off every mark.
    `tip`: (N, 3) metres; `contact`: (N,) probability; `data`: from `load`."""
    times, action_id, marks = data["times"], data["action_id"], data["marks"]
    on, xy = carving_frames(tip, contact), tip[:, :2] * 1e3
    path, path_time = [xy[on]], [times[on]]
    for k in np.nonzero(on[:-1] & on[1:])[0]:             # fill in between neighbouring carving frames, every 0.5 mm
        steps = int(np.linalg.norm(tip[k + 1, :2] - tip[k, :2]) * 1e3 / 0.5)
        if steps > 1:
            share = np.linspace(0, 1, steps + 1)[1:-1]
            path.append((tip[k, :2] + share[:, None] * (tip[k + 1, :2] - tip[k, :2])) * 1e3)
            path_time.append(times[k] + share * (times[k + 1] - times[k]))
    tree, path_time = cKDTree(np.concatenate(path)), np.concatenate(path_time)
    per_action = {}
    for index, points in marks.items():
        if len(points) < 3:
            continue
        along, axis = along_mark(points)
        frames = np.nonzero((action_id == index) & np.isfinite(tip[:, 0]))[0]
        if len(frames) > 2 and np.polyfit(frames, (xy[frames] - points.mean(0)) @ axis, 1)[0] < 0:
            along = -along                                 # the tip moved the other way along the mark
        first = (along - along.min()) / max(np.ptp(along), 1e-9) < 0.2
        per_action[index] = (tree.query(points)[0] < REACH_MM, first)
    per_piece = {}
    for index, (centres, interval, _) in data["pieces"].items():
        passes = [path_time[near] for near in tree.query_ball_point(centres * 1e3, REACH_MM)]
        on_time = [np.any((t >= clean) & (t <= marked)) for t, (clean, marked) in zip(passes, interval)]
        per_piece[index] = (np.array([len(t) > 0 for t in passes]), np.array(on_time))
    off = cKDTree(np.concatenate(list(marks.values()))).query(xy[on])[0] > OFF_MM
    return per_action, per_piece, float(off.mean()) if on.any() else 0.0


def held_out(full: Smoothed, folds: list[tuple[Smoothed, float]], data: dict) -> tuple:
    """The results on marks the fit did not see: every action's frames taken from the fold that hid that
    action's marks (other frames from the fit with all marks, `full`). Returns the tip (N, 3), the carving
    probability (N,) and the tip covariance (N, 3, 3) put together that way, and per action its masks from
    `coverage` (mark pixels, pieces) in the fit that hid it."""
    action_id = data["action_id"]
    tip, contact, cov = full.tip_m.copy(), full.contact.copy(), full.tip_cov.copy()
    held_coverage, held_pieces = {}, {}
    for fold, (result, _) in enumerate(folds):
        frames = (action_id > 0) & (action_id % FOLDS == fold)
        tip[frames], contact[frames], cov[frames] = result.tip_m[frames], result.contact[frames], result.tip_cov[frames]
        per_action, per_piece, _ = coverage(result.tip_m, result.contact, data)
        held_coverage.update({index: masks for index, masks in per_action.items() if index % FOLDS == fold})
        held_pieces.update({index: masks for index, masks in per_piece.items() if index % FOLDS == fold})
    return tip, contact, cov, held_coverage, held_pieces


def evaluate(recording_path: str, pool: Pool) -> None:
    """Fit, measure and print everything listed in the module docstring for one recording."""
    data = load(recording_path)
    action_id, marks, burst, recorded = data["action_id"], data["marks"], data["burst"], data["recorded"]
    (full, seconds), *folds = pool.map(fit, [(recording_path, fold) for fold in range(-1, FOLDS)])
    print(f"== {recording_path}: tip in tool {np.round(full.tip_in_tool_m * 1e3, 2)} mm, carving in "
          f"{int((full.contact > 0.5)[recorded].sum())} frames, {int(np.isnan(full.tip_m[recorded, 0]).sum())} frames "
          f"not estimated; dropped frames: carving in {int((full.contact > 0.5)[~recorded].sum())} of "
          f"{int((~recorded).sum())}")

    tip, contact, cov, held_coverage, held_pieces = held_out(full, folds, data)
    distance = mark_distance(tip, action_id, marks)
    sets = {"fixed": data["fixed"], "own": (contact > 0.5) & (action_id > 0) & recorded}
    splits = {"all": np.ones(len(burst), bool), "clear": ~burst, "burst": burst}
    for set_name, in_set in sets.items():
        for split_name, in_split in splits.items():
            d = distance[in_set & in_split & np.isfinite(distance)]
            print(f"  held-out distance  {set_name:5s} {split_name:5s}  n {len(d):4d}  median {np.median(d):5.2f}  "
                  f"p90 {np.percentile(d, 90):5.2f}  over 10 mm {int((d > 10).sum()):3d}")

    per_action, per_piece, off = coverage(full.tip_m, full.contact, data)
    covered, first = (np.concatenate(masks) for masks in zip(*per_action.values()))
    held_all = np.mean([c.mean() for c, _ in held_coverage.values()])
    held_first = np.mean([c[f].mean() for c, f in held_coverage.values()])
    print(f"  mark coverage      all {covered.mean():.3f}  first 20 % {covered[first].mean():.3f}   held out, mean "
          f"over actions: all {held_all:.3f}  first 20 % {held_first:.3f}")
    any_time, on_time = (np.concatenate(masks) for masks in zip(*per_piece.values()))
    held_any, held_on = (np.mean([masks[i].mean() for masks in held_pieces.values()]) for i in (0, 1))
    print(f"  pieces carved      any time {any_time.mean():.3f}  on time {on_time.mean():.3f}   held out, mean "
          f"over actions: any time {held_any:.3f}  on time {held_on:.3f}  ({len(any_time)} pieces)")
    print_residual(*render_residual(full.tip_m, full.contact, full.T_canvas_tool, data["times"], data)[1:], data)
    print_steps(carving_steps(full.tip_m, full.contact, data["times"], burst, data))
    print(f"  off the marks      {off:.4f} of carving frames")

    sigma = np.sqrt(np.linalg.eigvalsh(np.nan_to_num(cov, nan=1e6))[:, -1]) * 1e3        # largest axis, mm
    for split_name, in_split in splits.items():
        frames = data["fixed"] & in_split & np.isfinite(distance)
        within = np.maximum(distance[frames] - GROOVE_HALF_MM, 0) <= 2 * sigma[frames]
        print(f"  within 2 sigma     fixed {split_name:5s}  {within.mean():.3f} of {len(within)} frames "
              f"(median sigma {np.median(sigma[frames]):.2f} mm)")

    speed = np.linalg.norm(np.diff(full.tip_m, axis=0), axis=1) / np.diff(data["times"])
    speed = speed[np.isfinite(speed)]
    print(f"  tip speed          p99 {np.percentile(speed, 99):.3f}  peak {speed.max():.3f} m/s")
    print(f"  run time           {seconds:.0f} s per fit", flush=True)


if __name__ == "__main__":
    with Pool(FOLDS + 1) as pool:
        for recording_path in sys.argv[1:]:
            evaluate(recording_path, pool)
