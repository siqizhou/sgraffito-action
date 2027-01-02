"""Step 3 - a first camera-from-mocap pose, to within a sphere radius, from nothing but the recording.

`T_cam_mocap` takes a point from the mocap frame to the camera frame. Nothing is known about it at the
start, and the sphere colour is not known either, so it is found from coarse to fine (`coarse_pose`):

    a. the path of the mocap body laid on the path of the foreground seen by the depth camera (`path_fit`);
    b. "the markers sit on the foreground": the pose for which the depth image, at the predicted markers,
       shows a surface at the predicted distance (`foreground_score`);
    c. the sphere colour, from small uniform isolated discs near the tool (`isolation`, sphere_colour.py);
    d. "each marker looks like a sphere-coloured disc of the right size" (`disc_score`), on maps that are
       blurred less and less.

b and d maximise a score by random search over the six numbers of the pose (`search`), on a few hundred
"key frames": frames where the tool is slow (so the one-frame error of the clock offset does not matter)
and well tracked, spread over the positions and orientations the tool took. They run on half-size images.
"""

from __future__ import annotations

from multiprocessing import Pool

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from pose import geometry as geo

from .camera_scan import NOISE_FACTOR, RANGE_FRACTION, Scan, image_noise
from .rigid_body import MAX_GAP_S, MIN_MARKERS, RigidBody, rigid_fit
from .sphere_colour import SphereColour, disc_filter, learn_colour, refine_colour

PATH_TRIALS = 3000             # RANSAC trials of `path_fit`; if half the frames fit, all failing: (1 - 0.5^3)^3000 = 0
KEY_FRAMES = (200, 400, 800)   # key frames; more are taken if two searches with different random numbers disagree
KEY_MAX_SHIFT = 0.25           # key frames: the tool moves under a quarter sphere radius per camera frame
FOREGROUND_SIGMA = 3.0         # step b scores the depth misfit with a sigma of 3 sphere radii (depth noise: 1-2 radii)
ISOLATED_MIN = 1.0             # step c: a disc differs from all its surroundings by more than its own colour spread
EMPTY_LIMIT = 0.01             # step c: a ring sector "has empty pixels" if their share is over 1 %: one empty pixel
#                                in a sector gives 3-10 %, the rounding of the image filter 0.0001 %
MIN_DISCS = 50                 # step c needs 50 candidate discs for "the most common colour" to mean something
SEARCH_SEEDS = 2               # step d runs twice with different random numbers; the results must agree
BATCH = 500                    # poses scored at once; bounds the memory
MIN_DEPTH_M = 0.05             # nearer than 5 cm is closer than the camera can focus or range


def path_fit(source: np.ndarray, target: np.ndarray, tolerance_m: float) -> np.ndarray:
    """The pose (4, 4) that puts path `source` (N, 3) on path `target` (N, 3), point i on point i, ignoring
    points that do not fit: RANSAC (try poses from 3 random points, keep the one most points agree with to
    within `tolerance_m`), then least squares on the points that agree."""
    rng, best_count = np.random.default_rng(0), 0
    for _ in range(PATH_TRIALS):
        pick = rng.choice(len(source), 3, replace=False)
        R, t = rigid_fit(source[pick], target[pick])
        count = (np.linalg.norm(source @ R.T + t - target, axis=1) < tolerance_m).sum()
        if count > best_count:
            best_count, best = count, (R, t)
    agree = np.linalg.norm(source @ best[0].T + best[1] - target, axis=1) < tolerance_m
    return geo.make_pose(*rigid_fit(source[agree], target[agree]))


def key_frames(body: RigidBody, mocap_time_s: np.ndarray, max_speed: float, count: int,
               usable: np.ndarray) -> np.ndarray:
    """Indices of up to `count` key frames among the frames at mocap times `mocap_time_s` (N,): slower than
    `max_speed` (m/s), all core markers but at most one tracked, `usable` (N,) True; picked one at a time,
    each the frame most different in position and orientation from those picked so far."""
    poses, gap, used = body.pose_at(mocap_time_s)
    good = np.nonzero((gap < 1.5 / body.rate_hz) & (used >= body.core.sum() - 1)
                      & (body.speed_at(mocap_time_s) < max_speed) & usable)[0]
    if len(good) <= count:
        return good
    # Position and rotation in one vector; the rotation is scaled by the tool size to be in metres too.
    feature = np.c_[poses[good, :3, 3], (poses[good, :3, :3] * body.size_m).reshape(len(good), 9)]
    picked, distance = [0], np.linalg.norm(feature - feature[0], axis=1)
    for _ in range(count - 1):
        picked.append(int(np.argmax(distance)))
        distance = np.minimum(distance, np.linalg.norm(feature - feature[picked[-1]], axis=1))
    return np.sort(good[picked])


def perturbed(pose: np.ndarray, change: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """`pose` (4, 4) = T_cam_mocap changed a little, B ways: `change` (B, 6) = a turn (rotation vector, radians)
    about the point `centre` (3,) of the mocap frame, then a shift (metres, camera frame). Returns (B, 4, 4)."""
    R = pose[:3, :3] @ Rotation.from_rotvec(change[:, :3]).as_matrix()
    out = np.tile(np.eye(4), (len(change), 1, 1))
    out[:, :3, :3], out[:, :3, 3] = R, geo.transform(pose, centre) - R @ centre + change[:, 3:]
    return out


def search(score, start: np.ndarray, centre: np.ndarray, shift_m: float, turn_rad: float, rounds: int, tries: int,
           shrink: float = 0.5, seed: int = 0) -> tuple[np.ndarray, float]:
    """The pose near `start` (4, 4) with the highest `score(poses (B, 4, 4)) -> (B,)`, and that score.
    Random search: each round tries `tries` random changes of the best pose so far (sigma `shift_m`,
    `turn_rad`), and the changes get smaller by the factor `shrink` from round to round."""
    rng, best, best_score = np.random.default_rng(seed), start, score(start[None])[0]
    for step in range(rounds):
        change = rng.normal(size=(tries, 6)) * ([turn_rad] * 3 + [shift_m] * 3) * shrink ** step
        change[0] = 0
        poses = perturbed(best, change, centre)
        scores = np.concatenate([score(poses[i:i + BATCH]) for i in range(0, tries, BATCH)])
        if scores.max() > best_score:
            best, best_score = poses[np.argmax(scores)], float(scores.max())
    return best, best_score


def _half_pixels(poses: np.ndarray, points: np.ndarray, K: np.ndarray, shape: tuple[int, int]):
    """Where mocap-frame `points` (P, 3) fall in half-size images of `shape` (rows, columns) for each of
    `poses` (B, 4, 4): column and row (B, P) clipped into the image, depth (B, P), and whether really inside."""
    in_camera = np.einsum("bij,pj->bpi", poses[:, :3, :3], points) + poses[:, None, :3, 3]
    depth = in_camera[..., 2]
    ahead = np.where(depth > 1e-3, depth, np.nan)
    column, row = (np.round(np.nan_to_num(in_camera[..., a] / ahead * K[a, a] + K[a, 2], nan=-1) / 2).astype(int)
                   for a in (0, 1))
    inside = (column >= 0) & (row >= 0) & (column < shape[1]) & (row < shape[0])
    return column.clip(0, shape[1] - 1), row.clip(0, shape[0] - 1), depth, inside


def foreground_score(depth_half: np.ndarray, points: np.ndarray, frame: np.ndarray, K: np.ndarray, radius_m: float):
    """Step b's score: how well the depth images show a surface where the markers should be. `depth_half`
    (F, h, w): foreground depth of the key frames, 0 elsewhere. `points` (P, 3): markers in the mocap frame,
    point p belonging to key frame `frame[p]`. A sphere's front is one radius nearer than its centre."""
    def score(poses):
        column, row, depth, inside = _half_pixels(poses, points, K, depth_half.shape[1:])
        seen = depth_half[frame[None], row, column]
        misfit = (seen - (depth - radius_m)) / (FOREGROUND_SIGMA * radius_m)
        return (np.exp(-0.5 * misfit ** 2) * inside * (seen > 0)).mean(1)
    return score


def disc_score(maps: np.ndarray, radii_px: np.ndarray, points: np.ndarray, frame: np.ndarray, K: np.ndarray,
               radius_m: float):
    """Step d's score: the mean of `maps` at the predicted markers. `maps` (F, 3, h, w): per key frame, the
    disc filter response for three disc sizes `radii_px` (full-size pixels); the size nearest to the size
    the sphere should have at its predicted distance is read."""
    def score(poses):
        column, row, depth, inside = _half_pixels(poses, points, K, maps.shape[2:])
        inside &= depth > MIN_DEPTH_M
        radius_px = K[0, 0] * radius_m / np.where(depth > MIN_DEPTH_M, depth, 1.0)
        size = np.abs(np.log(radius_px)[..., None] - np.log(radii_px)).argmin(-1)
        return (maps[frame[None], size, row, column].astype(np.float32) * inside).mean(1)
    return score


def _isolation(task) -> np.ndarray:
    """For one half-size image (h, w, 3) and disc radii (half-size pixels): per radius, how isolated and uniform
    a disc centred on each pixel is, (radii, h, w). The value is the colour difference between the disc and
    the most similar of 8 sectors of a ring around it, over the disc's own colour spread plus image noise.
    Above 1: a disc of one colour that differs from everything around it. No colour is assumed."""
    image, radii = task
    image = image.astype(np.float32)
    squares = (image * image).sum(2)
    noise = image_noise(image) + 1.0                                      # + 1 grey level of rounding
    # The registered colour image is black where the colour camera saw nothing: discs near that are not judged.
    empty = cv2.dilate((image.max(2) == 0).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    out = []
    for radius in radii:
        half = int(np.ceil(1.7 * radius + 1))
        y, x = np.mgrid[-half:half + 1, -half:half + 1]
        distance = np.hypot(x, y)
        disc = np.clip(0.75 * radius - distance + 0.5, 0, 1).astype(np.float32)      # the inner 3/4: clear of the edge
        disc /= disc.sum()
        ring = (np.clip(1.7 * radius - distance + 0.5, 0, 1) - np.clip(1.25 * radius - distance + 0.5, 0, 1)).clip(0, 1)
        sector = ((np.arctan2(y, x) + np.pi) / (2 * np.pi) * 8).astype(int) % 8
        mean = cv2.filter2D(image, -1, disc)
        spread = np.sqrt((cv2.filter2D(squares, -1, disc) - (mean * mean).sum(2)).clip(0))
        nearest, near_empty = np.full(image.shape[:2], np.inf, np.float32), np.zeros(image.shape[:2], np.float32)
        for k in range(8):
            part = (ring * (sector == k)).astype(np.float32)
            part /= part.sum()
            nearest = np.minimum(nearest, np.linalg.norm(cv2.filter2D(image, -1, part) - mean, axis=2))
            near_empty += cv2.filter2D(empty, -1, part)
        out.append(np.where(near_empty > EMPTY_LIMIT, 0, nearest / (spread + 3 * noise)))
    return np.stack(out).astype(np.float16)


def _disc_colours(isolation: np.ndarray, rgb_half: np.ndarray, origin_px: np.ndarray, reach_px: np.ndarray) -> list:
    """Colours of the isolated discs near the tool: per key frame, at the local peaks of `isolation`
    (F, radii, h, w) above `ISOLATED_MIN` and within `reach_px` (F,) of the body origin `origin_px` (F, 2)
    (both in half-size pixels), the colour of the slightly blurred image `rgb_half` (F, h, w, 3)."""
    colours = []
    for maps, image, origin, reach in zip(isolation, rgb_half, origin_px, reach_px):
        best = cv2.GaussianBlur(maps.astype(np.float32).max(0), (0, 0), 1.0)
        rows, columns = np.nonzero((best == cv2.dilate(best, np.ones((9, 9), np.uint8))) & (best > ISOLATED_MIN))
        near = np.hypot(columns - origin[0], rows - origin[1]) < reach
        colours += list(cv2.GaussianBlur(image, (0, 0), 2.0)[rows[near], columns[near]])
    return colours


def coarse_pose(recording, scan: Scan, body: RigidBody, mocap_time_s: np.ndarray, radius_m: float,
                processes: int) -> tuple[np.ndarray, SphereColour]:
    """`T_cam_mocap` (4, 4) to within a sphere radius, and the sphere colour (see the module docstring).
    `mocap_time_s` (N,): the mocap time of every recorded frame by the coarse clock offset.
    `radius_m`: nominal sphere radius."""
    K, size = recording.K, body.size_m
    period = float(np.median(np.diff(recording.times_s)))
    poses, gap, used = body.pose_at(mocap_time_s)
    have = np.isfinite(scan.foreground_m[:, 0]) & (used >= MIN_MARKERS) & (gap < MAX_GAP_S)
    by_path = path_fit(poses[have, :3, 3], scan.foreground_m[have], size)                                 # step a
    usable = have & (np.linalg.norm(geo.transform(by_path, np.nan_to_num(poses[:, :3, 3])) - scan.foreground_m,
                                    axis=1) < size)
    limit = scan.background_m[::2, ::2]                       # foreground = clearly nearer than the static scene
    limit = limit - (NOISE_FACTOR * scan.depth_noise_m + RANGE_FRACTION * np.where(np.isfinite(limit), limit, 1))
    for count in KEY_FRAMES:
        keys = key_frames(body, mocap_time_s, KEY_MAX_SHIFT * radius_m / period, count, usable)
        frames = [recording.frame(int(i)) for i in keys]
        rgb = np.stack([cv2.resize(f.rgb, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for f in frames])
        depth = np.stack([f.depth_m[::2, ::2] for f in frames])
        depth = np.where(depth < limit, depth, 0)
        key_poses = poses[keys]
        # The core markers of every key frame, in the mocap frame.
        points = (np.einsum("fij,mj->fmi", key_poses[:, :3, :3], body.model_m[body.core])
                  + key_poses[:, None, :3, 3]).reshape(-1, 3)
        frame, centre = np.repeat(np.arange(len(keys)), body.core.sum()), points.mean(0)
        by_depth, score = search(foreground_score(depth, points, frame, K, radius_m), by_path, centre,
                                 size, np.radians(20), rounds=5, tries=4000)                               # step b
        print(f"  {len(keys)} key frames; markers on the foreground: score {score:.2f}")

        in_camera = geo.transform(by_depth, points)                                                        # step c
        sizes_px = K[0, 0] * radius_m / in_camera[in_camera[:, 2] > 0.02, 2]
        radii_px = np.geomspace(np.percentile(sizes_px, 2), np.percentile(sizes_px, 98), 3)
        with Pool(min(processes, 6)) as pool:                 # 6 at most: each holds several copies of an image
            isolation = np.stack(pool.map(_isolation, [(image, radii_px / 2) for image in rgb]))
        origin = geo.transform(by_depth, key_poses[:, :3, 3])
        colours = _disc_colours(isolation, rgb, geo.project(origin, K) / 2, K[0, 0] * 1.5 * size / origin[:, 2] / 2)
        del isolation
        if len(colours) < MIN_DISCS:
            print(f"  only {len(colours)} isolated discs near the tool: more key frames")
            continue
        first_colour = learn_colour(colours)

        # Step d.
        maps = np.stack([[disc_filter(first_colour.likeness(image), r / 2) for r in radii_px] for image in rgb])

        def blurred(sigma):
            """The maps with peaks widened to `sigma` pixels, so that a search from further away finds them."""
            return np.stack([[cv2.GaussianBlur(m, (0, 0), sigma) for m in per_frame]
                             for per_frame in maps]).astype(np.float16)

        middle, runs = radii_px[1] / 2, []
        for seed in range(SEARCH_SEEDS):
            # Three searches, each starting where the last ended: maps blurred by 3 disc radii, by 1, not at all;
            # search width half the tool size, then 2 sphere radii, then 2/3 of one (turns: the same at the tool's rim).
            pose, _ = search(disc_score(blurred(3 * middle), radii_px, points, frame, K, radius_m), by_depth, centre,
                             size / 2, 0.5, rounds=4, tries=12000, shrink=0.7, seed=seed)
            pose, _ = search(disc_score(blurred(middle), radii_px, points, frame, K, radius_m), pose, centre,
                             2 * radius_m, 2 * radius_m / size, rounds=4, tries=6000, shrink=0.6, seed=seed)
            runs.append(search(disc_score(maps.astype(np.float16), radii_px, points, frame, K, radius_m), pose, centre,
                               radius_m / 1.5, radius_m / 1.5 / size, rounds=5, tries=6000, shrink=0.6, seed=seed))
        pose, score = max(runs, key=lambda run: run[1])
        apart = max(np.linalg.norm(geo.transform(other, points) - geo.transform(pose, points), axis=1).max()
                    for other, _ in runs)
        print(f"  sphere colour rgb {first_colour.mean.round(0)} from {first_colour.members} of "
              f"{first_colour.candidates} isolated discs; discs at the markers: score {score:.3f}, two searches agree to {apart * 1e3:.1f} mm")
        if apart > radius_m:
            print("  the two searches differ by more than a sphere radius: more key frames")
            continue
        return pose, refine_colour(_disc_pixels(rgb, frame, geo.transform(pose, points), K, radius_m), first_colour)
    raise RuntimeError("no first camera-from-mocap pose found: is the tool moving in view of the camera, "
                       "and is the sphere diameter right?")


def _disc_pixels(rgb_half: np.ndarray, frame: np.ndarray, in_camera: np.ndarray, K: np.ndarray, radius_m: float):
    """(n, 3) colours of the pixels in the inner half of every predicted sphere disc that is well inside its
    half-size image. `in_camera` (P, 3): predicted sphere centres, point p in image `frame[p]` of `rgb_half`."""
    pixels = []
    for (u, v), r, f in zip(geo.project(in_camera, K) / 2, K[0, 0] * radius_m / in_camera[:, 2] / 2, frame):
        if np.isfinite(u) and 2 * r < u < rgb_half.shape[2] - 2 * r and 2 * r < v < rgb_half.shape[1] - 2 * r:
            half = max(int(0.5 * r), 1)
            pixels.append(rgb_half[f, int(v) - half:int(v) + half + 1, int(u) - half:int(u) + half + 1].reshape(-1, 3))
    return np.concatenate(pixels)
