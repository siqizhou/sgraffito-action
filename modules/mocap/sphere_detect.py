"""Find the motion capture spheres in the colour images, to a fraction of a pixel.

A sphere of radius R at distance Z shows as a disc of radius f R / Z pixels (7-14 px here). Given where a
sphere should be (predicted from the motion capture), how large, and the sphere colour, `locate`:

    1. maps how sphere-coloured each pixel of a window is,
    2. finds the disc to one pixel with a disc-minus-ring filter (works with the sphere half hidden),
    3. walks outwards from inside the disc along 72 rays to the edge of the coloured blob, and fits a
       circle to those edge points; points on a straight edge (an arm of the tool in front) do not fit.

`detect` does this for every sphere in many frames, on several processor cores; `accepted` says which
results are good enough to calibrate with. No learned detector is involved.
"""

from __future__ import annotations

from dataclasses import dataclass
from multiprocessing import Pool

import cv2
import numpy as np

from pose.rgbd import RgbdRecording

from .sphere_colour import SphereColour, disc_filter

MIN_RADIUS_PX = 3.0            # a disc under 3 px radius has too few edge pixels for a sub-pixel centre
RAYS = 72                      # one ray every 5 degrees: 1 px apart on the edge of a 12 px disc
RAY_STEP_PX = 0.25             # sampling along a ray; the edge is then placed between samples by a parabola
EDGE_WINDOW = 8                # the edge is searched within 8 samples (2 px) of where the coloured blob ends
EDGE_SNR = 3.0                 # an edge must be stronger than 3 x the image noise in each colour channel
INSIDE_MIN = 0.3               # "still inside the blob": likeness above 0.3 (3.1 sigma from the sphere colour)
MIN_COVERAGE = 0.4             # accepted: 40 % of the rays have an edge on the circle ...
MAX_ARC_GAP_DEG = 200.0        # ... with no gap much over half a circle (the centre needs edges on both sides) ...
MAX_EDGE_RMS_PX = 0.6          # ... lying within 0.6 px (rms) of the circle ...
MIN_FILTER_SCORE = 0.25        # ... the disc filter gives a quarter of its ideal response ...
MAX_BLUR = 0.5                 # ... and the sphere moved under half its radius during the exposure
CIRCLE_TOLERANCE_PX = 0.5      # edge points within 0.5 px of the circle belong to it (twice that in the first search)
MAX_CANDIDATES = 600           # circle candidates tried per sphere; bounds the run time
FRAMES_PER_TASK = 100          # frames handed to a process at a time

_ANGLES = np.linspace(0, 2 * np.pi, RAYS, endpoint=False)
_DIRECTIONS = np.stack([np.cos(_ANGLES), np.sin(_ANGLES)], 1)


@dataclass
class Detections:
    """What `detect` found, for N frames and M spheres; NaN where a sphere was not found."""
    centre_px: np.ndarray        # (N, M, 2) centre of the fitted circle
    radius_px: np.ndarray        # (N, M) its radius (the predicted one unless the radius was left free)
    coverage: np.ndarray         # (N, M) share of the rays with an edge point on the circle
    score: np.ndarray            # (N, M) response of the disc filter, 1 = ideal isolated disc
    edge_rms_px: np.ndarray      # (N, M) spread of those edge points about the circle
    arc_gap_deg: np.ndarray      # (N, M) largest arc of the circle without an edge point


def _circle_through(points: np.ndarray, radius: float, tolerance: float):
    """The centre (2,) of the circle of known `radius` that passes within `tolerance` of the most `points`
    (P, 2), and which points those are (P,) bool; (None, none) if no two points can lie on such a circle.
    Candidates are the circles through two of the points (RANSAC, with a fixed random choice when there are
    more than `MAX_CANDIDATES`, so the same image always gives the same result)."""
    i, j = np.triu_indices(len(points), 3)
    a, chord = points[i], points[j] - points[i]
    height2 = radius ** 2 - (chord ** 2).sum(1) / 4            # squared distance from the chord's middle to the centre
    fits = height2 > 0
    if not fits.any():
        return None, np.zeros(len(points), bool)
    a, chord, height = a[fits], chord[fits], np.sqrt(height2[fits])
    normal = np.stack([-chord[:, 1], chord[:, 0]], 1) / np.linalg.norm(chord, axis=1)[:, None]
    centres = np.concatenate([a + chord / 2 + normal * height[:, None], a + chord / 2 - normal * height[:, None]])
    if len(centres) > MAX_CANDIDATES:
        centres = centres[np.random.default_rng(0).choice(len(centres), MAX_CANDIDATES, replace=False)]
    distance = np.abs(np.linalg.norm(points[None] - centres[:, None], axis=-1) - radius)
    best = int(np.argmax((distance < tolerance).sum(1)))
    return centres[best], distance[best] < tolerance


def _edge_points(patch: np.ndarray, likeness: np.ndarray, start: np.ndarray, radius_px: float, noise: float):
    """Edge points (P, 2) of the sphere-coloured blob around `start` (2,), one per ray that has a clear edge:
    the strongest colour change near where the ray leaves the blob. `patch` (h, w, 3) float, `likeness` (h, w)."""
    smooth = cv2.GaussianBlur(patch, (0, 0), 0.8)                                 # 0.8 px: evens out pixel noise only
    along = np.arange(0.5, 2.3 * radius_px, RAY_STEP_PX)
    x = (start[0] + along[None] * _DIRECTIONS[:, :1]).astype(np.float32)
    y = (start[1] + along[None] * _DIRECTIONS[:, 1:]).astype(np.float32)
    change = np.abs(np.gradient(cv2.remap(smooth, x, y, cv2.INTER_LINEAR), RAY_STEP_PX, axis=1)).sum(2)
    inside = np.minimum.accumulate(cv2.remap(likeness, x, y, cv2.INTER_LINEAR), axis=1) > INSIDE_MIN
    end = inside.sum(1)                                                     # sample where each ray leaves the blob
    points = []
    for ray in range(RAYS):
        if end[ray] < 4 or end[ray] >= len(along) - 2:
            continue
        first = int(np.clip(end[ray] - EDGE_WINDOW, 1, len(along) - 2))
        k = first + int(np.argmax(change[ray, first:min(end[ray] + EDGE_WINDOW, len(along) - 1)]))
        if change[ray, k] <= EDGE_SNR * 3 * noise or k > len(along) - 2:          # 3 channels are summed
            continue
        before, at, after = change[ray, k - 1:k + 2]
        bend = before - 2 * at + after                                            # parabola through the three samples
        shift = np.clip(0.5 * (before - after) / bend, -1, 1) if bend < -1e-6 else 0.0
        points.append(start + (along[k] + shift * RAY_STEP_PX) * _DIRECTIONS[ray])
    return np.array(points).reshape(-1, 2)


def locate(rgb: np.ndarray, predicted_px: np.ndarray, radius_px: float, search_px: float, colour: SphereColour,
           noise: float, free_radius: bool = False) -> tuple | None:
    """One sphere in image `rgb` (H, W, 3): searched within `search_px` of `predicted_px` (2,), as a disc of
    radius `radius_px`. `noise`: image noise in grey levels. `free_radius`: also fit the radius.
    Returns (centre x, centre y, radius, coverage, score, edge rms, arc gap) as in `Detections`, or None."""
    margin = int(np.ceil(search_px + 2.7 * radius_px + 6))
    u, v = int(round(predicted_px[0])), int(round(predicted_px[1]))
    if u - margin < 0 or v - margin < 0 or u + margin >= rgb.shape[1] or v + margin >= rgb.shape[0]:
        return None
    patch = rgb[v - margin:v + margin + 1, u - margin:u + margin + 1].astype(np.float32)
    likeness = colour.likeness(patch)
    yy, xx = np.mgrid[:patch.shape[0], :patch.shape[1]]
    near = (xx - margin - (predicted_px[0] - u)) ** 2 + (yy - margin - (predicted_px[1] - v)) ** 2 <= search_px ** 2
    response = np.where(near, disc_filter(likeness, radius_px), -1)
    peak_y, peak_x = np.unravel_index(np.argmax(response), response.shape)
    score = float(response[peak_y, peak_x])
    # A point safely inside the visible part of the sphere: the centre of the sphere-coloured pixels under the disc.
    weight = likeness * ((xx - peak_x) ** 2 + (yy - peak_y) ** 2 <= radius_px ** 2)
    if score <= 0 or weight.sum() < 3:
        return None
    start = np.array([(weight * xx).sum(), (weight * yy).sum()]) / weight.sum()
    points = _edge_points(patch, likeness, start, radius_px, noise)
    if len(points) < 0.2 * RAYS:
        return None
    centre, on_circle = _circle_through(points, radius_px, 2 * CIRCLE_TOLERANCE_PX)
    if centre is None or on_circle.sum() < 0.2 * RAYS:
        return None
    radius, rms = float(radius_px), np.nan
    for _ in range(4):               # least-squares circle on its points, points chosen again, until they stay
        members = points[on_circle]
        if free_radius:              # centre and radius in one linear solve: |p|^2 = 2 c.p + (r^2 - |c|^2)
            solution = np.linalg.lstsq(np.c_[2 * members, np.ones(len(members))], (members ** 2).sum(1), rcond=None)[0]
            centre = solution[:2]
            radius = float(np.sqrt(max(solution[2] + centre @ centre, 1e-9)))
            if not 0.7 * radius_px < radius < 1.4 * radius_px:       # not this sphere's edge: keep the radius
                radius, free_radius = float(radius_px), False
                continue
        else:
            for _ in range(5):       # Gauss-Newton on the centre alone
                offset = members - centre
                distance = np.linalg.norm(offset, axis=1)
                centre = centre - np.linalg.lstsq(-offset / distance[:, None], distance - radius, rcond=None)[0]
        residual = np.linalg.norm(points - centre, axis=1) - radius
        rms = float(np.sqrt((residual[on_circle] ** 2).mean()))
        again = np.abs(residual) < max(CIRCLE_TOLERANCE_PX, 2.0 * rms)
        if again.sum() < 0.2 * RAYS or (again == on_circle).all():
            break
        on_circle = again
    angle = np.sort(np.arctan2(*(points[on_circle] - centre).T[::-1]))
    gap = float(np.degrees(np.diff(np.r_[angle, angle[0] + 2 * np.pi]).max())) if len(angle) > 1 else 360.0
    corner = np.array([u - margin, v - margin])
    return (*(centre + corner), radius, on_circle.sum() / RAYS, score, rms, gap)


_worker = {}


def _open(recording_path: str, colour: SphereColour, noise: float) -> None:
    """Start of a detection process: open the recording once."""
    _worker.update(recording=RgbdRecording(recording_path), colour=colour, noise=noise)


def _detect_frames(task) -> np.ndarray:
    """`locate` for every sphere of the frames of one task; (n, M, 7), NaN where not found."""
    frames, predicted_px, radius_px, search_px, free_radius = task
    found = np.full(radius_px.shape + (7,), np.nan)
    for row, index in enumerate(frames):
        wanted = np.nonzero(np.isfinite(predicted_px[row, :, 0]) & (radius_px[row] >= MIN_RADIUS_PX))[0]
        if len(wanted):
            rgb = _worker["recording"].frame(int(index)).rgb
        for m in wanted:
            result = locate(rgb, predicted_px[row, m], radius_px[row, m], search_px[row, m], _worker["colour"],
                            _worker["noise"], free_radius)
            if result is not None:
                found[row, m] = result
    return found


def detect(recording_path: str, colour: SphereColour, noise: float, frames: np.ndarray, predicted_px: np.ndarray,
           radius_px: np.ndarray, search_px: np.ndarray, free_radius: bool, processes: int) -> Detections:
    """Locate M spheres in the recorded frames `frames` (N,) of the recording at `recording_path`.
    `predicted_px` (N, M, 2), `radius_px` (N, M), `search_px` (N, M): where to look, per `locate`; a sphere with
    a NaN prediction is skipped."""
    parts = np.array_split(np.arange(len(frames)), max(1, len(frames) // FRAMES_PER_TASK))
    with Pool(processes, initializer=_open, initargs=(recording_path, colour, noise)) as pool:
        found = np.concatenate(pool.map(_detect_frames, [(frames[p], predicted_px[p], radius_px[p], search_px[p],
                                                          free_radius) for p in parts]))
    return Detections(found[..., :2], *np.moveaxis(found[..., 2:], -1, 0))


def accepted(found: Detections, predicted_px: np.ndarray, radius_px: np.ndarray, search_px: np.ndarray,
             blur_px: np.ndarray) -> np.ndarray:
    """(N, M) bool: the detections good enough to calibrate with (the limits at the top of this file).
    `blur_px` (N, M): how far each sphere moved in the image during the exposure."""
    moved = np.linalg.norm(found.centre_px - predicted_px, axis=-1)
    return ((found.coverage >= MIN_COVERAGE) & (found.arc_gap_deg <= MAX_ARC_GAP_DEG)       # NaN (not found): False
            & (found.edge_rms_px <= MAX_EDGE_RMS_PX) & (found.score >= MIN_FILTER_SCORE)
            & (moved <= search_px) & (blur_px <= MAX_BLUR * radius_px))
