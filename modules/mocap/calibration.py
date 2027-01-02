"""Step 4 - the camera-from-mocap pose and the clock offset, fitted to the spheres seen in the images.

From the first pose of step 3, the spheres are predicted in every frame, located in the image to a fraction
of a pixel (sphere_detect.py), and one least-squares fit (`fit`) finds what makes predictions and images agree:

    T_cam_mocap      6 numbers: the pose of the mocap frame in the camera frame
    clock offset     mocap time = camera time + offset + drift x (camera time - reference time)
    marker shifts    3 numbers per marker: where the camera sees a sphere's centre, relative to where the
                     mocap system has it on the body (they differ by 0.5-2 mm per marker in trial 3,
                     constantly; probably the spheres sit in recesses and are partly hidden from the mocap cameras)

`calibrate` does this twice: first on every third frame with a wide search, which also measures the sphere
size in the image, then on all frames with a search of one disc radius.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from pose import geometry as geo

from .coarse import perturbed
from .rigid_body import MAX_GAP_S, RigidBody
from .sphere_detect import MAX_BLUR, accepted, detect

MIN_DETECTIONS = 50            # a marker's shift is fitted only if the marker was found this often
SHIFT_PULL = 20.0              # shifts are pulled to zero: 1/20 sphere radius counts like 1 px of one detection
#                                (weak: a marker has thousands of detections; it only stops a runaway)
GAUGE_M = 1e-5                 # mean shift and net turn of the shifts are held to zero within 10 micrometres
MIN_SCALE_PX = (0.2, 0.05)     # lower bounds of the robust residual scale in the two solves (sub-pixel floor)
DIFF_STEP = 1e-2               # relative step of the numerical derivative; the interpolated mocap poses have
#                                kinks at every sample, a smaller step would measure those
PARAMETER_SCALE = dict(turn=1e-3, shift=1e-4, offset=1e-3, drift=1e-5, marker=1e-4)   # rad, m, s, s/s, m: the size
#                                of a change that moves a sphere by a fraction of a pixel; only conditions the solver
FIRST_SEARCH_RADII = 2.0       # first round: the first pose is good to a sphere radius, search 2 disc radii ...
FIRST_SEARCH_FRAMES = 1.5      # ... plus the distance moved in 1.5 frames (the first clock offset is good to one)
NEIGHBOUR_LIMIT = 0.45         # never search further than 45 % of the way to the next sphere in the image
ROUND_STEP = (3, 1)            # first round on every third frame, second on all
FULL_CIRCLE_GAP_DEG = 90.0     # the sphere size is measured on nearly full circles (no arc gap over 90 degrees) ...
SHARP_BLUR = 0.1               # ... of spheres that moved under a tenth of their radius during the exposure
SIZE_TRUST = 0.25              # the measured sphere size is used if within 25 % of the nominal one
MIN_FOUND = 0.25               # self-check: spheres found in a quarter of the frames that show the tool sharply ...
MAX_RESIDUAL = 0.5             # ... and the median residual is under half a disc radius


@dataclass
class Calibration:
    """How the camera and the motion capture system relate, for one recording."""
    T_cam_mocap: np.ndarray        # (4, 4) mocap frame -> camera frame
    time_offset_s: float           # mocap time - camera time, at `time_reference_s`
    time_drift: float              # how much faster the mocap clock runs, seconds per second
    time_reference_s: float        # camera time at which the offset holds: the mean time of the frames used
    marker_shift_m: np.ndarray     # (M, 3) seen sphere centre minus mocap marker, body frame
    sphere_radius_m: float         # sphere radius used: as measured in the image, or the nominal one
    residual_px: float = np.nan    # median distance between predicted and found sphere centres after the fit

    def mocap_time(self, time_s: np.ndarray) -> np.ndarray:
        """Mocap time (s since the first mocap sample) at camera times `time_s` (s since the first frame)."""
        return time_s + self.time_offset_s + self.time_drift * (time_s - self.time_reference_s)


def predict(body: RigidBody, calibration: Calibration, time_s: np.ndarray, K: np.ndarray):
    """The spheres at camera times `time_s` (N,): centres in the camera frame (N, M, 3), in the image
    (N, M, 2), disc radius in pixels (N, M); and the mocap gap bridged (N,) (`RigidBody.pose_at`)."""
    T_mocap_body, gap, _ = body.pose_at(calibration.mocap_time(time_s))
    T_cam_body = calibration.T_cam_mocap @ T_mocap_body
    centres = np.einsum("nij,mj->nmi", T_cam_body[:, :3, :3], body.model_m + calibration.marker_shift_m) \
        + T_cam_body[:, None, :3, 3]
    centres[centres[..., 2] <= 0.02] = np.nan              # behind or at the camera: no image
    return centres, geo.project(centres, K), K[0, 0] * calibration.sphere_radius_m / centres[..., 2], gap


def fit(body: RigidBody, time_s: np.ndarray, found_px: np.ndarray, use: np.ndarray, start: Calibration,
        K: np.ndarray, fit_drift: bool) -> Calibration:
    """The calibration that best explains the sphere centres `found_px` (N, M, 2) of the frames at camera
    times `time_s` (N,), using the detections `use` (N, M) bool; starts from `start`, ends with drift 0
    unless `fit_drift`.

    Least squares on the pixel distance between predicted and found centres, with a loss that grows only
    linearly for large residuals (soft L1; its scale is the spread of the residuals themselves), solved twice
    with the scale measured again. The marker shifts could imitate a different `T_cam_mocap`; they are held
    to zero mean and zero net turn over the markers so they cannot."""
    frame, marker = np.nonzero(use)
    times, seen = time_s[frame], found_px[frame, marker]
    reference = float(np.mean(time_s[np.unique(frame)]))
    model, centre, radius = np.nan_to_num(body.model_m), body.centre_m, start.sphere_radius_m
    shifted = np.nonzero(np.bincount(marker, minlength=len(model)) >= MIN_DETECTIONS)[0]
    n_time = 2 if fit_drift else 1

    def calibration(p):
        """The calibration for the solver's numbers `p`: turn (3), shift (3), offset, [drift], marker shifts."""
        shift = np.zeros_like(model)
        shift[shifted] = p[6 + n_time:].reshape(-1, 3)
        return Calibration(perturbed(start.T_cam_mocap, p[None, :6], centre)[0], start.time_offset_s + p[6],
                           p[7] if fit_drift else 0.0, reference, shift, radius)

    def residuals(p, constrained=True):
        """Predicted minus found sphere centres (2 per detection, pixels), then the terms that hold the shifts."""
        c = calibration(p)
        T_cam_body = c.T_cam_mocap @ body.pose_at(c.mocap_time(times))[0]
        predicted = geo.project(np.einsum("nij,nj->ni", T_cam_body, np.c_[(model + c.marker_shift_m)[marker],
                                                                          np.ones(len(marker))])[:, :3], K)
        pixels = (predicted - seen).ravel()
        if not constrained:
            return pixels
        shift, placed = c.marker_shift_m[shifted], model[shifted] - model[shifted].mean(0)
        gauge = np.r_[shift.mean(0), np.cross(placed, shift).mean(0) / body.size_m] * np.sqrt(len(pixels)) / GAUGE_M
        return np.r_[pixels, (shift / radius).ravel() * SHIFT_PULL, gauge]

    def spread(pixels):
        """Robust standard deviation of the residuals: 1.4826 x their median deviation."""
        return 1.4826 * np.median(np.abs(pixels - np.median(pixels)))

    s = PARAMETER_SCALE
    scales = np.r_[[s["turn"]] * 3, [s["shift"]] * 3, s["offset"], [s["drift"]] * (n_time - 1),
                   [s["marker"]] * (3 * len(shifted))]
    p = np.zeros(len(scales))
    for floor in MIN_SCALE_PX:
        scale = max(spread(residuals(p, False)), floor)
        p = least_squares(residuals, p, loss="soft_l1", f_scale=2 * scale, x_scale=scales, diff_step=DIFF_STEP).x
    result = calibration(p)
    result.residual_px = float(np.median(np.linalg.norm(residuals(p, False).reshape(-1, 2), axis=1)))
    return result


def calibrate(recording_path: str, recording, scan, body: RigidBody, first_pose: np.ndarray, colour,
              clock_offset_s: float, radius_m: float, processes: int):
    """Step 4's two rounds (see the module docstring), from the first pose (4, 4), the sphere colour and the
    coarse clock offset of step 3 and the nominal sphere radius. Returns the calibration, and from the second
    round, for all N recorded frames: the detections (`sphere_detect.Detections`) and which were used (N, M)."""
    K, period = recording.K, float(np.median(np.diff(recording.times_s)))
    result = Calibration(first_pose, clock_offset_s, 0.0, 0.0, np.zeros_like(body.model_m), radius_m)
    for round_, step in enumerate(ROUND_STEP):
        frames = np.arange(0, len(recording), step)
        time_s = recording.times_s[frames]
        centres, predicted_px, radius_px, gap = predict(body, result, time_s, K)
        # Speed of each sphere in the image, pixels per second.
        speed_px = body.speed_at(result.mocap_time(time_s))[:, None] * K[0, 0] / centres[..., 2]
        apart = np.linalg.norm(predicted_px[:, :, None] - predicted_px[:, None], axis=-1)
        apart[:, np.arange(apart.shape[1]), np.arange(apart.shape[1])] = np.inf
        reach = radius_px if round_ else FIRST_SEARCH_RADII * radius_px + FIRST_SEARCH_FRAMES * speed_px * period
        search_px = np.minimum(reach, NEIGHBOUR_LIMIT * np.fmin.reduce(apart, axis=2))
        predicted_px = np.where((gap < MAX_GAP_S)[:, None, None], predicted_px, np.nan)
        found = detect(recording_path, colour, scan.image_noise, frames, predicted_px, radius_px, search_px,
                       free_radius=round_ == 0, processes=processes)
        blur_px = speed_px * scan.exposure_s[frames, None]
        use = accepted(found, predicted_px, radius_px, search_px, blur_px)
        if round_ == 0:                                   # the sphere size, from sharp and nearly full circles
            sharp = use & (found.arc_gap_deg < FULL_CIRCLE_GAP_DEG) & (blur_px < SHARP_BLUR * radius_px)
            measured = float(np.median((found.radius_px * centres[..., 2] / K[0, 0])[sharp]))
            print(f"  sphere diameter in the image {2e3 * measured:.2f} mm ({int(sharp.sum())} sharp full circles); "
                  f"nominal {2e3 * radius_m:.2f} mm")
        result = fit(body, time_s, found.centre_px, use, result, K, fit_drift=round_ == 1)
        print(f"  round {round_ + 1}: {int(use.sum())} spheres in {int(use.any(1).sum())} of {len(frames)} frames; "
              f"clock offset {result.time_offset_s:.4f} s, drift {result.time_drift * 1e3:.4f} ms/s; residual "
              f"{result.residual_px:.2f} px (median); marker shifts "
              f"{np.round(np.linalg.norm(result.marker_shift_m, axis=1) * 1e3, 2)} mm")
        # Self-check: a wrong first pose or colour shows as spheres not found where predicted.
        shown = np.isfinite(predicted_px[..., 0]).all(1) & (blur_px.max(1) <= MAX_BLUR * radius_px.min(1))
        share = use.any(1)[shown].mean() if shown.any() else 0.0
        if share < MIN_FOUND or result.residual_px > MAX_RESIDUAL * np.nanmedian(radius_px):
            raise RuntimeError(f"calibration failed its self-check (round {round_ + 1}): spheres found in "
                               f"{share * 100:.0f} % of the frames that show the tool, residual {result.residual_px:.1f} px")
        if round_ == 0 and abs(measured - radius_m) < SIZE_TRUST * radius_m:
            result.sphere_radius_m = measured
    return result, found, use
