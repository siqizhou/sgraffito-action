"""One estimate of the tool and its tip from everything that is known: a factor-graph smoother (GTSAM).

A factor graph is a list of unknowns and a list of factors. A factor is one piece of knowledge about a few
unknowns, with its uncertainty ("the pose in frame k was measured as Z, give or take sigma"). Solving the graph
finds the values that agree best with all factors at once (least squares); the marginals of the solved graph
say how uncertain each unknown still is (its covariance).

Unknowns
    per frame    the tool pose in the canvas frame (position and orientation) and its velocity
    once         the tip, as a point of the tool frame
                 the tilt of the clay surface about the middle of the work area (z = 0 is not exactly the clay)
                 per extra estimator, its tool frame in the first estimator's tool frame (a fixed pose offset)
    latent       per frame, whether the tip is carving (not solved for directly: a probability, see step 2)

What is known, each with its uncertainty (where each number comes from is in brackets)
    motion       the tool has no reason to change velocity: white-noise acceleration between frames, using the
                 real time stamps [density: from the pose streams, `stream_noise`]
    estimators   each measures the tool pose, times its offset. Gaussian core [size: from the stream's own
                 frame-to-frame jitter, `stream_noise`] with heavy tails (Cauchy loss), so a pose that disagrees
                 with everything else loses its weight by itself
    calibration  the tip is near where the tool calibration put it [SmootherConfig.tip_sigma_m]
    carving      while carving, the tip is on the clay surface [within SmootherConfig.cut_depth_m] and on the
                 centre line of a mark, neither beside it nor beyond its ends [groove spread: from the mark pixels]
    marks        every piece of every mark was carved: the carving path passes over it [same groove spread]

The last two are the two directions of comparing the canvas the trajectory would carve with the canvas that
was observed: a carved groove needs a mark under it, and a mark needs a carved groove over it.

How it is solved
    1  Motion + estimators only (Gauss-Newton on the GTSAM graph: solve a straight-line approximation of the
       problem, move there, repeat; with the Cauchy loss this is iteratively reweighted least squares). The
       robust cost has one minimum per "which estimator to believe where", so it is started once from each
       estimator and the lowest cost is kept. Pose covariances are kept too.
    2  Passes until the carving probabilities stop changing:
       E  carving probability per frame: is the tip, as step 1 places it (with its covariance and that of the
          tip point), on the surface and on a mark? Against "anywhere", with the share of carving frames inside
          and outside the stroke windows estimated along the way. Judging from step 1 rather than from the
          current solution keeps a frame from confirming its own pull towards the clay.
       M  everything together: the graph of step 1 + calibration + carving factors weighted by their
          probability + mark-coverage factors; solved for poses, tip, tilt and offsets at once.
    3  Tip position and covariance per frame from the marginals of the final graph.

Frames before the first and after the last pose measurement are not estimated (NaN).
Canvas frame: x, y along the canvas, z out of the clay. Units: metres, radians, seconds; marks in millimetres.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import gtsam
import numpy as np
from gtsam import Pose3
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from strokes.grooves import Groove, mark_lines

from . import geometry as geo
from .smoother_graph import (CAUCHY, O, TILT, TIP, V, X, carving_error, measurement_error, optimize, robust,
                             tip_at_error, tip_of, tips)


@dataclass
class SmootherConfig:
    """Settings of the smoother; the same for every recording."""
    tip_sigma_m: float = 0.005            # how well the calibration knows the tip (its refits moved it 2-5 mm)
    cut_depth_m: float = 0.001            # while carving the tip is within this of the surface (measured cut depth)
    # Solver settings.
    passes: int = 25                      # carving passes at most
    contact_tolerance: float = 0.02       # stop when no carving probability changes by more than this
    gauss_newton_iterations: int = 30
    cost_tolerance: float = 1e-4          # Gauss-Newton stops when the cost changes by less than this share


@dataclass
class Smoothed:
    """The smoother's result, for the N frames of a recording; NaN on frames that are not estimated."""
    T_canvas_tool: np.ndarray             # (N, 4, 4) tool pose, in the tool frame of the first estimator
    tip_m: np.ndarray                     # (N, 3) tip in the canvas frame
    tip_cov: np.ndarray                   # (N, 3, 3) its covariance, m^2
    contact: np.ndarray                   # (N,) probability that the tip is carving
    weights: dict[str, np.ndarray]        # per estimator (N,): 1 = measurement fully trusted, 0 = ignored or missing
    tip_in_tool_m: np.ndarray             # (3,) the tip in the tool frame
    surface_tilt: np.ndarray              # (2,) slope of the clay surface along x and y (metres per metre)...
    surface_centre_m: np.ndarray          # (2,) ...about this point of the canvas, where the surface is z = 0
    noise: dict[str, np.ndarray]          # per estimator (2,): its measurement noise, rad and m


class Clay(NamedTuple):
    """What a carving tip has to agree with."""
    grooves: dict[int, Groove]            # per stroke that left marks, its centre line (strokes/grooves.py)
    groove_sigma: float                   # spread of the mark pixels about their centre line, metres
    centre_xy: np.ndarray                 # (2,) the surface is z = tilt . (xy - centre_xy)
    variance: np.ndarray                  # (3,) of a carving tip, m^2: height, across the groove, beyond its ends


def smooth(times: np.ndarray, measurements: dict[str, np.ndarray], stroke_id: np.ndarray,
           marks: dict[int, np.ndarray], tip_in_tool_m: np.ndarray, config: SmootherConfig | None = None) -> Smoothed:
    """Estimate the tool pose, the tip and the carving probability in every frame (see the module docstring).

    times          (N,) frame times, seconds
    measurements   per estimator, (N, 4, 4) tool poses in the canvas frame, NaN where missing. Any number of
                   estimators; the result is in the tool frame of the first one
    stroke_id      (N,) the stroke whose mark is appearing in each frame, 0 if none
    marks          per stroke, (n, 2) canvas positions of its mark pixels, millimetres
    tip_in_tool_m  (3,) the tip in the tool frame, from the tool calibration
    """
    config = config or SmootherConfig()
    solver = (config.gauss_newton_iterations, config.cost_tolerance)
    names, all_frames = list(measurements), len(times)
    measured = np.nonzero(np.any([geo.has_pose(T) for T in measurements.values()], 0))[0]
    span = slice(measured[0], measured[-1] + 1)           # the frames that are estimated
    times, stroke_id = times[span], stroke_id[span]
    measurements = {name: T[span] for name, T in measurements.items()}
    n, tip0 = len(times), np.asarray(tip_in_tool_m, float)

    # Numbers measured from the recording itself. Every pose stream sees the tool's motion plus its own
    # errors, so the smallest acceleration noise among them is the nearest to the motion's.
    noise = {name: stream_noise(times, T) for name, T in measurements.items()}
    models = {name: gtsam.noiseModel.Diagonal.Sigmas(np.repeat(noise[name][0], 3)) for name in names}
    acceleration = np.repeat(np.min([noise[name][1] for name in names], 0), 3) ** 2
    grooves, groove_sigma = mark_lines(marks)

    # 1. Motion + estimators: started from each estimator, lowest cost kept.
    offsets = _first_offsets(measurements)
    base = _pose_graph(times, measurements, models, acceleration)
    values = min((optimize(base, _start(measurements, offsets, first), *solver) for first in names), key=base.error)
    marginals = gtsam.Marginals(base, values)
    free_pose = [values.atPose3(X(k)) for k in range(n)]
    free_cov = np.stack([marginals.marginalCovariance(X(k)) for k in range(n)])

    # 2. Carving: the tip point and the surface tilt join the unknowns; E and M passes.
    centre_xy = np.median([pose.transformFrom(tip0)[:2] for pose in free_pose], 0)   # the middle of the work area
    clay = Clay(grooves, groove_sigma, centre_xy, np.array([config.cut_depth_m, groove_sigma, groove_sigma]) ** 2)
    candidates = _candidate_strokes(times, stroke_id)
    values.insert(TIP, tip0)
    values.insert(TILT, np.zeros(2))
    base.add(gtsam.PriorFactorPoint3(TIP, tip0, gtsam.noiseModel.Isotropic.Sigma(3, config.tip_sigma_m)))
    base.add(gtsam.PriorFactorVector(TILT, np.zeros(2), gtsam.noiseModel.Isotropic.Sigma(2, 0.1)))  # weak: keeps it set
    inside = stroke_id > 0                                # frames inside a stroke window
    prior, contact, tip_cov, graph = np.full(n, 0.5), np.zeros(n), config.tip_sigma_m ** 2 * np.eye(3), base
    for _ in range(config.passes):
        tip_in_tool, tilt = values.atPoint3(TIP), values.atVector(TILT)
        tip, cov = _free_tips(free_pose, free_cov, tip_in_tool, tip_cov)
        stroke = _carved_stroke(tip[:, :2], candidates, grooves)
        before, contact = contact, _carving_probability(tip, cov, stroke, tilt, prior, clay)            # E
        share = np.where(inside, contact[inside].mean() if inside.any() else 0, contact[~inside].mean())
        prior = np.clip(share, 1e-3, 1 - 1e-3)
        path = np.array([values.atPose3(X(k)).transformFrom(tip_in_tool)[:2] for k in range(n)])
        graph = _carving_graph(base, path, contact, stroke, clay)                                       # M
        values = optimize(graph, values, *solver)
        tip_cov = gtsam.Marginals(graph, values).marginalCovariance(TIP)
        if np.abs(contact - before).max() < config.contact_tolerance:
            break

    # 3. Results, put back on all frames of the recording.
    tip, cov = tips(graph, values, n)
    weights = _weights(values, measurements, models)
    T = np.stack([values.atPose3(X(k)).matrix() for k in range(n)])
    return Smoothed(_pad(T, span, all_frames), _pad(tip, span, all_frames), _pad(cov, span, all_frames),
                    _pad(contact, span, all_frames, 0.0),
                    {name: _pad(weight, span, all_frames, 0.0) for name, weight in weights.items()},
                    values.atPoint3(TIP), values.atVector(TILT), centre_xy, {name: noise[name][0] for name in names})


def stream_noise(times: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """White measurement noise (rad, m) and acceleration noise density (rad, m per s^2 per sqrt(Hz)) of one
    pose stream, from how much it zigzags: the second difference x[k-h] - 2 x[k] + x[k+h] has variance
    6 sigma^2 from white noise at any spacing h, plus (2/3) q^2 (h dt)^3 from white-noise acceleration.
    Two spacings (1 and 2 frames, evenly spaced triples only) give both. Spreads are measured robustly:
    1.4826 x the median absolute value (MAD), which outliers do not inflate."""
    rotation = Rotation.from_matrix(np.where(np.isfinite(T[:, :1, :1]), T[:, :3, :3], np.eye(3)))
    dt = np.median(np.diff(times))
    variance = []
    for h in (1, 2):
        a, b, c = slice(0, -2 * h), slice(h, -h), slice(2 * h, None)
        even = np.isfinite(T[a, 0, 0] + T[b, 0, 0] + T[c, 0, 0]) \
            & (np.abs(times[c] - times[b] - h * dt) < 0.1 * dt) & (np.abs(times[b] - times[a] - h * dt) < 0.1 * dt)
        turn = ((rotation[b].inv() * rotation[c]).as_rotvec() - (rotation[a].inv() * rotation[b]).as_rotvec())[even]
        shift = (T[c, :3, 3] - 2 * T[b, :3, 3] + T[a, :3, 3])[even]
        variance.append([(1.4826 * np.median(np.abs(d))) ** 2 for d in (turn, shift)])
    one, two = np.array(variance)
    q = np.sqrt(np.maximum(two - one, 0) / (7 * (2 / 3) * dt ** 3))
    sigma = np.sqrt(np.maximum(one - (two - one) / 7, 0.1 * one) / 6)
    return sigma, q


# ---- step 1: motion + estimators --------------------------------------------------------------------

def _first_offsets(measurements: dict[str, np.ndarray]) -> dict[str, Pose3]:
    """First guess of each extra estimator's tool frame in the first estimator's: their typical difference."""
    (_, T_first), *others = measurements.items()
    offsets = {}
    for name, T in others:
        both = geo.has_pose(T_first) & geo.has_pose(T)
        D = np.linalg.inv(T_first[both]) @ T[both]
        offsets[name] = Pose3(geo.make_pose(Rotation.from_matrix(D[:, :3, :3]).mean().as_matrix(),
                                            np.median(D[:, :3, 3], 0)))
    return offsets


def _pose_graph(times, measurements, models, acceleration) -> gtsam.NonlinearFactorGraph:
    """Step 1's graph: a motion factor between neighbouring frames, and a factor per measured pose."""
    graph = gtsam.NonlinearFactorGraph()
    for k in range(len(times) - 1):
        graph.add(gtsam.WnoaMotionFactorPose3(gtsam.StateData(X(k), V(k), times[k]),
                                              gtsam.StateData(X(k + 1), V(k + 1), times[k + 1]), acceleration))
    for j, (name, T) in enumerate(measurements.items()):
        for k in np.nonzero(geo.has_pose(T))[0]:
            Z = Pose3(T[k])
            graph.add(gtsam.PriorFactorPose3(X(k), Z, robust(models[name])) if j == 0 else
                      gtsam.CustomFactor(robust(models[name]), [X(k), O(j)], measurement_error(k, j, Z.inverse())))
    return graph


def _start(measurements, offsets, first: str) -> gtsam.Values:
    """Starting values: every frame at the nearest measured pose, estimator `first` preferred; no velocity."""
    names = list(measurements)
    seen = {name: geo.has_pose(T) for name, T in measurements.items()}
    measured = np.nonzero(np.any(list(seen.values()), 0))[0]
    values = gtsam.Values()
    for k in range(len(seen[first])):
        nearest = measured[np.abs(measured - k).argmin()]
        name = first if seen[first][nearest] else next(name for name in names if seen[name][nearest])
        pose = Pose3(measurements[name][nearest])
        values.insert(X(k), pose if name == names[0] else pose.compose(offsets[name].inverse()))
        values.insert(V(k), np.zeros(6))
    for j, name in enumerate(names[1:], 1):
        values.insert(O(j), offsets[name])
    return values


# ---- step 2: carving --------------------------------------------------------------------------------

def _free_tips(free_pose, free_cov, tip_in_tool, tip_cov) -> tuple[np.ndarray, np.ndarray]:
    """Where step 1 puts the tip in every frame, (n, 3), and how uncertain that is, (n, 3, 3): the
    uncertainty of the pose and that of the tip point, each carried over to the tip."""
    tip, cov = np.empty((len(free_pose), 3)), np.empty((len(free_pose), 3, 3))
    for k, pose in enumerate(free_pose):
        tip[k], d_pose, d_tip = tip_of(pose, tip_in_tool)
        cov[k] = d_pose @ free_cov[k] @ d_pose.T + d_tip @ tip_cov @ d_tip.T
    return tip, cov


def _candidate_strokes(times, stroke_id) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per frame, the strokes it could be carving: the one whose window it is in or that ended last, the
    one whose window comes next, and the one whose window is nearest in time."""
    n, in_window = len(times), np.nonzero(stroke_id > 0)[0]
    if not len(in_window):
        return (np.zeros(n, int),) * 3
    at = lambda position: stroke_id[in_window[np.clip(position, 0, len(in_window) - 1)]]
    last = at(np.searchsorted(in_window, np.arange(n), "right") - 1)
    following = at(np.searchsorted(in_window, np.arange(n), "left"))
    by_time = stroke_id[in_window[np.abs(times[in_window][:, None] - times[None]).argmin(0)]]
    return last, following, by_time


def _carved_stroke(tip_xy, candidates, grooves) -> np.ndarray:
    """Per frame, the stroke the tip would be carving. Stroke windows start late (the hand hides the
    fresh mark), so of the last and the next stroke it is the one whose groove is nearer to the tip;
    if either of them left no marks, the stroke nearest in time."""
    last, following, by_time = candidates
    to_groove = {index: groove.tree.query(tip_xy)[0] for index, groove in grooves.items()}
    distance = lambda strokes: np.array([to_groove[s][k] if s in to_groove else np.inf for k, s in enumerate(strokes)])
    both_marked = np.isin(last, list(grooves)) & np.isin(following, list(grooves))
    return np.where(both_marked, np.where(distance(last) <= distance(following), last, following), by_time)


def _carving_probability(tip, cov, stroke, tilt, prior, clay: Clay) -> np.ndarray:
    """E step: per frame, the probability that the tip is carving, given where step 1 puts it (`tip`, `cov`).
    A carving tip misses "on the surface, on the centre line of its stroke's groove, not beyond its ends" only
    by `clay.variance` plus its own uncertainty; a tip that is not carving can be anywhere in the range seen.
    `prior`: (n,) probability of carving before looking at the tip."""
    n, marked = len(tip), np.isin(stroke, list(clay.grooves))
    miss, rows = np.zeros((n, 3)), np.zeros((n, 3, 3))            # the three misses, and their derivatives by the tip
    miss[:, 0] = tip[:, 2] - (tip[:, :2] - clay.centre_xy) @ tilt
    rows[:, 0] = [-tilt[0], -tilt[1], 1.0]
    for index, (tree, centre, across, along) in clay.grooves.items():
        frames = np.nonzero(stroke == index)[0]
        i = tree.query(tip[frames, :2])[1]
        ahead = ((tip[frames, :2] - centre[i]) * along[i]).sum(1)
        miss[frames, 1] = ((tip[frames, :2] - centre[i]) * across[i]).sum(1)
        miss[frames, 2] = ahead - np.clip(ahead, -clay.groove_sigma, clay.groove_sigma)
        rows[frames, 1, :2], rows[frames, 2, :2] = across[i], along[i]
    on, off = prior.copy(), 1 - prior
    for use, d in ((marked, 3), (~marked, 1)):         # without marks to go by, the height alone
        if use.any():
            S = (rows[use] @ cov[use] @ rows[use].transpose(0, 2, 1))[:, :d, :d] + np.diag(clay.variance[:d])
            on[use] *= np.exp(-0.5 * np.einsum("ni,nij,nj->n", miss[use, :d], np.linalg.inv(S), miss[use, :d])) \
                / np.sqrt((2 * np.pi) ** d * np.linalg.det(S))
            off[use] /= np.prod(np.ptp(miss[use, :d], axis=0))
    return on / (on + off)


def _carving_graph(base, path, contact, stroke, clay: Clay) -> gtsam.NonlinearFactorGraph:
    """M step's graph: step 1's graph and the calibration, plus
    - per frame that may be carving, a carving factor, weighted by its probability `contact`;
    - per piece of every groove (one piece per groove sigma), a coverage factor on the carving frame whose
      tip is nearest: the piece lies on the carved path. `path`: (n, 2) the tip per frame, current solution."""
    graph = gtsam.NonlinearFactorGraph(base)
    for k in np.nonzero(contact > 1e-3)[0]:
        groove = clay.grooves.get(stroke[k])
        sigmas = np.sqrt(clay.variance[:1 if groove is None else 3] / contact[k])
        graph.add(gtsam.CustomFactor(gtsam.noiseModel.Diagonal.Sigmas(sigmas), [X(k), TIP, TILT],
                                     carving_error(k, clay.centre_xy, clay.groove_sigma, groove)))
    for index, groove in clay.grooves.items():
        frames = np.nonzero((stroke == index) & (contact > 0.5))[0]
        if len(frames) < 2:
            continue
        pieces = np.unique(np.round(groove.centre / clay.groove_sigma), axis=0) * clay.groove_sigma
        for piece, k in zip(pieces, frames[cKDTree(path[frames]).query(pieces)[1]]):
            back, forth = (k - 1 if k - 1 in frames else k), (k + 1 if k + 1 in frames else k)
            along = (path[forth] - path[back]) / max(np.linalg.norm(path[forth] - path[back]), 1e-9)
            ahead = (piece - path[k]) @ along
            if (ahead > 0 and forth != k) or (ahead < 0 and back != k):
                rows = np.array([[-along[1], along[0], 0.0]])    # beside the path: distance across it
            else:
                rows = np.eye(3)[:2]                             # the path ends short of it: all of the distance
            noise = robust(gtsam.noiseModel.Isotropic.Sigma(len(rows), clay.groove_sigma))
            graph.add(gtsam.CustomFactor(noise, [X(k), TIP], tip_at_error(k, rows, rows[:, :2] @ piece)))
    return graph


# ---- step 3: results --------------------------------------------------------------------------------

def _weights(values, measurements, models) -> dict[str, np.ndarray]:
    """Per estimator, (n,) how much each of its measurements counted in the end: the Cauchy weight of its
    residual, 1 = fully trusted, towards 0 = ignored; 0 where there is no measurement."""
    weights = {}
    for j, (name, T) in enumerate(measurements.items()):
        weights[name] = np.zeros(len(T))
        for k in np.nonzero(geo.has_pose(T))[0]:
            predicted = values.atPose3(X(k)) if j == 0 else values.atPose3(X(k)).compose(values.atPose3(O(j)))
            r = models[name].whiten(Pose3(T[k]).localCoordinates(predicted))
            weights[name][k] = 1 / (1 + (r @ r) / (6 * CAUCHY ** 2))
    return weights


def _pad(values: np.ndarray, span: slice, frames: int, fill: float = np.nan) -> np.ndarray:
    """Back to all frames of the recording: `fill` outside the estimated span."""
    out = np.full((frames,) + values.shape[1:], fill)
    out[span] = values
    return out
