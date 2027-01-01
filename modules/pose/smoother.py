"""One estimate of the tool and its tip from everything that is known: a factor-graph smoother (GTSAM).

Unknowns
    per frame    the tool pose in the canvas frame (SE(3)) and its velocity
    once         the tip, as a point of the tool frame
                 the tilt of the clay surface about the middle of the work area (z = 0 is not exactly the clay)
                 per extra estimator, its tool frame in the first estimator's tool frame (a fixed SE(3) offset)
    latent       per frame, whether the tip is carving

What is known, each with its uncertainty (where each number comes from is in brackets)
    motion       the tool has no reason to change velocity: white-noise acceleration between frames, using the
                 real time stamps [density: from the pose streams, `stream_noise`]
    estimators   each measures the tool pose, times its offset. Gaussian core [size: from the stream's own
                 frame-to-frame jitter, `stream_noise`] with heavy tails (Cauchy loss), so a pose that disagrees
                 with everything else loses its weight by itself
    calibration  the tip is near where the tool calibration put it [config.tip_in_tool_m, tip_sigma_m]
    carving      while carving, the tip is on the clay surface [within config.cut_depth_m] and on the centre
                 line of a mark, neither beside it nor beyond its ends [groove spread: from the mark pixels]
    marks        every piece of every mark was carved: the carving path passes over it [same groove spread]

The last two are the two directions of comparing the canvas the trajectory would carve with the canvas that
was observed: a carved groove needs a mark under it, and a mark needs a carved groove over it.

How it is solved
    1  Motion + estimators only (Gauss-Newton on the GTSAM graph; with the Cauchy loss this is iteratively
       reweighted least squares). The robust cost has one minimum per "which estimator to believe where", so it
       is started once from each estimator and the lowest cost is kept. Pose covariances are kept too.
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

from dataclasses import dataclass, field

import gtsam
import numpy as np
from gtsam import Pose3
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

X = lambda k: gtsam.symbol("x", k)            # tool pose in the canvas frame, frame k
V = lambda k: gtsam.symbol("v", k)            # its velocity (rad/s, m/s, tool frame)
O = lambda j: gtsam.symbol("o", j)            # tool frame of estimator j in the tool frame of estimator 0
TIP, TILT = gtsam.symbol("p", 0), gtsam.symbol("s", 0)
CAUCHY = 2.3849                               # Cauchy loss scale with 95 % efficiency on Gaussian data (textbook)


@dataclass
class SmootherConfig:
    tip_in_tool_m: np.ndarray             # the tip in the tool frame, from the tool calibration
    tip_sigma_m: float = 0.005            # how well the calibration knows it (its refits moved it 2-5 mm)
    cut_depth_m: float = 0.001            # while carving the tip is within this of the surface (measured cut depth)
    # Solver settings.
    passes: int = 25                      # carving passes at most
    contact_tolerance: float = 0.02       # stop when no carving probability changes by more than this
    gauss_newton_iterations: int = 30
    cost_tolerance: float = 1e-4          # Gauss-Newton stops when the cost changes by less than this share


@dataclass
class Smoothed:
    T_canvas_tool: np.ndarray             # (N, 4, 4) tool pose, in the tool frame of the first estimator
    tip_m: np.ndarray                     # (N, 3) tip in the canvas frame
    tip_cov: np.ndarray                   # (N, 3, 3) its covariance, m^2
    contact: np.ndarray                   # (N,) probability that the tip is carving
    weights: dict[str, np.ndarray]        # per estimator (N,): 1 = measurement fully trusted, 0 = ignored or missing
    tip_in_tool_m: np.ndarray             # (3,) the tip in the tool frame
    params: dict = field(default_factory=dict)   # every number estimated from the recording


def smooth(times: np.ndarray, measurements: dict[str, np.ndarray], stroke_id: np.ndarray,
           marks: dict[int, np.ndarray], config: SmootherConfig, params: dict | None = None) -> Smoothed:
    """`measurements`: per estimator, (N, 4, 4) tool poses in the canvas frame, NaN where missing (any number
    of estimators; the first one's tool frame is the one the result is in).
    `stroke_id`: per frame, the stroke whose mark is appearing, 0 if none. `marks`: per stroke, (n, 2) canvas
    positions of its mark pixels in millimetres. `params`: noise numbers from another recording of the same
    setup (`Smoothed.params`), to use instead of estimating them here."""
    names = list(measurements)
    measured = np.nonzero(np.any([np.isfinite(T[:, 0, 0]) for T in measurements.values()], 0))[0]
    span = slice(measured[0], measured[-1] + 1)
    times, stroke_id, all_frames = times[span], stroke_id[span], len(times)
    measurements = {name: T[span] for name, T in measurements.items()}
    n, tip0 = len(times), np.asarray(config.tip_in_tool_m, float)
    seen = {name: np.isfinite(T[:, 0, 0]) for name, T in measurements.items()}

    # ---- numbers from the recording ------------------------------------------------------------------
    est = dict(params or {})
    if not params:
        noise = {name: stream_noise(times, T) for name, T in measurements.items()}
        est["sigma"] = {name: noise[name][0].tolist() for name in names}              # rad, m per estimator
        est["q"] = np.min([noise[name][1] for name in names], 0).tolist()             # every stream sees the motion
    lines, groove_sigma = mark_lines(marks)                                           # plus its own errors: take the least
    est["mark_sigma"] = groove_sigma
    acceleration = np.repeat(est["q"], 3) ** 2
    models = {name: gtsam.noiseModel.Diagonal.Sigmas(np.repeat(est["sigma"][name], 3)) for name in names}
    cauchy = lambda model: gtsam.noiseModel.Robust.Create(                            # on the RMS of the residuals
        gtsam.noiseModel.mEstimator.Cauchy.Create(CAUCHY * np.sqrt(model.dim())), model)
    offset0 = {}                                       # first guess of each estimator's offset: its typical difference
    for name in names[1:]:
        both = seen[names[0]] & seen[name]
        D = np.linalg.inv(measurements[names[0]][both]) @ measurements[name][both]
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = Rotation.from_matrix(D[:, :3, :3]).mean().as_matrix(), np.median(D[:, :3, 3], 0)
        offset0[name] = Pose3(T)

    # ---- 1. motion + estimators ----------------------------------------------------------------------
    base = gtsam.NonlinearFactorGraph()
    for k in range(n - 1):
        base.add(gtsam.WnoaMotionFactorPose3(gtsam.StateData(X(k), V(k), times[k]),
                                             gtsam.StateData(X(k + 1), V(k + 1), times[k + 1]), acceleration))
    for j, name in enumerate(names):
        for k in np.nonzero(seen[name])[0]:
            Z = Pose3(measurements[name][k])
            base.add(gtsam.PriorFactorPose3(X(k), Z, cauchy(models[name])) if j == 0 else
                     gtsam.CustomFactor(cauchy(models[name]), [X(k), O(j)], _measurement(k, j, Z.inverse())))

    def start(first):
        """Every frame at the nearest measured pose, estimator `first` preferred."""
        values = gtsam.Values()
        for k in range(n):
            nearest = measured[np.abs(measured - span.start - k).argmin()] - span.start
            name = first if seen[first][nearest] else next(name for name in names if seen[name][nearest])
            pose = Pose3(measurements[name][nearest])
            values.insert(X(k), pose if name == names[0] else pose.compose(offset0[name].inverse()))
            values.insert(V(k), np.zeros(6))
        for j, name in enumerate(names[1:], 1):
            values.insert(O(j), offset0[name])
        return values

    values = min((_optimize(base, start(name), config) for name in names), key=base.error)
    marginals = gtsam.Marginals(base, values)
    free_pose = [values.atPose3(X(k)) for k in range(n)]
    free_cov = np.stack([marginals.marginalCovariance(X(k)) for k in range(n)])
    free_tip = np.array([pose.transformFrom(tip0) for pose in free_pose])

    # ---- 2. carving: tip, surface tilt, contact ------------------------------------------------------
    centre_xy = np.median(free_tip[:, :2], 0)          # the surface tilts about the middle of the work area
    # Which stroke a frame could be carving: the one whose window it is in or that ended last, or the next.
    # Windows start late (the hand hides the fresh mark), so where both have marks the nearer mark decides.
    in_window = np.nonzero(stroke_id > 0)[0]
    if len(in_window):
        pick = lambda side, limit: stroke_id[in_window[np.clip(np.searchsorted(in_window, np.arange(n), side) - limit, 0, len(in_window) - 1)]]
        last, following = pick("right", 1), pick("left", 0)
        by_time = stroke_id[in_window[np.abs(times[in_window][:, None] - times[None]).argmin(0)]]
    else:
        last = following = by_time = np.zeros(n, int)
    both_marked = np.isin(last, list(lines)) & np.isin(following, list(lines))

    values.insert(TIP, tip0)
    values.insert(TILT, np.zeros(2))
    base.add(gtsam.PriorFactorPoint3(TIP, tip0, gtsam.noiseModel.Isotropic.Sigma(3, config.tip_sigma_m)))
    base.add(gtsam.PriorFactorVector(TILT, np.zeros(2), gtsam.noiseModel.Isotropic.Sigma(2, 0.1)))   # weak: keeps it defined
    carving_var = np.array([config.cut_depth_m, groove_sigma, groove_sigma]) ** 2     # height, across, beyond the end
    prior, contact, tip_cov, graph = np.full(n, 0.5), np.zeros(n), config.tip_sigma_m ** 2 * np.eye(3), base
    for passes in range(1, config.passes + 1):
        # E: where step 1 puts the tip, and how far that is from "on the surface, on a mark".
        tip_in_tool, tilt = values.atPoint3(TIP), values.atVector(TILT)
        tip, cov = np.empty((n, 3)), np.empty((n, 3, 3))
        for k, pose in enumerate(free_pose):
            Hp, Ht = np.zeros((3, 6), order="F"), np.zeros((3, 3), order="F")
            tip[k] = pose.transformFrom(tip_in_tool, Hp, Ht)
            cov[k] = Hp @ free_cov[k] @ Hp.T + Ht @ tip_cov @ Ht.T
        to_line = {index: line[0].query(tip[:, :2])[0] for index, line in lines.items()}
        distance = lambda strokes: np.array([to_line[s][k] if s in to_line else np.inf for k, s in enumerate(strokes)])
        stroke = np.where(both_marked, np.where(distance(last) <= distance(following), last, following), by_time)
        marked = np.isin(stroke, list(lines))
        rows, miss = np.zeros((n, 3, 3)), np.zeros((n, 3))
        rows[:, 0] = [-tilt[0], -tilt[1], 1.0]
        miss[:, 0] = tip[:, 2] - (tip[:, :2] - centre_xy) @ tilt
        for index, (tree, centre, across, along) in lines.items():
            frames = np.nonzero(stroke == index)[0]
            i = tree.query(tip[frames, :2])[1]
            ahead = ((tip[frames, :2] - centre[i]) * along[i]).sum(1)
            miss[frames, 1] = ((tip[frames, :2] - centre[i]) * across[i]).sum(1)
            miss[frames, 2] = ahead - np.clip(ahead, -groove_sigma, groove_sigma)
            rows[frames, 1, :2], rows[frames, 2, :2] = across[i], along[i]
        on, off = prior.copy(), 1 - prior
        for use, d in ((marked, 3), (~marked, 1)):     # without marks to go by, the height alone
            if use.any():
                S = (rows[use] @ cov[use] @ rows[use].transpose(0, 2, 1))[:, :d, :d] + np.diag(carving_var[:d])
                on[use] *= np.exp(-0.5 * np.einsum("ni,nij,nj->n", miss[use, :d], np.linalg.inv(S), miss[use, :d])) \
                    / np.sqrt((2 * np.pi) ** d * np.linalg.det(S))
                off[use] /= np.prod(np.ptp(miss[use, :d], axis=0))     # not carving: anywhere in the range seen
        before, contact = contact, on / (on + off)
        inside = stroke_id > 0                         # share of carving frames inside / outside the stroke windows
        prior = np.clip(np.where(inside, contact[inside].mean() if inside.any() else 0, contact[~inside].mean()), 1e-3, 1 - 1e-3)

        # M: carving factors by their probability, mark-coverage factors, then everything together.
        graph = gtsam.NonlinearFactorGraph(base)
        for k in np.nonzero(contact > 1e-3)[0]:
            d = 3 if marked[k] else 1
            graph.add(gtsam.CustomFactor(gtsam.noiseModel.Diagonal.Sigmas(np.sqrt(carving_var[:d] / contact[k])),
                                         [X(k), TIP, TILT], _carving(k, centre_xy, groove_sigma, *(lines[stroke[k]] if marked[k] else ()))))
        path = np.array([values.atPose3(X(k)).transformFrom(tip_in_tool)[:2] for k in range(n)])
        for index, (_, centre, _, _) in lines.items():
            frames = np.nonzero((stroke == index) & (contact > 0.5))[0]
            if len(frames) < 2:
                continue
            pieces = np.unique(np.round(centre / groove_sigma), axis=0) * groove_sigma    # one piece per groove sigma
            for piece, k in zip(pieces, frames[cKDTree(path[frames]).query(pieces)[1]]):
                back, forth = (k - 1 if k - 1 in frames else k), (k + 1 if k + 1 in frames else k)
                along = (path[forth] - path[back]) / max(np.linalg.norm(path[forth] - path[back]), 1e-9)
                ahead = (piece - path[k]) @ along
                if (ahead > 0 and forth != k) or (ahead < 0 and back != k):
                    rows_k = np.array([[-along[1], along[0], 0.0]])      # beside the path: distance across it
                else:
                    rows_k = np.eye(3)[:2]                               # the path ends short of it: all of the distance
                graph.add(gtsam.CustomFactor(cauchy(gtsam.noiseModel.Isotropic.Sigma(len(rows_k), groove_sigma)),
                                             [X(k), TIP], _tip_at(k, rows_k, rows_k[:, :2] @ piece)))
        values = _optimize(graph, values, config)
        tip_cov = gtsam.Marginals(graph, values).marginalCovariance(TIP)
        if np.abs(contact - before).max() < config.contact_tolerance:
            break

    # ---- 3. results ------------------------------------------------------------------------------------
    tip, cov = _tips(graph, values, n)
    weights = {}
    for j, name in enumerate(names):
        weights[name] = np.zeros(n)
        for k in np.nonzero(seen[name])[0]:
            predicted = values.atPose3(X(k)) if j == 0 else values.atPose3(X(k)).compose(values.atPose3(O(j)))
            r = models[name].whiten(Pose3(measurements[name][k]).localCoordinates(predicted))
            weights[name][k] = 1 / (1 + (r @ r) / (6 * CAUCHY ** 2))
    est.update(surface_tilt=values.atVector(TILT).tolist(), surface_centre_m=centre_xy.tolist(),
               contact_prior=[float(prior[inside].max(initial=0)), float(prior[~inside].max(initial=0))],
               offsets={names[j]: Pose3.Logmap(values.atPose3(O(j))).tolist() for j in range(1, len(names))},
               tip_sigma_mm=(np.sqrt(np.diag(tip_cov)) * 1e3).tolist(), passes=passes,
               free_tip_m=_pad(np.array([pose.transformFrom(values.atPoint3(TIP)) for pose in free_pose]), span, all_frames))
    T = np.stack([values.atPose3(X(k)).matrix() for k in range(n)])
    return Smoothed(_pad(T, span, all_frames), _pad(tip, span, all_frames), _pad(cov, span, all_frames),
                    _pad(contact, span, all_frames, 0.0), {name: _pad(w, span, all_frames, 0.0) for name, w in weights.items()},
                    values.atPoint3(TIP), est)


def stream_noise(times: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """White measurement noise (rad, m) and acceleration noise density (rad, m per s^2 per sqrt(Hz)) of one
    pose stream, from how much it zigzags: the second difference x[k-h] - 2 x[k] + x[k+h] has variance
    6 sigma^2 from white noise at any spacing h, plus (2/3) q^2 (h dt)^3 from white-noise acceleration.
    Two spacings (1 and 2 frames, evenly spaced triples only) give both; robust scale (MAD) throughout."""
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


def mark_lines(marks: dict[int, np.ndarray], shifts: int = 5) -> tuple[dict, float]:
    """Per stroke, the centre line of its groove as a dense set of points: (KD-tree, points, direction across
    the groove at each, direction along it).
    Mark pixels are moved to the mean of the pixels around them a few times (mean shift), which collects them
    on the centre line. "Around" is one groove width, itself measured: a uniform band of width w has standard
    deviation w / sqrt(12) across. Also returns that standard deviation (metres), over all strokes."""
    lines, spreads = {}, []
    for index, points in marks.items():
        if len(points) < 3:
            continue
        points = points * 1e-3
        tree = cKDTree(points)
        radius = np.sqrt(12 * np.linalg.eigvalsh(np.cov(points.T))[0])      # first guess of the width: the whole stroke's
        for _ in range(2):
            centre = points.copy()
            for _ in range(shifts):
                centre = np.array([points[members].mean(0) for members in tree.query_ball_point(centre, radius)])
            across, spread = np.empty_like(points), np.empty(len(points))
            for i, members in enumerate(tree.query_ball_point(centre, radius)):
                s, vt = np.linalg.svd(points[members] - centre[i], full_matrices=False)[1:]
                across[i], spread[i] = vt[-1], s[-1] / np.sqrt(len(members))
            radius = np.sqrt(12) * np.median(spread)
        lines[index] = (cKDTree(centre), centre, across, across[:, ::-1] * [-1, 1])
        spreads.append(spread)
    return lines, (float(np.median(np.concatenate(spreads))) if spreads else np.nan)


def _optimize(graph, values, config):
    """Gauss-Newton on GTSAM's linearisation (with robust noise models: iteratively reweighted least squares).
    GTSAM's own optimizer classes take the same steps but ~30x slower here, because of how they call the
    Python factors (measured: 1.8 s against 0.06 s per iteration)."""
    cost = graph.error(values)
    for _ in range(config.gauss_newton_iterations):
        values = values.retract(graph.linearize(values).optimize())
        cost, before = graph.error(values), cost
        if abs(before - cost) < config.cost_tolerance * before:
            break
    return values


def _measurement(k, j, Z_inverse):
    """Estimator j sees the tool at (tool pose) * (its fixed offset)."""
    def error(this, values, H):
        offset = values.atPose3(O(j))
        difference = Z_inverse.compose(values.atPose3(X(k)).compose(offset))
        if H is None:
            return Pose3.Logmap(difference)
        J = np.zeros((6, 6), order="F")
        e = Pose3.Logmap(difference, J)
        H[0], H[1] = J @ offset.inverse().AdjointMap(), J
        return e
    return error


def _tip_at(k, rows, target):
    """rows . (tip of frame k in the canvas frame) - target."""
    def error(this, values, H):
        Hp, Ht = np.zeros((3, 6), order="F"), np.zeros((3, 3), order="F")
        point = values.atPose3(X(k)).transformFrom(values.atPoint3(TIP), Hp, Ht)
        if H is not None:
            H[0], H[1] = rows @ Hp, rows @ Ht
        return rows @ point - target
    return error


def _carving(k, centre_xy, groove_sigma, tree=None, centre=None, across=None, along=None):
    """While carving: height of the tip above the (slightly tilted) clay surface and, where the marks are
    known, its distance from the groove's centre line: across it, and beyond where it ends."""
    def error(this, values, H):
        Hp, Ht = np.zeros((3, 6), order="F"), np.zeros((3, 3), order="F")
        point = values.atPose3(X(k)).transformFrom(values.atPoint3(TIP), Hp, Ht)
        tilt = values.atVector(TILT)
        rows, miss, d_tilt = [[-tilt[0], -tilt[1], 1.0]], [point[2] - tilt @ (point[:2] - centre_xy)], [centre_xy - point[:2]]
        if tree is not None:
            i = tree.query(point[:2])[1]
            ahead = along[i] @ (point[:2] - centre[i])
            beyond = ahead - np.clip(ahead, -groove_sigma, groove_sigma)    # the next point of the line is nearer than this
            rows += [[*across[i], 0.0], [*along[i] * (beyond != 0), 0.0]]
            miss += [across[i] @ (point[:2] - centre[i]), beyond]
            d_tilt += [np.zeros(2), np.zeros(2)]
        if H is not None:
            H[0], H[1], H[2] = np.array(rows) @ Hp, np.array(rows) @ Ht, np.array(d_tilt)
        return np.array(miss)
    return error


def _tips(graph, values, n):
    """Tip position per frame in the canvas frame, and its covariance. The tip depends on the pose of its
    frame and on the tip point, which are correlated: cov = (pose part, given the tip point) + (tip point
    part), with the sensitivity of each pose to the tip point from four extra linear solves. (GTSAM's joint
    marginal of pose and tip point gives the same but takes ~45 ms per frame.)"""
    tip_in_tool = values.atPoint3(TIP)
    marginals, linear = gtsam.Marginals(graph, values), graph.linearize(values)
    tip_cov = marginals.marginalCovariance(TIP)

    def solve(tip_moved_by):
        pinned = gtsam.GaussianFactorGraph()
        pinned.push_back(linear)
        pinned.add(gtsam.JacobianFactor(TIP, np.eye(3), tip_moved_by, gtsam.noiseModel.Constrained.All(3)))
        return pinned.optimize()
    still, moved = solve(np.zeros(3)), [solve(axis) for axis in np.eye(3)]
    tip, cov = np.empty((n, 3)), np.empty((n, 3, 3))
    for k in range(n):
        Hp, Ht = np.zeros((3, 6), order="F"), np.zeros((3, 3), order="F")
        tip[k] = values.atPose3(X(k)).transformFrom(tip_in_tool, Hp, Ht)
        through_pose = Hp @ np.stack([m.at(X(k)) - still.at(X(k)) for m in moved], 1)      # d(tip) / d(tip point) via the pose
        total = through_pose + Ht
        cov[k] = Hp @ marginals.marginalCovariance(X(k)) @ Hp.T - through_pose @ tip_cov @ through_pose.T + total @ tip_cov @ total.T
    return tip, cov


def _pad(values, span, frames, fill=np.nan):
    """Back to all frames of the recording: `fill` outside the estimated span."""
    out = np.full((frames,) + values.shape[1:], fill)
    out[span] = values
    return out
