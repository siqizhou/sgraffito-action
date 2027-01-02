"""The GTSAM side of the smoother (smoother.py): the names of the unknowns, the solver, the factors GTSAM
does not have ready-made, the two graphs (`pose_graph` for step 1, `carving_graph` for step 2), and the tip
with its uncertainty from a solved graph.

A hand-written factor is a function `error(this, values, H)`. It returns the factor's error vector at the
current `values` and, when `H` is given, fills `H[i]` with the derivative of the error by the factor's i-th
unknown (GTSAM needs those to take its steps). The functions below each build one such `error` function.
"""

from __future__ import annotations

from functools import partial

import gtsam
import numpy as np
from gtsam import Pose3

from .geometry import has_pose
from .smoother_carving import Clay, mark_at
from .trajectory import tip_frame

# GTSAM names every unknown with a key.
X = partial(gtsam.symbol, "x")                # X(k): tool pose in the canvas frame at frame k
V = partial(gtsam.symbol, "v")                # V(k): its velocity (rad/s, m/s, in the tool frame)
O = partial(gtsam.symbol, "o")                # O(j): tool frame of estimator j in the tool frame of estimator 0
TIP, TILT = gtsam.symbol("p", 0), gtsam.symbol("s", 0)    # the tip point; the tilt of the clay surface
CAUCHY = 2.3849                               # Cauchy loss scale with 95 % efficiency on Gaussian data (textbook)


def robust(model):
    """The noise model with a Cauchy loss on top, scaled for the size (RMS) of all its residuals together."""
    return gtsam.noiseModel.Robust.Create(
        gtsam.noiseModel.mEstimator.Cauchy.Create(CAUCHY * np.sqrt(model.dim())), model)


def optimize(graph, values, iterations: int, cost_tolerance: float):
    """Gauss-Newton on GTSAM's linearisation (with robust noise models: iteratively reweighted least squares),
    until the cost changes by less than the share `cost_tolerance`. Returns the improved values.
    GTSAM's own optimizer classes take the same steps but ~30x slower here, because of how they call the
    Python factors (measured: 1.8 s against 0.06 s per iteration)."""
    cost = graph.error(values)
    for _ in range(iterations):
        values = values.retract(graph.linearize(values).optimize())
        cost, before = graph.error(values), cost
        if abs(before - cost) < cost_tolerance * before:
            break
    return values


def tip_of(pose: Pose3, tip_in_tool: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The tip in the canvas frame, and its derivatives by the pose (3, 6) and by the tip point (3, 3)."""
    d_pose, d_tip = np.zeros((3, 6), order="F"), np.zeros((3, 3), order="F")     # GTSAM fills these in
    return pose.transformFrom(tip_in_tool, d_pose, d_tip), d_pose, d_tip


def measurement_error(k: int, j: int, Z_inverse: Pose3):
    """Estimator j sees the tool at (tool pose of frame k) * (its fixed offset), and measured Z there."""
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


def carving_error(k: int, centre_xy: np.ndarray, end_m: float, groove: tuple | None):
    """While carving in frame k: the height of the tip above the (slightly tilted) clay surface and, if the
    mark is known (`groove`, from `smoother_carving.mark_at`; None for an action without marks), its distance
    from the centre line: across it, and beyond where it ends (`end_m`: how exactly the end of a mark is
    known). The surface is z = tilt . (xy - centre_xy)."""
    tree, centre, across, along = groove or (None,) * 4

    def error(this, values, H):
        point, d_pose, d_tip = tip_of(values.atPose3(X(k)), values.atPoint3(TIP))
        tilt = values.atVector(TILT)
        miss = [point[2] - tilt @ (point[:2] - centre_xy)]
        rows, d_tilt = [[-tilt[0], -tilt[1], 1.0]], [centre_xy - point[:2]]     # derivatives by the tip and the tilt
        if tree is not None:
            i = tree.query(point[:2])[1]
            ahead = along[i] @ (point[:2] - centre[i])
            # Within `end_m` of the point the tip is still on the line, so only what is beyond counts.
            # (min and max rather than np.clip: same value, and this line runs ~100,000 times per fit.)
            beyond = ahead - min(max(ahead, -end_m), end_m)
            rows += [[*across[i], 0.0], [*along[i] * (beyond != 0), 0.0]]
            miss += [across[i] @ (point[:2] - centre[i]), beyond]
            d_tilt += [np.zeros(2), np.zeros(2)]
        if H is not None:
            H[0], H[1], H[2] = np.array(rows) @ d_pose, np.array(rows) @ d_tip, np.array(d_tilt)
        return np.array(miss)
    return error


def tip_at_error(k: int, rows: np.ndarray, target: np.ndarray):
    """rows . (tip of frame k in the canvas frame) - target: the tip lies on a given line or point."""
    def error(this, values, H):
        point, d_pose, d_tip = tip_of(values.atPose3(X(k)), values.atPoint3(TIP))
        if H is not None:
            H[0], H[1] = rows @ d_pose, rows @ d_tip
        return rows @ point - target
    return error


def pose_graph(times: np.ndarray, measurements: dict[str, np.ndarray], models: dict,
               acceleration: np.ndarray) -> gtsam.NonlinearFactorGraph:
    """Step 1's graph: a motion factor between neighbouring frames (white-noise acceleration of variance
    density `acceleration`, (6,): rotation, translation), and a factor per measured pose (`measurements`:
    per estimator (n, 4, 4), NaN where missing; `models`: per estimator its GTSAM noise model)."""
    graph = gtsam.NonlinearFactorGraph()
    for k in range(len(times) - 1):
        graph.add(gtsam.WnoaMotionFactorPose3(gtsam.StateData(X(k), V(k), times[k]),
                                              gtsam.StateData(X(k + 1), V(k + 1), times[k + 1]), acceleration))
    for j, (name, T) in enumerate(measurements.items()):
        for k in np.nonzero(has_pose(T))[0]:
            Z = Pose3(T[k])
            graph.add(gtsam.PriorFactorPose3(X(k), Z, robust(models[name])) if j == 0 else
                      gtsam.CustomFactor(robust(models[name]), [X(k), O(j)], measurement_error(k, j, Z.inverse())))
    return graph


def carving_graph(base, path, times, state, carver, clay: Clay) -> gtsam.NonlinearFactorGraph:
    """M step's graph: step 1's graph and the calibration, plus
    - per frame and mark it may be carving, a carving factor against that mark as it exists at that time,
      weighted by the probability of it (`state`, from `smoother_carving.carving_states`);
    - per piece of every mark, a coverage factor on the frame that carved it (`carver`): the piece lies
      on the path carved then. `path`: (n, 2) the tip per frame, current solution."""
    graph = gtsam.NonlinearFactorGraph(base)
    for k, mark in np.argwhere(state[:, 1:] > 1e-3):             # below 1 in 1000 a factor has no weight: left out
        groove = mark_at(clay, mark, times[k])
        sigmas = np.sqrt(clay.variance[:1 if groove is None else 3] / state[k, mark + 1])
        graph.add(gtsam.CustomFactor(gtsam.noiseModel.Diagonal.Sigmas(sigmas), [X(k), TIP, TILT],
                                     carving_error(k, clay.centre_xy, clay.end, groove)))
    carving = np.r_[state[:, 0] < 0.5, False]                    # the False: frame -1 and frame n are not carving
    for piece, k in zip(clay.pieces, carver):
        if k >= 0:
            back, forth = (k - 1 if carving[k - 1] else k), (k + 1 if carving[k + 1] else k)
            along = (path[forth] - path[back]) / max(np.linalg.norm(path[forth] - path[back]), 1e-9)
            ahead = (piece - path[k]) @ along
            if (ahead > 0 and forth != k) or (ahead < 0 and back != k):
                rows = np.array([[-along[1], along[0], 0.0]])    # beside the path: distance across it
            else:
                rows = np.eye(3)[:2]                             # the path ends short of it: all of the distance
            noise = robust(gtsam.noiseModel.Isotropic.Sigma(len(rows), clay.groove_sigma))
            graph.add(gtsam.CustomFactor(noise, [X(k), TIP], tip_at_error(k, rows, rows[:, :2] @ piece)))
    return graph


def tips(graph, values, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tip position per frame in the canvas frame, (n, 3), its covariance, (n, 3, 3), the covariance of
    the whole tip pose, (n, 6, 6), and that of the tool pose, (n, 6, 6), from a solved graph. The tip depends on the pose of its frame and on the
    tip point, which are correlated:
    cov = (pose part, given the tip point) + (tip point part), with the sensitivity of each pose to the tip
    point from four extra linear solves. (GTSAM's joint marginal of pose and tip point gives the same but
    takes ~45 ms per frame.)
    The pose covariance is for a small motion of the tip frame (`trajectory.tip_frame`) written in that frame,
    rotation about x, y, z (rad) first, then shift along x, y, z (m): GTSAM's order. Its position block, turned
    into the canvas frame, is the (3, 3) covariance. One thing is left out of it: a shift of the tip point also
    turns the tip frame's axes a little (by the shift over the tool length, 0.18 m).
    The tool pose covariance is the same thing for the tool frame (GTSAM's marginal of that pose)."""
    tip_in_tool = values.atPoint3(TIP)
    marginals, linear = gtsam.Marginals(graph, values), graph.linearize(values)
    tip_cov = marginals.marginalCovariance(TIP)

    def solve(tip_moved_by):
        """The linearised solution with the tip point held at a given shift."""
        pinned = gtsam.GaussianFactorGraph()
        pinned.push_back(linear)
        pinned.add(gtsam.JacobianFactor(TIP, np.eye(3), tip_moved_by, gtsam.noiseModel.Constrained.All(3)))
        return pinned.optimize()
    still, moved = solve(np.zeros(3)), [solve(axis) for axis in np.eye(3)]
    T_tool_tip = Pose3(tip_frame(tip_in_tool))
    to_tip = T_tool_tip.inverse().AdjointMap()            # a small motion of the tool frame, seen in the tip frame
    point_to_tip = np.vstack([np.zeros((3, 3)), T_tool_tip.rotation().matrix().T])      # a shift of the tip point
    tip, cov, pose_cov, tool_covs = np.empty((n, 3)), np.empty((n, 3, 3)), np.empty((n, 6, 6)), np.empty((n, 6, 6))
    for k in range(n):
        tip[k], d_pose, d_tip = tip_of(values.atPose3(X(k)), tip_in_tool)
        tool_cov = tool_covs[k] = marginals.marginalCovariance(X(k))
        pose_to_point = np.stack([m.at(X(k)) - still.at(X(k)) for m in moved], 1)      # d(pose) / d(tip point)
        # d(tip) / d(tip point), through the pose alone and in total
        through_pose = d_pose @ pose_to_point
        total = through_pose + d_tip
        cov[k] = d_pose @ tool_cov @ d_pose.T - through_pose @ tip_cov @ through_pose.T + total @ tip_cov @ total.T
        both = to_tip @ pose_to_point @ tip_cov @ point_to_tip.T                      # pose and tip point together
        pose_cov[k] = to_tip @ tool_cov @ to_tip.T + both + both.T + point_to_tip @ tip_cov @ point_to_tip.T
    return tip, cov, pose_cov, tool_covs
