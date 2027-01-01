"""The GTSAM side of the smoother (smoother.py): the names of the unknowns, the solver, the factors GTSAM
does not have ready-made, and the tip with its uncertainty from a solved graph.

A hand-written factor is a function `error(this, values, H)`. It returns the factor's error vector at the
current `values` and, when `H` is given, fills `H[i]` with the derivative of the error by the factor's i-th
unknown (GTSAM needs those to take its steps). The functions below each build one such `error` function.
"""

from __future__ import annotations

from functools import partial

import gtsam
import numpy as np
from gtsam import Pose3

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


def carving_error(k: int, centre_xy: np.ndarray, end_m: float, groove=None):
    """While carving in frame k: the height of the tip above the (slightly tilted) clay surface and, if the
    stroke's `groove` (strokes/grooves.py) is known, its distance from the centre line: across it, and beyond
    where it ends (`end_m`: how exactly the end of a mark is known). The surface is z = tilt . (xy - centre_xy)."""
    tree, centre, across, along = (groove or (None,) * 4)[:4]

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


def tips(graph, values, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Tip position per frame in the canvas frame, (n, 3), and its covariance, (n, 3, 3), from a solved
    graph. The tip depends on the pose of its frame and on the tip point, which are correlated:
    cov = (pose part, given the tip point) + (tip point part), with the sensitivity of each pose to the tip
    point from four extra linear solves. (GTSAM's joint marginal of pose and tip point gives the same but
    takes ~45 ms per frame.)"""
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
    tip, cov = np.empty((n, 3)), np.empty((n, 3, 3))
    for k in range(n):
        tip[k], d_pose, d_tip = tip_of(values.atPose3(X(k)), tip_in_tool)
        # d(tip) / d(tip point), through the pose alone and in total
        through_pose = d_pose @ np.stack([m.at(X(k)) - still.at(X(k)) for m in moved], 1)
        total = through_pose + d_tip
        cov[k] = (d_pose @ marginals.marginalCovariance(X(k)) @ d_pose.T - through_pose @ tip_cov @ through_pose.T
                  + total @ tip_cov @ total.T)
    return tip, cov
