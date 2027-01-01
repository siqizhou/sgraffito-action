"""The centre line of each action's groove, from its mark pixels.

A mark is a band of pixels a few millimetres wide; the tip ran along its middle. The smoother
(pose/smoother.py) compares the tip path with these centre lines.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .timing import widen


class Groove(NamedTuple):
    """The centre lines of one action's marks, as m points along them."""
    tree: cKDTree          # finds the point nearest to a position (a KD-tree: a fast nearest-neighbour search)
    centre: np.ndarray     # (m, 2) the points, canvas frame, metres
    across: np.ndarray     # (m, 2) unit direction across the groove at each point
    along: np.ndarray      # (m, 2) unit direction along it
    pixel: np.ndarray      # (m,) the mark pixel each point came from (its row in the action's mark pixels)


def mark_lines(marks: dict[int, np.ndarray]) -> tuple[dict[int, Groove], float]:
    """Per action, the centre line of its groove as a dense set of points, from its mark pixels (n, 2) in
    millimetres (`marks.mark_points`). An action's marks can be several separate lines (two passes side by
    side that the action detector took for one action), so each connected patch of mark pixels gets its own
    centre line; patches of fewer than 3 pixels are left out.
    Mark pixels are moved to the mean of the pixels around them a few times (mean shift), which collects them
    on the centre line. "Around" is one groove width, itself measured: a uniform band of width w has standard
    deviation w / sqrt(12) across. Also returns that standard deviation (metres), over all actions."""
    grooves, spreads = {}, []
    for index, points in marks.items():
        points = points * 1e-3
        lines = [(_centre_line(points[patch]), patch) for patch in _patches(points) if len(patch) >= 3]
        if lines:
            centre, across, spread = (np.concatenate(parts) for parts in zip(*(line for line, _ in lines)))
            grooves[index] = Groove(cKDTree(centre), centre, across, across[:, ::-1] * [-1, 1],
                                    np.concatenate([patch for _, patch in lines]))
            spreads.append(spread)
    return grooves, (float(np.median(np.concatenate(spreads))) if spreads else np.nan)


def pieces(grooves: dict[int, Groove], carved_s: dict[int, np.ndarray],
           groove_sigma: float) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Every groove cut into pieces one groove sigma long. Per action: the pieces (p, 2) in metres; the
    interval in which each was carved, (p, 2) seconds = the median over its mark pixels of [last seen
    clean, first seen marked] (`carved_s`, from timing.py), widened by one mark width (`timing.widen`; a
    band with standard deviation sigma across is sqrt(12) sigma wide); and for every centre-line point
    its piece, (m,)."""
    result = {}
    for index, groove in grooves.items():
        cells, member = np.unique(np.round(groove.centre / groove_sigma), axis=0, return_inverse=True)
        member, carved = member.ravel(), carved_s[index][groove.pixel]
        interval = np.array([np.median(carved[member == piece], 0) for piece in range(len(cells))])
        result[index] = (cells * groove_sigma, widen(interval, cells, np.sqrt(12)), member)
    return result


def _patches(points: np.ndarray) -> list[np.ndarray]:
    """The connected patches of a set of pixel positions (n, 2): for each patch, the rows of its pixels.
    Pixels are connected when they are neighbours on the pixel grid, diagonals included."""
    if len(points) < 2:
        return []
    tree = cKDTree(points)
    grid = tree.query(points, 2)[0][:, 1].min()                             # the spacing of the pixel grid
    count, patch = connected_components(tree.sparse_distance_matrix(tree, 1.5 * grid))
    return [np.nonzero(patch == i)[0] for i in range(count)]


def _centre_line(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The centre line of one patch of mark pixels (n, 2), metres (see `mark_lines`): per pixel, the point
    of the centre line it moved to (n, 2), the unit direction across the groove there (n, 2), and the spread
    of the pixels around it across the groove (n,)."""
    tree = cKDTree(points)
    radius = np.sqrt(12 * np.linalg.eigvalsh(np.cov(points.T))[0])          # first guess of the width: the patch's own
    for _ in range(2):
        centre = points.copy()
        for _ in range(5):
            centre = np.array([points[members].mean(0) for members in tree.query_ball_point(centre, radius)])
        # Direction across the groove at each point: the one in which the pixels around it spread least.
        across, spread = np.empty_like(points), np.empty(len(points))
        for i, members in enumerate(tree.query_ball_point(centre, radius)):
            s, vt = np.linalg.svd(points[members] - centre[i], full_matrices=False)[1:]
            across[i], spread[i] = vt[-1], s[-1] / np.sqrt(len(members))
        radius = np.sqrt(12) * np.median(spread)
    # Mean shift also pulls the pixels at the two ends of the mark inwards, by about one radius, which would cut
    # the line short. Only the move across the groove is kept, so the line is as long as the mark.
    centre = points + across * ((centre - points) * across).sum(1, keepdims=True)
    return centre, across, spread
