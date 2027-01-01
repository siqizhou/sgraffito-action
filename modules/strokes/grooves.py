"""The centre line of each stroke's groove, from its mark pixels.

A mark is a band of pixels a few millimetres wide; the tip ran along its middle. The smoother
(pose/smoother.py) compares the tip path with these centre lines.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.spatial import cKDTree


class Groove(NamedTuple):
    """The centre line of one stroke's groove, as m points along it."""
    tree: cKDTree          # finds the point nearest to a position (a KD-tree: a fast nearest-neighbour search)
    centre: np.ndarray     # (m, 2) the points, canvas frame, metres
    across: np.ndarray     # (m, 2) unit direction across the groove at each point
    along: np.ndarray      # (m, 2) unit direction along it


def mark_lines(marks: dict[int, np.ndarray]) -> tuple[dict[int, Groove], float]:
    """Per stroke, the centre line of its groove as a dense set of points, from its mark pixels (n, 2) in
    millimetres (`marks.mark_points`). Strokes with fewer than 3 mark pixels are left out.
    Mark pixels are moved to the mean of the pixels around them a few times (mean shift), which collects them
    on the centre line. "Around" is one groove width, itself measured: a uniform band of width w has standard
    deviation w / sqrt(12) across. Also returns that standard deviation (metres), over all strokes."""
    grooves, spreads = {}, []
    for index, points in marks.items():
        if len(points) < 3:
            continue
        points = points * 1e-3
        tree = cKDTree(points)
        radius = np.sqrt(12 * np.linalg.eigvalsh(np.cov(points.T))[0])      # first guess of the width: the stroke's own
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
        grooves[index] = Groove(cKDTree(centre), centre, across, across[:, ::-1] * [-1, 1])
        spreads.append(spread)
    return grooves, (float(np.median(np.concatenate(spreads))) if spreads else np.nan)
