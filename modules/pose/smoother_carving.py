"""Is the tip carving, and which mark? The smoother's E step (smoother.py, step 2), without GTSAM.

Per frame the tip is in one hidden state: not carving, carving one of the marks on the clay, or carving an
action that left no marks. "Hidden" because no measurement shows the state directly; it is worked out from

    the canvas     every piece of every mark was carved by some frame inside the interval in which the camera
                   saw it change from clean to marked (`carvers`)
    each frame     how well the tip, as the pose measurements and the motion place it, fits each state
                   (`state_fits`)
    the frames     a carving tip stays in its mark, and carving starts and stops only now and then: a chain
    around it      of states over time (`carving_states`)

A chain in which each state depends only on the state one frame earlier, seen only through noisy evidence,
is a hidden Markov model. The forward-backward algorithm is the standard way to solve it: one sweep forward
in time collects what the frames up to k say about frame k, one sweep backward what the later frames say,
and their product is the probability of every state in frame k given all frames.

Canvas frame, metres, seconds. "Step 1" is the smoother's first solve: motion + pose measurements only.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from actions.grooves import Groove, pieces


class Mark(NamedTuple):
    """One mark on the clay: the centre lines of all actions that run into each other, as m points."""
    tree: cKDTree                         # finds the point nearest to a position
    centre: np.ndarray                    # (m, 2) the points, canvas frame, metres
    across: np.ndarray                    # (m, 2) unit direction across the groove at each point
    along: np.ndarray                     # (m, 2) unit direction along it
    clean: np.ndarray                     # (m,) the time until which the point was seen clean: not carved before


class Clay(NamedTuple):
    """What a carving tip has to agree with."""
    marks: list[Mark]                     # the marks on the clay (`make_clay`)
    pieces: np.ndarray                    # (p, 2) every centre line cut into pieces (`grooves.pieces`), metres
    interval: np.ndarray                  # (p, 2) when each piece was carved: last seen clean, first seen marked
    groove_sigma: float                   # spread of the mark pixels about their centre line, metres
    end: float                            # how well the end of a mark is known: half a mark pixel, metres
    centre_xy: np.ndarray                 # (2,) the surface is z = tilt . (xy - centre_xy)
    variance: np.ndarray                  # (3,) of a carving tip, m^2: height, across the groove, beyond its ends


def make_clay(marks: dict[int, np.ndarray], grooves: dict[int, Groove], carved_s: dict[int, np.ndarray],
              groove_sigma: float, centre_xy: np.ndarray, cut_depth_m: float) -> Clay:
    """The marks a carving tip has to agree with, from the centre line of every action (`grooves.mark_lines`)
    and when its mark pixels were carved (`carved_s`). The action detector can cut one mark into several
    actions (two passes over the same line), so centre-line points nearer to each other than one mark width
    (sqrt(12) x `groove_sigma`, see `grooves.mark_lines`) are put together as one mark.
    A mark ends where its last pixel is, so its end is known to half a pixel of the `marks` (mm, on a grid)."""
    join = lambda parts, width: np.concatenate([np.zeros((0, width)), *parts])
    pixels = join(marks.values(), 2)
    end = 0.5e-3 * cKDTree(pixels).query(pixels, 2)[0][:, 1].min() if grooves else 0.0
    cut = pieces(grooves, carved_s, groove_sigma)
    centre, across, along = (join([groove[i] for groove in grooves.values()], 2) for i in (1, 2, 3))
    clean = join([interval[member, :1] for _, interval, member in cut.values()], 1)[:, 0]
    tree = cKDTree(centre)
    label = connected_components(tree.sparse_distance_matrix(tree, np.sqrt(12) * groove_sigma))[1] if grooves else []
    marks = [Mark(cKDTree(centre[label == i]), *(part[label == i] for part in (centre, across, along, clean)))
             for i in np.unique(label)]
    return Clay(marks, join([xy for xy, _, _ in cut.values()], 2),
                join([interval for _, interval, _ in cut.values()], 2),
                groove_sigma, end, centre_xy, np.array([cut_depth_m, groove_sigma, end]) ** 2)


def in_unmarked_action(times: np.ndarray, action_id: np.ndarray, grooves: dict[int, Groove]) -> np.ndarray:
    """Per frame, True if the action window nearest in time belongs to an action without marks. The canvas
    says nothing about such an action, so only the tip's height can tell whether it is carving then."""
    in_window = np.nonzero(action_id > 0)[0]
    if not len(in_window):
        return np.zeros(len(times), bool)
    nearest = action_id[in_window[np.abs(times[in_window][:, None] - times[None]).argmin(0)]]
    return ~np.isin(nearest, list(grooves))


def carvers(tip, cov, times, tilt, clay: Clay) -> np.ndarray:
    """Per piece of every mark (in the order of `clay.pieces`), the frame that carved it. The canvas shows
    that the piece was carved inside its interval, so it is the frame of that interval whose tip, as step 1
    places it, fits "on the surface, at the piece" best. (p,) frame numbers; -1 if the interval holds no frame.
    `tip`: (n, 3) and `cov`: (n, 3, 3), the tip per frame and its covariance (`smoother._free_tips`);
    `times`: (n,); `tilt`: (2,) slope of the clay surface (see `Clay.centre_xy`)."""
    height = tip[:, 2] - (tip[:, :2] - clay.centre_xy) @ tilt
    rows = np.array([[-tilt[0], -tilt[1], 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    S = rows @ cov @ rows.T + np.diag(clay.variance)
    S_inverse, log_volume = np.linalg.inv(S), np.log(np.linalg.det(S))
    carvers = []
    for piece, (clean, marked) in zip(clay.pieces, clay.interval):
        frames = np.nonzero((times >= clean) & (times <= marked))[0]
        miss = np.column_stack([height[frames], tip[frames, :2] - piece])
        misfit = np.einsum("ni,nij,nj->n", miss, S_inverse[frames], miss) + log_volume[frames]
        carvers.append(frames[misfit.argmin()] if len(frames) else -1)
    return np.array(carvers, int)


def state_fits(tip, cov, times, measured, unmarked, carver, tilt, clay: Clay) -> np.ndarray:
    """What each frame by itself says about the state of the tip: (n, 2 + marks) how well the tip, as step 1
    places it, fits each state: its likelihood (the probability density of seeing the tip there if the state
    were true), scaled to 1 for the best state of the frame.
    The states (columns): not carving; carving each of `clay.marks`; carving an action that left no marks
    (possible only in `unmarked` frames).
        carving a mark   the tip misses "on the surface, on the centre line of the mark, not beyond its ends"
                         only by `clay.variance` plus its own uncertainty. A mark counts as far as it exists
                         at that time: a point seen clean later has not been carved yet
        without marks    the same for the height alone; the tip can be anywhere on the canvas
        not carving      the tip can be anywhere in the range seen
    The frames of a gap (no pose measurement: the recorder dropped them) are all placed by the same
    measurements around the gap, so together they count as one frame: each as one over their number.
    A frame that carved a piece of a mark (`carver`, from `carvers`) is carving.
    `tip`, `cov`, `times`, `tilt`: as in `carvers`; `measured`: (n,) bool, the frame has a pose measurement;
    `unmarked`: (n,) bool, from `in_unmarked_action`."""
    n, frame = len(tip), np.arange(len(tip))
    height = tip[:, 2] - (tip[:, :2] - clay.centre_xy) @ tilt
    area, up = np.prod(np.ptp(tip[:, :2], axis=0)), np.array([-tilt[0], -tilt[1], 1.0])
    fits = np.full((n, len(clay.marks) + 2), -np.inf)         # logarithms
    fits[:, 0] = -np.log(np.ptp(height) * area)
    spread = up @ cov @ up + clay.variance[0]
    fits[unmarked, -1] = (-0.5 * height ** 2 / spread - 0.5 * np.log(2 * np.pi * spread) - np.log(area))[unmarked]
    for column, (_, centre, across, along, clean) in enumerate(clay.marks, 1):
        distance = np.linalg.norm(tip[:, None, :2] - centre[None], axis=2)
        distance[times[:, None] < clean[None]] = np.inf
        i = distance.argmin(1)
        ahead = ((tip[:, :2] - centre[i]) * along[i]).sum(1)
        miss = np.column_stack([height, ((tip[:, :2] - centre[i]) * across[i]).sum(1),
                                ahead - np.clip(ahead, -clay.end, clay.end)])
        rows = np.zeros((n, 3, 3))                           # derivatives of the three misses by the tip
        rows[:, 0], rows[:, 1, :2], rows[:, 2, :2] = up, across[i], along[i]
        S = rows @ cov @ rows.transpose(0, 2, 1) + np.diag(clay.variance)
        fit = -0.5 * np.einsum("ni,nij,nj->n", miss, np.linalg.inv(S), miss) \
            - 0.5 * np.log((2 * np.pi) ** 3 * np.linalg.det(S))
        fits[:, column] = np.where(np.isfinite(distance[frame, i]), fit, -np.inf)
    run = np.cumsum(measured)[~measured]                     # the gap each frame without a measurement is in
    fits[~measured] /= np.bincount(run)[run][:, None]
    fits[carver[carver >= 0], 0] = -np.inf
    # 1e-300: no state is exactly impossible, or two frames could contradict each other.
    return np.exp(fits - fits.max(1, keepdims=True)) + 1e-300


def carving_states(fits: np.ndarray, passes: int, tolerance: float) -> np.ndarray:
    """Per frame, the probability of each state of the tip, (n, 2 + marks), columns as in `state_fits`:
    from what each frame says by itself (`fits`) and from the frames around it. A carving tip stays in its
    mark: it cannot get to another mark without leaving the clay in between, and it starts and stops carving
    with a small chance per frame. This chain is solved with the forward-backward algorithm (see the module
    docstring). The two chances are not known beforehand: they are counted from the result and the chain is
    run again, until no carving probability changes by more than `tolerance` (`passes` times at most)."""
    n, states = fits.shape
    (start, stop), contact = (0.5, 0.5), np.zeros(n)          # first guess: as likely as not; counted below
    for _ in range(passes):
        move = np.diag(np.r_[1 - start, np.full(states - 1, 1 - stop)])       # move[a, b]: chance to go from a to b
        move[0, 1:], move[1:, 0] = start / (states - 1), stop
        forward, backward = np.empty_like(fits), np.ones_like(fits)     # what the frames up to k say about k; after k
        forward[0] = fits[0] / fits[0].sum()
        for k in range(1, n):
            forward[k] = fits[k] * (forward[k - 1] @ move)
            forward[k] /= forward[k].sum()
        for k in range(n - 2, -1, -1):
            backward[k] = move @ (fits[k + 1] * backward[k + 1])
            backward[k] /= backward[k].sum()
        state = forward * backward
        state /= state.sum(1, keepdims=True)
        before, contact = contact, 1 - state[:, 0]
        # Counted: starts per frame not carving, stops per carving frame. Kept between 1 in 1000 and 1 in 2,
        # so that a pass without any start or stop cannot make the next one impossible (numerical guard).
        start, stop = np.clip([np.maximum(np.diff(contact), 0).sum() / (1 - contact[:-1]).sum(),
                               np.maximum(-np.diff(contact), 0).sum() / contact[:-1].sum()], 1e-3, 0.5)
        if np.abs(contact - before).max() < tolerance:
            break
    return state


def mark_at(clay: Clay, index: int, time: float) -> tuple | None:
    """The part of a mark that exists at a time (see `state_fits`), as `smoother_graph.carving_error`
    takes it: (tree, centre, across, along). None past the last mark: an action without marks."""
    if index == len(clay.marks):
        return None
    mark = clay.marks[index]
    exists = mark.clean <= time
    return mark[:4] if exists.all() else (cKDTree(mark.centre[exists]), *(part[exists] for part in mark[1:4]))
