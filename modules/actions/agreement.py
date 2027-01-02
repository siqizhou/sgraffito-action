"""Per action, do the two tip estimators tell the same story?

While an action is being drawn both estimators should put the tip in the same
place. An action is flagged when they are far apart on the whole (median), when
they jump far apart at any moment (maximum), or when one of them has no pose for
most of it; its tip trajectory should not be trusted as it stands.

The result is not saved with the actions. To compare two saved estimates of a recording:

    python modules/actions/agreement.py data/trial1/pose                       # FoundationPose against the markers
    python modules/actions/agreement.py data/trial1/pose foundation_pose markers
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class AgreementConfig:
    """When two estimators count as disagreeing on an action."""
    max_distance_mm: float = 10.0   # flag an action whose median tip distance is above this
    max_peak_mm: float = 50.0       # ...or whose largest tip distance in any frame is above this
    min_overlap: float = 0.5        # ...or where both estimators have a pose in less than this share of its frames


@dataclass
class ActionAgreement:
    """The result of `estimator_agreement`."""
    distance_mm: np.ndarray    # per action: median distance between the two tip estimates (NaN if never both)
    peak_mm: np.ndarray        # per action: largest distance in any frame
    overlap: np.ndarray        # per action: share of its frames where both estimators have a pose
    flagged: np.ndarray        # per action: True if the estimators disagree
    config: AgreementConfig


def estimator_agreement(actions, tip_a: np.ndarray, tip_b: np.ndarray,
                        config: AgreementConfig | None = None) -> ActionAgreement:
    """Compare two tip estimates over each action's frames (`actions`: `marks.ActionResult`).
    `tip_a`, `tip_b`: (frames, 3) tip positions in metres, NaN where an estimator has no pose."""
    return _agreement([(a.start_frame, a.end_frame) for a in actions.actions], tip_a, tip_b, config)


def saved_agreement(pose_dir: str, a: str = "foundation_pose", b: str = "markers",
                    config: AgreementConfig | None = None) -> ActionAgreement:
    """The same comparison from the files the pipeline saved in `pose_dir`: actions.npz and the two
    trajectory_<estimator>.npz files named by `a` and `b` (one row per recorded frame each)."""
    actions = np.load(Path(pose_dir) / "actions.npz")
    tips = [np.load(Path(pose_dir) / f"trajectory_{name}.npz")["tip_m"] for name in (a, b)]
    spans = []
    for index in range(1, len(actions["depth_mm"]) + 1):
        recorded = actions[f"action_{index:02d}/frame_index"]
        spans.append(tuple(recorded[recorded >= 0][[0, -1]]))          # an action can start in a dropped frame
    return _agreement(spans, *tips, config)


def _agreement(spans: list, tip_a: np.ndarray, tip_b: np.ndarray, config: AgreementConfig | None) -> ActionAgreement:
    """`estimator_agreement` for actions given as (first frame, last frame) pairs, both included."""
    config = config or AgreementConfig()
    apart = np.linalg.norm(tip_a - tip_b, axis=1) * 1e3
    distance, peak, overlap = [], [], []
    for start, end in spans:
        during = apart[start:end + 1]
        both = np.isfinite(during)
        overlap.append(both.mean())
        distance.append(np.median(during[both]) if both.any() else np.nan)
        peak.append(during[both].max() if both.any() else np.nan)
    distance, peak, overlap = np.array(distance), np.array(peak), np.array(overlap)
    flagged = ~(distance <= config.max_distance_mm) | ~(peak <= config.max_peak_mm) | (overlap < config.min_overlap)
    return ActionAgreement(distance, peak, overlap, flagged, config)


if __name__ == "__main__":
    result = saved_agreement(*sys.argv[1:4])
    print("action  median mm  largest mm  both have a pose  disagree")
    for i, row in enumerate(zip(result.distance_mm, result.peak_mm, result.overlap, result.flagged), start=1):
        print(f"{i:6d}  {row[0]:9.1f}  {row[1]:10.1f}  {row[2]:15.0%}   {'yes' if row[3] else ''}")
