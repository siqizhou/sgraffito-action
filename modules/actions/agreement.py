"""Per action, do the two tip estimators tell the same story?

While an action is being drawn both estimators should put the tip in the same
place. An action is flagged when they are far apart on the whole (median), when
they jump far apart at any moment (maximum), or when one of them has no pose for
most of it; its tip trajectory should not be trusted as it stands.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .marks import ActionResult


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


def estimator_agreement(actions: ActionResult, tip_a: np.ndarray, tip_b: np.ndarray,
                        config: AgreementConfig | None = None) -> ActionAgreement:
    """Compare two tip estimates over each action's frames.
    `tip_a`, `tip_b`: (frames, 3) tip positions in metres, NaN where an estimator has no pose."""
    config = config or AgreementConfig()
    apart = np.linalg.norm(tip_a - tip_b, axis=1) * 1e3
    distance, peak, overlap = [], [], []
    for action in actions.actions:
        during = apart[action.start_frame:action.end_frame + 1]
        both = np.isfinite(during)
        overlap.append(both.mean())
        distance.append(np.median(during[both]) if both.any() else np.nan)
        peak.append(during[both].max() if both.any() else np.nan)
    distance, peak, overlap = np.array(distance), np.array(peak), np.array(overlap)
    flagged = ~(distance <= config.max_distance_mm) | ~(peak <= config.max_peak_mm) | (overlap < config.min_overlap)
    return ActionAgreement(distance, peak, overlap, flagged, config)
