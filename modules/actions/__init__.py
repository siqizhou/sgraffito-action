"""Find each action on the canvas from the marks it leaves, and measure it (README.md: how to run).

In pipeline order:
    marks.py       front view of the canvas, mark pixels, when each appeared, actions, mark positions
    depth.py       canvas height above the marker plane, cut depth per action
    timing.py      when each mark pixel was carved: last seen clean and first seen marked, hand and tool masked
    alignment.py   the tip refitted so its path lies on the marks; distance from the tip to the marks
    grooves.py     the centre line of each action's groove, from its mark pixels; its pieces and when each was carved
    agreement.py   per action, how far apart the two tip estimators are
    carved.py      the canvas a trajectory would carve (render) against the canvas the camera saw (video)
    dataset.py     one learning sample per action, read back from the saved files
"""

from .agreement import AgreementConfig, ActionAgreement, estimator_agreement
from .alignment import align_tip, carving_frames, mark_distance
from .depth import DepthConfig, ActionDepth, measure_depth
from .marks import Action, ActionConfig, ActionResult, detect_actions, map_mm_per_px, mark_points
from .timing import CarvingTimes, TimingConfig, carving_times, last_clear_frames, widen

__all__ = ["AgreementConfig", "CarvingTimes", "DepthConfig", "Action", "ActionAgreement", "ActionConfig",
           "ActionDepth", "ActionResult", "TimingConfig", "align_tip", "carving_times", "detect_actions",
           "carving_frames", "estimator_agreement", "last_clear_frames", "map_mm_per_px", "mark_distance", "mark_points", "measure_depth", "widen"]
