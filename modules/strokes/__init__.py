"""Find each stroke on the canvas from the marks it leaves, and measure it.

    marks.py       front view of the canvas, mark pixels, when each appeared, strokes, mark positions
    timing.py      when each mark pixel was carved: last seen clean and first seen marked, hand and tool masked
    depth.py       canvas height above the marker plane, cut depth per stroke
    agreement.py   per stroke, how far apart the two tip estimators are
    grooves.py     the centre line of each stroke's groove, from its mark pixels; its pieces and when each was carved
    carved.py      the canvas a trajectory would carve (render) against the canvas the camera saw (video)
    alignment.py   the tip refitted so its path lies on the marks; distance from the tip to the marks
    dataset.py     one learning sample per stroke, read back from the saved files
"""

from .agreement import AgreementConfig, StrokeAgreement, estimator_agreement
from .alignment import align_tip, mark_distance
from .depth import DepthConfig, StrokeDepth, measure_depth
from .marks import Stroke, StrokeConfig, StrokeResult, detect_strokes, map_mm_per_px, mark_points
from .timing import CarvingTimes, TimingConfig, carving_times, widen

__all__ = ["AgreementConfig", "CarvingTimes", "DepthConfig", "Stroke", "StrokeAgreement", "StrokeConfig",
           "StrokeDepth", "StrokeResult", "TimingConfig", "align_tip", "carving_times", "detect_strokes",
           "estimator_agreement", "map_mm_per_px", "mark_distance", "mark_points", "measure_depth", "widen"]
