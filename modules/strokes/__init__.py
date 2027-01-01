"""Find each stroke on the canvas from the marks it leaves, and measure it.

    marks.py       front view of the canvas, mark pixels, when each appeared, strokes, mark positions
    depth.py       canvas height above the marker plane, cut depth per stroke
    agreement.py   per stroke, how far apart the two tip estimators are
    grooves.py     the centre line of each stroke's groove, from its mark pixels
    alignment.py   the tip refitted so its path lies on the marks; distance from the tip to the marks
    dataset.py     one learning sample per stroke, read back from the saved files
"""

from .agreement import AgreementConfig, StrokeAgreement, estimator_agreement
from .alignment import align_tip, mark_distance
from .depth import DepthConfig, StrokeDepth, measure_depth
from .marks import Stroke, StrokeConfig, StrokeResult, detect_strokes, map_mm_per_px, mark_points

__all__ = ["AgreementConfig", "DepthConfig", "Stroke", "StrokeAgreement", "StrokeConfig", "StrokeDepth",
           "StrokeResult", "align_tip", "detect_strokes", "estimator_agreement", "map_mm_per_px", "mark_distance",
           "mark_points", "measure_depth"]
