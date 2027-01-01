"""Find each stroke on the canvas from the marks it leaves, and measure it.

    marks.py       front view of the canvas, mark pixels, when each appeared, strokes
    depth.py       canvas height above the marker plane, cut depth per stroke
    agreement.py   per stroke, how far apart the two tip estimators are
    alignment.py   the tip refitted so its path lies on the marks; distance from the path to the marks
    dataset.py     one learning sample per stroke, read back from the saved files
"""

from .agreement import AgreementConfig, StrokeAgreement, estimator_agreement
from .depth import DepthConfig, StrokeDepth, measure_depth
from .marks import Stroke, StrokeConfig, StrokeResult, detect_strokes

__all__ = ["AgreementConfig", "DepthConfig", "Stroke", "StrokeAgreement", "StrokeConfig", "StrokeDepth",
           "StrokeResult", "detect_strokes", "estimator_agreement", "measure_depth"]
