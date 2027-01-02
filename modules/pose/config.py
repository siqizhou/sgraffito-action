"""Everything a new recording might need changed lives here."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CanvasConfig:
    """Settings of stage 2 (canvas.py)."""
    # Board markers (see the first frame of the recording): the canvas frame has
    # its origin at `origin_marker`, x towards `x_marker`, y towards `y_marker`.
    origin_marker: int = 11
    x_marker: int = 12
    y_marker: int = 10
    # The clay sits inside the marker rectangle; fit the surface plane on the
    # rectangle shrunk by this fraction so the fit stays on clay.
    surface_margin: float = 0.15
    # Frames used to build the static background depth image.
    background_frames: int = 80
    # The hand and tool are always in front of the canvas, so the background is
    # taken as a high percentile of each pixel's depth over time.
    background_percentile: float = 85.0
    # Depth readings within this distance of the surface plane count as clay.
    surface_band_m: float = 0.010


@dataclass
class ToolConfig:
    """What the pipeline has to be told about the tool."""
    marker_ids: tuple[int, ...] = (0, 1, 2, 3, 4, 5)   # faces of the cube on the tool
    # Contact frames (tip touching the canvas) are those where the tip is within
    # this distance of the surface; used to calibrate the tip and label actions.
    contact_band_m: float = 0.0015
    # A tool with no marker cube: the phrase that names it for SAM 3 (tool_masks.py), e.g. "white star-shaped
    # object". None = the tool has the marker cube.
    phrase: str | None = None
    # ...and how often SAM 3 outlines it. FoundationPose registers on these masks and is checked against
    # them, so a lost track is noticed within this time. A mask takes SAM 3 about 0.4 s.
    mask_every_s: float = 1.0


@dataclass
class PipelineConfig:
    """All settings of run_pose_pipeline.py."""
    marker_dictionary: str = "DICT_4X4_50"   # the family of ArUco patterns printed on the board and the cube
    canvas: CanvasConfig = field(default_factory=CanvasConfig)
    tool: ToolConfig = field(default_factory=ToolConfig)
