"""Stage 8 - the pose part of the recording's HTML page.

Draws, on a sample of frames, exactly what each stage believes (canvas frame,
the tool pose from each estimator, the tip) and collects the tip trajectories
and stage measurements. `data_parser/visualize.py` owns the page itself.
"""

from __future__ import annotations

import base64

import cv2
import numpy as np

from data_parser.visualize import IMAGE_WIDTH, NO_DEPTH, RAMP, hex_rgb, ramp_lookup
from actions.dataset import canvas_state

from . import geometry as geo

# RGB, matched to the page's series colors.
COLORS = {"markers": (37, 125, 224), "foundation_pose": (244, 114, 48)}
LABELS = {"markers": "Marker cube", "foundation_pose": "FoundationPose"}
CANVAS_COLOR = (255, 255, 255)
# How things are drawn (choices of appearance, no effect on any result).
TRAIL_FRAMES = 40                # the tip's path is drawn over this many past frames
HEIGHT_IMAGE_SCALE = 2           # the height map is shown at this many pixels per map cell
SLICE_MARGIN_MM, SLICE_PX_PER_MM = 10.0, 3     # per-action patches: clay shown around the action, and their scale


def _jpeg(rgb: np.ndarray, quality: int = 72) -> str:
    """RGB image -> JPEG as base64 text, ready to embed in the page."""
    data = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    return base64.b64encode(data.tobytes()).decode("ascii")


def _png(rgb: np.ndarray) -> str:
    """RGB image -> PNG (exact colors) as base64 text."""
    return base64.b64encode(cv2.imencode(".png", rgb[..., ::-1])[1].tobytes()).decode("ascii")


def _px(points) -> np.ndarray:
    """Pixel positions rounded to whole pixels, as OpenCV's drawing functions want them."""
    return np.round(points).astype(np.int32)


def _draw_frame(frame, canvas, tool, mesh, trajectories, estimates) -> np.ndarray:
    """One annotated image: canvas frame, each estimator's tool (its cube, or the box around its mesh) and tip,
    and the tip's recent path. `estimates`: per estimator, (N, 4, 4) tool poses in the camera frame."""
    image, K, i = frame.rgb.copy(), frame.K, frame.index
    cv2.polylines(image, [_px(canvas.outline_px(K))], True, CANVAS_COLOR, 1, cv2.LINE_AA)
    for label, axis in (("x", [0.06, 0, 0]), ("y", [0, 0.06, 0])):
        a, b = _px(geo.project(np.array([[0, 0, 0], axis]), K, canvas.T_cam_canvas))
        cv2.arrowedLine(image, tuple(a), tuple(b), CANVAS_COLOR, 2, cv2.LINE_AA, tipLength=0.25)
        cv2.putText(image, label, tuple(b + [6, -6]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, CANVAS_COLOR, 2, cv2.LINE_AA)

    if tool.cube:
        low, high = np.full(3, -tool.cube.cube_side_m / 2), np.full(3, tool.cube.cube_side_m / 2)
    else:
        low, high = np.min(mesh.vertices, 0), np.max(mesh.vertices, 0)
    corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
    edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.sum(corners[a] != corners[b]) == 1]
    for name, T_cam_tool in estimates.items():
        color, trajectory = COLORS[name], trajectories[name]
        # Recent tip path, drawn on the image.
        recent = [j for j in range(max(0, i - TRAIL_FRAMES), i + 1) if trajectory.valid[j]]
        if len(recent) > 1:
            path = geo.project(trajectory.tip_smooth[recent], K, canvas.T_cam_canvas)
            cv2.polylines(image, [_px(path)], False, color, 1, cv2.LINE_AA)
        if np.isnan(T_cam_tool[i, 0, 0]):                      # this estimator has no pose in this frame
            continue
        cube_px = _px(geo.project(corners, K, T_cam_tool[i]))
        for a, b in edges:
            cv2.line(image, tuple(cube_px[a]), tuple(cube_px[b]), color, 1, cv2.LINE_AA)
        tip_px = _px(geo.project(trajectory.tip[i], K, canvas.T_cam_canvas))
        cv2.line(image, tuple(_px(geo.project(T_cam_tool[i][:3, 3], K))), tuple(tip_px), color, 1, cv2.LINE_AA)
        cv2.circle(image, tuple(tip_px), 7, color, 2, cv2.LINE_AA)
    return image


def _series(values: np.ndarray, scale: float = 1.0, digits: int = 2) -> list:
    """Numbers for the page: scaled, rounded, and None in place of NaN (JSON has no NaN)."""
    return [None if np.isnan(v) else round(float(v) * scale, digits) for v in values]


def _height_image(height_mm: np.ndarray, actions) -> tuple[str, float, float]:
    """Front-view height map as a JPEG (light = low, dark = high), with action numbers; and the
    heights (mm) at the light and dark end of its colours."""
    scale = HEIGHT_IMAGE_SCALE
    lo, hi = (float(v) for v in np.nanpercentile(height_mm, [2, 98]))
    level = np.clip((np.nan_to_num(height_mm, nan=lo) - lo) / (hi - lo), 0, 1)
    image = ramp_lookup()[(level * 255).astype(np.uint8)]
    image[np.isnan(height_mm)] = hex_rgb(NO_DEPTH)
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    rows = image.shape[0]
    for action in actions.actions:
        x, top = action.centre_mm[0], action.extent_mm[3]
        label = str(action.index)
        width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]
        at = (int(x * scale - width / 2), int(rows - (top + 6) * scale))
        cv2.putText(image, label, at, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(image, label, at, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (25, 25, 25), 1, cv2.LINE_AA)
    return _jpeg(image, 88), lo, hi


# Height relative to the clay around an action: blue = lower, orange = higher, grey = level.
_BELOW, _LEVEL, _ABOVE = (37, 125, 224), (228, 228, 228), (244, 114, 48)
_RELIEF_MM = 3.0


def _relief(height_mm: np.ndarray) -> np.ndarray:
    """Color image of a height patch relative to its own median, over +-_RELIEF_MM."""
    t = np.clip((height_mm - np.nanmedian(height_mm)) / _RELIEF_MM, -1, 1)
    t = np.nan_to_num(t)[..., None]
    image = np.where(t < 0, np.array(_LEVEL) + (np.array(_BELOW) - _LEVEL) * -t,
                     np.array(_LEVEL) + (np.array(_ABOVE) - _LEVEL) * t)
    image[np.isnan(height_mm)] = 255
    return image.astype(np.uint8)


def _action_slices(canvas, actions, depth) -> dict:
    """One same-sized front-view patch per action: canvas before and after it, its mark pixels,
    height before and after. The patch is the largest action plus SLICE_MARGIN_MM all round."""
    margin_mm, px_per_mm = SLICE_MARGIN_MM, SLICE_PX_PER_MM
    rows, cols = actions.mark_mask.shape
    mm_per_px = canvas.width_m * 1e3 / cols
    state = lambda done: canvas_state(actions.clean_rgb, actions.finished_rgb, actions.action_map, done)
    extents = np.array([s.extent_mm for s in actions.actions])
    width = float((extents[:, 1] - extents[:, 0]).max() + 2 * margin_mm)
    height = float((extents[:, 3] - extents[:, 2]).max() + 2 * margin_mm)
    grow = lambda image: cv2.resize(image, None, fx=px_per_mm, fy=px_per_mm, interpolation=cv2.INTER_NEAREST)
    items = []
    for action in actions.actions:
        x0 = (action.extent_mm[0] + action.extent_mm[1] - width) / 2       # patch corner in canvas mm
        y0 = (action.extent_mm[2] + action.extent_mm[3] - height) / 2
        c0, c1 = (int(round(v / mm_per_px)) for v in (x0, x0 + width))
        r0, r1 = (rows - int(round(v / mm_per_px)) for v in (y0 + height, y0))
        # Pad first so a patch that reaches past the canvas edge still has the full size.
        cut = lambda image, fill: cv2.copyMakeBorder(image, rows, rows, cols, cols, cv2.BORDER_CONSTANT,
                                                     value=fill)[r0 + rows:r1 + rows, c0 + cols:c1 + cols]
        marks = np.full((rows, cols, 3), 255, np.uint8)
        marks[actions.mark_mask] = (200, 200, 200)                          # other actions, faint
        marks[actions.action_map == action.index] = (60, 60, 60)
        items.append({"x0": round(x0, 1), "y0": round(y0, 1),
                      "canvasBefore": _jpeg(grow(cut(state(action.index - 1), (128, 128, 128))), 85),
                      "canvasAfter": _jpeg(grow(cut(state(action.index), (128, 128, 128))), 85),
                      "marks": _png(grow(cut(marks, (255, 255, 255)))),
                      "before": _png(grow(_relief(cut(depth.height_clean_mm, np.nan)))),
                      "after": _png(grow(_relief(cut(depth.height_finished_mm, np.nan))))})
    return {"width": round(width, 1), "height": round(height, 1), "reliefMm": _RELIEF_MM, "items": items,
            "colors": ["#%02x%02x%02x" % c for c in (_BELOW, _LEVEL, _ABOVE)]}


def pose_section(recording, canvas, tool, faces, estimates, trajectories, fp_result, mesh, actions, depth,
                 agreement, picks: list[int]) -> tuple[dict, list[str]]:
    """The page's `pose` data, and one annotated JPEG per frame index in `picks`.
    The other arguments are the results of the pipeline's stages (run_pose_pipeline.py);
    `estimates` and `trajectories` are per estimator, `fp_result` and `agreement` may be None."""
    n = len(recording)
    images = []
    for index in picks:
        image = _draw_frame(recording.frame(int(index)), canvas, tool, mesh, trajectories, estimates)
        height = round(IMAGE_WIDTH * image.shape[0] / image.shape[1])
        images.append(_jpeg(cv2.resize(image, (IMAGE_WIDTH, height), interpolation=cv2.INTER_AREA)))

    sources = {}
    for name, trajectory in trajectories.items():
        v = trajectory.valid
        steps = np.linalg.norm(np.diff(trajectory.tip, axis=0), axis=1)[v[:-1] & v[1:]]
        sources[name] = {
            "label": LABELS[name],
            "x": _series(trajectory.tip_smooth[:, 0], 1e3), "y": _series(trajectory.tip_smooth[:, 1], 1e3),
            "z": _series(trajectory.tip_smooth[:, 2], 1e3),
            "tilt": _series(trajectory.tilt_deg, 1, 1), "heading": _series(trajectory.heading_deg, 1, 1),
            "contact": [bool(c) for c in trajectory.contact],
            "frames": int(v.sum()), "jitterMm": round(float(np.median(steps)) * 1e3, 2),
        }

    disagreement = None
    if len(trajectories) == 2:
        a, b = trajectories.values()
        disagreement = _series(np.linalg.norm(a.tip - b.tip, axis=1), 1e3)

    cal, cube = tool.tip_calibration, tool.cube
    height_image, height_lo, height_hi = _height_image(depth.height_finished_mm, actions)
    section = {
        "frames": n,
        "faces": [int(f) for f in faces],
        "sources": sources, "disagreement": disagreement,
        "canvas": {"width": round(canvas.width_m * 1e3, 1), "height": round(canvas.height_m * 1e3, 1),
                   "surfaceRms": round(canvas.surface_rms_m * 1e3, 2),
                   "markerStep": round(canvas.marker_step_m * 1e3, 1),
                   "cameraMotion": round(canvas.camera_motion_px, 2)},
        "cube": cube and {"marker": round(cube.marker_side_m * 1e3, 2), "side": round(cube.cube_side_m * 1e3, 2),
                          "reprojection": round(cube.reprojection_px, 2),
                          "poseFrames": int((faces > 0).sum()), "multiFaceFrames": int((faces >= 2).sum())},
        "tip": {"length": round(float(np.linalg.norm(tool.tip)) * 1e3, 1),
                "contactFrames": cal.contact_frames, "frames": cal.frames,
                "rms": round(cal.residual_rms_m * 1e3, 2), "splitHalf": round(cal.split_half_gap_m * 1e3, 1)},
        "foundationPose": None if fp_result is None else {
            "frames": int(geo.has_pose(fp_result.T_cam_tool).sum()),
            "registrations": int(fp_result.registered.sum()),
            "registeredAt": [round(float(recording.times_s[i]), 2) for i in np.nonzero(fp_result.registered)[0]],
            "meshTriangles": len(mesh.faces)},
        # Actions as [first frame, last frame] among the paired frames.
        "actions": {"frames": [[s.start_frame, s.end_frame] for s in actions.actions],
                    "cut": _series(depth.cut_mm), "floor": _series(depth.floor_mm, digits=1),
                    "surface": _series(depth.surface_mm, digits=1),
                    "centre": [[round(v, 1) for v in s.centre_mm] for s in actions.actions],
                    "extent": [[round(v, 1) for v in s.extent_mm] for s in actions.actions],
                    "pixels": [s.pixels for s in actions.actions],
                    "slices": _action_slices(canvas, actions, depth),
                    "cutNoise": round(depth.cut_noise_mm, 1),
                    "clayThickness": round(depth.clay_thickness_mm, 1), "baseTilt": round(depth.base_tilt_deg, 1),
                    "heightImage": height_image, "heightLo": round(height_lo, 1), "heightHi": round(height_hi, 1),
                    "ramp": RAMP, "noDepth": NO_DEPTH,
                    "apart": None if agreement is None else _series(agreement.distance_mm, digits=1),
                    "disagree": None if agreement is None else [bool(f) for f in agreement.flagged],
                    "maxApart": None if agreement is None else agreement.config.max_distance_mm,
                    "peak": None if agreement is None else _series(agreement.peak_mm, digits=1),
                    "maxPeak": None if agreement is None else agreement.config.max_peak_mm,
                    "level": [int(v) for v in actions.mark_level],
                    "markPixels": actions.mark_pixels,
                    "drawingFrames": int((actions.action_id > 0).sum())},
    }
    return section, images
