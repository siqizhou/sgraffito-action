"""Stage 7 - the pose part of the recording's HTML page.

Draws, on a sample of frames, exactly what each stage believes (canvas frame,
the cube pose from each estimator, the tip) and collects the tip trajectories
and stage measurements. `data_parser/visualize.py` owns the page itself.
"""

from __future__ import annotations

import base64

import cv2
import numpy as np

from . import geometry as geo

# RGB, matched to the page's series colors.
COLORS = {"markers": (37, 125, 224), "foundation_pose": (244, 114, 48)}
LABELS = {"markers": "Marker cube", "foundation_pose": "FoundationPose"}
CANVAS_COLOR = (255, 255, 255)


def _jpeg(rgb: np.ndarray, quality: int = 72) -> str:
    ok, data = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(data.tobytes()).decode("ascii")


def _px(points) -> np.ndarray:
    return np.round(points).astype(np.int32)


def _draw_frame(frame, canvas, tool, trajectories, estimates, trail: int = 40) -> np.ndarray:
    """One annotated image: canvas frame, each estimator's cube and tip, recent tip path."""
    image, K, i = frame.rgb.copy(), frame.K, frame.index
    cv2.polylines(image, [_px(canvas.outline_px(K))], True, CANVAS_COLOR, 1, cv2.LINE_AA)
    for label, axis in (("x", [0.06, 0, 0]), ("y", [0, 0.06, 0])):
        a, b = _px(geo.project(geo.transform(canvas.T_cam_canvas, np.array([[0, 0, 0], axis])), K))
        cv2.arrowedLine(image, tuple(a), tuple(b), CANVAS_COLOR, 2, cv2.LINE_AA, tipLength=0.25)
        cv2.putText(image, label, tuple(b + [6, -6]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, CANVAS_COLOR, 2, cv2.LINE_AA)

    half = tool.cube.cube_side_m / 2
    corners = np.array([[x, y, z] for x in (-half, half) for y in (-half, half) for z in (-half, half)])
    edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.sum(corners[a] != corners[b]) == 1]
    for name, T_cam_tool in estimates.items():
        color, trajectory = COLORS[name], trajectories[name]
        # Recent tip path, drawn on the image.
        recent = [j for j in range(max(0, i - trail), i + 1) if trajectory.valid[j]]
        if len(recent) > 1:
            path = geo.project(geo.transform(canvas.T_cam_canvas, trajectory.tip_smooth[recent]), K)
            cv2.polylines(image, [_px(path)], False, color, 1, cv2.LINE_AA)
        if np.isnan(T_cam_tool[i, 0, 0]):
            continue
        cube_px = _px(geo.project(geo.transform(T_cam_tool[i], corners), K))
        for a, b in edges:
            cv2.line(image, tuple(cube_px[a]), tuple(cube_px[b]), color, 1, cv2.LINE_AA)
        tip_px = _px(geo.project(geo.transform(T_cam_tool[i], tool.tip), K))
        cv2.line(image, tuple(_px(geo.project(T_cam_tool[i][:3, 3], K))), tuple(tip_px), color, 1, cv2.LINE_AA)
        cv2.circle(image, tuple(tip_px), 7, color, 2, cv2.LINE_AA)
    return image


def _series(values: np.ndarray, scale: float = 1.0, digits: int = 2) -> list:
    return [None if np.isnan(v) else round(float(v) * scale, digits) for v in values]


def pose_section(recording, canvas, tool, faces, trajectories, fp_result, mesh,
                 picks: list[int], image_width: int = 720) -> tuple[dict, list[str]]:
    """The page's `pose` data, and one annotated JPEG per frame index in `picks`."""
    n = len(recording)
    # Tool poses back in the camera frame, for drawing.
    estimates = {}
    for name, trajectory in trajectories.items():
        poses = np.full((n, 4, 4), np.nan)
        poses[trajectory.valid] = canvas.T_cam_canvas @ trajectory.T_canvas_tool[trajectory.valid]
        estimates[name] = poses

    images = []
    for index in picks:
        image = _draw_frame(recording.frame(int(index)), canvas, tool, trajectories, estimates)
        height = round(image_width * image.shape[0] / image.shape[1])
        images.append(_jpeg(cv2.resize(image, (image_width, height), interpolation=cv2.INTER_AREA)))

    sources = {}
    for name, trajectory in trajectories.items():
        v = trajectory.valid
        steps = np.linalg.norm(np.diff(trajectory.tip, axis=0), axis=1)[v[:-1] & v[1:]]
        sources[name] = {
            "label": LABELS[name],
            "x": _series(trajectory.tip_smooth[:, 0], 1e3), "y": _series(trajectory.tip_smooth[:, 1], 1e3),
            "z": _series(trajectory.tip_smooth[:, 2], 1e3),
            "contact": [bool(c) for c in trajectory.contact],
            "frames": int(v.sum()), "jitterMm": round(float(np.median(steps)) * 1e3, 2),
        }

    disagreement = None
    if len(trajectories) == 2:
        a, b = trajectories.values()
        disagreement = _series(np.linalg.norm(a.tip - b.tip, axis=1), 1e3)

    cal, cube = tool.tip_calibration, tool.cube
    section = {
        "frames": n,
        "faces": [int(f) for f in faces],
        "sources": sources, "disagreement": disagreement,
        "canvas": {"width": round(canvas.width_m * 1e3, 1), "height": round(canvas.height_m * 1e3, 1),
                   "surfaceRms": round(canvas.surface_rms_m * 1e3, 2),
                   "markerStep": round(canvas.marker_step_m * 1e3, 1),
                   "cameraMotion": round(canvas.camera_motion_px, 2)},
        "cube": {"marker": round(cube.marker_side_m * 1e3, 2), "side": round(cube.cube_side_m * 1e3, 2),
                 "reprojection": round(cube.reprojection_px, 2),
                 "poseFrames": int((faces > 0).sum()), "multiFaceFrames": int((faces >= 2).sum())},
        "tip": {"length": round(float(np.linalg.norm(tool.tip)) * 1e3, 1),
                "contactFrames": cal.contact_frames, "frames": cal.frames,
                "rms": round(cal.residual_rms_m * 1e3, 2), "splitHalf": round(cal.split_half_gap_m * 1e3, 1)},
        "foundationPose": None if fp_result is None else {
            "frames": int((~np.isnan(fp_result.T_cam_tool[:, 0, 0])).sum()),
            "registrations": int(fp_result.registered.sum()),
            "registeredAt": [round(float(recording.times_s[i]), 2) for i in np.nonzero(fp_result.registered)[0]],
            "meshTriangles": len(mesh.faces)},
    }
    return section, images
