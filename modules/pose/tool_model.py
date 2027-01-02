"""Stage 4 - the tool model.

Everything here is expressed in the tool frame, which is the cube frame of
`marker_cube.py` (origin at the cube centre). A tool with no marker cube gets its
mesh from `tool_shape.py` instead, and only the tip calibration from here.

Two things are measured from the recording, with the marker cube as the reference:

* the tip - found from the fact that the tip touches the canvas during actions.
  Each contact frame says "the tip lies on the canvas plane", and because the
  tool is held at varying angles those planes intersect in one point.
* the red handle - a straight segment, measured from its color and depth.

From those a simple mesh is written for FoundationPose: the cube with its real
marker pattern, and sticks for shaft, handle and needle.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import geometry as geo
from .marker_cube import MarkerCube

WHITE, BLACK, STEEL, RED = (235, 235, 235), (25, 25, 25), (150, 150, 155), (200, 40, 35)   # mesh colours, RGB

# Round numbers chosen by hand; no test behind them was recorded.
TIP_TRIALS = 4000                # RANSAC trials of the tip calibration (each needs 3 contact frames out of all frames)
TIP_DISTANCE_M = (0.03, 0.40)    # the tip is this far from the cube centre: a hand tool, not a metre long
HANDLE_FRAMES = 120              # frames the handle is measured in (more only costs time)
HANDLE_RADIUS_M = 0.0055         # radius of the red handle
SILHOUETTE_GROW_PX = 3           # the tool's mask is grown by this much, so that it covers the whole tool


@dataclass
class TipCalibration:
    """The tip found by `calibrate_tip`, and how well the frames agreed on it."""
    tip: np.ndarray              # tip position, tool frame, metres
    contact_frames: int          # frames that agreed the tip was on the canvas
    frames: int                  # frames with a tool pose that the calibration looked at
    residual_rms_m: float        # tip height spread over the contact frames
    split_half_gap_m: float      # tip from first half vs second half of the recording


@dataclass
class Handle:
    """The red handle as a cylinder, in the tool frame, metres."""
    start: np.ndarray            # end nearer the cube, tool frame
    end: np.ndarray              # end nearer the tip
    radius_m: float


@dataclass
class ToolModel:
    """What is known about the tool, all in the tool frame."""
    cube: MarkerCube | None      # None for a tool with no marker cube (its mesh comes from tool_shape.py)
    tip_calibration: TipCalibration
    handle: Handle | None

    @property
    def tip(self) -> np.ndarray:
        """Tip position in the tool frame, metres."""
        return self.tip_calibration.tip


# ---------------------------------------------------------------- tip ---------

def _contact_tip(T_canvas_tool: np.ndarray, band_m: float, seed: int):
    """Point p (tool frame) with canvas height ~0 in as many frames as possible.

    Height of p in frame i is a_i @ p + b_i, with a_i the canvas normal seen from
    the tool and b_i the height of the tool origin. Found by RANSAC: solve for p from 3 random
    frames (`seed` fixes which), keep the p most frames agree with (within `band_m`), then least
    squares on those. Returns (p, which frames agree, height of p in every frame)."""
    a, b = T_canvas_tool[:, 2, :3], T_canvas_tool[:, 2, 3]
    rng = np.random.default_rng(seed)
    best_count, inliers = -1, None
    for _ in range(TIP_TRIALS):
        pick = rng.choice(len(a), 3, replace=False)
        try:
            p = np.linalg.solve(a[pick], -b[pick])
        except np.linalg.LinAlgError:
            continue
        if not TIP_DISTANCE_M[0] < np.linalg.norm(p) < TIP_DISTANCE_M[1]:
            continue
        agree = np.abs(a @ p + b) < band_m
        if agree.sum() > best_count:
            best_count, inliers = agree.sum(), agree
    if inliers is None:
        raise RuntimeError("tip calibration found no consistent contact frames")
    for _ in range(5):
        p = np.linalg.lstsq(a[inliers], -b[inliers], rcond=None)[0]
        inliers = np.abs(a @ p + b) < band_m
    return p, inliers, a @ p + b


def calibrate_tip(T_canvas_tool: np.ndarray, band_m: float) -> TipCalibration:
    """The tip in the tool frame, from (N, 4, 4) tool poses in the canvas frame (no NaN). A frame is a
    contact frame if it puts the tip within `band_m` (metres) of the surface.
    Fitted a second time on each half of the recording to show how repeatable it is."""
    tip, inliers, heights = _contact_tip(T_canvas_tool, band_m, seed=0)
    half = len(T_canvas_tool) // 2
    first = _contact_tip(T_canvas_tool[:half], band_m, seed=1)[0]
    second = _contact_tip(T_canvas_tool[half:], band_m, seed=2)[0]
    return TipCalibration(
        tip=tip, contact_frames=int(inliers.sum()), frames=len(T_canvas_tool),
        residual_rms_m=float(np.sqrt(np.mean(heights[inliers] ** 2))),
        split_half_gap_m=float(np.linalg.norm(first - second)))


# ------------------------------------------------------------- handle ---------

def red_mask(rgb: np.ndarray) -> np.ndarray:
    """(H, W) mask, 1 on strongly red pixels (the handle); specks are removed. Red = hue within 8 of 0
    (OpenCV's hue runs 0-180), saturation above 130 and brightness above 90 out of 255."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    red = ((hsv[..., 0] < 8) | (hsv[..., 0] > 172)) & (hsv[..., 1] > 130) & (hsv[..., 2] > 90)
    return cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _handle_line(frame, T_tool_cam: np.ndarray):
    """The red handle in one frame (`rgbd.RgbdFrame`), in the tool frame: (centre, direction, points),
    or None if it is not seen. The handle is the most elongated red patch near the cube: at least 250
    pixels, 150 of them with depth, and 4 times longer than wide."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(red_mask(frame.rgb))
    best = None
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < 250:
            continue
        vs, us = np.nonzero(labels == label)
        z = frame.depth_m[vs, us]
        ok = (z > 0.1) & (z < 0.8)
        points = geo.transform(T_tool_cam, geo.backproject(np.stack([us[ok], vs[ok]], -1), z[ok], frame.K))
        points = points[np.linalg.norm(points, axis=1) < 0.25]     # near the cube
        if len(points) < 150:
            continue
        centre = points.mean(0)
        _, spread, axes = np.linalg.svd(points - centre, full_matrices=False)
        elongation = spread[0] / max(spread[1], 1e-9)
        if elongation > 4 and (best is None or elongation > best[0]):
            direction = axes[0] if axes[0] @ centre > 0 else -axes[0]   # away from the cube
            best = (elongation, centre, direction, points)
    return best[1:] if best else None


def measure_handle(recording, T_cam_tool: dict[int, np.ndarray]) -> Handle | None:
    """The handle as a segment in the tool frame, or None if it is seen in fewer than 10 frames.
    `T_cam_tool`: frame index -> trusted tool pose (use multi-face frames)."""
    indices = sorted(T_cam_tool)
    indices = indices[:: max(1, len(indices) // HANDLE_FRAMES)]
    directions, anchors, extents = [], [], []
    for index in indices:
        line = _handle_line(recording.frame(index), geo.invert_pose(T_cam_tool[index]))
        if line is None:
            continue
        centre, direction, points = line
        directions.append(direction)
        anchors.append(centre - (centre @ direction) * direction)   # closest point to the cube centre
        extents.append(np.percentile(points @ direction, [2, 98]))
    if len(directions) < 10:
        return None
    directions = np.array(directions)
    axis = np.median(directions, 0)
    axis /= np.linalg.norm(axis)
    anchor = np.median(anchors, 0)
    extents = np.array(extents)
    # Fingers hide part of the handle, so take the widest extent seen (robustly).
    start, end = np.percentile(extents[:, 0], 10), np.percentile(extents[:, 1], 90)
    return Handle(anchor + start * axis, anchor + end * axis, HANDLE_RADIUS_M)


# --------------------------------------------------------------- mesh ---------

class Mesh:
    """Flat-colored quads; every quad owns its vertices so colors stay crisp."""

    def __init__(self):
        self.vertices, self.colors, self.faces = [], [], []   # points (3,), RGB per vertex, vertex index triples

    def quad(self, corners, color):
        """Add a flat four-cornered face (as two triangles)."""
        base = len(self.vertices)
        self.vertices.extend(corners)
        self.colors.extend([color] * 4)
        self.faces.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])

    def stick(self, start, end, radius, color, sides=10):
        """Add a cylinder from `start` to `end`, approximated by `sides` flat faces."""
        axis = (end - start) / np.linalg.norm(end - start)
        u = np.cross(axis, [1, 0, 0] if abs(axis[0]) < 0.9 else [0, 1, 0])
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        ring = [radius * (np.cos(t) * u + np.sin(t) * v) for t in np.linspace(0, 2 * np.pi, sides + 1)]
        for a, b in zip(ring[:-1], ring[1:]):
            self.quad([start + a, start + b, end + b, end + a], color)

    def write_ply(self, path: Path):
        """Save the mesh as a text .ply file (a common mesh format, which FoundationPose reads)."""
        lines = ["ply", "format ascii 1.0", f"element vertex {len(self.vertices)}",
                 "property float x", "property float y", "property float z",
                 "property uchar red", "property uchar green", "property uchar blue",
                 f"element face {len(self.faces)}", "property list uchar int vertex_indices", "end_header"]
        lines += [f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {c[0]} {c[1]} {c[2]}"
                  for v, c in zip(self.vertices, self.colors)]
        lines += [f"3 {a} {b} {c}" for a, b, c in self.faces]
        path.write_text("\n".join(lines) + "\n")

    def triangles(self) -> np.ndarray:
        """(F, 3, 3) triangle corners, for drawing silhouettes."""
        return np.array(self.vertices)[np.array(self.faces)]


def _add_cube(mesh: Mesh, cube: MarkerCube, dictionary: str):
    """Add the cube: six white faces, and on each calibrated face its marker, one black quad per dark cell."""
    half, m = cube.cube_side_m / 2, cube.marker_side_m
    aruco = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    cells = aruco.markerSize + 2                          # pattern plus its black border
    z = np.array([0, 0, 1.0])
    # Six faces: the calibrated ones carry their marker, the others stay white.
    known = {tuple(np.round(T[:3, :3] @ z).astype(int)): (i, T) for i, T in cube.T_cube_face.items()}
    for axis in range(3):
        for sign in (1, -1):
            normal = np.zeros(3)
            normal[axis] = sign
            marker_id, T = known.get(tuple(normal.astype(int)), (None, None))
            if T is None:                                  # any frame with z along the normal
                x = np.roll(np.array([1.0, 0, 0]), axis + 1)
                T = geo.make_pose(np.stack([x, np.cross(normal, x), normal], 1), half * normal)

            def on_face(x, y, lift=0.0):
                """A point of this face, given in the face's own x, y, in the tool frame."""
                return geo.transform(T, np.array([x, y, lift]))

            mesh.quad([on_face(-half, -half), on_face(half, -half), on_face(half, half), on_face(-half, half)], WHITE)
            if marker_id is None:
                continue
            bits = cv2.aruco.generateImageMarker(aruco, marker_id, cells)   # one pixel per cell
            step, lift = m / cells, 1e-4                                    # marker just above the face
            for row in range(cells):
                for col in range(cells):
                    if bits[row, col] > 127:
                        continue
                    x0, y1 = -m / 2 + col * step, m / 2 - row * step
                    mesh.quad([on_face(x0, y1 - step, lift), on_face(x0 + step, y1 - step, lift),
                               on_face(x0 + step, y1, lift), on_face(x0, y1, lift)], BLACK)


def build_mesh(tool: ToolModel, dictionary: str, parts: str) -> Mesh:
    """The mesh of the tool, in the tool frame, metres. `dictionary`: the marker family printed on the cube.
    `parts`: "cube" for the marker cube alone, "tool" to add shaft, handle and needle."""
    mesh = Mesh()
    _add_cube(mesh, tool.cube, dictionary)
    if parts == "tool":
        if tool.handle is not None:
            # Shaft leaves the cube where the handle line points back at it.
            exit_point = tool.handle.start * (tool.cube.cube_side_m / 2 / np.abs(tool.handle.start).max())
            mesh.stick(exit_point, tool.handle.start, 0.0015, STEEL)
            mesh.stick(tool.handle.start, tool.handle.end, tool.handle.radius_m, RED)
            mesh.stick(tool.handle.end, tool.tip, 0.001, STEEL)
        else:
            mesh.stick(np.zeros(3), tool.tip, 0.001, STEEL)
    return mesh


def silhouette(mesh: Mesh, T_cam_tool: np.ndarray, K: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """(H, W) image mask (255 on the tool) of the mesh at a pose, for an image of `shape` (H, W).
    FoundationPose needs it to register."""
    mask = np.zeros(shape, np.uint8)
    pixels = geo.project(mesh.triangles(), K, T_cam_tool)
    for triangle in np.round(pixels).astype(np.int32):
        cv2.fillConvexPoly(mask, triangle, 255)
    return cv2.dilate(mask, np.ones((2 * SILHOUETTE_GROW_PX + 1,) * 2, np.uint8))
