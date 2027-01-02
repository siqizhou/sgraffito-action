"""Stage 4 for a tool with no markers on it - the tool's mesh, from what the depth camera sees of it.

FoundationPose tracks a mesh. Without a drawing or a scan of the tool, the mesh is made from the
recording itself. In a frame, the depth readings inside the tool's mask (`tool_masks.py`) are the
tool's surface as seen from the camera (a "view"). The mesh is that surface: one corner per pixel of
the view, at the depth and with the colour seen there, and neighbouring pixels joined into triangles. Only the side that faces the camera is in the mesh;
that is the side the camera sees in the other frames too, since the hand holds the tool from behind.

One view is enough to start tracking. With the tool's pose in more frames, their views are put into
the first view's pixel grid and each pixel takes the middle (median) depth of all of them, which takes
out most of the depth camera's noise and whatever is not part of the tool.

The tool frame of such a mesh: origin in the middle of the surface the first view sees, axes those of
the camera in that frame.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import geometry as geo
from .tool_model import Mesh

# A surface tilted further than this away from the camera gives no trustworthy depth; what looks steeper is a
# jump from one part of the tool to another one behind it, and gets no triangle. (A usual limit for stereo depth
# cameras; 80 degrees means 5.7 times deeper than wide.)
STEEPEST_SEEN_DEG = 80.0
# How many times the mesh is made again from the views of a finished track (run_pose_pipeline.py). Measured on
# trial 3 against motion capture: see docs/findings.txt.
MESH_ROUNDS = 1


def stillest_view(recording, masks: dict[int, np.ndarray]) -> int:
    """The frame to make the first mesh from: the one, among those with a mask, where the tool moves least
    (smallest change of the image inside the mask to the next frame), so that it is not blurred by motion."""
    def change(index: int) -> float:
        """Mean colour change inside the mask from this frame to the next."""
        here, after = (recording.frame(i).rgb.astype(float) for i in (index, index + 1))
        return float(np.abs(here - after)[masks[index] > 0].mean())
    return min((i for i in masks if i + 1 < len(recording)), key=change)


def view(frame, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What one frame (`rgbd.RgbdFrame`) sees of the tool: camera-frame points (P, 3), metres, and their
    colours (P, 3), one per pixel of `mask` (H, W, non-zero on the tool) with a depth reading. A tool is not
    deeper than it is wide, so readings further from its middle depth than its half-width are left out
    (background seen past an edge)."""
    vs, us = np.nonzero((mask > 0) & (frame.depth_m > 0))
    points = geo.backproject(np.stack([us, vs], -1), frame.depth_m[vs, us], frame.K)
    offset = points - np.median(points, 0)
    keep = np.abs(offset[:, 2]) < np.linalg.norm(offset[:, :2], axis=1).max()
    return points[keep], frame.rgb[vs[keep], us[keep]]


def first_pose(points: np.ndarray) -> np.ndarray:
    """`T_cam_tool` (4, 4) of the view a mesh starts from: the tool frame is put in the middle of its points."""
    return geo.make_pose(np.eye(3), points.mean(0))


def height_mesh(views: list[tuple[np.ndarray, np.ndarray]], T_cam_tool: np.ndarray, K: np.ndarray) -> Mesh:
    """The mesh of the tool, in the tool frame, from one or more views. `views`: per view, its points (P, 3)
    moved into the camera frame of the first view, and their colours (P, 3). `T_cam_tool`: the tool's pose in
    the first view. `K`: (3, 3) camera matrix.
    The grid cells are the pixels of the first view. A cell is part of the tool if at least half of the views
    see it; it takes the median of their depths and the mean of their colours. Of the pieces the triangles
    form, only the largest is kept."""
    points = np.concatenate([p for p, _ in views])
    colours = np.concatenate([c for _, c in views])
    pixel = np.round(geo.project(points, K)).astype(int)
    pixel -= pixel.min(0) - 1                                     # numbered from 1, so the grid has an empty rim
    shape = pixel.max(0) + 2
    number = pixel[:, 0] * shape[1] + pixel[:, 1]
    order = np.lexsort((points[:, 2], number))                    # by cell, and by depth inside a cell
    cells, first, count = np.unique(number[order], return_index=True, return_counts=True)
    seen = count >= len(views) / 2
    middle = order[first + count // 2][seen]                      # the point with the median depth, per cell
    colour = np.stack([np.bincount(number, c, shape.prod())[cells[seen]] / count[seen] for c in colours.T], 1)
    grid = np.full(shape, -1)
    grid.flat[cells[seen]] = np.arange(seen.sum())                # vertex number of every cell of the tool
    # Two triangles per square of four neighbouring cells, facing the camera of the first view.
    a, b, c, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]
    triangles = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([c, b, d], -1).reshape(-1, 3)])
    triangles = triangles[(triangles >= 0).all(1)]
    depth = points[middle, 2]
    step = np.ptp(depth[triangles], axis=1)                       # depth difference across each triangle
    triangles = triangles[step < depth[triangles[:, 0]] / K[0, 0] * np.tan(np.radians(STEEPEST_SEEN_DEG))]
    links = coo_matrix((np.ones(len(triangles) * 2), (np.repeat(triangles[:, 0], 2), triangles[:, 1:].ravel())),
                       shape=(len(depth),) * 2)
    piece = connected_components(links, directed=False)[1]
    triangles = triangles[piece[triangles[:, 0]] == np.bincount(piece[triangles[:, 0]]).argmax()]
    used, triangles = np.unique(triangles, return_inverse=True)   # drop the vertices no triangle uses
    mesh = Mesh()
    mesh.vertices = list(geo.transform(geo.invert_pose(T_cam_tool), points[middle][used]))
    mesh.colors = list(np.round(colour[used]).astype(int))
    mesh.faces = [tuple(t) for t in triangles.reshape(-1, 3)]
    return mesh


def tool_mesh(recording, masks: dict[int, np.ndarray], T_cam_tool: np.ndarray, first: int) -> Mesh:
    """The mesh of the tool from every frame that has a mask and a pose. `T_cam_tool`: (N, 4, 4) tool poses,
    NaN where there is none; `first`: the frame whose view the mesh is laid out in (see `height_mesh`).
    With a pose in that frame alone this is the mesh from one view."""
    views = []
    for index in [first] + sorted(set(masks) - {first}):
        if np.isfinite(T_cam_tool[index, 0, 0]):
            points, colours = view(recording.frame(index), masks[index])
            views.append((geo.transform(T_cam_tool[first] @ geo.invert_pose(T_cam_tool[index]), points), colours))
    return height_mesh(views, T_cam_tool[first], recording.K)
