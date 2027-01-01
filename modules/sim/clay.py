"""Clay models. Every model has the same two methods, so the rest of the code does not care which one runs:

    clay.advance(T_canvas_tip, time_s)    move the tool to this tip pose at this time, carving on the way from
                                          the previous pose; None = the tool is away from the clay
    clay.height_map()                     (height [m], cell size [m], canvas position [m] of cell [0, 0])

Canvas frame: x right, y up, z out of the clay, z = 0 the untouched surface; height maps are indexed [y, x].
Tip frame (modules/pose/trajectory.py): origin at the tip, z along the tool towards the tip.
Poses are 4 x 4 matrices, `T_canvas_tip` takes a point from the tip frame to the canvas frame.

    PhysicsClay       default: the tool pushes the clay aside (physics_clay.py; minutes per recording, needs Warp and a GPU)
    HeightfieldClay   quick preview: whatever the tool sweeps through is removed (this file, numpy only)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

CELL_M = 0.0005           # height map cell: 2 cells under a 1 mm cut and 5 across the tip, and finer than a camera pixel (0.9 mm)
PLATE_REACH_M = 0.003     # how much of the plate above its end the quick model sweeps: more than twice any cut depth


@dataclass
class Plate:
    """The carving tip: a flat plate, its end face at the tip, `width_m` wide and `thickness_m` thick,
    the wide side turned by `angle_rad` about the tool axis from the tip frame's x axis."""
    width_m: float
    thickness_m: float
    angle_rad: float = 0.0

    def axes(self) -> np.ndarray:
        """The plate's wide side, thin side and the tool axis, as the columns of a 3 x 3 matrix in the tip frame."""
        return Rotation.from_rotvec([0, 0, self.angle_rad]).as_matrix()

    def sweep_points(self, cell_m: float) -> np.ndarray:
        """Points (N, 3) filling the end of the plate (its last PLATE_REACH_M), in the tip frame, for marking
        the height-map cells the plate is over. They are at most half a cell apart and stop half a cell short
        of the plate's sides, so a cell counts as under the plate when its centre is (otherwise every
        groove would come out half a cell too wide on each side)."""
        def across(size_m: float) -> np.ndarray:
            """Positions across a side of the plate `size_m` long."""
            reach = max(size_m / 2 - cell_m / 2, 0.0)
            return np.linspace(-reach, reach, 2 * int(np.ceil(reach / (cell_m / 2))) + 1)
        along = -np.arange(0, PLATE_REACH_M, cell_m / 2)
        grid = np.meshgrid(across(self.width_m), across(self.thickness_m), along, indexing="ij")
        return np.stack(grid, -1).reshape(-1, 3) @ self.axes().T


class Clay:
    """What every clay model starts from: a flat height map of the whole board and the tool's last pose."""

    def __init__(self, origin_m, shape, cell_m: float, tool: Plate):
        """Untouched clay: `shape` (rows, columns) cells of `cell_m`, cell [0, 0] at canvas position `origin_m`."""
        self.origin, self.cell, self.tool = np.asarray(origin_m, float), cell_m, tool
        self.height = np.zeros(shape, np.float32)
        self.pose = None                       # the tip pose of the last `advance`; None = the tool is away

    def advance(self, T_canvas_tip: np.ndarray | None, time_s: float) -> None:
        """Move the tool to this tip pose (None = away), carving on the way from the previous one. `time_s` is
        when it gets there; neither model here needs it (carving is slow: the groove depends on the path only)."""
        raise NotImplementedError

    def height_map(self):
        """Surface height [m] (rows, columns), cell size [m], canvas position [m] of cell [0, 0]."""
        return self.height, self.cell, self.origin


class HeightfieldClay(Clay):
    """Quick preview: the surface is lowered to the underside of the plate wherever the plate goes.
    No clay is pushed aside."""

    def __init__(self, origin_m, shape, cell_m: float, tool: Plate):
        super().__init__(origin_m, shape, cell_m, tool)
        self.points = tool.sweep_points(cell_m)

    def advance(self, T_canvas_tip: np.ndarray | None, time_s: float = 0.0) -> None:
        """Carve along the straight line from the previous pose to this one, in steps of half a cell."""
        previous, self.pose = self.pose, T_canvas_tip
        if previous is None or T_canvas_tip is None:
            return
        move = T_canvas_tip[:3, 3] - previous[:3, 3]
        for u in np.linspace(0, 1, int(np.linalg.norm(move) / (self.cell / 2)) + 2):
            points = self.points @ T_canvas_tip[:3, :3].T + previous[:3, 3] + u * move
            col, row = np.floor((points[:, :2] - self.origin) / self.cell).astype(int).T
            ok = (row >= 0) & (row < self.height.shape[0]) & (col >= 0) & (col < self.height.shape[1])
            np.minimum.at(self.height, (row[ok], col[ok]), points[ok, 2])


def new_clay(kind: str, canvas, margin_m: float, tool: Plate) -> Clay:
    """Untouched clay over the canvas and `margin_m` of board around it; `kind` is "physics" or "heightfield"."""
    model = HeightfieldClay
    if kind == "physics":
        from sim.physics_clay import PhysicsClay as model      # imported here: only this model needs Warp and a GPU
    shape = (round((canvas.height_m + 2 * margin_m) / CELL_M), round((canvas.width_m + 2 * margin_m) / CELL_M))
    return model((-margin_m, -margin_m), shape, CELL_M, tool)


def carve(clay: Clay, path: np.ndarray, time_s: np.ndarray) -> dict:
    """Drive a clay model along a tool path (N, 4, 4; NaN = tool away) and record what it did.

    Returns the untouched map's shape, cell and origin, and for every frame the cells whose height
    changed (`cell`, numbered along the flattened map) with their new `height_m`; frame i owns entries
    `start[i]:start[i + 1]`. `heights_over_time` plays this back, so drawing needs no clay model."""
    height, cell_m, origin_m = clay.height_map()
    before, cells, heights, was_away = height.copy(), [], [], True
    for pose, time in zip(path, time_s):
        away = bool(np.isnan(pose[0, 0]))
        clay.advance(None if away else pose, time)
        changed = np.zeros(0, int)
        if not (away and was_away):            # the clay changes only while the tool is in it, or has just left
            height = clay.height_map()[0]
            changed = np.flatnonzero(height != before)
            before.ravel()[changed] = height.ravel()[changed]
        cells.append(changed)
        heights.append(before.ravel()[changed])
        was_away = away
    return dict(shape=before.shape, cell_m=cell_m, origin_m=origin_m, start=np.cumsum([0] + [len(c) for c in cells]),
                cell=np.concatenate(cells), height_m=np.concatenate(heights))


def heights_over_time(carved: dict):
    """Play back `carve`: yields, frame by frame, (the height map after that frame, the cells it changed)."""
    height = np.zeros(carved["shape"], np.float32)
    for a, b in zip(carved["start"][:-1], carved["start"][1:]):
        height.ravel()[carved["cell"][a:b]] = carved["height_m"][a:b]
        yield height, carved["cell"][a:b]
