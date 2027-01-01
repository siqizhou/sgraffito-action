"""The default clay model: the tool pushes the clay aside. Same interface as clay.HeightfieldClay (see clay.py).

Method: the material point method on the graphics card. The clay is a cloud of particles that is moved in
small time steps; one time step, and the clay's material law, are in mpm_step.py. This file decides which
clay is simulated: PhysicsClay keeps a height map of the whole board and a small window of particles.

What keeps it fast (tests and the accuracy each costs: docs/physics_clay_convergence.txt):
  * Only a small window of clay around the tool is simulated, and it travels with the tool. Clay that
    falls behind is frozen into the height map, clay that comes in ahead is created from the height map,
    clay in between keeps its state. For clay that does not harden the shape is the whole state.
  * Carving is far too slow for the clay's inertia to matter, so the groove depends on the path and not
    on the time taken. The tool is replayed along its path at a fixed speed, REPLAY_SPEED, faster than
    the hand but still slow enough for inertia not to show. `time_s` is therefore not used.
  * The time steps run on the graphics card in batches, with nothing read back in between.

What is not physics: the clay has no way to tear. A real plate cuts a chip that breaks off and falls (the
board is vertical; real grooves end without a mound). Here the clay scooped up in front of the plate is
removed once it is pushed out of the window or above HEADROOM_M.

Simulation frame: x, y from the window's corner, z up from the board (the clay surface starts at DEPTH_M); metres.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from sim.clay import Clay
from sim.mpm_step import PAD, grid_to_particles, grid_velocities, move_tool, particles_to_grid

REPLAY_SPEED = 0.3       # [m/s] tool speed in the simulation. Test: 0.1 and 0.3 give the same groove (depth within 0.03 mm),
                         # 1.0 digs 0.2 mm deeper (inertia). Density x speed^2 / yield stress = 0.009 here
COURANT = 0.5            # time step as a fraction of the time sound needs to cross a cell. Test: 0.25 to 0.6 give the same groove
BATCH_CELLS = 0.1        # the tool travels this fraction of a cell between two looks at where the window should be
MARGIN_M = 0.005         # clay simulated around the tool. Test: 8 mm gives the same groove, 3 mm ridges 13% higher
SHIFT_M = 0.002          # the window is re-centred after the tool has moved this far (any value gives the same clay)
DEPTH_M = 0.003          # clay thickness simulated; twice the deepest cut (1.4 mm). Test: 2 to 5 mm give the same groove
HEADROOM_M = 0.003       # clay scooped higher than this above the untouched surface is a chip and is removed.
                         # Test: 3 and 5 mm give the same groove and ridges, 2 mm ridges 40% higher
PARTICLES_PER_CELL = 2   # along each side of a cell, so 8 in a cell. Test: 3 give the same depth and width at 4 times the cost
# The material: soft modelling clay, textbook values, none measured here. Test (stiffness and yield stress at half and at
# double, friction 0 and 0.6): the groove's depth and width stay within 0.1 mm, the ridges change by up to half.
YOUNG_MODULUS = 1.0e6    # [Pa] stiffness: stress per unit of elastic stretch
POISSON_RATIO = 0.4      # how much the clay widens when squeezed; 0.5 = keeps its volume exactly
YIELD_STRESS = 2.0e4     # [Pa] shear stress at which the clay starts to flow
DENSITY = 1900.0         # [kg/m3]
TOOL_FRICTION = 0.3      # clay sliding on the steel plate: friction force / pressing force
# Gravity is left out: the weight of 3 mm of clay is 0.3% of the yield stress.


class PhysicsClay(Clay):
    """A window of elastoplastic clay that travels with the tool over a height map of the whole board.
    `self.height` is the board outside the window; inside, the particles are the clay."""

    def __init__(self, origin_m, shape, cell_m: float, tool):
        """Untouched clay: `shape` (rows, columns) cells of `cell_m`, cell [0, 0] at canvas position `origin_m`;
        `tool` is a clay.Plate. The simulation uses the same cells."""
        if not wp.get_device().is_cuda:
            raise RuntimeError("PhysicsClay needs Warp on a CUDA graphics card (on the CPU a recording takes hours)")
        super().__init__(origin_m, shape, cell_m, tool)
        self.margin, shift = round(MARGIN_M / cell_m), round(SHIFT_M / cell_m)      # in cells
        self.size = 2 * (self.margin + shift)                       # window edge in cells: the tool stays `margin` from its border
        self.corner = None                                          # window corner in map cells (col, row); None = no window

        # A cell's clay is a bundle of particle columns hanging from the surface; each particle stands for a fixed volume.
        s = cell_m / PARTICLES_PER_CELL
        across, below = (np.arange(PARTICLES_PER_CELL) + 0.5) * s, (np.arange(round((DEPTH_M + HEADROOM_M) / s)) + 0.5) * s
        self.in_cell = np.stack(np.meshgrid(below, across, across, indexing="ij")[::-1], -1).reshape(-1, 3)      # x, y, distance below the surface; top first
        self.layer_m = s / PARTICLES_PER_CELL**2                    # height of one particle's volume spread over a cell
        self.remainder = np.zeros(shape, np.float32)                # thickness too small for a particle, kept per cell
        count = self.size**2 * len(self.in_cell)                    # enough particles for a window full to the headroom

        shear, bulk = YOUNG_MODULUS / (2 * (1 + POISSON_RATIO)), YOUNG_MODULUS / (3 * (1 - 2 * POISSON_RATIO))    # stiffness against shear, and against squeezing
        self.dt = COURANT * cell_m / np.sqrt((bulk + 4 / 3 * shear) / DENSITY)      # sound speed from stiffness and density
        self.batch = max(int(BATCH_CELLS * cell_m / (REPLAY_SPEED * self.dt)), 1)   # time steps per batch
        grid = (self.size + 2 * PAD + 1, self.size + 2 * PAD + 1, round((DEPTH_M + HEADROOM_M) / cell_m) + 2 * PAD + 1)
        vec3, mat33 = (lambda n: wp.zeros(n, dtype=wp.vec3)), (lambda n: wp.zeros(n, dtype=wp.mat33))
        self.state = dict(x=vec3(count), v=vec3(count), C=mat33(count), F=mat33(count), stress=mat33(count))     # per particle, see the kernels
        self.on = wp.zeros(count, dtype=int)                        # 1 for the particles that exist
        self.grid_mv, self.grid_m = wp.zeros(grid, dtype=wp.vec3), wp.zeros(grid, dtype=float)
        self.tool_x, self.tool_v, self.tool_axes = vec3(1), vec3(1), mat33(1)
        half = wp.vec3(tool.width_m / 2, tool.thickness_m / 2, 0.0)
        x, v, C, F, stress = self.state.values()
        with wp.ScopedCapture() as capture:                         # record one batch of time steps, to replay it without Python in between
            for _ in range(self.batch):
                self.grid_mv.zero_()
                self.grid_m.zero_()
                wp.launch(particles_to_grid, count, [x, v, C, stress, self.on, 1 / cell_m, self.dt, DENSITY * s**3, s**3, self.grid_mv, self.grid_m])
                wp.launch(grid_velocities, grid, [self.grid_mv, self.grid_m, 1 / cell_m, TOOL_FRICTION, half, self.tool_x, self.tool_v, self.tool_axes])
                wp.launch(grid_to_particles, count, [x, v, C, F, stress, self.on, self.grid_mv, 1 / cell_m, self.dt, shear, bulk, YIELD_STRESS,
                                                     half, self.tool_x, self.tool_v, self.tool_axes])
                wp.launch(move_tool, 1, [self.tool_x, self.tool_v, self.dt])
        self.graph = capture.graph

    # -- interface ----------------------------------------------------------------------------------------
    def advance(self, T_canvas_tip: np.ndarray | None, time_s: float) -> None:
        """Move the tool in a straight line from its previous pose to this one, carving on the way. Poses arrive
        only while it carves, so at the start of a run it is lowered in from two cells above the clay; when it
        leaves (None) the window is frozen into the height map."""
        if T_canvas_tip is None and self.pose is not None:
            self._move_window(None)
        elif T_canvas_tip is not None:
            start = self.pose
            if start is None:
                start = T_canvas_tip.copy()
                start[2, 3] = self._surface_near(T_canvas_tip[:2, 3]) + 2 * self.cell
            self._move(start, T_canvas_tip)
        self.pose = T_canvas_tip

    def height_map(self):
        """Surface height [m], cell size [m], canvas position of cell [0, 0]; includes the window being carved."""
        height = self.height
        if self.corner is not None:
            height = height.copy()
            self._freeze(self.state["x"].numpy(), self.on.numpy() != 0, height)
        return height, self.cell, self.origin

    # -- the tool -----------------------------------------------------------------------------------------
    def _surface_near(self, xy_m) -> float:
        """Highest point of the clay within a plate width of this position [m]."""
        col, row = ((np.asarray(xy_m) - self.origin) / self.cell).astype(int)
        r = int(np.ceil(self.tool.width_m / self.cell))
        return float(self.height[max(row - r, 0):row + r + 1, max(col - r, 0):col + r + 1].max(initial=0.0))

    def _move(self, start: np.ndarray, end: np.ndarray) -> None:
        """Take the tool from one pose to another at the replay speed, turned as in the end pose."""
        axes = end[:3, :3] @ self.tool.axes()
        position, move = start[:3, 3].copy(), end[:3, 3] - start[:3, 3]
        batches = int(np.ceil(np.linalg.norm(move) / (REPLAY_SPEED * self.dt * self.batch)))
        for _ in range(batches):
            in_map = (position - [*self.origin, -DEPTH_M]) / [self.cell, self.cell, 1.0]       # x, y in cells of the height map, z from the board
            tip_cell = np.floor(in_map[:2]).astype(int)
            if self.corner is None or not np.all((tip_cell >= self.corner + self.margin) & (tip_cell < self.corner + self.size - self.margin)):
                self._move_window(tip_cell)
            self.tool_x.assign([[*(in_map[:2] - self.corner) * self.cell, in_map[2]]])
            self.tool_v.assign([move / (batches * self.batch * self.dt)])
            self.tool_axes.assign([axes])
            wp.capture_launch(self.graph)
            position += move / batches

    # -- the window ---------------------------------------------------------------------------------------
    def _freeze(self, x: np.ndarray, active: np.ndarray, height: np.ndarray) -> np.ndarray:
        """Write the window's surface into `height`: the volume of clay in each cell divided by the cell's area,
        so that freezing clay and creating it again neither adds nor loses any.
        Returns each particle's (col, row) in the height map."""
        if not np.isfinite(x[active]).all():
            raise RuntimeError("the clay simulation diverged (the time step is too long for this clay: see COURANT)")
        cell = np.floor(x[:, :2] / self.cell).astype(int).clip(0, self.size - 1)
        count = np.bincount(cell[active, 1] * self.size + cell[active, 0], minlength=self.size**2).reshape(self.size, self.size)
        rows, cols = slice(self.corner[1], self.corner[1] + self.size), slice(self.corner[0], self.corner[0] + self.size)
        height[rows, cols] = np.minimum(count * self.layer_m + self.remainder[rows, cols] - DEPTH_M, HEADROOM_M)      # more than the headroom: chips
        return cell + self.corner

    def _move_window(self, tip_cell) -> None:
        """Centre the window on the tool's cell (None: remove the window). Clay left behind is frozen into the
        height map, clay that stays keeps its state, and the cells that come in are filled up to the height map."""
        values = {name: array.numpy() for name, array in self.state.items()}
        x, old, active = values["x"], self.corner, self.on.numpy() != 0
        if old is not None:
            cell = self._freeze(x, active, self.height)
        if tip_cell is None:
            self.corner = None
            self.on.zero_()
            return
        self.corner = np.clip(tip_cell - self.size // 2, 0, np.array(self.height.shape[::-1]) - self.size)
        cols, rows = np.meshgrid(self.corner[0] + np.arange(self.size), self.corner[1] + np.arange(self.size))
        new = np.ones_like(cols, bool)                                           # the cells to fill: all of them, or
        if old is not None:                                                      # those the old window did not hold
            active &= np.all((cell >= self.corner) & (cell < self.corner + self.size), axis=1)
            x[:, :2] -= (self.corner - old) * self.cell
            new = ~((cols >= old[0]) & (cols < old[0] + self.size) & (rows >= old[1]) & (rows < old[1] + self.size))
        cols, rows = cols[new], rows[new]
        thickness = DEPTH_M + self.height[rows, cols]
        count = np.round(thickness / self.layer_m).astype(int)                   # particles that make up this thickness
        self.remainder[rows, cols] = thickness - count * self.layer_m            # what they cannot represent is added back in _freeze
        points = np.stack([cols - self.corner[0], rows - self.corner[1], np.zeros(len(cols))], -1)[:, None] * self.cell + self.in_cell * [1, 1, -1]
        points[..., 2] += thickness[:, None]                                     # the bundle hangs from the surface
        points = points[(np.arange(len(self.in_cell)) < count[:, None]) & (points[..., 2] > 0)]
        free = np.nonzero(~active)[0][:len(points)]                              # unused particles become the new clay, at rest and relaxed
        x[free], values["v"][free], values["C"][free], values["F"][free], values["stress"][free] = points[:len(free)], 0.0, 0.0, np.eye(3), 0.0
        active[free] = True
        for name, array in self.state.items():
            array.assign(values[name])
        self.on.assign(active.astype(np.int32))
