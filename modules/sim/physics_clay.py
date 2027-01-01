"""The default clay model: the tool pushes the clay aside. Same interface as clay.HeightfieldClay.

    clay = PhysicsClay(origin_m, shape, cell_m, tool)    # untouched clay; `tool` is a clay.Plate
    clay.advance(T_canvas_tip, time_s)                   # move the tool to this pose; None = the tool is away
    clay.height_map()                                    # (height [m], cell size [m], canvas position [m] of cell [0, 0])

Method: the explicit material point method (MLS-MPM, Hu et al. 2018) written in Warp, on the graphics card.
The clay is a cloud of particles; in every time step they hand their momentum and stress to a grid, the
grid is moved (here the tool and the board act), and the particles take the motion back. The clay is
elastic until its shear stress reaches `yield_stress`, then it flows and does not harden (von Mises).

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
removed once it is pushed out of the window or above `headroom_m`; see HEADROOM_M.

Simulation frame: x, y from the window's corner, z up from the board (the clay surface starts at `depth_m`).
"""

from __future__ import annotations

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

PAD = 2                  # grid nodes kept around the window: a particle reaches the 3 nearest nodes along each axis
TOUCH_CELLS = 0.5        # a grid node this close to the plate moves with it. A grid cannot hold an edge sharper than half
                         # a cell; without this clay leaks through the 2-cell-thick plate (test: groove 0.62 mm deep for a 1.09 mm cut)
REPLAY_SPEED = 0.3       # [m/s] tool speed in the simulation. Test: 0.1 and 0.3 give the same groove (depth within 0.03 mm),
                         # 1.0 digs 0.2 mm deeper (inertia). Density x speed^2 / yield stress = 0.009 here
COURANT = 0.5            # time step as a fraction of the time sound needs to cross a cell. Test: 0.25 to 0.6 give the same groove
BATCH_CELLS = 0.1        # the tool travels this fraction of a cell between two looks at where the window should be
MARGIN_M = 0.005         # clay simulated around the tool. Test: 8 mm gives the same groove, 3 mm ridges 13% higher
SHIFT_M = 0.002          # the window is re-centred after the tool has moved this far (any value gives the same clay)
DEPTH_M = 0.003          # clay thickness simulated; twice the deepest cut (1.4 mm). Test: 2 to 5 mm give the same groove
HEADROOM_M = 0.003       # clay scooped higher than this above the untouched surface is a chip and is removed.
                         # Test: 3 and 5 mm give the same groove and ridges, 2 mm ridges 40% higher


@wp.func
def plate_distance(point: wp.vec3, tip: wp.vec3, axes: wp.mat33, half: wp.vec3):
    """How far a point is from the plate's surface (negative = inside) and the outward direction of the
    nearest face. `axes`: the plate's wide side, thin side and the tool axis towards the tip, as columns;
    `half`: half its width and half its thickness. The plate has no upper end."""
    local = wp.transpose(axes) * (point - tip)
    d = wp.vec3(wp.abs(local[0]) - half[0], wp.abs(local[1]) - half[1], local[2])
    normal = wp.vec3(0.0, 0.0, 1.0)
    distance = d[2]
    if d[0] > distance:
        distance = d[0]
        normal = wp.vec3(wp.sign(local[0]), 0.0, 0.0)
    if d[1] > distance:
        distance = d[1]
        normal = wp.vec3(0.0, wp.sign(local[1]), 0.0)
    return distance, axes * normal


@wp.func
def node_weights(f: wp.vec3):
    """How a particle is shared among the three nearest grid nodes along each axis (quadratic B-spline);
    `f` is its position counted in cells from the first of them. Row = node, column = axis."""
    return wp.matrix_from_rows(0.5 * wp.cw_mul(wp.vec3(1.5) - f, wp.vec3(1.5) - f), wp.vec3(0.75) - wp.cw_mul(f - wp.vec3(1.0), f - wp.vec3(1.0)),
                               0.5 * wp.cw_mul(f - wp.vec3(0.5), f - wp.vec3(0.5)))


@wp.kernel
def particles_to_grid(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), C: wp.array(dtype=wp.mat33), stress: wp.array(dtype=wp.mat33),
                      active: wp.array(dtype=int), inv_dx: float, dt: float, mass: float, volume: float,
                      grid_mv: wp.array3d(dtype=wp.vec3), grid_m: wp.array3d(dtype=float)):
    """Each particle hands its mass, its momentum and the push of its stress to the 27 grid nodes around it.
    `C` is how the velocity varies around the particle (its velocity gradient)."""
    p = wp.tid()
    if active[p] == 0:
        return
    g = x[p] * inv_dx + wp.vec3(float(PAD))
    base = wp.vec3(wp.floor(g[0] - 0.5), wp.floor(g[1] - 0.5), wp.floor(g[2] - 0.5))
    f = g - base
    w = node_weights(f)
    affine = stress[p] * (-dt * volume * 4.0 * inv_dx * inv_dx) + C[p] * mass
    for i in range(3):
        for j in range(3):
            for k in range(3):
                offset = (wp.vec3(float(i), float(j), float(k)) - f) / inv_dx
                weight = w[i, 0] * w[j, 1] * w[k, 2]
                wp.atomic_add(grid_mv, int(base[0]) + i, int(base[1]) + j, int(base[2]) + k, weight * (mass * v[p] + affine * offset))
                wp.atomic_add(grid_m, int(base[0]) + i, int(base[1]) + j, int(base[2]) + k, weight * mass)


@wp.kernel
def grid_velocities(grid_mv: wp.array3d(dtype=wp.vec3), grid_m: wp.array3d(dtype=float), inv_dx: float, friction: float, half: wp.vec3,
                    tool_x: wp.array(dtype=wp.vec3), tool_v: wp.array(dtype=wp.vec3), tool_axes: wp.array(dtype=wp.mat33)):
    """Momentum to velocity on every node (written into `grid_mv`), then the boundaries: the clay sticks to the
    board and to the clay around the window, and cannot move into the tool (it may slide along it with
    friction, or come away from it)."""
    i, j, k = wp.tid()
    velocity = wp.vec3(0.0)
    if grid_m[i, j, k] > 0.0:
        velocity = grid_mv[i, j, k] / grid_m[i, j, k]
    if k <= PAD or i <= PAD or j <= PAD or i >= grid_m.shape[0] - PAD - 1 or j >= grid_m.shape[1] - PAD - 1:
        velocity = wp.vec3(0.0)
    point = wp.vec3(float(i - PAD), float(j - PAD), float(k - PAD)) / inv_dx
    distance, normal = plate_distance(point, tool_x[0], tool_axes[0], half)
    if distance < TOUCH_CELLS / inv_dx:
        relative = velocity - tool_v[0]
        approach = wp.dot(relative, normal)
        if approach < 0.0:
            slide = relative - approach * normal
            speed = wp.length(slide)
            if speed > 0.0:
                slide = slide * wp.max(0.0, 1.0 + friction * approach / speed)
            velocity = tool_v[0] + slide
    grid_mv[i, j, k] = velocity


@wp.kernel
def grid_to_particles(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), C: wp.array(dtype=wp.mat33), F: wp.array(dtype=wp.mat33),
                      stress: wp.array(dtype=wp.mat33), active: wp.array(dtype=int), grid_v: wp.array3d(dtype=wp.vec3),
                      inv_dx: float, dt: float, shear_modulus: float, bulk_modulus: float, yield_stress: float, half: wp.vec3,
                      tool_x: wp.array(dtype=wp.vec3), tool_v: wp.array(dtype=wp.vec3), tool_axes: wp.array(dtype=wp.mat33)):
    """Each particle takes its new velocity from the grid, moves, and updates its elastic deformation `F` and
    its stress. Where the shear stress would exceed the yield stress, the excess strain becomes permanent."""
    p = wp.tid()
    if active[p] == 0:
        return
    g = x[p] * inv_dx + wp.vec3(float(PAD))
    base = wp.vec3(wp.floor(g[0] - 0.5), wp.floor(g[1] - 0.5), wp.floor(g[2] - 0.5))
    f = g - base
    w = node_weights(f)
    velocity = wp.vec3(0.0)
    gradient = wp.mat33(0.0)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                node_v = grid_v[int(base[0]) + i, int(base[1]) + j, int(base[2]) + k]
                weight = w[i, 0] * w[j, 1] * w[k, 2]
                velocity += weight * node_v
                gradient += wp.outer(node_v, wp.vec3(float(i), float(j), float(k)) - f) * (weight * 4.0 * inv_dx)
    position = x[p] + dt * velocity
    # The tool is solid: a particle that ends inside it is put back on its nearest face.
    distance, normal = plate_distance(position, tool_x[0] + dt * tool_v[0], tool_axes[0], half)
    if distance < 0.0:
        position -= distance * normal
        velocity -= wp.min(wp.dot(velocity - tool_v[0], normal), 0.0) * normal
    # Clay pushed out of the window, or above the headroom (the top of the grid), is a chip: it is removed.
    g = position * inv_dx + wp.vec3(float(PAD))
    if wp.min(g) < 1.5 or g[0] > float(grid_v.shape[0]) - 2.5 or g[1] > float(grid_v.shape[1]) - 2.5 or g[2] > float(grid_v.shape[2]) - 2.5:
        active[p] = 0
        return
    # Elastic strain: stretch the old one by this step's deformation, then limit its shear part to what the clay can carry.
    U, stretch, V = wp.svd3((wp.identity(3, dtype=float) + dt * gradient) * F[p])
    strain = wp.vec3(wp.log(wp.max(stretch[0], 1.0e-6)), wp.log(wp.max(stretch[1], 1.0e-6)), wp.log(wp.max(stretch[2], 1.0e-6)))
    volume_strain = strain[0] + strain[1] + strain[2]
    shear = strain - wp.vec3(volume_strain / 3.0)
    limit = wp.sqrt(2.0 / 3.0) * yield_stress / (2.0 * shear_modulus)       # von Mises
    if wp.length(shear) > limit:
        shear = shear * (limit / wp.length(shear))
    strain = shear + wp.vec3(volume_strain / 3.0)
    x[p] = position
    v[p] = velocity
    C[p] = gradient
    F[p] = U * wp.diag(wp.vec3(wp.exp(strain[0]), wp.exp(strain[1]), wp.exp(strain[2]))) * wp.transpose(V)
    stress[p] = U * wp.diag(2.0 * shear_modulus * shear + wp.vec3(bulk_modulus * volume_strain)) * wp.transpose(U)


@wp.kernel
def move_tool(tool_x: wp.array(dtype=wp.vec3), tool_v: wp.array(dtype=wp.vec3), dt: float):
    """The tool moves on at its constant velocity."""
    tool_x[0] = tool_x[0] + dt * tool_v[0]


class PhysicsClay:
    """A window of elastoplastic clay that travels with the tool over a height map of the whole board."""

    def __init__(self, origin_m, shape, cell_m: float, tool, young_modulus: float = 1.0e6, poisson_ratio: float = 0.4,
                 yield_stress: float = 2.0e4, density: float = 1900.0, tool_friction: float = 0.3, particles_per_cell: int = 2):
        """Untouched clay: `shape` (rows, columns) cells of `cell_m`, cell [0, 0] at canvas position `origin_m`;
        `tool` is a clay.Plate. The simulation uses the same cells. Material: soft modelling clay, textbook
        values in SI units (stiffness, strength, density, friction on steel); the groove's shape hardly
        depends on them, only the force does. Gravity is left out: the clay's weight is 0.3% of its strength."""
        if not wp.get_device().is_cuda:
            raise RuntimeError("PhysicsClay needs Warp on a CUDA graphics card (on the CPU a recording takes hours)")
        self.origin, self.cell, self.tool = np.asarray(origin_m, float), cell_m, tool
        self.height = np.zeros(shape, np.float32)                   # the board's surface outside the window
        self.margin, shift = round(MARGIN_M / cell_m), round(SHIFT_M / cell_m)      # in cells
        self.size = 2 * (self.margin + shift)                       # window edge in cells: the tool stays `margin` from its border
        self.pose, self.corner = None, None                         # corner: window corner in map cells (col, row); None = no window
        self.steps = 0                                              # time steps taken so far

        # A cell's clay is a bundle of particle columns hanging from the surface; each particle stands for a fixed volume.
        s = cell_m / particles_per_cell
        across, below = (np.arange(particles_per_cell) + 0.5) * s, (np.arange(round((DEPTH_M + HEADROOM_M) / s)) + 0.5) * s
        self.in_cell = np.stack(np.meshgrid(below, across, across, indexing="ij")[::-1], -1).reshape(-1, 3)      # x, y, distance below the surface; top first
        self.layer_m = s / particles_per_cell**2                    # height of one particle's volume spread over a cell
        self.remainder = np.zeros(shape, np.float32)                # thickness too small for a particle, kept per cell
        count = self.size**2 * len(self.in_cell)                    # enough particles for a window full to the headroom

        shear, bulk = young_modulus / (2 * (1 + poisson_ratio)), young_modulus / (3 * (1 - 2 * poisson_ratio))
        self.dt = COURANT * cell_m / np.sqrt((bulk + 4 / 3 * shear) / density)      # sound speed from stiffness and density
        self.batch = max(int(BATCH_CELLS * cell_m / (REPLAY_SPEED * self.dt)), 1)   # time steps per batch
        grid = (self.size + 2 * PAD + 1, self.size + 2 * PAD + 1, round((DEPTH_M + HEADROOM_M) / cell_m) + 2 * PAD + 1)
        vec3, mat33 = (lambda n: wp.zeros(n, dtype=wp.vec3)), (lambda n: wp.zeros(n, dtype=wp.mat33))
        self.state = dict(x=vec3(count), v=vec3(count), C=mat33(count), F=mat33(count), stress=mat33(count))
        self.on, self.active = wp.zeros(count, dtype=int), np.zeros(count, bool)    # which particles exist: on the card, and its copy here
        self.grid_mv, self.grid_m = wp.zeros(grid, dtype=wp.vec3), wp.zeros(grid, dtype=float)
        self.tool_x, self.tool_v, self.tool_axes = vec3(1), vec3(1), mat33(1)
        half = wp.vec3(tool.width_m / 2, tool.thickness_m / 2, 0.0)
        x, v, C, F, stress = self.state.values()
        with wp.ScopedCapture() as capture:                         # record one batch of time steps, to replay it without Python in between
            for _ in range(self.batch):
                self.grid_mv.zero_()
                self.grid_m.zero_()
                wp.launch(particles_to_grid, count, [x, v, C, stress, self.on, 1 / cell_m, self.dt, density * s**3, s**3, self.grid_mv, self.grid_m])
                wp.launch(grid_velocities, grid, [self.grid_mv, self.grid_m, 1 / cell_m, tool_friction, half, self.tool_x, self.tool_v, self.tool_axes])
                wp.launch(grid_to_particles, count, [x, v, C, F, stress, self.on, self.grid_mv, 1 / cell_m, self.dt, shear, bulk, yield_stress,
                                                     half, self.tool_x, self.tool_v, self.tool_axes])
                wp.launch(move_tool, 1, [self.tool_x, self.tool_v, self.dt])
        self.graph = capture.graph

    # -- interface ----------------------------------------------------------------------------------------
    def advance(self, T_canvas_tip: np.ndarray | None, time_s: float = 0.0) -> None:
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
        axes = end[:3, :3] @ Rotation.from_rotvec([0, 0, self.tool.angle_rad]).as_matrix()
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
            self.steps += self.batch

    # -- the window ---------------------------------------------------------------------------------------
    def _freeze(self, x: np.ndarray, active: np.ndarray, height: np.ndarray) -> np.ndarray:
        """Write the window's surface into `height`: the volume of clay in each cell divided by the cell's area,
        so that freezing clay and creating it again neither adds nor loses any.
        Returns each particle's (col, row) in the height map."""
        if not np.isfinite(x[active]).all():
            raise RuntimeError(f"the clay simulation diverged (time step {self.steps})")
        cell = np.floor(x[:, :2] / self.cell).astype(int).clip(0, self.size - 1)
        count = np.bincount(cell[active, 1] * self.size + cell[active, 0], minlength=self.size**2).reshape(self.size, self.size)
        rows, cols = slice(self.corner[1], self.corner[1] + self.size), slice(self.corner[0], self.corner[0] + self.size)
        height[rows, cols] = np.minimum(count * self.layer_m + self.remainder[rows, cols] - DEPTH_M, HEADROOM_M)      # more than the headroom: chips
        return cell + self.corner

    def _move_window(self, tip_cell) -> None:
        """Centre the window on the tool's cell (None: remove the window). Clay left behind is frozen into the
        height map, clay that stays keeps its state, and the cells that come in are filled up to the height map."""
        values = {name: array.numpy() for name, array in self.state.items()}
        x, old = values["x"], self.corner
        if old is not None:
            self.active = self.on.numpy() != 0
            cell = self._freeze(x, self.active, self.height)
        self.corner = None if tip_cell is None else np.clip(tip_cell - self.size // 2, 0, np.array(self.height.shape[::-1]) - self.size)
        if self.corner is None:
            self.active[:] = False
        else:
            cols, rows = np.meshgrid(self.corner[0] + np.arange(self.size), self.corner[1] + np.arange(self.size))
            new = np.ones_like(cols, bool)
            if old is not None:
                self.active &= np.all((cell >= self.corner) & (cell < self.corner + self.size), axis=1)
                x[:, :2] -= (self.corner - old) * self.cell
                new = ~((cols >= old[0]) & (cols < old[0] + self.size) & (rows >= old[1]) & (rows < old[1] + self.size))
            cols, rows = cols[new], rows[new]
            thickness = DEPTH_M + self.height[rows, cols]
            count = np.round(thickness / self.layer_m).astype(int)                   # particles that make up this thickness
            self.remainder[rows, cols] = thickness - count * self.layer_m            # what they cannot represent is added back in _freeze
            points = np.stack([cols - self.corner[0], rows - self.corner[1], np.zeros(len(cols))], -1)[:, None] * self.cell + self.in_cell * [1, 1, -1]
            points[..., 2] += thickness[:, None]                                     # the bundle hangs from the surface
            points = points[(np.arange(len(self.in_cell)) < count[:, None]) & (points[..., 2] > 0)]
            free = np.nonzero(~self.active)[0][:len(points)]
            x[free], values["v"][free], values["C"][free], values["F"][free], values["stress"][free] = points[:len(free)], 0.0, 0.0, np.eye(3), 0.0
            self.active[free] = True
            for name, array in self.state.items():
                array.assign(values[name])
        self.on.assign(self.active.astype(np.int32))
