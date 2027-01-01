"""The default clay model: the tool pushes the clay aside. Same interface as clay.HeightfieldClay.

Elastoplastic clay simulated with Newton's implicit MPM solver (particles of clay on a grid), on the
graphics card. The whole board at half-millimetre detail does not fit in memory, so only a small patch
of clay around the tool is simulated. The patch's only lasting state is the height map: it is filled
with fresh clay up to the map when it is placed, and written back to the map when the tool leaves it.
That is exact for clay that does not harden, where the shape is the whole state.

This file holds the prototype (about 200 times slower than real time). A faster PhysicsClay can replace
the class below; nothing else needs to change as long as the constructor's first four arguments,
`advance` and `height_map` stay.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import grey_dilation
from scipy.spatial.transform import Rotation

# None of these numbers is fitted to a recording. The material is not measured: the recordings hold no forces,
# and the groove's shape hardly changes with stiffness or strength (docs/findings.txt, physics clay prototype).
YOUNG_MODULUS, POISSON_RATIO = 1.0e6, 0.4      # stiffness [Pa] and sideways bulging: soft modelling clay, textbook range
YIELD_STRESS = 2.0e4      # stress [Pa] at which the clay starts to flow: soft modelling clay, textbook range
DENSITY = 1900.0          # [kg/m^3], wet clay
TOOL_FRICTION = 0.3       # steel on wet clay, assumed
PATCH_M = (0.020, 0.028)  # simulated patch along x and y: room for several plate widths around the tool, about 3 GB on the card
DEPTH_M = 0.003           # how deep the patch reaches: more than twice any cut depth
SPARE_M = 0.002           # room above the surface for clay that piles up; clay piled higher than half of it is dropped
MARGIN_M = 0.006          # the patch moves on when the tip comes this close to its edge: two plate widths
LIFT_M = 0.003            # the tool enters and leaves the clay from this far above the carving pose, clear of any pile
PLUNGE_S = 0.1            # time taken to lower the tool in or lift it out; assumed (a real plunge was not measured)
SHAFT_M = 0.02            # how much of the tool above the tip is modelled; far more than any cut depth
PARTICLES_PER_CELL = 2    # along each axis (8 per cell), the usual choice for this method
MAX_TIME_STEP_S = 1 / 960 # numerical; taken over from the prototype (data/agent_results/mpm/), not re-tested here
MAX_STEP_CELLS = 1 / 16   # numerical; the tool moves at most this part of a cell per step. Taken over likewise


class PhysicsClay:
    """A patch of elastoplastic clay that follows the tool over a height map of the whole board."""

    def __init__(self, origin_m, shape, cell_m: float, tool):
        """Untouched clay: `shape` (rows, columns) cells of `cell_m`, cell [0, 0] at canvas position `origin_m`;
        `tool` is a clay.Plate."""
        import newton          # imported here so that the rest of the package works without Newton and Warp
        import warp as wp
        from newton.solvers import SolverImplicitMPM
        self.origin, self.cell, self.tool = np.asarray(origin_m, float), cell_m, tool
        self.height = np.zeros(shape, np.float32)
        self.patch_m = np.array(PATCH_M)
        self.pose, self.time_s, self.corner = None, None, None      # corner: patch corner in map cells (col, row), None = no patch
        self.steps = 0

        # Columns of particles that hang from the surface, so a patch filled from the height map reproduces it exactly.
        s = self.spacing_m = cell_m / PARTICLES_PER_CELL
        self.column_xy = np.stack(np.meshgrid(*(np.arange(0.5 * s, extent, s) for extent in PATCH_M), indexing="ij"), -1).reshape(-1, 2)
        self.below_m = (np.arange(round((DEPTH_M + SPARE_M) / s)) + 0.5) * s     # particle centres below the surface; spare ones for piled-up clay
        count = len(self.column_xy) * len(self.below_m)

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, -9.81, 0.0))   # the board is vertical: gravity is along -y
        SolverImplicitMPM.register_custom_attributes(builder)
        builder.add_ground_plane()                                                        # the board behind the clay
        builder.add_particles(pos=np.zeros((count, 3)), vel=np.zeros((count, 3)), mass=np.full(count, DENSITY * s**3), radius=np.full(count, 0.5 * s))
        body = builder.add_body(is_kinematic=True)
        builder.add_shape_box(body, hx=tool.width_m / 2, hy=tool.thickness_m / 2, hz=SHAFT_M / 2,
                              cfg=newton.ModelBuilder.ShapeConfig(density=0.0, mu=TOOL_FRICTION),
                              xform=wp.transform((0.0, 0.0, -SHAFT_M / 2), wp.quat(*Rotation.from_rotvec([0, 0, tool.angle_rad]).as_quat())))
        self.model = builder.finalize()
        self.model.mpm.young_modulus.fill_(YOUNG_MODULUS)
        self.model.mpm.poisson_ratio.fill_(POISSON_RATIO)
        self.model.mpm.yield_stress.fill_(YIELD_STRESS)
        self.model.mpm.friction.fill_(0.0)                 # strength does not depend on pressure (von Mises), as for wet clay
        self.model.mpm.tensile_yield_ratio.fill_(1.0)      # as strong in tension as in compression (cohesive)
        self.model.mpm.yield_pressure.fill_(1.0e10)        # wet clay does not compact
        config = SolverImplicitMPM.Config(voxel_size=cell_m, max_iterations=50, tolerance=1e-5, strain_basis="P1d",
                                          integration_scheme="gimp", collider_basis="pic27", grid_type="sparse",
                                          max_active_cell_count=count // PARTICLES_PER_CELL**3,
                                          # the clay stays in the patch, so its 8-voxel grid leaves are few: bound them, or memory is
                                          # reserved for one leaf per active cell (several GB)
                                          max_leaf_node_count=int(np.prod(np.ceil(np.array([*PATCH_M, DEPTH_M + 2 * SPARE_M]) / cell_m / 8) + 2)))
        self.solver = SolverImplicitMPM(self.model, config)
        # The clay sticks to the board (gravity is along it, so friction alone would let it slide off) and not to the tool.
        self.solver.setup_collider(collider_body_ids=[-1, body], collider_adhesion=[1.0e5, 0.0])
        self.flags_active = self.model.particle_flags.numpy()
        self.state, self.fresh = self.model.state(), self.model.state()
        self.changed = newton.ModelFlags.PARTICLE_PROPERTIES

    # -- interface ----------------------------------------------------------------------------------------
    def advance(self, T_canvas_tip: np.ndarray | None, time_s: float = 0.0) -> None:
        """Move the tool to this pose. Poses arrive only while it carves, so at the start of a run it is
        lowered in from LIFT_M above, and when it leaves (None) it is lifted out and the patch is kept."""
        lifted = np.eye(4)
        lifted[2, 3] = LIFT_M
        if T_canvas_tip is None and self.pose is not None:
            self._move(self.pose, lifted @ self.pose, PLUNGE_S)
            self._write_back()
        elif T_canvas_tip is not None and self.pose is None:
            self._move(lifted @ T_canvas_tip, T_canvas_tip, PLUNGE_S)
        elif T_canvas_tip is not None:
            self._move(self.pose, T_canvas_tip, max(time_s - self.time_s, 1e-3))
        self.pose, self.time_s = T_canvas_tip, time_s

    def height_map(self):
        """Surface height [m], cell size [m], canvas position of cell [0, 0]; includes the patch being carved."""
        height = self.height
        if self.corner is not None:
            height = height.copy()
            height[self._cells()] = self._patch_height()
        return height, self.cell, self.origin

    # -- the patch ----------------------------------------------------------------------------------------
    def _move(self, start, end, duration):
        """Take the tool from one pose to another in steps small enough for the contact to follow."""
        move = end[:3, 3] - start[:3, 3]
        steps = max(int(np.ceil(duration / MAX_TIME_STEP_S)), int(np.ceil(np.linalg.norm(move) / (MAX_STEP_CELLS * self.cell))), 1)
        rotations = Rotation.from_matrix([start[:3, :3], end[:3, :3]])
        turn = (rotations[1] * rotations[0].inv()).as_rotvec()
        for u in np.arange(1, steps + 1) / steps:
            position, quaternion = start[:3, 3] + u * move, (Rotation.from_rotvec(u * turn) * rotations[0]).as_quat()
            tip_cells = (position[:2] - self.origin) / self.cell
            margin, size = MARGIN_M / self.cell, self.patch_m / self.cell
            if self.corner is not None and not np.all((tip_cells > self.corner + margin) & (tip_cells < self.corner + size - margin)):
                self._write_back()                                   # the tool is about to leave the patch: move the patch
            if self.corner is None:
                self._place_patch(tip_cells, move[:2], position, Rotation.from_quat(quaternion).as_matrix())
            local = position - np.array([*(self.origin + self.corner * self.cell), -DEPTH_M])
            self.state.body_q.assign(np.array([[*local, *quaternion]], np.float32))
            self.state.body_qd.assign(np.array([[*move / duration, *turn / duration]], np.float32))
            if self.steps_in_patch == 0:
                self.solver.reset(self.state)
            self.solver.step(self.state, self.state, None, None, duration / steps)
            self.steps, self.steps_in_patch = self.steps + 1, self.steps_in_patch + 1
            if self.steps % 50 == 0 and not np.isfinite(self.state.particle_q.numpy()).all():
                raise RuntimeError(f"the clay simulation diverged: step {self.steps}, tool at {position}")

    def _cells(self):
        """The part of the height map the patch covers, as (rows, columns) slices."""
        size = np.round(self.patch_m / self.cell).astype(int)
        return slice(self.corner[1], self.corner[1] + size[1]), slice(self.corner[0], self.corner[0] + size[0])

    def _place_patch(self, tip_cells, direction, position, rotation):
        """Fresh clay filled up to the height map, placed so that the tool has the most room ahead."""
        size = np.round(self.patch_m / self.cell).astype(int)
        ahead = direction / max(np.linalg.norm(direction), 1e-9) * (0.5 * size - MARGIN_M / self.cell - 1)
        self.corner = np.clip(np.round(tip_cells + ahead).astype(int) - size // 2, 0, np.array(self.height.shape[::-1]) - size)
        col, row = (self.column_xy / self.cell).astype(int).T
        # A plate ploughs the clay it displaces into a mound ahead of it, which grows with the stroke. The model has no
        # fracture, so nothing ever breaks off; clay piled higher than `shed_m` is dropped here, when the patch moves on.
        self.height[self._cells()] = np.minimum(self.height[self._cells()], (SPARE_M / 2))
        z = (DEPTH_M + self.height[self._cells()][row, col])[:, None] - self.below_m
        points = np.concatenate([np.repeat(self.column_xy, len(self.below_m), 0), z.reshape(-1, 1)], 1)
        tip_local = position - np.array([*(self.origin + self.corner * self.cell), -DEPTH_M])
        inside = self.tool.inside((points - tip_local) @ rotation)               # clay cannot be where the tool already is
        self.state.particle_q.assign(points.astype(np.float32))
        self.state.particle_qd.zero_()
        for name in ("particle_qd_grad", "particle_elastic_strain", "particle_Jp", "particle_stress", "particle_transform"):
            getattr(self.state.mpm, name).assign(getattr(self.fresh.mpm, name))
        self.model.particle_flags.assign(np.where((z.ravel() > 0.5 * self.spacing_m) & ~inside, self.flags_active, 0))      # nothing below the board
        self.solver.notify_model_changed(self.changed)
        self.steps_in_patch = 0

    def _write_back(self):
        """The tool has left the patch: keep what it did to the surface."""
        self.height[self._cells()] = self._patch_height()
        self.corner = None
        self.solver.check_sparse_grid_rebuild_status()

    def _patch_height(self) -> np.ndarray:
        """Surface height over the patch: the top of the highest particle in each cell."""
        q = self.state.particle_q.numpy()[self.model.particle_flags.numpy() != 0]
        if not np.isfinite(q).all():
            raise RuntimeError("the clay simulation diverged")
        cols, rows = np.round(self.patch_m / self.cell).astype(int)
        col, row = np.floor(q[:, :2] / self.cell).astype(int).T
        ok = (col >= 0) & (col < cols) & (row >= 0) & (row < rows)
        top = np.full((rows, cols), -np.inf, np.float32)
        np.maximum.at(top, (row[ok], col[ok]), q[ok, 2] + 0.5 * self.spacing_m - DEPTH_M)
        return np.where(np.isfinite(top), top, grey_dilation(top, 3))          # a cell left empty takes its highest neighbour
