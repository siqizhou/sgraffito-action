"""One time step of the material point method, as Warp kernels (functions compiled for the graphics card).

The material point method: the clay is a cloud of particles, each standing for a small fixed volume. A time
step has three parts, run in this order by physics_clay.PhysicsClay:

    particles_to_grid    the particles hand their mass, momentum and the push of their stress to a grid
    grid_velocities      the grid turns momentum into velocity; the board, the window's border and the tool act here
    grid_to_particles    the particles take the velocity back, move, and update their deformation and stress
    move_tool            the tool moves on

This is the explicit MLS-MPM scheme of Hu et al. 2018 ("A moving least squares material point method ...").
The clay is elastoplastic: it springs back (is elastic) until its shear stress reaches the yield stress;
beyond that it flows and stays where it is put, without getting harder (the von Mises rule).

Simulation frame: x, y from the window's corner, z up from the board; metres, seconds, SI units throughout.
Grid node (i, j, k) is at ((i, j, k) - PAD) * cell size. The tool is a plate without an upper end, given by
its tip position, its velocity and its axes, each an array of one element so that PhysicsClay can change
them between batches of recorded time steps.
"""

import warp as wp

PAD = 2                  # grid nodes kept around the window: a particle reaches the 3 nearest nodes along each axis
TOUCH_CELLS = 0.5        # a grid node this close to the plate moves with it. A grid cannot hold an edge sharper than half
                         # a cell; without this clay leaks through the 2-cell-thick plate (test: groove 0.62 mm deep for a 1.09 mm cut)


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


@wp.func
def nodes_around(position: wp.vec3, inv_dx: float):
    """The first of the 3 x 3 x 3 grid nodes around a particle (its indices, as numbers), and the particle's
    position counted in cells from that node. `inv_dx` = 1 / cell size."""
    g = position * inv_dx + wp.vec3(float(PAD))
    base = wp.vec3(wp.floor(g[0] - 0.5), wp.floor(g[1] - 0.5), wp.floor(g[2] - 0.5))
    return base, g - base


@wp.kernel
def particles_to_grid(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), C: wp.array(dtype=wp.mat33), stress: wp.array(dtype=wp.mat33),
                      active: wp.array(dtype=int), inv_dx: float, dt: float, mass: float, volume: float,
                      grid_mv: wp.array3d(dtype=wp.vec3), grid_m: wp.array3d(dtype=float)):
    """Each active particle hands its mass, its momentum and the push of its stress to the 27 grid nodes around
    it. `C` is how the velocity varies around the particle (its velocity gradient); `mass` [kg] and `volume`
    [m3] are one particle's; `grid_mv` (momentum) and `grid_m` (mass) must be zero on entry."""
    p = wp.tid()
    if active[p] == 0:
        return
    base, f = nodes_around(x[p], inv_dx)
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
    friction, or come away from it). The tool's tip position, velocity and axes are arrays of one element,
    so that they can change between batches of recorded time steps; `half` as in `plate_distance`."""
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
    """Each active particle takes its new velocity from the grid, moves, and updates its elastic deformation
    `F` (how the clay around it is stretched and turned from its relaxed shape) and its stress. Where the
    shear stress would exceed the yield stress, the excess strain becomes permanent."""
    p = wp.tid()
    if active[p] == 0:
        return
    base, f = nodes_around(x[p], inv_dx)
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
    g = position * inv_dx + wp.vec3(float(PAD))                 # in grid cells
    if wp.min(g) < 1.5 or g[0] > float(grid_v.shape[0]) - 2.5 or g[1] > float(grid_v.shape[1]) - 2.5 or g[2] > float(grid_v.shape[2]) - 2.5:
        active[p] = 0
        return
    # Elastic strain: stretch the old one by this step's deformation, split it into stretches along three
    # perpendicular directions (singular value decomposition), then limit its shear part to what the clay can carry.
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
