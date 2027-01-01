# modules/sim: simulated replay

The estimated tool carving simulated clay, rendered through the recording's camera, next to the real video.
If the estimate is right, the simulated grooves grow where and when the real ones do.

## Files, in the order they are used

| file | what it does |
| --- | --- |
| `replay.py` | the one command: recording -> video (camera left, simulation right). Start reading here |
| `tool_path.py` | from the smoothed trajectory to the tip poses that drive the clay; plate width, cut depth and groove colour measured from the recording |
| `clay.py` | the clay interface (`advance`, `height_map`), the plate-shaped tip, the quick clay model `HeightfieldClay`, and `carve` which drives a model along the path |
| `physics_clay.py` | the default clay model `PhysicsClay`: a small window of simulated clay that travels with the tool over a height map of the board |
| `mpm_step.py` | one time step of that simulation: the material point method (clay as particles on a grid) as Warp kernels |
| `scene.py` | MuJoCo scene that draws the result: board, clay surface, tool, the recording's camera |

## Run

Once: `third_party/setup_sim.sh` (its own Python env with MuJoCo and Warp; under a minute, 0.5 GB).
Before: `modules/pose/run_pose_pipeline.py` on the recording; the replay reads `pose/actions.npz`,
`pose/trajectory_smoothed_all.npz` and `pose/cache/2_canvas.pkl` from the recording's folder.

    source third_party/env_sim.sh
    $SIM_PYTHON modules/sim/replay.py data/trial1/Recording_1.db3                      # physics  -> data/trial1/pose/replay_physics.mp4
    $SIM_PYTHON modules/sim/replay.py data/trial1/Recording_1.db3 --clay heightfield   # preview  -> .../replay_heightfield.mp4
    $SIM_PYTHON modules/sim/replay.py data/trial1/Recording_1.db3 --seconds 20 28      # only that part of the recording

## How long it takes (RTX 3080 laptop card, nothing else on it)

| | trial1 (81 s, 1.7 m carved) | trial2 (127 s, 3.7 m carved) |
| --- | --- | --- |
| heightfield carve | 1 s | 2 s |
| physics carve | 3 min | 6.5 min (about 100 s per metre carved) |
| rendering and writing the video | 2.5 min | 4 min |

The physics result is kept in `pose/cache/sim_physics_<inputs>.pkl`, so a second run only renders. It is not
bit-reproducible: the graphics card adds in no fixed order, so two runs differ (removed clay by up to 1%, single
cells at the ends of grooves by millimetres). The heightfield carve is exactly reproducible.
What the physics model gets right and wrong, and the tests behind its constants: `docs/physics_clay_convergence.txt`.
