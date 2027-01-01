"""Simulated replay: the estimated tool carving simulated clay, rendered through the real camera.

    replay.py         one command: recording -> video of the camera next to the simulation (start reading here)
    tool_path.py      from the smoothed trajectory to the tip poses that drive the clay; the tip measured from the marks
    clay.py           the clay interface, the plate-shaped tip and the quick clay model (height map, no physics)
    physics_clay.py   the default clay model: a window of simulated clay that travels with the tool, on the graphics card
    mpm_step.py       one time step of that simulation (material point method, written in Warp)
    scene.py          MuJoCo scene: board, clay surface, tool and the recording's camera

Needs its own Python env (third_party/setup_sim.sh) and the results of modules/pose/run_pose_pipeline.py
(strokes.npz, trajectory_smoothed_all.npz and the cached canvas). How to run: README.md.
"""
