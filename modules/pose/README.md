# pose: where the tool tip is, in every frame

Takes one recording (`.db3`) and writes the tool-tip trajectory in the canvas frame, the actions, and one
HTML page. Canvas frame: origin at the bottom-left board marker on the clay surface, x right, y up, z out
of the clay; metres, seconds. A pose `T_a_b` takes a point from frame b to frame a.

## Run

    source third_party/env.sh
    $FP_PYTHON modules/pose/run_pose_pipeline.py data/trial1/Recording_1.db3
    $FP_PYTHON modules/pose/run_pose_pipeline.py data/trial2/Recording_2.db3 --calibration-from data/trial1/Recording_1.db3

Results go next to the recording (see Outputs below). Each stage keeps its result in `pose/cache/`: delete
a file there to redo that stage, or pass `--force` to redo all.
`--calibration-from` reuses the cube and tip calibration of another recording of the same tool.

A tool with no marker cube on it (trial 3) is named with a phrase instead; this path also needs SAM 3
(`third_party/setup_sam.sh`, once):

    source third_party/env_sam.sh
    $FP_PYTHON modules/pose/run_pose_pipeline.py data/trial3/recording2_realsense.db3 --tool-phrase "white star-shaped object"

Check a trajectory against the marks on the clay (needs the stage caches):

    $FP_PYTHON modules/pose/evaluate.py data/trial1/Recording_1.db3 data/trial2/Recording_2.db3

## Files, in pipeline order

| File | What it does |
| --- | --- |
| `run_pose_pipeline.py` | Start here: runs the stages in order, one function per stage |
| `config.py` | The settings a new recording might need changed (marker numbers, contact band) |
| `rgbd.py` | Before stage 1: colour and depth frames on one pixel grid, with their times |
| `markers.py` | Stage 1: the printed markers (ArUco) in a frame, measured in 3D with depth |
| `canvas.py` | Stage 2: the clay surface and the canvas frame |
| `marker_cube.py` | Stage 3: the marker cube on the tool: its calibration, and the tool pose it gives per frame |
| `tool_model.py` | Stage 4: where the tip and the handle are on the tool; the mesh FoundationPose tracks |
| `tool_masks.py` | Stages 3-5 without a marker cube: the tool outlined in the image by SAM 3, from a phrase |
| `tool_shape.py` | Stages 3-5 without a marker cube: the tool's mesh, from what the depth camera sees of it |
| `foundation_pose.py` | Stage 5: a second tool pose per frame, from the FoundationPose network (GPU) |
| `../actions/` | Stage 6: the actions, from the marks appearing on the canvas |
| `trajectory.py` | Stage 7: the tip in the canvas frame per estimator; the camera's timeline with dropped frames |
| `smoother.py` | Stage 7: the trajectory to use, from one estimator (FoundationPose), smooth motion and the marks |
| `smoother_carving.py` | The smoother's carving step, no GTSAM: how well each frame's tip fits "carving mark m", and the chain over time (hidden Markov model) that gives a carving probability per frame |
| `smoother_graph.py` | The GTSAM side: the unknowns, the hand-written factors, the graphs of the pose step and the carving step, the solver, tip covariance |
| `report.py` | Stage 8: the pose part of the HTML page (`../data_parser/visualize.py` writes the page) |
| `evaluate.py` | The fixed check of the smoothed trajectory against the marks |

Shared helpers: `geometry.py` (points, poses, planes, camera projection) and `cache.py` (stage results on disk).

## Outputs

Next to the recording:

```
<recording>.html                  the one page: recording overview + pose results
pose/trajectory_<estimator>.npz   tip position and orientation (`T_canvas_tip`, `tip_quat_xyzw`) and
                                  tool pose in the canvas frame, per frame,
                                  with `action_index` = number of the action being drawn, from 1 in drawing order (0 = none) and
                                  `mark_distance_mm` = how far the tip is from that action's marks
pose/trajectory_smoothed.npz      the one to use: one estimator, smooth motion and the canvas combined
                                  (pose/smoother.py). One row per frame the camera took, also the ones
                                  the recorder dropped (no image and no pose measurement: estimated from the
                                  motion and the canvas, with a larger uncertainty): the tool also carved
                                  in dropped frames. `frame_index` = row in the files with one row per
                                  recorded frame, -1 for a dropped frame. Per row, nothing that follows from
                                  another field: `time_s`, `frame_number`, `action_index`, `T_canvas_tool`,
                                  `T_canvas_tip`, `contact_probability`, `tip_pose_cov` and `tool_pose_cov` (6 x 6
                                  uncertainty of `T_canvas_tip` and of `T_canvas_tool`: rotation in rad, then
                                  position in m, each in its own frame); NaN before the first and after the last pose measurement.
                                  Once: `tip_in_tool_m`
pose/actions.npz                  per action (entry i is action i + 1, in drawing order): footprint on the canvas
                                  (`footprint_centre_mm`, `footprint_box_mm`), `depth_mm` (how far the groove is
                                  below the clay beside it, positive = below; not usable yet),
                                  each action's part of the smoothed trajectory under
                                  the keys `action_<index>/<field>` (e.g. `action_03/T_canvas_tip`), so this
                                  one file has everything needed to learn from; with a force/torque sensor
                                  also its force and torque on the same rows as the poses,
                                  `action_<index>/force_N` and `action_<index>/torque_Nm`;
                                  plus front-view maps of the canvas: image before and after,
                                  which action each mark belongs to, height above the marker plane
pose/trajectory_force_torque.npz  only if a force/torque sensor was recorded (WrenchStamped messages in the
                                  recording or in the file given with `--force-torque`): every measurement of the
                                  one sensor: `time_s` (recording clock), `stamp_s`,
                                  `received_s`, `force_N`, `torque_Nm` (sensor frame), `frame_id`, `topic`

pose/cache/                       per-stage results (pose/cache.py); delete a file to redo that stage,
                                  or use --force to redo all of them
```

`../actions/dataset.py` reads the trajectory and action files back as one learning sample per action.

Everything saved is in the canvas frame, in the units the field name says:

```
origin   the bottom-left board marker, dropped onto the clay surface
x, y     to the right and up the canvas;  z  out of the clay (z < 0 is cut in)
maps     (canvas_*_rgb, height_*_mm, action_map) are indexed [y, x] from that origin, so
         row 0 is the bottom edge; one cell is `map_mm_per_px` (about 1 mm).
         The values of height_*_mm are heights above the board, a plane fitted to the three
         board markers for these maps alone (actions/depth.py). `base_below_surface_mm`, how far
         the origin marker lies under the origin, comes from another fit: do not add the two.
```
