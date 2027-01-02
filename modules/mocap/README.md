# mocap: the tool trajectory from motion capture

Takes one recording (`.db3`) and the motion capture file of the same session (`.c3d`) and writes the pose of
the tool and of its tip in the canvas frame, for every frame the camera took. This is the reference a
camera-only pose estimate is scored against: the motion capture system measures the tool with its own
cameras, so its errors do not come from the images the pose pipeline uses.

Canvas frame, as everywhere (`../pose/README.md`): origin at the bottom-left board marker on the clay
surface, x right, y up, z out of the clay; metres, seconds. A pose `T_a_b` takes a point from frame b to frame a.

## Run

    source third_party/env.sh
    $FP_PYTHON modules/mocap/run_mocap.py data/trial3/recording2_realsense.db3 data/trial3/recording2_mc.c3d \
        --body Robotic_Sgrafitto_Prop --sphere-diameter-mm 9.5

It needs four things: the recording, the motion capture file, the name of the tool's rigid body in that
file, and the diameter of the reflective spheres on the tool (the nominal value is enough; the size is
measured again in the images). No GPU; 5 to 8 minutes for a 5 minute recording, on 8 cores. Results go next to the
recording, in `pose/`. Each step keeps its result in `pose/cache/mocap_*.pkl`: delete a file there to redo
that step (and the files after it), or pass `--force` to redo all.

The tool must move in view of the camera during the recording: how the two systems relate is found from
that motion. A recording in which the tool stands still cannot be processed on its own.

## How it works

The motion capture system and the camera each have their own frame and their own clock. Nothing
connects them but the recording, in which the camera sees the same reflective spheres the motion capture
system tracks. So the spheres predicted from the motion capture are found in the colour images, and the
camera-from-mocap pose and the clock offset are fitted until predictions and images agree.

## Files, in the order they run

| File | What it does |
| --- | --- |
| `run_mocap.py` | Start here: runs the steps in order and writes the output file |
| `rigid_body.py` | Step 1: the tool's markers in the `.c3d` file -> where each sits on the body -> the body pose per mocap sample, and at any time in between |
| `camera_scan.py` | Step 2: one pass over the recording: how much the image changes per frame, where hand and tool are in 3D. Step 3a: the clock offset to one frame (the image changes when the body moves) |
| `coarse.py` | Step 3: a first camera-from-mocap pose to a sphere radius: path of the body on the path of the foreground, markers on the foreground, then markers on sphere-coloured discs |
| `sphere_colour.py` | The sphere colour, learned from the recording: the most common colour of small isolated discs near the tool |
| `sphere_detect.py` | One sphere located in an image to a fraction of a pixel (circle fitted to the edge of its coloured disc); all spheres in all frames, on several cores |
| `calibration.py` | Step 4: camera-from-mocap pose, clock offset and drift, and a small shift per marker, by least squares on the located spheres |
| `tip.py` | Step 5: the carved marks on the canvas; the tip = the point of the body whose contact path lies on them |
| `check.py` | Step 6: accuracy (fit on half the session, test on the other half) and the overlay picture |

Shared with the pose pipeline (imported, not copied): the recording reader, the canvas (its stage 2 and
its cache file `pose/cache/2_canvas.pkl`, so both trajectories are in one and the same canvas frame), the
camera timeline with dropped frames, the tip frame, the geometry helpers and the step cache.

## Output

```
pose/trajectory_motion_capture.npz            the trajectory
pose/trajectory_motion_capture_overlay.jpg    the predicted spheres drawn on 8 camera images (top row: the
                                              fastest frames). Look at it: the circles must sit on the spheres
```

One row per frame the camera took, also the ones the recorder dropped (the motion capture has a pose
there too). The rows and the first six fields are the same as in `trajectory_smoothed.npz`, and like there nothing
is saved in two forms:

| Field | Shape | Meaning |
| --- | --- | --- |
| `time_s` | (M,) | camera time, seconds since the first recorded frame |
| `frame_number` | (M,) | the camera's frame counter |
| `observed` | (M,) bool | False for a frame the recorder dropped (there is no image, but there is a pose) |
| `frame_index` | (M,) | row in the per-recorded-frame files, -1 for a dropped frame |
| `T_canvas_tool` | (M, 4, 4) | pose of the tool in the canvas frame. "Tool" frame here = the motion capture body frame (below), not the frame of the marker cube or of FoundationPose's mesh: compare tips, or poses up to one fixed transform |
| `T_canvas_tip` | (M, 4, 4) | the tip frame in the canvas frame: origin at the tip, z along the line from the body origin to the tip (`../pose/trajectory.py`). The tip position is `T_canvas_tip[:, :3, 3]` |
| `valid` | (M,) bool | the motion capture has a pose here: at least 4 markers tracked, and no more than 0.1 s between the mocap samples on either side. The pose fields are NaN where False |
| `markers_used` | (M,) | markers behind the pose (4-8; fewer = less certain orientation) |

Once for the recording:

| Field | Shape | Meaning |
| --- | --- | --- |
| `tip_in_tool_m` | (3,) | the tip in the body frame; fitted so that its path, while at the clay surface, lies on the carved marks |
| `T_cam_mocap` | (4, 4) | motion capture frame -> camera frame |
| `time_offset_s`, `time_drift`, `time_reference_s` | | the two clocks: mocap time (seconds since the first mocap sample) `= time_s + time_offset_s + time_drift * (time_s - time_reference_s)` |
| `accuracy_lateral_m` | | measured error across the image: sphere centres of held-out frames, predicted against found; median, the worst of four halves |
| `accuracy_depth_m`, `accuracy_depth_p95_m` | | measured error along the viewing direction: sphere centres from two fits on separate halves of the session; median and 95th percentile, the worse of two pairs |
| `accuracy_rotation_deg` | | orientation of the body, between those two fits; median |
| `tip_mark_distance_m` | | median distance from the tip's contact path to the carved marks. The tip was fitted to those marks: a consistency figure, not an accuracy |

**Body frame.** Origin at the centre of the markers that are tracked most of the time, axes along the
directions in which those markers are spread most, second most and least (`rigid_body.marker_model`).
It is fixed to the tool but otherwise arbitrary, and a different recording gets its own.

**What the accuracy figures do not cover.** They measure how well the motion capture body is placed in
the camera frame. The tip adds its own uncertainty, because it carries no marker: about 1.5 mm per axis
in trial 3 (refits on half of the marks, measured before this code moved into the repo). And the canvas
frame is the pose pipeline's: an error there is shared by both trajectories and cancels in a comparison.

Trial 3 (`recording2`), measured: 8,920 camera frames (9 dropped by the recorder), a pose in all of them;
see `docs/findings.txt` for the numbers of the current run.
