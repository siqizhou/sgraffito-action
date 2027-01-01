---
name: method-rules
description: The owner's standing rules and decisions for how the tool pose is estimated, simulated and evaluated in this repo. Use before designing or changing any estimation, tracking, smoothing, action detection, simulation or evaluation step, and before briefing an agent on one.
---

# Method rules

The data trains generative policies, so it must be well aligned, correctly timed, complete during contact,
and honest about uncertainty. These rules were each stated by the owner more than once.

## How to solve problems

- **One clean estimation method, not a collection of patches.** A defect is fixed at its cause inside the one
  estimator (the factor-graph smoother), never with a special case for the frames where it showed.
- **No case-by-case tuning.** One configuration for every recording. Every number comes from the data, a
  physical reason, or a numerical test, and the code says which. Build the fixed evaluation first and do not
  tune on it ("self-optimise").
- **Off-the-shelf** algorithms where they exist; minimal code the owner will read.
- **Tool-agnostic.** Nothing may depend on ArUco markers on the tool (trial 3 has none). Board markers are fine.
- **One pose estimator, not a fusion.** The smoothed trajectory is built from one estimator (FoundationPose; it always
  runs). The marker estimate is not fused in: trial 3 has no tool markers, and both estimators read the same images,
  so their errors are not independent. The marker trajectory stays only as a file to compare against.
- **An offline smoother with a motion prior**: the hand does not jump. A pose that jumps is wrong even if it
  lands on a mark.

## Rendering is the refinement signal

The owner's direction: compare the render against the video, frame by frame, and use the difference to fix
the estimate. Trajectory -> simulated canvas -> compare with the seen canvas -> residual -> re-solve.
Marked in the video but not rendered = missed contact; rendered but seen clean = false contact. Occlusion by
the hand is handled explicitly (mask from depth); "there are clear differences even if there is occlusion".
Dating mark pixels from the video alone is not this comparison.

## Simulation

- Two clay models behind one interface (`advance(T_canvas_tip | None, time_s)`, `height_map()`).
  **Physics is the default** (owner's decision); the height-map carve is the quick preview. If physics is
  slow or wrong, that is a problem to fix, not a reason to demote it.
- Drive the clay from the trajectory's carving frames over the whole recording, never from action-detector
  time windows, and along the path between frames so dropped frames do not leave holes.
- The tip is a flat plate. Carving depth is a fixed cut depth while in contact (estimated height is too noisy).

## Evaluation

- Fixed measures in `modules/pose/evaluate.py`, reported in full before and after every change, including
  what got worse.
- Always split by clear actions / actions inside dropped-frame bursts, and by action start / whole action.
  Averages hid both before.
- A measure fitted to the marks is not an independent check; say so. Trial 3's mocap is the independent
  ground truth.

## Recordings

Trials 1-2 lose about 27% of frames in 14.2 s bursts every 30 s; timestamps are correct. Use real timestamps
everywhere (pairing, motion model, replay, datasets). The trajectory must also have states where frames were
dropped, flagged as not observed.
