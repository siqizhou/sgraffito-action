# actions

Finds each action on the canvas from the mark it leaves, and measures it. This is stage 6 of the pose
pipeline (`modules/pose/run_pose_pipeline.py`); stage 7 and the evaluation use the rest.

Everything is in the canvas frame: x, y along the canvas, z out of the clay. Mark positions are in
millimetres, poses and tips in metres, times in seconds. Maps are front views of the canvas, about
1 pixel = 1 mm, row 0 = top of the canvas in memory; in the saved actions.npz the maps are stored bottom row first (index [y, x] from the canvas origin).

## Files, in pipeline order

| file | what it does | used by |
| --- | --- | --- |
| `marks.py` | Front view of the canvas; mark pixels (darker at the end than at the start); when each appeared; the actions (`detect_actions` -> `ActionResult`); mark positions (`mark_points`). | stage 6 |
| `depth.py` | Height of the canvas above the board, clean and finished; cut depth per action (`measure_depth` -> `ActionDepth`). | stage 6 |
| `timing.py` | Per mark pixel, when it was carved: last seen clean, first seen marked, with hand and tool masked by depth (`carving_times` -> `CarvingTimes`). Also the frames that show the finished canvas, with no hand in front of it (`last_clear_frames`). | stage 6 |
| `alignment.py` | Per estimator, the tip refitted so its path lies on the marks (`align_tip`); distance from a tip path to its marks (`mark_distance`). | stage 7 |
| `grooves.py` | The centre line of each action's groove (`mark_lines`), cut into pieces with the time each was carved (`pieces`). | the smoother (stage 7), evaluation |
| `agreement.py` | Per action, how far apart two tip estimates are (`estimator_agreement`; `saved_agreement` and the command line do it from the saved files). | the HTML page, on request |
| `carved.py` | The canvas a trajectory would carve (`render`) against the canvas the camera saw (`seen`): missed and false contact (`residual`). | evaluation |
| `dataset.py` | One learning sample per action, read back from `actions.npz` alone (`load_actions`). | training code, the HTML page |

## How to run

The package has no entry point of its own; it runs as part of the pipeline:

    source third_party/env.sh
    $FP_PYTHON modules/pose/run_pose_pipeline.py data/trial1/Recording_1.db3     # stage 6 -> pose/cache/6_*.pkl
    $FP_PYTHON modules/pose/evaluate.py data/trial1/Recording_1.db3              # render against video, coverage

Stage 6 is cached in `data/<trial>/pose/cache/6_actions.pkl` and `6_carving_times.pkl`; delete them to
compute it again. Read the result back without the pipeline:

    from actions.dataset import load_actions            # with modules/ on the Python path
    samples = load_actions("data/trial1/pose")          # one dict per action, see dataset.py
