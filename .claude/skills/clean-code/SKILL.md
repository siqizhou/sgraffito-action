---
name: clean-code
description: The owner's code standard for this repo and the check that a clean-up changed no results. Use when writing, changing, reviewing or cleaning up any code under modules/ or the setup scripts, and when briefing an agent to do so.
---

# Clean code

The owner's words: "no redundancy and readability and well documentation for each function. The language
has to be readable by a junior student. But also be concise don't write long code. The changes though should
not compromise performance" and "a code base I can easily navigate and understandable by junior researchers".

## The standard

- **One job per file and per function**, named for what it does. One entry point per task. `run_pose_pipeline.py`
  reads as a table of contents: one function per stage.
- **No redundancy.** Before writing a helper, look in `modules/pose/geometry.py`, `rgbd.py`, `cache.py` and
  `modules/actions/`. If two places need the same thing, it gets one home.
- **A docstring on every module, class and function**, in plain language: what it does, what goes in and
  out with units and frames (canvas frame: x, y along the canvas, z out of the clay; metres, radians, seconds).
  Explain a term the first time it appears. No jargon a junior researcher would have to look up.
- **Concise.** Short code over long code; no dead code, no unused fields or parameters, no options nobody
  uses, no defensive branches for cases that cannot happen. Files stay under about 300 lines.
- **Off-the-shelf** algorithms and libraries where they exist (GTSAM, OpenCV, SciPy, MuJoCo).
- **Every constant has a stated origin**: measured from the data, a physical reason, or a numerical test.
  See the method-rules skill.
- **Navigation**: each module folder has a short README: its files in pipeline order, one line each, and how
  to run it.

## A clean-up must not change results

Before touching anything, save the current outputs of both trials as the reference. After:

1. Rerun the pipeline on both trials; `actions.npz` and every `trajectory_*.npz` must be byte-identical
   (`cmp`) to the reference. Stage caches, the HTML page and `replay.mp4` too if their code was touched.
2. `modules/pose/evaluate.py` must print the same numbers.
3. Run time must be no worse (same machine load, before and after interleaved).
4. Report anything that is not identical and why. Do not commit a clean-up that changes a number.

A change that is meant to change results is not a clean-up: it goes through the fixed evaluation and is
shown to the owner (show-results skill), in a separate commit.

## Several agents at once

Give each agent its own files (pose stages / smoother and actions / sim) so none edits another's. Agents do
not commit; verify their work with the check above, then commit each area separately.
