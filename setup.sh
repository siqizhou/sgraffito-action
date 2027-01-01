#!/usr/bin/env bash
# Set up everything this repo needs, in one go. No sudo, no Docker.
#
#   ./setup.sh
#
# What it does (each part is skipped if already done):
#   1. conda env "fpose" with Python, numpy, scipy, Pillow, OpenCV, trimesh, gtsam, ffmpeg and the CUDA toolkit
#   2. NVIDIA FoundationPose library, TensorRT and model weights, in third_party/
#   3. a check that the pieces import and a reminder of how to run things
#
# Needs: conda (or mamba), git, wget, an NVIDIA GPU with driver >= 570.
# Details and version pins live in third_party/setup_foundationpose.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"

for tool in git wget nvidia-smi; do
  command -v "$tool" > /dev/null || { echo "setup: '$tool' not found" >&2; exit 1; }
done
command -v mamba > /dev/null || command -v conda > /dev/null || { echo "setup: conda not found" >&2; exit 1; }

"$ROOT/third_party/setup_foundationpose.sh"

echo "=== check ==="
source "$ROOT/third_party/env.sh"
[[ -f "$FP_LIBRARY" ]] || { echo "setup: $FP_LIBRARY was not built" >&2; exit 1; }
PYTHONPATH="$ROOT/modules" "$FP_PYTHON" - <<'PY'
import cv2, gtsam, numpy, PIL, scipy, trimesh
import foundation_pose_nvidia
import data_parser, pose.evaluate, pose.run_pose_pipeline, strokes.dataset   # every module of the repo
cv2.aruco.ArucoDetector    # the marker detector needs OpenCV >= 4.7 with the ArUco module
print(f"numpy {numpy.__version__}, scipy {scipy.__version__}, Pillow {PIL.__version__}, OpenCV {cv2.__version__}, "
      f"trimesh {trimesh.__version__}, gtsam and the FoundationPose library ok")
PY

cat <<'MSG'

Setup complete. To process a recording:

    source third_party/env.sh
    $FP_PYTHON modules/pose/run_pose_pipeline.py data/trial1/Recording_1.db3

This writes data/trial1/Recording_1.html and data/trial1/pose/trajectory_*.npz. Then, if wanted:

    $FP_PYTHON modules/pose/evaluate.py data/trial1/Recording_1.db3     # check the smoothed tip against the marks

For the replay video (the recording next to the estimated tool carving simulated clay, rendered through the
same camera), once:

    third_party/setup_sim.sh        # its own env with MuJoCo and Warp; SIM_HOME=<folder> chooses where (about 0.5 GB)

and then:

    source third_party/env_sim.sh
    $SIM_PYTHON modules/sim/replay.py data/trial1/Recording_1.db3                       # -> data/trial1/pose/replay_physics.mp4
    $SIM_PYTHON modules/sim/replay.py data/trial1/Recording_1.db3 --clay heightfield    # quick preview, a few minutes less (modules/sim/README.md)
MSG
