#!/usr/bin/env bash
# Set up everything this repo needs, in one go. No sudo, no Docker.
#
#   ./setup.sh
#
# What it does (each part is skipped if already done):
#   1. conda env "fpose" with Python, numpy, Pillow, OpenCV and the CUDA toolkit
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
import cv2, numpy, PIL
import foundation_pose_nvidia
import data_parser, pose
print(f"numpy {numpy.__version__}, Pillow {PIL.__version__}, OpenCV {cv2.__version__}, FoundationPose library ok")
PY

cat <<'MSG'

Setup complete. To process a recording:

    source third_party/env.sh
    $FP_PYTHON modules/pose/run_pose_pipeline.py data/trial1/Recording_1.db3

This writes data/trial1/Recording_1.html and data/trial1/pose/trajectory_*.npz.
MSG
