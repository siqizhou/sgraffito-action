"""Before stage 4 - where the tool is in the image, with nothing printed on the tool.

SAM 3 is a neural network that outlines, in an image, whatever a short phrase names
("white star-shaped object"). The outline of the tool (its mask) is what FoundationPose needs
to find the tool the first time and again after losing it, and what the tool's mesh is made from.
The phrase is the one thing the pipeline is told about the tool's looks (`config.ToolConfig`).

SAM 3 needs its own Python environment (third_party/setup_sam.sh), so this file has two halves:
`text_masks` is called by the pipeline, and starts this same file in SAM 3's Python, which runs `_segment`.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


def text_masks(recording, indices, phrase: str) -> dict[int, np.ndarray]:
    """The tool's mask in the frames at `indices` of an `rgbd.RgbdRecording`: frame index -> (H, W) uint8,
    255 on the tool. `phrase` names the tool for SAM 3. Frames where the tool is not found, or only
    partly in view (its mask touches the edge of what the camera sees in colour), are left out."""
    if "SAM_PYTHON" not in os.environ:
        raise RuntimeError("SAM_PYTHON is not set; run third_party/setup_sam.sh, then `source third_party/env_sam.sh`")
    with tempfile.TemporaryDirectory(dir=Path(recording.bag.path).parent) as folder:
        for index in indices:
            cv2.imwrite(f"{folder}/{index:06d}.png", recording.frame(index).rgb[..., ::-1])
        subprocess.run([os.environ["SAM_PYTHON"], __file__, folder, phrase], check=True)
        found = np.load(f"{folder}/masks.npz")
        masks = {int(name): found[name] for name in found.files}
    inside = cv2.erode(recording.has_colour.astype(np.uint8), np.ones((3, 3), np.uint8), borderValue=0) > 0
    return {index: mask for index, mask in masks.items() if not (mask[~inside] > 0).any()}


def frames_every(times_s: np.ndarray, every_s: float) -> list[int]:
    """Frame indices spread through a recording, one per `every_s` seconds of camera time (N,)."""
    return sorted(set(np.searchsorted(times_s, np.arange(0, times_s[-1], every_s)).tolist()))


def _segment(folder: str, phrase: str) -> None:
    """Runs in SAM 3's Python. For every image NNNNNN.png in `folder`: the best-scored thing SAM 3 finds for
    `phrase`, saved into `folder`/masks.npz under the image's name. No entry where it finds nothing
    (nothing scored above the library's own confidence threshold)."""
    import torch
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    model = build_sam3_image_model(checkpoint_path=os.environ["SAM3_CHECKPOINT"], load_from_HF=False)
    processor, masks = Sam3Processor(model), {}
    with torch.autocast("cuda", dtype=torch.bfloat16), torch.inference_mode():   # as in the library's examples
        for path in sorted(Path(folder).glob("*.png")):
            found = processor.set_text_prompt(phrase, processor.set_image(Image.open(path).convert("RGB")))
            if len(found["scores"]):
                best = int(found["scores"].float().argmax())
                masks[path.stem] = (found["masks"][best, 0] > 0.5).cpu().numpy().astype(np.uint8) * 255
    np.savez_compressed(f"{folder}/masks.npz", **masks)


if __name__ == "__main__":
    _segment(*sys.argv[1:])
