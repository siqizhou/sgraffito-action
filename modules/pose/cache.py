"""Results of the pipeline's stages, kept on disk so that each stage runs only once.

They live in <recording folder>/pose/cache/, one file per stage, e.g. 2_canvas.pkl. The files are
pickles (Python's own format for saving objects), so they can only be read with this code.
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path


class StageCache:
    """The stage results of one recording."""

    def __init__(self, recording_path: str, force: bool = False):
        """`force`: compute every stage again instead of loading what is saved."""
        self.folder = Path(recording_path).parent / "pose" / "cache"
        self.force = force

    def load(self, stage: str):
        """The saved result of a stage, by its file name without the ending, e.g. "2_canvas"."""
        return pickle.loads((self.folder / f"{stage}.pkl").read_bytes())

    def get(self, stage: str, compute):
        """The result of a stage: loaded if it was saved before, otherwise `compute()` and saved."""
        path = self.folder / f"{stage}.pkl"
        if path.exists() and not self.force:
            print(f"  cached   {path.name}")
            return self.load(stage)
        self.folder.mkdir(parents=True, exist_ok=True)
        start = time.time()
        result = compute()
        path.write_bytes(pickle.dumps(result))
        print(f"  computed {path.name} in {time.time() - start:.1f} s")
        return result
