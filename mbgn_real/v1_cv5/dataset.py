"""Read the exported V1 frame cohort with NumPy. No original media dependencies."""
import csv
from pathlib import Path

import numpy as np


class V1Fold:
    """Only measured modalities and a hard target, no invented alignment or geometry."""
    def __init__(self, root, fold, role):
        if fold not in range(1,6) or role not in ("train","val"):
            raise ValueError("Choose fold 1..5 and train or val")
        self.root = Path(root)
        with (self.root/f"fold_{fold}"/f"{role}.csv").open(encoding="utf-8-sig",newline="") as fh:
            self.records = list(csv.DictReader(fh))
        self.arrays = {}

    def __len__(self):
        return len(self.records)

    def __getstate__(self):
        return dict(vars(self),arrays={})

    def __getitem__(self, index):
        if not self.arrays:
            self.arrays = {key:np.load(self.root/"arrays"/(key+".npy"),mmap_mode="r",allow_pickle=False)
                           for key in ("history","image","signal","power","thermal")}
        r = self.records[index]
        j = int(r["row_id"])
        tokens = self.arrays["history"][j]
        return {"signal":self.arrays["signal"][tokens],
                "image":self.arrays["image"][j].astype(np.float32)/255,
                "thermal":self.arrays["thermal"][tokens],
                "power":self.arrays["power"][tokens],
                "y_hard":np.int64(r["label"]), "index":np.int64(index)}
