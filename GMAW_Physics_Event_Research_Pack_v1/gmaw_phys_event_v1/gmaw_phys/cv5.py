"""Seam-exclusive CV5 data and the two V1 current-gray attention ablations."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .models import ElectricalEncoder, ImageEncoder

VARIANTS = {"B2": "power_features", "B3": "thermal_filter"}
TAUS = (0.15, 0.35, 0.75, 1.5)
GROUPS = "ABCDE"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4194304), b""):
            h.update(block)
    return h.hexdigest()


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class GrayAttention(nn.Module):
    """V1 attention without process metadata, geometry or position inputs."""

    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.name = VARIANTS[variant]
        self.electrical_encoder = ElectricalEncoder(32)
        self.image_encoder = ImageEncoder(32)
        self.image_encoder.net[0] = nn.Conv2d(1, 12, 5, stride=2, padding=2)
        self.token_projection = nn.Linear(33, 64)
        self.activate = nn.SiLU()
        self.query_projection = nn.Linear(32, 64)
        self.key_projection = nn.Linear(64, 64)
        self.value_projection = nn.Linear(64, 64)
        self.fusion = nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Dropout(0.1))
        self.classifier = nn.Linear(64, 1)
        # The extra column of the B3 projection is kept separate so identical
        # seeds yield identical initialization for every shared parameter.
        if variant == "B3":
            self.thermal_logits = nn.Parameter(torch.zeros(len(TAUS)))
            self.heat_column = nn.Linear(1, 64, bias=False)
            nn.init.uniform_(self.heat_column.weight, -34**-0.5, 34**-0.5)

    def forward(self, *, image, signal, power, thermal=None):
        b = image.shape[0]
        check(image.shape == (b, 1, 128, 128), "expected a single current grayscale frame")
        check(signal.shape == (b, 16, 2, 10000) and power.shape == (b, 16, 1), "electrical shape")
        image_feature = self.image_encoder(image)
        electrical = self.electrical_encoder(signal.reshape(b*16, 2, 10000)).reshape(b, 16, 32)
        pre = self.token_projection(torch.cat((electrical, power), dim=-1))
        if self.variant == "B3":
            check(thermal is not None and thermal.shape == (b,16,4), "B3 requires four heat states")
            mixed = (thermal * self.thermal_logits.softmax(0)).sum(-1, keepdim=True)
            pre = pre + self.heat_column(mixed)
        else:
            check(thermal is None, "B2 must not receive thermal states")
        tokens = self.activate(pre)
        query = self.query_projection(image_feature).unsqueeze(1)
        attention = ((self.key_projection(tokens)*query).sum(-1) / 8.0).softmax(1)
        context = (self.value_projection(tokens)*attention.unsqueeze(-1)).sum(1)
        fused = self.fusion(torch.cat((context, image_feature), dim=1))
        return self.classifier(fused).squeeze(-1), attention


class Cohort:
    """Validate the exported folds before staging their shared token bank once."""

    def __init__(self, directory, device):
        root = Path(directory)
        self.device = device
        self.fingerprint = digest(root/"checksums.json")
        hashes = json.loads((root/"checksums.json").read_text(encoding="utf8"))

        def verified(name):
            path = root/name
            check(digest(path) == hashes[name], "dataset checksum mismatch: " + name)
            return path

        self.rows = records(verified("samples.csv"))
        check(len(self.rows) == len({r["sample_id"] for r in self.rows}) == 1375, "duplicate sample")
        check([int(r["row_id"]) for r in self.rows] == list(range(1375)), "row order")
        arrays = {}
        for k in ["history", "signal", "image", "power", "thermal"]:
            # A private mapping allows CPU tensors without modifying the export.
            arrays[k] = np.load(verified("arrays/"+k+".npy"), mmap_mode="c", allow_pickle=False)
        n = len(arrays["signal"])
        shapes = {"image": (1375,3,128,128), "history": (1375,16),
                  "signal": (n,2,10000), "power": (n,1), "thermal": (n,4)}
        for key, a in arrays.items():
            dtype = {"image":np.uint8, "history":np.int32}.get(key,np.float32)
            check(a.shape == shapes[key] and a.dtype == dtype, key+" shape/dtype")
            for i in range(0,len(a),128):
                check(np.isfinite(a[i:i+128]).all(), key+" nonfinite")
        raw = arrays["image"]
        check(np.array_equal(raw[:,0], raw[:,1]) and np.array_equal(raw[:,0],raw[:,2]),
              "The audited export must have three identical gray channels")
        history = arrays["history"]
        check(np.array_equal(np.unique(history),np.arange(n)), "history indices")
        self.groups = np.array([r["group"] for r in self.rows])
        self.labels = np.array([int(r["label"]) for r in self.rows])
        self.folds = {}
        exposure = Counter()
        for fold, letter in enumerate(GROUPS,1):
            parts = {}
            for role,m in (("train",4),("val",1)):
                rows = records(verified(f"fold_{fold}/{role}.csv"))
                ids = np.array([int(r["row_id"]) for r in rows])
                check(rows == [self.rows[j] for j in ids], "fold rows differ from shared samples")
                check(np.array_equal(ids, np.flatnonzero((self.groups==letter)==(role=="val"))),
                      "incorrect fold membership")
                check(Counter(self.labels[ids]) == {0:165*m,1:110*m}, "class quotas")
                check(len({r["seam_id"] for r in rows})==3*m, "seam counts")
                parts[role] = ids
            train, val = parts["train"], parts["val"]
            for key in ("seam_id","event_id","crop_sha256"):
                a,b = ({self.rows[i][key] for i in ids} - {""} for ids in (train,val))
                check(not a.intersection(b), "overlap: "+key)
            check(not np.intersect1d(history[train], history[val]).size, "shared electrical tokens")
            exposure.update(val.tolist())
            # The next group is used ONLY inside outer training for epoch selection.
            inner = self.groups[train] == GROUPS[fold%5]
            parts["fit"], parts["select"] = train[~inner], train[inner]
            check(len(parts["fit"])==825 and len(parts["select"])==275, "inner split")
            self.folds[fold] = parts
        check(exposure == Counter(range(1375)), "OOF coverage")
        self.history = torch.as_tensor(history, dtype=torch.long,device=device)
        self.image = torch.as_tensor(raw[:,:1].copy(),device=device).float().div_(255)
        self.target = torch.as_tensor(self.labels,dtype=torch.float32,device=device)
        self.bank = {k:torch.as_tensor(arrays[k],device=device) for k in ("signal","power","thermal")}

    def batch(self, ids, variant):
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        idx = self.history[ids]
        inputs = {"image":self.image[ids], "signal":self.bank["signal"][idx],
                  "power":self.bank["power"][idx]}
        if variant=="B3":
            inputs["thermal"] = self.bank["thermal"][idx]
        return inputs, self.target[ids]
