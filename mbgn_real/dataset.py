"""Sparse supervision with a full camera clock and one real crop per anchor."""
from __future__ import annotations
from io import BytesIO
import hashlib
from collections import defaultdict
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from source import SPLITS, HZ, save_csv
from native import extract
from gmaw_phys.data import soft_interval_label
from gmaw_phys.physics import alignment_prior
from gmaw_phys.train import write_json

LIMITS = [
    "Camera timestamps mapped with documented shared I/U clock markers in daq_clock_used.csv. Continuous sampling required.",
    "Alignment uses a fixed nominal 4 mm/s, zero view offset and 0.5 mm sigma. Thickness is masked.",
    "Evaluation uses nominal seam length divided by camera duration, no measured trajectory.",
    "Events are contiguous Undercut label runs. Coverage is sparse selected cells, not RT inspection length.",
    "No measured geometry or arrival times. Auxiliary loss masked. Do not infer an auxiliary effect or real latency.",
]
STATUS = "REAL_SIGNALS_AND_CROPS_WEAK_FRAME_EVENTS_DAQ_MARKERS"


def set_time_method(method):
    global STATUS
    if method=="duration_estimate":
        LIMITS[0] = ("Estimated from each camera timestamp / full camera span and (N-1)/100000 s. "
                     "Matching recording boundaries and linear clock mapping are unverified.")
        STATUS = "REAL_SIGNALS_AND_CROPS_WEAK_FRAME_EVENTS_DURATION_ESTIMATE"
    elif method!="documented_markers":
        raise ValueError(method)


def cells(seg):
    t = seg["ticks"] / HZ
    nominal = float(np.median(np.diff(t)))
    x = t * seg["speed"]
    dx = np.minimum(np.diff(x), nominal * seg["speed"]) / 2
    return x, np.r_[0., x[1:] - dx], np.r_[x[:-1] + dx, seg["length"]]


def runs(seam, seg, rows):
    # Include unobserved positives; never bridge an unknown frame or a long gap.
    _, left, right = cells(seg)
    events, prev = [], -2
    for row in rows:
        if row["label"] != "Undercut" or row["archived_role"] != "undercut_only":
            continue
        k = row["k"]
        if prev + 1 == k and seg["ticks"][k] - seg["ticks"][prev] <= 20000:
            events[-1]["end_mm"] = right[k]
        else:
            events.append(dict(seam_id=seam, segment_id="clock", event_id=f"{seam}_frames_{k}",
                start_mm=left[k], end_mm=right[k], class_name="Undercut", confidence=1.,
                boundary_sigma_mm=0., reference_t_s=None))
        prev = k
    return events


class SparseDataset(Dataset):
    def __init__(self, entries, events, dc, delay=0):
        self.entries, self.delay, self.dc = entries, delay, dc
        self.records = [e["record"] for e in entries]
        self.events = pd.DataFrame(events, columns=["seam_id","segment_id","event_id","start_mm",
            "end_mm","class_name","confidence","boundary_sigma_mm","reference_t_s"])

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        e = self.entries[index]
        seg, k = e["segment"], e["k"]
        last = k - self.delay
        sl = slice(last-15, last+1)
        pos = seg["ticks"][sl] * (4.0/HZ)
        target = seg["ticks"][k] * (4.0/HZ)
        prior, mask = alignment_prior(pos, target, self.dc["position_sigma_floor_mm"],
                    self.dc["alignment_pre_mm"], self.dc["alignment_post_mm"])
        idx = seg["lookup"][sl]
        if len(idx) != 16 or idx.min() < 0 or not mask.any():
            raise ValueError("Invalid history or alignment support")
        record = e["record"]
        return dict(index=torch.tensor(index), signal=torch.from_numpy(seg["wave"][idx]),
                    image=e["image"], thermal=torch.from_numpy(seg["thermal"][sl]),
                    power=torch.from_numpy(seg["power"][sl,None]),
                    position=torch.tensor(pos, dtype=torch.float32), target_position=torch.tensor(target, dtype=torch.float32),
                    condition=torch.tensor([0., .8]), alignment_prior=torch.tensor(prior, dtype=torch.float32),
                    alignment_mask=torch.tensor(mask, dtype=torch.bool), geom_target=torch.zeros(3),
                    geom_mask=torch.zeros(3), y_hard=torch.tensor(record["y_hard"]),
                    y_soft=torch.tensor(record["y_soft"], dtype=torch.float32), label_weight=torch.tensor(1.))


def collate(batch):
    result = torch.utils.data.default_collate(batch) if hasattr(torch.utils.data,"default_collate") else None
    if result is None:
        from torch.utils.data.dataloader import default_collate
        result = default_collate(batch)
    # The pack indexes images[:, -1] exclusively. Broadcast for its shape check;
    # no optical history is observed or passed to an image sequence encoder.
    result["image"] = result["image"][:, None].expand(-1, 16, -1, -1, -1)
    return result


def supports(seg, k, delay, dc):
    first = k-delay-15
    return (first >= 0 and seg["daq"] is not None and seg["daq"]["power_ok"][first]
            and seg["daq"]["warm"][k-delay]
            and np.max(np.diff(seg["ticks"][first:k+1])) <= 20000
            and 4*(seg["ticks"][k]-seg["ticks"][k-delay])/HZ <= dc["alignment_pre_mm"])


def build(source, out, items, segments, images, dc):
    entries, events = defaultdict(list), defaultdict(list)
    signals, images_used, hashes = {}, [], {}
    bad = []
    heat_rows = []
    for r in items:
        if r["excluded"]:
            continue
        path = images[r["sample_id"]]
        try:
            blob = path.read_bytes()
            sha = hashlib.sha256(blob).hexdigest()
            with Image.open(BytesIO(blob)) as img:
                size = (dc["image_size"],)*2
                rgb = np.asarray(img.convert("RGB").resize(size, Image.Resampling.BILINEAR))
                r["crop"] = torch.from_numpy(rgb.transpose(2,0,1).copy()).float().div_(255.)
        except (OSError, ValueError) as exc:
            bad.append(dict(sample_id=r["sample_id"], path=str(path), error=str(exc)))
            continue
        if hashes.setdefault(sha, r["split"]) != r["split"]:
            raise ValueError(f"Duplicate crop bytes across splits: {path}")
        images_used.append(dict(sample_id=r["sample_id"], path=str(path), sha256=sha))
    if bad:
        save_csv(out/"bad_crops.csv", bad)
        raise ValueError("Corrupt crops. See bad_crops.csv")
    save_csv(out/"crop_hashes.csv", images_used)
    for seam, seg in segments.items():
        rows = [r for r in items if r["seam_id"] == seam]
        valid = [r for r in rows if not r["excluded"]]
        split = seg["split"]
        if not rows:
            continue
        gt = runs(seam, seg, rows)
        events[split].extend(gt)
        if not valid:
            continue
        print(f"Reading {seam}: {len(valid)} anchors", flush=True)
        needed = sorted({i for r in valid for i in range(max(0, r["k"]-19),r["k"]+1)
                         if seg["daq"]["power_ok"][i]})
        needed = np.asarray(needed, dtype=int)
        voltage = source/"voltage"
        wave, power, thermal, sig = extract(voltage/"current"/(seam+".txt"),
            voltage/(seam+".txt"), seg, needed, dc)
        signals[seam] = sig
        write_json(out/"signal_hashes.json", signals)
        lookup = np.full(len(seg["ticks"]), -1, dtype=int)
        lookup[needed] = np.arange(len(needed))
        seg.update(lookup=lookup, wave=wave, power=power, thermal=thermal)
        x, left, right = cells(seg)
        for r in valid:
            k = r["k"]
            soft, hard, weight, unsure = soft_interval_label(x[k], gt, 0., seg["length"],
                dc["position_sigma_floor_mm"])
            if hard != int(r["label"] == "Undercut") or not supports(seg, k, 0, dc):
                raise ValueError(f"Label or history inconsistency {r['sample_id']}")
            c=seg["daq"]
            heat_rows.append(dict(sample_id=r["sample_id"],split=split,camera_time=seg["tokens"][k],
                   daq_time_s=c["samples"][k]/c["rate"],time_method=r["time_method"],
                   mean_125ms_w=float(power[k])*dc["power_reference_w"],
                   **{f"thermal_{tau}s":float(v) for tau,v in zip(dc["thermal_taus_s"],thermal[k])}))
            rec = dict(sample_id=r["sample_id"], seam_id=seam, segment_id="clock",
                       s_mm=x[k], cell_start_mm=left[k], cell_end_mm=right[k],
                       t_frame_s=seg["ticks"][k]/HZ, y_hard=hard, y_soft=soft,
                       boundary_uncertain=unsure, label_weight=weight, synthetic=False,
                       event_source="frame_run", position_source="nominal")
            entries[split].append(dict(record=rec, k=k, segment=seg, image=r["crop"]))
    save_csv(out/"heat_at_image_times.csv",heat_rows)
    sets = {s: SparseDataset(entries[s], events[s], dc) for s in SPLITS}
    for s, ds in sets.items():
        pd.DataFrame(ds.records).to_csv(out/f"records_{s}.csv", index=False)
        ds.events.to_csv(out/f"events_{s}.csv", index=False)
    return sets

