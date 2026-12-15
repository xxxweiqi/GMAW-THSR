"""Reconcile MBGN frame keys without inferring missing labels or creating images."""
from __future__ import annotations
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from daq_clock import FIELDS, load_clocks, clock_reason, history_rows, duration_clock

ROOT = Path(__file__).absolute().parents[1]
PACK = ROOT / "GMAW_Physics_Event_Research_Pack_v1/gmaw_phys_event_v1"
INV = ROOT / "data_inventory"
MILE = INV / "milestone_20261205"
SPLIT = MILE / "delivery_v1/weld_split_v1.csv"
META = ROOT / "data/raw_access"
ROWS = INV / "signal_lengths.csv"
HZ = 100000
CLOCK_FILE = ROOT / "data/daq_clock.csv"
SPLITS = ("train", "val", "test")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def save_csv(path, items):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ms(token):
    h, m, s, t = map(int, token.split("_"))
    if not (0 <= h < 24 and 0 <= m < 60 and 0 <= s < 60 and 0 <= t < 1000):
        raise ValueError(token)
    return ((h*60 + m)*60 + s)*1000 + t


def read_list(path, normal_only=False):
    raw = path.read_bytes()
    try:
        lines = raw.decode("utf-8-sig").splitlines()
    except UnicodeDecodeError:
        lines = raw.decode("gb18030").splitlines()
    labels = {}
    duplicates = 0
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        cols = line.split()
        if len(cols) == 2 and normal_only:
            cols.append("Normal")
        if len(cols) != 3 or not re.fullmatch(r"LC\d{10}", cols[0]):
            raise ValueError(f"Malformed entry {path}:{n}")
        seam, token, label = cols
        key = (seam, Path(token).stem)
        ms(key[1])
        if key in labels:
            if labels[key] != label:
                raise ValueError(f"Conflicting label {key}")
            duplicates += 1
        labels[key] = label
    if not labels:
        raise ValueError(f"Empty list {path}")
    return labels, duplicates


def difference(source):
    folder = source / "weld_img"
    all_labels, dup1 = read_list(folder / "all_data_1.txt")
    removed, dup2 = read_list(folder / "remaining_normal.txt", True)
    errors = [k for k, v in removed.items() if v != "Normal" or all_labels.get(k) != "Normal"]
    if errors:
        raise ValueError(f"Invalid Normal subtraction for {len(errors)} keys, e.g. {errors[:3]}")
    return {k: v for k, v in all_labels.items() if k not in removed}, {
        "all_unique": len(all_labels), "remaining_unique": len(removed),
        "identical_duplicates": [dup1, dup2],
        "list_sha256": {n: digest(folder / n) for n in ("all_data_1.txt", "remaining_normal.txt")}}


def photo_index(folder, names):
    result = {}
    if folder.is_dir():
        for p in folder.rglob("*"):
            if p.suffix.lower() in {".jpg", ".jpeg", ".bmp", ".png", ".tif", ".tiff"} and p.stem in names:
                if p.stem in result:
                    raise ValueError(f"Ambiguous image for {p.stem} in {folder}")
                result[p.stem] = p
    return result


def audit(source, out, archived=False, crop_dir=None, clock_file=None):
    out.mkdir(parents=True, exist_ok=True)
    if archived:
        labels = {(r["seam"], r["time_token"]): r["five_class_label"]
                  for r in read_csv(INV / "candidate_supervised_keys.csv")}
        summary = {"source": "ARCHIVED_INDEX_ONLY_NO_TRAINING"}
    else:
        labels, summary = difference(source)
        summary["source"] = str(source.absolute())
    split_rows = list(read_csv(SPLIT))
    splits = {r["seam_id"]: r["split"] for r in split_rows}
    if len(splits) != 16 or len(split_rows) != 16 or Counter(splits.values()) != dict(train=10, val=3, test=3):
        raise ValueError("Invalid frozen split")
    meta_hash = json.loads((MILE / "raw_index_v2/summary.json").read_text("utf-8-sig"))["input_sha256"]
    for name in ("weld_info.csv", "image_data.csv", "merged_data.txt"):
        if digest(META / name) != meta_hash[name]:
            raise ValueError(f"Index changed: {name}")
        if not archived and (source / name).is_file() and digest(source / name) != meta_hash[name]:
            raise ValueError(f"Source differs from archived camera/length index: {name}")
    info = {r["Container_name"]: r for r in read_csv(META / "weld_info.csv")}
    frames = defaultdict(list)
    for r in read_csv(META / "image_data.csv"):
        if r["Container_name"] in splits:
            if r["Image Name"] != r["Container_name"] + "_" + r["Time_stamp"]:
                raise ValueError(f"Image filename and recorded timestamp disagree: {r}")
            frames[r["Container_name"]].append(Path(r["Time_stamp"]).stem)
    roles = {(r["seam_id"], r["camera_time_token"]): r["label_role"]
             for r in read_csv(MILE / "raw_index_v2/frame_labels.csv")}
    counts = {r["seam"]: int(r["lines"]) for r in read_csv(ROWS) if r["channel_directory"] == "voltage"}
    if {r["seam"]:int(r["lines"]) for r in read_csv(ROWS) if r["channel_directory"]=="voltage/current"} != counts:
        raise ValueError("Inventory must contain matched current and voltage pairs")
    clocks = load_clocks(clock_file, counts) if clock_file else {}
    method = "documented_markers" if clock_file else "duration_estimate"
    if clock_file and clock_file.is_file():
        (out/"daq_clock_used.csv").write_bytes(clock_file.read_bytes())
    save_csv(out/"daq_clock_template.csv", [dict(dict.fromkeys(FIELDS,""),seam_id=s)
             for s in splits])
    all_keys = {(s, t) for s, tokens in frames.items() for t in tokens}
    if not labels or labels.keys() - all_keys:
        raise ValueError(f"Empty selection or unmapped frame keys: {list(labels.keys()-all_keys)[:5]}")
    names = {s+"_"+t for s, t in labels}
    if archived and crop_dir is None:
        cuts = {}
        for r in read_csv(INV / "file_inventory.csv"):
            rel = r["relative_path"]
            if rel.startswith("weld_img/weld_cut_img/"):
                p = Path(rel)
                if p.stem in names:
                    cuts[p.stem] = p
    else:
        cuts = photo_index(crop_dir if crop_dir is not None else source / "weld_img/weld_cut_img", names)
    items, segments, histories, spans = [], {}, [], []
    for seam, split in splits.items():
        tokens = sorted(frames[seam], key=ms)
        row = info[seam]
        # Relative camera ticks only, retained for geometry and gap detection.
        # They never index either signal buffer.
        ticks = np.array([ms(t) - ms(row["Time_start"]) for t in tokens], dtype=np.int64) * 100
        daq = clocks[seam].project(tokens,counts[seam]) if seam in clocks else None
        if ticks[0] < 0 or np.any(np.diff(ticks) <= 0):
            raise ValueError(f"Invalid camera clock {seam}")
        dt = (ms(row["Time_end"]) - ms(row["Time_start"]))/1000
        if clock_file is None:
            daq = duration_clock(tokens,row["Time_start"],row["Time_end"],counts[seam],HZ)
        spans.append(dict(seam_id=seam,split=split,method=method,first_image=row["Time_start"],
                          last_image=row["Time_end"],camera_span_s=dt,rows=counts[seam],
                          daq_span_s=(counts[seam]-1)/(daq["rate"] if daq else HZ),
                          scale=daq.get("scale","") if daq else ""))
        segments[seam] = dict(split=split, tokens=tokens, ticks=ticks, n=counts[seam], daq=daq,
                              speed=float(row["weld_length"])/dt, length=float(row["weld_length"]))
        for k, token in enumerate(tokens):
            key = (seam, token)
            if key not in labels:
                continue
            label = labels[key]
            name = seam + "_" + token
            role = roles.get(key)
            reason = ""
            if label not in ("Normal", "Undercut"):
                reason = "other_defect"
            elif (label, role) not in {("Normal","normal_weak"), ("Undercut","undercut_only")}:
                reason = "conflict_or_mixed"
            elif k < 15:
                reason = "short_camera_history"
            elif np.max(np.diff(ticks[k-15:k+1])) > 20000:
                reason = "history_gap"
            else:
                reason = clock_reason(daq,k)
            if not reason:
                histories.extend(dict(sample_id=name, **h) for h in history_rows(segments[seam],k))
            match = daq is not None and daq["power_ok"][k]
            items.append(dict(seam_id=seam, split=split, sample_id=name, k=k, label=label,
                              archived_role=role, camera_time=token, camera_elapsed_ms=int(ticks[k])//100,
                              time_method=method,
                              daq_time_s=daq["samples"][k]/daq["rate"] if daq and daq["usable"][k] else "",
                              daq_first_row_1based=int(daq["start"][k])+1 if match else "",
                              daq_last_row_1based=int(daq["stop"][k]) if match else "",
                              cut=name in cuts,
                              excluded=reason))
    if len(items) != len(labels):
        raise ValueError("Frame identity mismatch")
    needed = {r["sample_id"] for r in items if not r["excluded"]}
    images, mode = cuts, str(crop_dir) if crop_dir is not None else "weld_cut_img"
    missing = sorted(needed - images.keys())
    missing_clocks=sorted({r["seam_id"] for r in items if r["excluded"]=="missing_daq_clock"})
    if histories:
        save_csv(out/"timestamp_histories.csv",histories)
    save_csv(out/"clock_spans.csv",spans)
    summary.update(time_method=method,missing_daq_clocks=missing_clocks,
                   clock_sha256=digest(out/"daq_clock_used.csv") if clock_file and clock_file.is_file() else None,
                   unique_keys=len(labels), classes=dict(Counter(labels.values())),
                   seams=len({k[0] for k in labels}), crop_matches=len(cuts),
                   supervised_image_folder=mode, missing_eligible_images=len(missing),
                   eligible_before_image_check=len(needed), split_sha256=digest(SPLIT),
                   excluded=dict(Counter(r["excluded"] for r in items if r["excluded"])),
                   by_split={s: dict(Counter(r["label"] for r in items if r["split"] == s
                             and not r["excluded"])) for s in SPLITS})
    summary["covered_by_split"] = {s: dict(Counter(r["label"] for r in items if r["split"] == s
                                      and not r["excluded"] and r["cut"])) for s in SPLITS}
    gaps = [dict(sample_id=r["sample_id"], split=r["split"], label=r["label"],
                 required_for_training=not r["excluded"], excluded_reason=r["excluded"])
            for r in items if not r["cut"]]
    if gaps:
        save_csv(out / "missing_all_crops.csv", gaps)
    save_csv(out / "selection.csv", items)
    (out / "missing_images.txt").write_text("\n".join(missing), encoding="utf-8")
    (out / "audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return items, segments, images, summary


