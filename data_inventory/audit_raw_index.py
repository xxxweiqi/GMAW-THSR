"""Audit original camera keys and RT tables before image or event scoring."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np

from audit_milestone_20261205 import (
    DEVELOPMENT, FRAME_PATH, HISTORY_FRAMES, INVENTORY, clock_ms, csv_rows, image_support,
    nominal_positions, read_frame_keys,
)


VERSION = "20261205_raw_index_v2"
TARGET = "咬边"
NORMAL = "正常"
OUT = INVENTORY / "milestone_20261205" / "raw_index_v2"
SPLIT_SOURCE = OUT.parent / "delivery_v1" / "weld_split_v1.csv"
IMAGE_AUDIT_SEED = 42


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_inputs(root):
    welds = {}
    for row in csv_rows(root / "weld_info.csv"):
        seam = row["Container_name"]
        if seam in welds or not re.fullmatch(r"LC\d{10}", seam):
            raise ValueError(f"Invalid or duplicate seam: {seam}")
        welds[seam] = (Decimal(row["weld_length"]), clock_ms(row["Time_start"]), clock_ms(row["Time_end"]))
    frames = defaultdict(list)
    seen = set()
    for row in csv_rows(root / "image_data.csv"):
        relative = "voltage/images/" + row["Image Name"]
        m = FRAME_PATH.fullmatch(relative)
        if not m or m.groups() != (row["Container_name"], row["Time_stamp"].removesuffix(".jpg")):
            raise ValueError(f"Image filename and index fields disagree: {row}")
        seam, token = m.groups()
        if (seam, token) in seen:
            raise ValueError(f"Duplicate image index key: {seam}/{token}")
        seen.add((seam, token))
        frames[seam].append((clock_ms(token), token))
    frames = {seam: sorted(keys) for seam, keys in frames.items()}
    for seam, (length, first, last) in welds.items():
        times = [time for time, _ in frames[seam]]
        if length <= 0 or len(times) < 2 or times[0] != first or times[-1] != last:
            raise ValueError(f"Invalid weld length or camera endpoints: {seam}")
    label_path = root / "merged_data.txt"
    if not label_path.is_file():
        label_path = root / "label" / "merged_data.txt"
    labels = {}
    for line in label_path.read_text(encoding="utf-8-sig").splitlines():
        seam, token, raw = line.split(maxsplit=2)
        key = (seam, token)
        if key in labels or key not in seen:
            raise ValueError(f"Label key is duplicate or missing from the image index: {key}")
        labels[key] = raw
    rt_paths = {p.name.removesuffix("_results.txt"): p
                for p in sorted((root / "defect_result").glob("*_results.txt"))}
    if welds.keys() != rt_paths.keys():
        raise ValueError(f"Weld and RT tables differ: {sorted(welds.keys() ^ rt_paths.keys())}")
    return welds, frames, labels, label_path, rt_paths


def frame_role(raw):
    if raw == NORMAL:
        return "normal_weak"
    classes = set(raw.split(",")) if raw else set()
    if classes == {TARGET}:
        return "undercut_only"
    if TARGET in classes:
        return "exclude_mixed_undercut"
    return "exclude_other_defect" if classes else "exclude_missing_label"


def read_rt(root, welds, rt_paths):
    result = defaultdict(list)
    for seam, path in rt_paths.items():
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                start = Decimal(row["起点(cm)"]) * 10
                end = Decimal(row["终点(cm)"]) * 10
                status_ok = row["状态"] == "成功"
                endpoints_ok = 0 <= start < end <= welds[seam][0]
                reason = []
                if not status_ok:
                    reason.append("reference_unverified")
                if not endpoints_ok:
                    reason.append("endpoints_outside_weld_or_unordered")
                result[seam].append(dict(
                    version=VERSION, seam_id=seam, row_id=f"{seam}:L{reader.line_num}",
                    source_file=path.relative_to(root).as_posix(), source_line=reader.line_num,
                    rt_piece=row["来源文件"], defect_cn=row["缺陷名称"], start_mm=start, end_mm=end,
                    source_reference=row["参考数字"], source_spacing_px=row["间距(px)"],
                    source_status=row["状态"], valid_interval=status_ok and endpoints_ok,
                    exclusion_reason="|".join(reason), candidate_id="", physical_event_id="",
                ))
    return result


def find_pairs(rows):
    pairs = []
    for a, b in combinations((row for row in rows if row["valid_interval"]), 2):
        width = min(a["end_mm"], b["end_mm"]) - max(a["start_mm"], b["start_mm"])
        is_a, is_b = a["defect_cn"] == TARGET, b["defect_cn"] == TARGET
        if width <= 0 or not (is_a or is_b):
            continue
        pairs.append(dict(version=VERSION, seam_id=a["seam_id"],
                          finding="undercut_pair" if is_a and is_b else "mixed_defect_pair",
                          row_a=a["row_id"], piece_a=a["rt_piece"], class_a=a["defect_cn"],
                          row_b=b["row_id"], piece_b=b["rt_piece"], class_b=b["defect_cn"],
                          overlap_mm=width, same_piece=a["rt_piece"] == b["rt_piece"]))
    return pairs


def provisional_groups(seam, rows, pairs):
    target = sorted((r for r in rows if r["valid_interval"] and r["defect_cn"] == TARGET),
                    key=lambda r: (r["start_mm"], r["end_mm"]))
    groups = []
    covered_to = None
    for row in target:
        if covered_to is None or row["start_mm"] >= covered_to:
            groups.append([])
            covered_to = row["end_mm"]
        groups[-1].append(row)
        covered_to = max(covered_to, row["end_mm"])
    mixed_ids = {pair[k] for pair in pairs if pair["finding"] == "mixed_defect_pair" for k in ("row_a", "row_b")}
    candidates = []
    for group in groups:
        ids = [r["row_id"] for r in group]
        candidate_id = f"{seam}:C{min(r['source_line'] for r in group):03d}"
        mixed = any(rid in mixed_ids for rid in ids)
        for row in group:
            row["candidate_id"] = candidate_id
        candidates.append(dict(
            version=VERSION, seam_id=seam, candidate_id=candidate_id, physical_event_id="",
            start_mm=group[0]["start_mm"], end_mm=max(r["end_mm"] for r in group),
            source_row_count=len(group), source_rows="|".join(ids),
            rt_pieces="|".join(sorted({r["rt_piece"] for r in group})), spatially_mixed=mixed,
            review_status=("exclude_pending_mixed_review" if mixed else
                           "overlap_requires_box_review" if len(group) > 1 else "single_observation_pending_review"),
            camera_only_coverage_status="", camera_only_visible_mm="", raw_frame_keys_in_candidate="",
        ))
    return candidates


def development_mapping(seam, offsets, length, frames, labels, rt, candidates):
    # Inspect both directions only for development examples. Event truth and
    # the independent direction of every weld remain unset.
    target = np.asarray([TARGET in labels.get((seam, token), "").split(",") for _, token in frames])
    overlaps = []
    positions = {}
    verified = set()
    for direction in ("forward", "reverse"):
        pos = nominal_positions(offsets, offsets[-1], length, direction)
        positions[direction] = pos
        found = np.zeros(len(offsets), dtype=bool)
        for row in rt:
            if row["defect_cn"] == TARGET and row["valid_interval"]:
                found |= (pos >= float(row["start_mm"])) & (pos <= float(row["end_mm"]))
        if target.any() and np.array_equal(found, target):
            verified.add(direction)
        overlaps.append(dict(version=VERSION, seam_id=seam, assumed_direction=direction,
                             chinese_undercut_keys=int(target.sum()), rt_projected_keys=int(found.sum()),
                             both=int((target & found).sum()),
                             label_only=int((target & ~found).sum()), rt_only=int((found & ~target).sum())))
    if len(verified) != 1:
        return "unresolved", overlaps, []
    direction, = verified
    pos = positions[direction]
    half_left, half_right = image_support(np.diff(offsets))
    if direction == "reverse":
        half_left, half_right = half_right, half_left
    scale = length / offsets[-1]
    cell_left, cell_right = pos - half_left * scale, pos + half_right * scale
    traces = []
    for candidate in candidates:
        lo, hi = float(candidate["start_mm"]), float(candidate["end_mm"])
        inside = (lo <= pos) & (pos <= hi)
        visible = float(np.maximum(0, np.minimum(hi, cell_right) - np.maximum(lo, cell_left)).sum())
        candidate["camera_only_coverage_status"] = (
            "none" if visible < 1e-8 else "full" if abs(visible - (hi - lo)) < 1e-8 else "partial")
        candidate["camera_only_visible_mm"] = round(visible, 6)
        candidate["raw_frame_keys_in_candidate"] = int(inside.sum())
        nearest = np.flatnonzero(inside) if inside.any() else np.argsort(abs(pos - (lo + hi) / 2))[:3]
        for i in sorted(nearest):
            token = frames[i][1]
            traces.append(dict(version=VERSION, seam_id=seam, candidate_id=candidate["candidate_id"],
                               source_rows=candidate["source_rows"], rt_pieces=candidate["rt_pieces"],
                               image_name=f"{seam}_{token}.jpg", raw_label=labels.get((seam, token), ""),
                               camera_time_token=token, camera_elapsed_s=offsets[i] / 1000,
                               nominal_position_mm=round(pos[i], 6), inside_candidate=bool(inside[i]),
                               mapping_basis="old_label_reconstruction", verified_daq_row=""))
    return direction, overlaps, traces


def image_manifest(rows, *, positive_cap=64, normal_cap=96):
    rng = np.random.default_rng(IMAGE_AUDIT_SEED)
    groups = defaultdict(list)
    for row in rows:
        if row["split"] in ("train", "val") and row["label_role"] in ("undercut_only", "normal_weak"):
            groups[row["seam_id"], row["label_role"]].append(row)
    chosen = []
    for (_, role), members in sorted(groups.items()):
        cap = positive_cap if role == "undercut_only" else normal_cap
        count = min(cap, len(members))
        for i in sorted(rng.choice(len(members), size=count, replace=False)):
            row = members[i]
            chosen.append(dict(version=VERSION, seam_id=row["seam_id"], split=row["split"],
                               image_path="voltage/images/" + row["image_name"],
                               weak_label=int(role == "undercut_only"),
                               sampled_class_total=count, available_class_total=len(members)))
    return chosen


def audit(root, out):
    welds, frames, labels, label_path, rt_paths = read_inputs(root)
    locked = csv_rows(SPLIT_SOURCE)
    split = {row["seam_id"]: row["split"] for row in locked}
    if len(split) != len(locked) or set(split.values()) != {"train", "val", "test"}:
        raise ValueError("Invalid locked weld split")
    if split.keys() != welds.keys():
        raise ValueError(f"Raw weld table differs from the candidate split: {sorted(split.keys() ^ welds.keys())}")
    if any(split[seam] == "test" for seam in DEVELOPMENT):
        raise ValueError("A development weld appears in test")
    historical = read_frame_keys()
    rt = read_rt(root, welds, rt_paths)
    signal_paths = [root.parent / channel / "LC0190125011.txt" for channel in ("current", "voltage")]
    paired_row_clock_present = all(p.is_file() for p in signal_paths)
    seam_tables, all_frames, all_candidates, all_pairs = [], [], [], []
    direction_checks, all_traces = [], []
    for seam, keys in sorted(frames.items()):
        rows = rt[seam] if seam in welds else []
        pairs = find_pairs(rows)
        candidates = provisional_groups(seam, rows, pairs)
        all_candidates.extend(candidates)
        all_pairs.extend(pairs)
        timestamps = np.asarray([ts for ts, _ in keys])
        offsets = timestamps - timestamps[0]
        gaps = np.diff(timestamps)
        counts = Counter()
        roles = []
        anchors = {}
        for limit in (200, 250, 300):
            bad = np.r_[0, np.cumsum(gaps > limit)]
            eligible = np.zeros(len(keys), dtype=bool)
            eligible[HISTORY_FRAMES - 1:] = bad[HISTORY_FRAMES - 1:] == bad[:1 - HISTORY_FRAMES]
            anchors[limit] = eligible
        for i, (_, token) in enumerate(keys):
            raw = labels.get((seam, token), "")
            role = frame_role(raw)
            counts[role] += 1
            roles.append(role)
            all_frames.append(dict(version=VERSION, seam_id=seam, split=split.get(seam, "excluded"),
                                   image_name=f"{seam}_{token}.jpg", camera_time_token=token,
                                   raw_label=raw, label_role=role, camera_history_16f_200ms=bool(anchors[200][i])))
        direction = "not_audited_outside_two_development_welds"
        if seam in DEVELOPMENT:
            direction, checks, traces = development_mapping(seam, offsets, float(welds[seam][0]),
                                                            keys, labels, rows, candidates)
            direction_checks.extend(checks)
            all_traces.extend(traces)
        retained_roles = Counter(role for role, present in zip(roles, anchors[200]) if present)
        camera_metrics = {}
        for limit, eligible in anchors.items():
            camera_metrics[f"gaps_gt_{limit}ms"] = int((gaps > limit).sum())
            camera_metrics[f"camera_anchors_16f_{limit}ms"] = int(eligible.sum())
        widths = sum(image_support(gaps))
        nominal_mm = float(welds[seam][0]) if seam in welds else None
        seam_tables.append(dict(
            version=VERSION, seam_id=seam, split=split.get(seam, "excluded"),
            source_frame_keys=len(keys), same_as_historical_image_index=(keys == historical.get(seam)),
            max_adjacent_frame_gap_ms=int(gaps.max()), nominal_weld_length_mm=nominal_mm,
            **camera_metrics,
            camera_only_nominal_mm=(round(float(widths.sum() * nominal_mm / offsets[-1]), 6)
                                    if nominal_mm is not None else ""),
            camera_only_nominal_mm_16f_200ms=(round(float(widths[anchors[200]].sum() * nominal_mm / offsets[-1]), 6)
                                              if nominal_mm is not None else ""),
            nominal_development_direction=direction, independent_direction="",
            undercut_only_frames=counts["undercut_only"], weak_normal_frames=counts["normal_weak"],
            mixed_undercut_frames=counts["exclude_mixed_undercut"],
            excluded_other_defect_frames=counts["exclude_other_defect"],
            missing_label_keys=counts["exclude_missing_label"],
            raw_undercut_only_frames_16f_200ms=retained_roles["undercut_only"],
            raw_weak_normal_frames_16f_200ms=retained_roles["normal_weak"],
            rt_rows=len(rows), rt_undercut_rows=sum(r["defect_cn"] == TARGET for r in rows),
            excluded_rt_rows=sum(not r["valid_interval"] for r in rows),
            undercut_overlap_pairs=sum(p["finding"] == "undercut_pair" for p in pairs),
            mixed_defect_overlap_pairs=sum(p["finding"] == "mixed_defect_pair" for p in pairs),
            undercut_candidates=len(candidates), mixed_candidates=sum(r["spatially_mixed"] for r in candidates),
            paired_daq_files_local=(seam == "LC0190125011" and paired_row_clock_present),
            verified_physical_events="", verified_radiographic_extent_mm="", verified_normal_m="",
            verified_daq_time_support_s="", common_eval_m="",
            status="provisional_metadata_only" if seam in welds else "excluded_no_weld_metadata_or_label",
        ))
    out.mkdir(parents=True, exist_ok=True)
    observations = [row for rows in rt.values() for row in rows]
    selected = image_manifest(all_frames)
    tables = {"seams.csv": seam_tables, "frame_labels.csv": all_frames, "rt_observations.csv": observations,
              "rt_overlap_pairs.csv": all_pairs, "undercut_candidates.csv": all_candidates,
              "development_direction_checks.csv": direction_checks, "development_trace.csv": all_traces,
              "image_feature_manifest.csv": selected}
    for name, rows in tables.items():
        if rows:
            write_csv(out / name, rows)
    source_files = [root / "weld_info.csv", root / "image_data.csv", label_path, *rt_paths.values()]
    summary = dict(
        version=VERSION,
        input_sha256={p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest() for p in source_files},
        frame_roles=dict(Counter(r["label_role"] for r in all_frames)),
        raw_rt_defects=dict(Counter(r["defect_cn"] for r in observations)),
        raw_rt_exclusions=sum(not r["valid_interval"] for r in observations),
        rt_overlap_pair_types=dict(Counter(r["finding"] for r in all_pairs)),
        candidate_review_status=dict(Counter(r["review_status"] for r in all_candidates)),
        image_manifest_count=dict(Counter(row["split"] for row in selected)),
        data_rows={name: len(rows) for name, rows in tables.items()},
    )
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "input_sha256"}, ensure_ascii=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=INVENTORY.parent / "data" / "raw_access")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    audit(args.raw, args.out)
