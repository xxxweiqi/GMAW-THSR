"""Rebuild the pre-Dec-6 inventory evidence without assuming DAQ/RT calibration."""

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


INVENTORY = Path(__file__).resolve().parent
OUT = INVENTORY / "milestone_20261205"
VERSION = "20261205_inventory_v1"
DEVELOPMENT = ("LC0250125017", "LC0190125011")
VALIDATION = {"LC0190125011", "LC0250225021", "LC0250125019"}
HELD_OUT = {"LC0600125041", "LC0300225019", "LC0600125040"}
FRAME_PATH = re.compile(r"voltage/images/(LC\d{10})_(\d\d_\d\d_\d\d_\d{3})\.jpg")
HISTORY_FRAMES = 16


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def clock_ms(token):
    h, m, s, ms = map(int, token.split("_"))
    return (((h * 60) + m) * 60 + s) * 1000 + ms


def read_frame_keys():
    keys = defaultdict(list)
    with (INVENTORY / "file_inventory.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            match = FRAME_PATH.fullmatch(row["relative_path"])
            if match:
                seam, token = match.groups()
                keys[seam].append((clock_ms(token), token))
    return {seam: sorted(frames) for seam, frames in keys.items()}


def direction_from_label_audit(row):
    positives = int(row["all1_undercut"])
    consistent = [
        direction for direction in ("forward", "reverse")
        if int(row[direction + "_both"]) == positives
        and all(int(row[direction + "_" + key]) == 0
                for key in ("rt_only_known", "label_only", "rt_unknown"))
    ]
    return consistent[0] if positives and len(consistent) == 1 else "unresolved"


def nominal_positions(t_rel_ms, span_ms, length_mm, direction):
    pos = np.asarray(t_rel_ms) * length_mm / span_ms
    return length_mm - pos if direction == "reverse" else pos


def image_support(gaps):
    # The radius follows the observed median cadence. Midpoint clipping makes
    # cells disjoint, so summing retained widths gives their union length.
    half_cadence = np.median(gaps) / 2
    return (
        np.minimum(np.r_[0, gaps] / 2, half_cadence),
        np.minimum(np.r_[gaps, 0] / 2, half_cadence),
    )


def audit_coverage(summary, frame_keys, workbook, registrations, signal_lengths):
    tables, all_gaps = [], []
    for row in summary:
        seam = row["seam"]
        _, _, start, end = workbook[seam]
        frames = frame_keys[seam]
        ts = np.array([ms for ms, _ in frames])
        elapsed = ts - ts[0]
        gaps = np.diff(ts)
        if (len(ts) != int(row["frames"]) or ts[0] != clock_ms(start)
                or ts[-1] != clock_ms(end) or np.any(gaps <= 0)
                or max(gaps) != int(row["max_ms"])):
            raise ValueError(f"Archived frame inventory is inconsistent for {seam}")
        a, b = image_support(gaps)
        cell_width = a + b
        length_mm = float(row["length_raw"])
        span_ms = elapsed[-1]
        direction = direction_from_label_audit(registrations[seam])
        n = signal_lengths[seam]
        result = dict(
            version=VERSION, seam_id=seam, frame_keys=len(ts), camera_span_s=span_ms / 1000,
            nominal_weld_mm=length_mm, nominal_direction_from_labels=direction,
            independent_direction="", paired_signal_rows=n,
            signal_duration_s_if_100khz=n / 100000,
            camera_minus_nominal_signal_duration_s=round(span_ms / 1000 - n / 100000, 6),
            median_frame_gap_ms=np.median(gaps), max_frame_gap_ms=int(max(gaps)),
            nominal_image_support_mm=round(float(cell_width.sum() * length_mm / span_ms), 3),
        )
        for max_gap in (200, 250, 300):
            bad = np.r_[0, np.cumsum(gaps > max_gap)]
            mask = np.zeros(len(ts), bool)
            mask[HISTORY_FRAMES - 1:] = bad[HISTORY_FRAMES - 1:] == bad[:1 - HISTORY_FRAMES]
            widths_mm = cell_width[mask].sum() * length_mm / span_ms
            history_ms = (elapsed[HISTORY_FRAMES - 1:] - elapsed[:1 - HISTORY_FRAMES])
            result.update({
                f"gaps_gt_{max_gap}ms": int((gaps > max_gap).sum()),
                f"anchors_16f_at_{max_gap}ms": int(mask.sum()),
                f"nominal_support_mm_16f_at_{max_gap}ms": round(float(widths_mm), 3),
                f"median_span_s_16f_at_{max_gap}ms": (
                    round(float(np.median(history_ms[mask[HISTORY_FRAMES - 1:]]) / 1000), 3)
                    if mask.any() else ""),
            })
        result.update(verified_signal_start_s="", verified_signal_end_s="",
                      verified_inspection_intervals_mm="", common_eval_m="", verified_normal_m="",
                      evidence_gap="DAQ timebase, trajectory and RT inspection extent unverified")
        tables.append(result)
        for i in np.flatnonzero(gaps > 200):
            bounds = ["", ""]
            if direction != "unresolved":
                bounds = sorted(nominal_positions(
                    [elapsed[i] + b[i], elapsed[i + 1] - a[i + 1]],
                    span_ms, length_mm, direction))
                bounds = [round(float(v), 6) for v in bounds]
            all_gaps.append(dict(version=VERSION, seam_id=seam,
                                 before=frames[i][1], after=frames[i + 1][1],
                                 before_s=elapsed[i] / 1000, after_s=elapsed[i + 1] / 1000,
                                 gap_ms=int(gaps[i]), nominal_uncovered_start_mm=bounds[0],
                                 nominal_uncovered_end_mm=bounds[1]))
    return tables, sorted(all_gaps, key=lambda row: (row["seam_id"], -row["gap_ms"]))


def audit_rt(exceptions, summary):
    rt_review = []
    for seam, a, b, a_start, a_end, b_start, b_end in exceptions["overlaps"]:
        rt_review.append(dict(version=VERSION, seam_id=seam, finding="overlap_review",
                              defect_cn="咬边", rt_piece_a=a, a_start_mm=round(10 * a_start, 6),
                              a_end_mm=round(10 * a_end, 6), rt_piece_b=b, b_start_mm=round(10 * b_start, 6),
                              b_end_mm=round(10 * b_end, 6), conversion_status="成功/成功",
                              physical_event_id="", disposition="review_duplicate_or_adjacent"))
    for seam, row in exceptions["interval_issues"]:
        status = row["状态"]
        rt_review.append(dict(version=VERSION, seam_id=seam, finding="invalid_or_unverified",
                              defect_cn=row["缺陷名称"], rt_piece_a=row["来源文件"],
                              a_start_mm=round(10 * float(row["起点(cm)"]), 6),
                              a_end_mm=round(10 * float(row["终点(cm)"]), 6), rt_piece_b="",
                              b_start_mm="", b_end_mm="", conversion_status=status,
                              physical_event_id="", disposition=("exclude_missing_reference"
                                  if status != "成功" else "exclude_invalid_endpoint")))
    by_seam = defaultdict(list)
    for item in rt_review:
        by_seam[item["seam_id"]].append(item)
    seam_counts = [dict(version=VERSION, seam_id=row["seam"], rt_rows=int(row["rt_rows"]),
                        undercut_rows=int(row["rt_undercut"]),
                        known_overlapping_undercut_pairs=sum(
                            item["finding"] == "overlap_review" for item in by_seam[row["seam"]]),
                        archived_issue_rows=sum(item["finding"] == "invalid_or_unverified"
                                                for item in by_seam[row["seam"]]),
                        confirmed_physical_events="", mixed_defect_review="pending_raw_rt_and_labels")
                   for row in summary]
    return rt_review, seam_counts


def seam_splits(summary):
    rows = []
    for row in summary:
        seam = row["seam"]
        split = "val" if seam in VALIDATION else "test" if seam in HELD_OUT else "train"
        rows.append(dict(version=VERSION, seam_id=seam, candidate_split=split,
                         dev_trace=seam in DEVELOPMENT, nominal_length_mm=row["length_raw"],
                         all1_undercut_frames=row["frame_undercut"], rt_undercut_rows=row["rt_undercut"],
                         verified_undercut_events="", verified_normal_m="", weld_settings="",
                         status="provisional_pending_verified_support"))
    if (VALIDATION & HELD_OUT or set(DEVELOPMENT) & HELD_OUT
            or len({row["seam_id"] for row in rows}) != len(rows)):
        raise ValueError("Weld split overlaps or includes a development weld in test")
    return rows


def plot_trace(seam, frames, coverage, pair, seam_gaps):
    ts = np.array([ms for ms, _ in frames])
    elapsed = (ts - ts[0]) / 1000
    length = coverage["nominal_weld_mm"]
    direction = coverage["nominal_direction_from_labels"]
    space = nominal_positions(elapsed, elapsed[-1], length, direction)
    start = min(pair["a_start_mm"], pair["b_start_mm"])
    end = max(pair["a_end_mm"], pair["b_end_mm"])
    nearest = np.argsort(abs(space - (start + end) / 2))[:3]
    gap = seam_gaps[0]
    a, b = sorted([gap["before_s"], gap["after_s"]])
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.4), layout="constrained")
    fig.suptitle(f"{seam} | {direction} label-derived trace", fontsize=16)
    ax = axes[0]
    for i, prefix in enumerate(("a", "b")):
        left = pair[f"{prefix}_start_mm"]
        right = pair[f"{prefix}_end_mm"]
        ax.hlines(2 - i, left, right, color=("#007a78", "#a45121")[i], lw=6,
                  label=f"{pair['rt_piece_' + prefix]}: {left:.3f} to {right:.3f} mm")
    ax.scatter(space[nearest], np.repeat(0.3, len(nearest)), color="#172e61", s=25,
               label="Nearest archived frames via nominal map")
    x_min, x_max = ax.get_xlim()
    for item in seam_gaps:
        left = item["nominal_uncovered_start_mm"]
        right = item["nominal_uncovered_end_mm"]
        if left <= start and right >= end:
            ax.axvspan(max(left, x_min), min(right, x_max), alpha=0.28, color="#e59c59",
                       label=f"Local frame gap ({item['gap_ms'] / 1000:.3f} s)")
            break
    ax.set(xlim=(x_min, x_max), xlabel="RT table and nominal frame positions (mm)",
           ylim=(-0.1, 3.1), yticks=[], title="Recorded RT intervals and archived frames")
    ax.legend(loc="upper left", ncol=2, fontsize=8)

    ax = axes[1]
    ax.vlines(elapsed, 0.10, 0.62, color="#24557a", lw=0.35)
    ax.axvspan(a, b, color="#e59c59", alpha=0.65, label=f"Longest frame gap: {b-a:.3f} s")
    ax.scatter(elapsed[nearest], np.repeat(0.78, len(nearest)), color="#172e61", s=18,
               label="Frame IDs nearest the RT overlap")
    ax.set(xlabel="Camera time from first archived frame (s)", xlim=(0, elapsed[-1]),
           ylim=(0, 1), yticks=[], title=f"Archived frame keys ({gap['before']} to {gap['after']} across gap)")
    ax.legend(loc="upper right", ncol=2, fontsize=8)

    ax = axes[2]
    n = coverage["paired_signal_rows"]
    ax.hlines(0.55, 1, n, color="#52657c", lw=5, label=f"{n:,} rows per channel")
    ax.text(n * 0.5, 0.22, "DAQ first-row time and camera offset are unknown", ha="center", fontsize=10)
    ax.set(xlim=(1, n), ylim=(0, 1), yticks=[], xlabel="Electrical file row (millions, one-based)",
           title="DAQ record axis has its own origin")
    ax.xaxis.set_major_formatter(lambda value, _: f"{value / 1_000_000:g}")
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(OUT / f"trace_{seam}.png", dpi=155)
    plt.close(fig)

    return [dict(version=VERSION, seam_id=seam, frame_token=frames[i][1],
                 camera_elapsed_s=round(float(elapsed[i]), 3), nominal_x_mm=round(float(space[i]), 6),
                 verified_daq_row="", rt_piece_a=pair["rt_piece_a"], rt_piece_b=pair["rt_piece_b"],
                 status="archived_frame_nominal_position_daq_mapping_unverified")
            for i in sorted(nearest)]


def main():
    OUT.mkdir(exist_ok=True)
    summary = csv_rows(INVENTORY / "seam_summary.csv")
    workbook = {row[0]: row for row in json.loads((INVENTORY / "evidence.json").read_text(
        encoding="utf-8"))["xlsx"]["Sheet1"][1:]}
    registrations = {row["seam"]: row for row in csv_rows(INVENTORY / "registration_check.csv")}
    signal_lengths = defaultdict(set)
    for row in csv_rows(INVENTORY / "signal_lengths.csv"):
        signal_lengths[row["seam"]].add(int(row["lines"]))
    if any(len(lengths) != 1 for lengths in signal_lengths.values()):
        raise ValueError("Unequal paired signal file counts")
    frame_keys = read_frame_keys()
    coverage, gaps = audit_coverage(summary, frame_keys, workbook, registrations,
                                    {k: v.pop() for k, v in signal_lengths.items()})
    rt_review, event_counts = audit_rt(json.loads((INVENTORY / "interval_checks.json").read_text(
        encoding="utf-8")), summary)
    write_csv("coverage.csv", coverage)
    write_csv("frame_gaps.csv", gaps)
    write_csv("rt_review.csv", rt_review)
    write_csv("event_counts.csv", event_counts)
    write_csv("candidate_split.csv", seam_splits(summary))
    traces = []
    for seam in DEVELOPMENT:
        pair = next(row for row in rt_review if row["seam_id"] == seam
                    and row["finding"] == "overlap_review")
        seam_gaps = [row for row in gaps if row["seam_id"] == seam]
        traces.extend(plot_trace(seam, frame_keys[seam],
                                 next(row for row in coverage if row["seam_id"] == seam), pair, seam_gaps))
    write_csv("trace_frame_keys.csv", traces)


if __name__ == "__main__":
    main()
