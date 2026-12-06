"""Build the trace figures, coverage intervals, and a validation score replay."""

from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_milestone_20261205 import clock_ms, image_support, nominal_positions


HERE = Path(__file__).resolve().parent
BASE = HERE / "milestone_20261205"
V2 = BASE / "raw_index_v2"
OUT = BASE / "delivery_v1"
PACK = HERE.parent / "GMAW_Physics_Event_Research_Pack_v1" / "gmaw_phys_event_v1"
sys.path.insert(0, str(PACK))
from gmaw_phys.metrics import evaluate_predictions


def coverage_rows(frames, seams, locked):
    rows = []
    for seam, block in frames.groupby("seam_id", sort=True):
        if seam not in locked:
            continue
        ticks = np.array([clock_ms(x) for x in block.camera_time_token])
        times = ticks - ticks[0]
        left, right = image_support(np.diff(ticks))
        reasons = block.label_role.to_numpy().copy()
        for i, eligible in enumerate(block.camera_history_16f_200ms):
            prefix = "" if eligible else ("first_15_frames+" if i < 15 else "history_crosses_gap+")
            reasons[i] = prefix + reasons[i]
        intervals = []
        def append(lo, hi, reason, anchors):
            if hi <= lo:
                return
            if intervals and intervals[-1][1] == lo and intervals[-1][2] == reason:
                intervals[-1][1] = hi
                intervals[-1][3] += anchors
            else:
                intervals.append([lo, hi, reason, anchors])
        previous = 0
        for t, a, b, reason in zip(times, left, right, reasons):
            append(previous, t-a, "camera_cell_gap", 0)
            append(t-a, t+b, reason, 1)
            previous = t+b
        meta = seams.loc[seam]
        scale = float(meta.nominal_weld_length_mm) / times[-1]
        if sum(hi-lo for lo, hi, _, _ in intervals) != times[-1]:
            raise ValueError(f"Incomplete coverage partition for {seam}")
        for lo, hi, reason, count in intervals:
            pos = [None, None]
            if meta.nominal_development_direction in ("forward", "reverse"):
                pos = sorted(nominal_positions([lo, hi], times[-1], meta.nominal_weld_length_mm,
                                               meta.nominal_development_direction))
            rows.append((seam, locked[seam], lo/1000, hi/1000, reason, count, (hi-lo)*scale,
                         *pos, "unverified", "unverified", None))
    return pd.DataFrame(rows, columns=["seam_id","split","camera_from_first_s","camera_to_first_s",
                        "support_and_label","anchor_count","nominal_span_mm","nominal_low_mm",
                        "nominal_high_mm","daq_camera_pairing","rt_inspection_extent","common_eval_m"])


def trace_figure(seam, frames, observations, gaps, meta, candidate):
    ticks = np.array([clock_ms(t) for t in frames.camera_time_token])
    elapsed = (ticks-ticks[0])/1000
    direction = meta.nominal_direction_from_labels
    x = nominal_positions(elapsed, elapsed[-1], meta.nominal_weld_mm, direction)
    lo, hi = candidate.start_mm, candidate.end_mm
    rows = observations[observations.candidate_id == candidate.candidate_id].sort_values("source_line")
    regional = gaps[(gaps.nominal_uncovered_start_mm <= lo) & (gaps.nominal_uncovered_end_mm >= hi)]
    gap = (regional if len(regional) else gaps).sort_values("gap_ms",ascending=False).iloc[0]
    inside = (x >= lo) & (x <= hi)
    if inside.any():
        indices = [int(np.argmin(abs(x - (lo+hi)/2)))]
    else:
        indices = [frames.index.get_loc(frames[frames.camera_time_token == key].index[0])
                   for key in (gap.before, gap.after)]
    key_rows = []
    for i in indices:
        delta = int(ticks[i]-ticks[0])
        first = 1 + delta*100
        last = int(meta.paired_signal_rows) - int(ticks[-1]-ticks[i])*100
        key_rows.append(dict(seam_id=seam, candidate_id=candidate.candidate_id,
                             camera_frame=frames.image_name.iloc[i], camera_elapsed_s=elapsed[i],
                             nominal_x_mm=x[i], lies_in_nominal_candidate=bool(inside[i]),
                             row_if_first_endpoints_coincident=first, row_if_last_endpoints_coincident=last,
                             measured_daq_row=None))

    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"font.size":9})
    fig, ax = plt.subplots(2,2,figsize=(13.2,8.0), layout="constrained")
    fig.suptitle(f"{seam}　|　" + ("训练焊缝 · 名义正向" if direction=="forward" else "验证焊缝 · 名义反向"), fontsize=17)
    panel=ax[0,0]
    pair_sheet = OUT/f"rt_pair_{seam}.png"
    if pair_sheet.is_file():
        panel.imshow(plt.imread(pair_sheet))
        panel.set_title("源影像与 XML 像素框　左右为相邻 RT 分片")
        panel.axis("off")
    elif direction=="forward":
        panel.imshow(plt.imread(HERE/"figures"/"rt_boxes.png"))
        panel.set_title("归档实测影像　A1-04 原片显示图及 XML 框")
        panel.axis("off")
    else:
        panel.set_title("原始 RT 区间记录　A1-05 / A1-06")
        panel.axis("off")
        for k,r in enumerate(rows.itertuples()):
            panel.text(.03,.8-.31*k,f"{r.rt_piece}　原表第 {r.source_line} 行\n"
                       f"{r.start_mm:.3f}–{r.end_mm:.3f} mm　参考数字 {r.source_reference}",
                       transform=panel.transAxes,fontsize=12,va="top")
        panel.text(.03,.10,"原片像素框与片位标定待核。",transform=panel.transAxes)
    panel=ax[0,1]
    for j,r in enumerate(rows.itertuples()):
        panel.hlines(2-j,r.start_mm,r.end_mm,lw=7,color=["#0d7773","#b05b23"][j])
        panel.text((r.start_mm+r.end_mm)/2,2.18-j,f"{r.rt_piece}　{r.start_mm:.3f}–{r.end_mm:.3f} mm",ha="center")
    pad = 3 if inside.any() else 8
    nearby=(x>=lo-pad)&(x<=hi+pad)
    panel.scatter(x[nearby],np.zeros(nearby.sum()),s=10,color="#29476b")
    panel.set(xlim=(lo-pad,hi+pad),ylim=(-.4,2.65),yticks=[0],yticklabels=["帧键"],xlabel="RT 表端点 / 帧名义位置（mm）",
              title=f"跨片重叠　候选区间内有 {inside.sum()} 个帧键")
    panel=ax[1,0]
    t0,t1=gap.before_s,gap.after_s
    local=(elapsed>=t0-1.4)&(elapsed<=t1+1.4)
    panel.vlines(elapsed[local],.2,.75,color="#224767",lw=1.4)
    panel.axvspan(t0,t1,color="#eac79f",alpha=.7)
    panel.text((t0+t1)/2,.86,f"{gap.gap_ms/1000:.3f} s",ha="center")
    panel.set(xlim=(t0-1.4,t1+1.4),ylim=(0,1),yticks=[],xlabel="距首帧时间（s）",
              title=f"相机索引实录　{gap.before} 至 {gap.after}")
    panel=ax[1,1];panel.axis("off");panel.set_title("帧时间 → 电信号文件行号")
    y=.88
    for row in key_rows:
        panel.text(.01,y,row["camera_frame"]+"\n"
                   +f"名义位置 {row['nominal_x_mm']:.3f} mm　首端对齐 {row['row_if_first_endpoints_coincident']:,} 行\n"
                   +f"末端对齐 {row['row_if_last_endpoints_coincident']:,} 行",
                   transform=panel.transAxes,va="top",fontsize=10)
        y-=.34
    panel.text(.01,.03,"两种假设均使用 100 kHz、1 基行号。实测配对行号、\n相机视场偏置、完整已检范围待核。",transform=panel.transAxes)
    fig.savefig(OUT/f"trace_{seam}.png",dpi=155)
    plt.close(fig)
    return key_rows


def score_replay():
    suite=PACK/"results"/"demo_suite"
    parts=[]
    checks={}
    for name in ("B0_reference","B1_history"):
        run=suite/name/"seed_42"
        pred=pd.read_csv(run/"predictions_val.csv")
        events=pd.read_csv(run/"events_val.csv")
        block=pred[(pred.seam_id=="SYNTH_06") & pred.s_mm.between(22,34)].copy()
        truth=events[events.event_id=="SYNTH_06_E1"]
        selection=json.loads((run/"threshold_selection.json").read_text())
        threshold=selection["threshold"]
        metrics=evaluate_predictions(block,truth,threshold=threshold,**selection["evaluation_parameters"])
        checks[name]={"threshold":threshold,"events":metrics["events"],"evaluated_m":metrics["coverage"]["total_evaluated_m"]}
        parts.append(block[["sample_id","s_mm","cell_start_mm","cell_end_mm","p_defect"]].rename(columns={"p_defect":name}))
    parts[0].merge(parts[1],on=["sample_id","s_mm","cell_start_mm","cell_end_mm"],validate="one_to_one").to_csv(
        OUT/"synthetic_validation_example.csv",index=False)
    (OUT/"synthetic_score_replay.json").write_text(json.dumps(checks,indent=2)+"\n",encoding="utf-8")


def check_asset_groups(locked):
    assets=pd.read_csv(HERE/"file_inventory.csv",keep_default_na=False)
    photos=assets[assets.relative_path.str.match(r".*/LC\d{10}_\d{2}_\d{2}_\d{2}_\d{3}\.jpg$")].copy()
    photos["frame_key"]=photos.relative_path.str.rsplit("/",n=1).str[-1]
    photos["seam_id"]=photos.frame_key.str.split("_").str[0]
    if not photos.seam_id.eq(photos.seam_id_candidate).all():
        raise ValueError("Image key conflicts with indexed seam")
    photos["split"]=photos.seam_id.map(locked).fillna("excluded")
    if (photos.groupby("frame_key").split.nunique()>1).any():
        raise ValueError("Duplicate image key crosses splits")
    groups=photos.groupby(["seam_id","split"]).agg(frame_asset_paths=("frame_key","size"),
                                                   unique_frame_keys=("frame_key","nunique"))
    groups["extra_same_key_exports"]=groups.frame_asset_paths-groups.unique_frame_keys
    rt=assets[assets.relative_path.str.match(r"^image/LC\d{10}/.+\.xml$")].copy()
    rt["seam_id"]=rt.relative_path.str.split("/").str[1]
    if not rt.seam_id.eq(rt.seam_id_candidate).all() or not set(rt.seam_id)<=locked.keys():
        raise ValueError("RT annotation source does not resolve to a locked weld")
    groups["rt_piece_xmls"]=groups.index.get_level_values("seam_id").map(rt.groupby("seam_id").size()).fillna(0).astype(int)
    groups.to_csv(OUT/"asset_group_check.csv")


def main():
    split=pd.read_csv(OUT/"weld_split_v1.csv")
    locked=dict(zip(split.seam_id, split.split))
    frames=pd.read_csv(V2/"frame_labels.csv",keep_default_na=False)
    seams=pd.read_csv(V2/"seams.csv").set_index("seam_id")
    v1=pd.read_csv(BASE/"coverage.csv").set_index("seam_id")
    intervals=coverage_rows(frames,seams,locked)
    intervals.to_csv(OUT/"coverage_intervals_v1.csv",index=False,float_format="%.7f")
    candidates=pd.read_csv(V2/"undercut_candidates.csv")
    observations=pd.read_csv(V2/"rt_observations.csv")
    gaps=pd.read_csv(BASE/"frame_gaps.csv")
    keys=[]
    for seam,cid in [("LC0250125017","C008"),("LC0190125011","C015")]:
        keys.extend(trace_figure(seam,frames[frames.seam_id==seam],observations,gaps[gaps.seam_id==seam],
                                 v1.loc[seam],candidates[candidates.candidate_id==seam+":"+cid].iloc[0]))
    pd.DataFrame(keys).to_csv(OUT/"trace_row_hypotheses.csv",index=False,float_format="%.6f")
    score_replay()
    check_asset_groups(locked)


if __name__=="__main__":
    main()
