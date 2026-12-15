"""Replay the 14 Dec suite using the reference evaluator. Never refit models or thresholds.
Run with the same Python interpreter as Run_MBGN.cmd. Inputs are read-only.
"""
import sys, json, hashlib
from pathlib import Path
import torch
if sys.version_info[:2] == (3,8) and Path(sys.prefix).name=="pytorch":
    sys.path.append(str(Path(sys.prefix).parent/"d2l/Lib/site-packages"))
import pandas as pd
import numpy as np
import yaml
from sklearn.metrics import roc_auc_score
from source import ROOT,PACK,digest
sys.path.insert(0,str(PACK))
from gmaw_phys.metrics import evaluate_predictions

D=ROOT/"data/mbgn_runs/suite_20261214_135206_496844"
O=ROOT/"data/mbgn_analysis"/D.name
O.mkdir(parents=True,exist_ok=True)
load=lambda p:json.loads(p.read_text(encoding="utf-8-sig"))
csv=lambda p:pd.read_csv(p,float_precision="round_trip")
def save(rows,name):
    df=pd.DataFrame(rows)
    df.to_csv(O/(name+".csv"),encoding="utf-8-sig",index=False)
    return df
def equal(a,b):
    if a is None or b is None:
        assert a is b,(a,b)
    else:
        assert np.isclose(a,b,atol=1e-10,rtol=1e-9),(a,b)

def replay(frame,events,threshold):
    return evaluate_predictions(frame,events,threshold,**options)

def classify_fp(m):
    pred=m["event_details"]["predictions"]
    gt=m["event_details"]["ground_truth"]
    def touches(a,b):
        return a["seam_id"]==b["seam_id"] and max(a["start_mm"],b["start_mm"])<min(a["end_mm"],b["end_mm"])-1e-8
    unmatched=[p for p in pred if not p["matched"]]
    assert len(unmatched)==m["events"]["fp"]
    return sum(any(touches(p,g) for g in gt) for p in unmatched)

protocol=load(D/"protocol.json")
assert protocol["config"]==yaml.safe_load((PACK/"configs/research.yaml").read_text("utf8"))
assert protocol["matrix"]==yaml.safe_load((PACK/"configs/experiments.yaml").read_text("utf8"))["experiments"]
for path,h in protocol["code_hashes"].items():
    rel=path.replace("\\","/")
    snapshot=O/"code_snapshot"/rel
    assert digest(snapshot if snapshot.is_file() else ROOT/rel)==h,path
options={k:protocol["config"]["evaluation"][k] for k in ("iou_threshold","merge_gap_mm","min_length_mm")}
records={s:csv(D/f"records_{s}.csv") for s in ("train","val","test")}
events={s:csv(D/f"events_{s}.csv") for s in records}
seams=[set(df.seam_id) for df in records.values()]
assert sum(map(len,seams))==len(set.union(*seams))==15
crops=csv(D/"crop_hashes.csv")
assert crops.sha256.nunique()==len(crops)==1515
assert set(crops.sample_id)==set(pd.concat(records.values()).sample_id)
assert not any(x.synthetic.any() for x in records.values())
selection=csv(D/"selection.csv").set_index("sample_id")
checks,diagnostic,fragments=[],[],[]
for s,f in records.items():
    # An identity test, not a trained model or an upper bound on event F1.
    gt=events[s]
    oracle=replay(f.assign(p_defect=f.y_hard),gt,.5)
    e=oracle["events"]
    checks.append(dict(split=s,n=len(f),positive=int(f.y_hard.sum()),seams=f.seam_id.nunique(),
        length_mm=oracle["coverage"]["total_evaluated_m"]*1000,
        components=sum(len(v["intervals_mm"]) for v in oracle["coverage"]["segments"]),
        n_events=len(gt),full=e["fully_covered_gt_events"],partial=e["partially_covered_gt_events"],
        unseen=e["unobserved_gt_events"],identity_frame_f1=oracle["frame"]["macro_f1"],
        identity_event_f1=e["f1"],identity_alarms=e["predicted_events"],identity_tp=e["tp"],
        identity_fp=e["fp"],identity_fp_overlaps=classify_fp(oracle)))
    for ev in oracle["event_details"]["ground_truth"]:
        a=f[(f.seam_id==ev["seam_id"]) & (f.s_mm>=ev["start_mm"]) & (f.s_mm<=ev["end_mm"])].sort_values("s_mm")
        k=selection.loc[a.sample_id,"k"].values
        gap=a.cell_start_mm.values[1:]-a.cell_end_mm.values[:-1]
        islands=len(ev["visible_intervals_mm"])
        fragments.append(dict(split=s,seam=ev["seam_id"],event=ev["event_id"],left=ev["start_mm"],
            right=ev["end_mm"],coverage=ev["coverage_fraction"],visible_frames=len(a),islands=islands,
            consecutive_index_breaks=int(((gap>1e-8)&(np.diff(k)==1)).sum()),
            skipped_index_breaks=int(((gap>1e-8)&(np.diff(k)>1)).sum())))
save(checks,"coverage")
save(fragments,"fragmentation")
summary=csv(D/"summary.csv")
expected={(r["id"],seed) for r in protocol["matrix"] for seed in protocol["seeds"]}|{("linear",42)}
assert len(summary)==25 and set(zip(summary.experiment,summary.seed))==expected
preds={}; byseam=[]; metrics=[]; drift=[]; delay=[]; traces=[]
for row in summary.itertuples():
    name,seed=row.experiment,row.seed
    folder=D/name/f"seed_{seed}"
    cfg=yaml.safe_load((folder/"resolved_config.yaml").read_text("utf8"))
    assert cfg["seed"]==seed and all(cfg[k]==protocol["config"][k] for k in ["data","train","evaluation"])
    if name!="linear":
        spec=next(q for q in protocol["matrix"] if q["id"]==name)
        assert cfg["model"]["name"]==spec["model"]
        assert all(cfg["model"][k]==spec[k] for k in ("use_heat","use_alignment","use_aux"))
    choice=load(folder/"threshold_selection.json")
    assert choice["selection_split"]=="validation" and choice["split_column_verified"]
    assert choice["objective"]=="events.f1"
    equal(row.threshold,choice["threshold"])
    for s in ("val","test"):
        x=csv(folder/f"predictions_{s}.csv")
        pd.testing.assert_frame_equal(x[records[s].columns],records[s],check_exact=True)
        pd.testing.assert_frame_equal(csv(folder/f"events_{s}.csv"),events[s],check_exact=True)
        assert x.split.eq(s).all() and x.filter(regex="geom_.*_target").isna().all().all()
        m=replay(x,events[s],row.threshold)
        if s=="val":equal(m["events"]["f1"],choice["objective_value"])
    saved=load(folder/"metrics_test.json")
    for sec in ("events","frame","clear_core"):
        for k,v in saved[sec].items():equal(v,m[sec][k])
    e=m["events"]; p=x.p_defect; t=row.threshold
    equal(e["f1"],row.event_f1_proxy)
    equal(m["coverage"]["total_evaluated_m"],row.sampled_m_nominal)
    preds[name,seed]=p.to_numpy()
    overlap=classify_fp(m)
    meta=dict(model=name,seed=seed)
    metrics.append(dict(**meta,**{"frame_"+k:v for k,v in m["frame"].items()},
        **{"core_"+k:v for k,v in m["clear_core"].items()},**{"event_"+k:v for k,v in e.items()},
        threshold=t,fp_overlap=overlap,fp_no_overlap=e["fp"]-overlap,
        p_min=p.min(),p_max=p.max(),p_std=p.std(),n_ge_half=int((p>=.5).sum())))
    if name!="linear":
        h=csv(folder/"training_history.csv")
        assert int(h.loc[h.val_classification_loss.idxmin(),"epoch"])==int(row.best_epoch)
        assert (h.geometry_loss==0).all()
        traces.append(dict(**meta,epochs=len(h),best_epoch=row.best_epoch,
            train_first=h.classification_loss.iloc[0],train_last=h.classification_loss.iloc[-1],
            val_best=h.val_classification_loss.min(),val_last=h.val_classification_loss.iloc[-1]))
    if name!="P_full":continue
    for seam,g in x.groupby("seam_id"):
        values=replay(g,events["test"][events["test"].seam_id==seam],t)
        byseam.append(dict(**meta,seam=seam,n=len(g),positives=g.y_hard.sum(),
                      **{"frame_"+k:values["frame"][k] for k in ("auroc","tp","fp","tn","fn")},
                      **{"event_"+k:values["events"][k] for k in ("tp","fp","fn","observed_gt_events","f1")},
                      mean_prob=g.p_defect.mean(),sd_prob=g.p_defect.std()))
    # Read only this run's own locally generated checkpoint, never arbitrary external pickles.
    weights=torch.load(folder/"model.pt",map_location="cpu")["state_dict"]["thermal_logits"].softmax(0).numpy()
    diagnostic.append(dict(**meta,**{f"tau_{tau}":w for tau,w in zip(cfg["data"]["thermal_taus_s"],weights)}))
    for lag in protocol["delays"]:
        q=csv(folder/f"stress/predictions_delay_{lag}.csv")
        if lag==0: ref=q
        pd.testing.assert_frame_equal(q[records["test"].columns],ref[records["test"].columns],check_exact=True)
        test=replay(q,events["test"],t)
        equal(test["events"]["f1"],load(folder/f"stress/metrics_delay_{lag}.json")["events"]["f1"])
        delay.append(dict(**meta,lag=lag,n=len(q),median_ms=q.electrical_age_s.median()*1000,
             event_f1=test["events"]["f1"],macro_f1=test["frame"]["macro_f1"],
             changed=int(((q.p_defect>=t)!=(ref.p_defect>=t)).sum()),
             mean_abs_change=(q.p_defect-ref.p_defect).abs().mean()))
metrics=save(metrics,"metrics_by_seed")
save(traces,"training"); save(byseam,"pfull_by_seam");save(diagnostic,"heat_weights");save(delay,"delay")
keys=["frame_macro_f1","frame_auroc","frame_average_precision","frame_balanced_accuracy","frame_brier","frame_ece",
      "core_macro_f1","event_f1","event_precision","event_recall","event_fp","event_full_coverage_recall",
      "event_false_positive_events_per_evaluated_m"]
agg=metrics.groupby("model",sort=False)[keys].agg(["mean","std"])
agg.columns=["_".join(k) for k in agg.columns]
save(agg.reset_index(),"models")
for name in ("A1_no_heat","A2_no_alignment","A3_no_aux","B0_reference","B2_power_features"):
    for seed in protocol["seeds"]:
        sel=metrics[metrics.seed==seed].set_index("model")
        delta=sel.loc["P_full",keys]-sel.loc[name,keys]
        score=preds["P_full",seed]-preds[name,seed]
        diff=dict(reference=name,seed=seed,**delta.to_dict(),max_abs_probability_change=abs(score).max())
        if name.startswith("A"):
            c=load(D/f"compare_{name}_{seed}.json")
            assert c["paired_inputs_verified"] and c["bootstrap"]["completed_replicates"]==2000
            comp=c["metric_comparisons"]["events.f1"]
            diff.update(comp["paired_bootstrap_ci"])
            diff.update(saved_delta=comp["difference_b_minus_a"])
            equal(diff["event_f1"],diff["saved_delta"])
        drift.append(diff)
save(drift,"paired_deltas")
print(agg[[x for x in agg if x.endswith("_mean")]].round(4).to_string())
print("Replayed 25 test sets, 25 validation objectives, 12 delay conditions and 9 paired point differences.")


# Post-hoc sensitivity test: group consecutive positive frame IDs without adding any
# unobserved length. Reuse the original frozen threshold and IoU, never optimize on test.
from gmaw_phys.metrics import _match_iou
def component_test(df, threshold, by_index):
    total=dict(tp=0,fp=0,fn=0)
    for seam,g in df.groupby("seam_id"):
        g=g.sort_values("s_mm")
        gt=events["test"].query("seam_id==@seam")
        left=g.cell_start_mm.values
        right=g.cell_end_mm.values
        lengths=right-left
        ov=np.maximum(0,np.minimum(right[:,None],gt.end_mm.to_numpy()[None,:])-
                        np.maximum(left[:,None],gt.start_mm.to_numpy()[None,:]))
        ov=ov[:,ov.sum(axis=0)>1e-8]
        k=selection.loc[g.sample_id,"k"].to_numpy()
        link=(np.diff(k)==1)&(np.diff(g.t_frame_s)<=.2+1e-9) if by_index else left[1:]<=right[:-1]+1e-8
        groups=[]
        for i in np.flatnonzero(g.p_defect.to_numpy()>=threshold):
            if groups and groups[-1][-1]==i-1 and link[i-1]:groups[-1].append(i)
            else:groups.append([i])
        mat=np.zeros((len(groups),ov.shape[1]))
        for j,idx in enumerate(groups):
            inter=ov[idx].sum(axis=0)
            mat[j]=inter/(lengths[idx].sum()+ov.sum(axis=0)-inter)
        tp=len(_match_iou(mat,options["iou_threshold"]))
        total["tp"]+=tp;total["fp"]+=len(groups)-tp;total["fn"]+=ov.shape[1]-tp
    total["f1"]=2*total["tp"]/(2*total["tp"]+total["fp"]+total["fn"])
    return total
sensitivity=[]; within=[]
for row in metrics.itertuples():
    frame=records["test"].assign(p_defect=preds[row.model,row.seed])
    control=component_test(frame,row.threshold,False)
    equal(control["f1"],row.event_f1)
    sensitivity.append(dict(model=row.model,seed=row.seed,original_f1=row.event_f1,
                      **component_test(frame,row.threshold,True)))
    n=0;concordant=0
    for seam,g in frame.groupby("seam_id"):
        pairs=int(g.y_hard.sum()*(len(g)-g.y_hard.sum()))
        if pairs:
            n+=pairs;concordant+=pairs*roc_auc_score(g.y_hard,g.p_defect)
    overall=int(frame.y_hard.sum()*(len(frame)-frame.y_hard.sum()))
    within.append(dict(model=row.model,seed=row.seed,pooled_auc=row.frame_auroc,
        same_seam_pairs=n,same_seam_auc=concordant/n,cross_seam_pairs=overall-n,
        cross_seam_auc=(overall*row.frame_auroc-concordant)/(overall-n)))
frame=records["test"].assign(p_defect=records["test"].y_hard)
sensitivity.append(dict(model="identity_control",seed=0,original_f1=checks[-1]["identity_event_f1"],
                        **component_test(frame,.5,True)))
save(sensitivity,"posthoc_adjacency")
save(within,"auc_pairs")

