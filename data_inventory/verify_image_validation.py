"""Verify the returned industrial frame scores and audit one validation case."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audit_milestone_20261205 import clock_ms, image_support
from build_dec05_delivery import OUT, PACK, V2, evaluate_predictions
from run_image_only_baseline import frame_metrics, read_manifest


def verify(run):
    manifest = V2 / "image_feature_manifest.csv"
    config = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if config["manifest_sha256"] != sha256(manifest.read_bytes()).hexdigest():
        raise ValueError("Manifest hash differs from run")
    frame = pd.DataFrame(read_manifest(manifest))
    locked = pd.read_csv(OUT / "weld_split_v1.csv").set_index("seam_id").split
    if not frame.seam_id.map(locked).eq(frame.split).all():
        raise ValueError("Image rows disagree with the locked weld assignments")
    with np.load(run / "image_features.npz", allow_pickle=False) as features:
        x = features["pixels"]
        if not np.array_equal(frame.image_path, features["image_paths"]) or x.shape != (len(frame), 1024):
            raise ValueError("Feature keys or dimensions differ from manifest")
    val = frame.split.eq("val").to_numpy()
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1500))
    model.fit(x[~val], frame.weak_label[~val])
    prob = model.predict_proba(x[val])[:,1]
    raw = pd.read_csv(run / "validation_predictions.csv")
    checks = frame[val].merge(raw, on=["image_path","seam_id","split","weak_label"],
                              validate="one_to_one", how="left", sort=False)
    if len(raw) != val.sum() or not np.allclose(checks.p_weak_undercut, prob, atol=1e-7, rtol=1e-6):
        raise ValueError("Exported validation predictions disagree with refit")
    metrics = []
    for seam, rows in [("ALL",raw), *raw.groupby("seam_id")]:
        metric = frame_metrics(rows.weak_label.to_numpy(),rows.p_weak_undercut.to_numpy(),
                               (rows.available_class_total/rows.sampled_class_total).to_numpy())
        metrics.append(dict(seam_id=seam,**metric))
    pd.DataFrame(metrics).to_csv(OUT/"image_validation_by_weld.csv",index=False)

    # Preselected unmixed RT candidate on the validation development weld.
    seam = "LC0190125011"
    case = pd.read_csv(V2/"undercut_candidates.csv").set_index("candidate_id").loc[seam+":C029"]
    frames = pd.read_csv(V2/"frame_labels.csv")
    frames = frames.loc[frames.seam_id == seam,["image_name","camera_time_token"]].copy()
    weld = pd.read_csv(V2/"seams.csv").set_index("seam_id").loc[seam]
    ticks = frames.camera_time_token.map(clock_ms).to_numpy()
    delta = ticks - ticks[0]
    scale = weld.nominal_weld_length_mm / delta[-1]
    left, right = image_support(np.diff(ticks))
    frames["s_mm"] = weld.nominal_weld_length_mm - delta * scale
    frames["cell_start_mm"] = frames.s_mm - right * scale
    frames["cell_end_mm"] = frames.s_mm + left * scale
    scores = raw.loc[raw.seam_id==seam].copy()
    scores["image_name"] = scores.image_path.str.rsplit("/",n=1).str[-1]
    subset = frames.merge(scores,on="image_name",validate="one_to_one")
    subset = subset[subset.s_mm.between(case.start_mm-4,case.end_mm+4)].sort_values("s_mm").copy()
    subset["seam_id"] = seam
    subset["segment_id"] = "nominal_sampled_case"
    subset["y_hard"] = subset.weak_label
    subset["p_defect"] = subset.p_weak_undercut
    subset.to_csv(OUT/"industrial_validation_case.csv",index=False)
    event = pd.DataFrame([dict(seam_id=seam,segment_id="nominal_sampled_case",event_id=case.name,
                               start_mm=case.start_mm,end_mm=case.end_mm,class_name="Undercut")])
    evidence = dict(evidence="weak frame scores and nominal RT candidate; physical event truth and denominator unverified",
                    max_refit_abs_difference=float(np.max(abs(prob-checks.p_weak_undercut))),
                    candidate=case.name, rt_bounds_mm=[case.start_mm,case.end_mm], sample_count=len(subset))
    if len(subset):
        m = evaluate_predictions(subset,event,threshold=0.5,iou_threshold=0.1,merge_gap_mm=0)
        # Include geometry for a hand check; industrial false alarms/m require inspection coverage.
        evidence["case_geometry"] = {"coverage":m["coverage"], **m["event_details"]}
        evidence["matched_candidate"] = m["events"]["tp"]
    (OUT/"industrial_validation_check.json").write_text(json.dumps(evidence,indent=2)+"\n",encoding="utf-8")
    log=yaml.safe_load((PACK/"templates"/"experiment_log.yaml").read_text(encoding="utf-8"))
    log.update(record_status="verified",experiment_id="dec05_image_only_v1",experiment_date="2026-12-06",
               hypothesis="A full-field image can distinguish archived frame labels on unseen welds.",
               primary_comparison="Weak-frame validation of the image-only fallback.",
               evidence_type="real_weld_experiment")
    log["data"].update(root="F:/Data_GMAW",manifest_sha256=config["manifest_sha256"],
                       split_freeze_date="2026-12-06",train_seams=config["train_welds"],
                       val_seams=sorted(raw.seam_id.unique().tolist()),
                       test_seams=locked[locked=="test"].index.tolist())
    log["method"].update(original_mbgn_or_reference="image-only logistic regression",
                         resolved_config_path="../raw_index_v2/image_only_v1/summary.json",
                         seed=42,trainable_parameters=int(model[-1].coef_.size+model[-1].intercept_.size),
                         use_heat=False,use_alignment=False,use_aux=False,future_input_allowed_s=0.0)
    log["selection"].update(checkpoint_selection_rule="single fit",
                            threshold_policy="fixed 0.50, no threshold search",frozen_before_test=True)
    log["results"].update(run_directory="../raw_index_v2/image_only_v1",
                          prediction_csv="../raw_index_v2/image_only_v1/validation_predictions.csv",
                          metrics_json="../raw_index_v2/image_only_v1/summary.json",
                          evidence_limits=["sampled weak frame labels","unknown inspected length",
                                           "independent camera-to-DAQ timebase unavailable"])
    log["deviations"]["test_results_seen_before_changes"]=False
    (OUT/"image_experiment_log.yaml").write_text(yaml.safe_dump(log,sort_keys=False),encoding="utf-8")
    print(pd.DataFrame(metrics).to_string(index=False))
    print(subset[["camera_time_token","cell_start_mm","cell_end_mm","p_defect","y_hard"]].to_string(index=False))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=V2/"image_only_v1")
    verify(parser.parse_args().run)
