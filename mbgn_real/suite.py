"""Run the package matrix on in-memory, sparse real-data observations."""
from __future__ import annotations
from copy import deepcopy
from datetime import date
import json
import random
import time
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from source import PACK, ROOT, SPLIT, SPLITS, digest, read_csv, save_csv
from dataset import build, collate, SparseDataset, supports, STATUS, LIMITS
from gmaw_phys.train import (read_config, write_json, choose_device, validation_loss,
                             predict_loader, _to_device, _bce, _aux_loss, _versions)
from gmaw_phys.models import build_model
from gmaw_phys.metrics import evaluate_predictions, select_threshold
from gmaw_phys.comparison import compare_predictions

SEEDS = (17, 42, 73)
DELAYS = (0, 1, 2, 4)


def options(cfg):
    return {k: cfg["evaluation"][k] for k in ("iou_threshold", "merge_gap_mm", "min_length_mm")}


def initialize(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        return "deterministic_algorithms_warn_only"
    except TypeError:
        # torch 1.10 lacks warn_only; retain deterministic cuDNN and log this limitation.
        return "seeded_cudnn_deterministic_only_legacy_torch"


def loader(ds, cfg, train=False):
    return DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=train,
                      collate_fn=collate, num_workers=0,
                      generator=torch.Generator().manual_seed(cfg["seed"]) if train else None)


def fit(sets, cfg, out, device):
    tr = cfg["train"]
    mode = initialize(cfg["seed"], tr["torch_threads"])
    train = loader(sets["train"], cfg, True)
    val = loader(sets["val"], cfg)
    y = np.array([r["y_hard"] for r in sets["train"].records])
    if set(y) != {0, 1}:
        raise ValueError("Missing training class")
    ratio = float(np.clip((y == 0).sum() / y.sum(), .1, 10))
    pos = torch.tensor(ratio, device=device)
    net = build_model(cfg).to(device)
    optim = torch.optim.AdamW(net.parameters(), lr=tr["learning_rate"], weight_decay=tr["weight_decay"])
    history, best, state, best_epoch = [], float("inf"), None, 0
    for epoch in range(1, tr["epochs"]+1):
        net.train()
        loss_sum = []
        for raw in train:
            b = _to_device(raw, device)
            optim.zero_grad(set_to_none=True)
            pred = net(b)
            loss = _bce(pred["logits"], b, pos)
            if cfg["model"]["use_aux"]:
                loss = loss + tr["aux_weight"]*_aux_loss(pred, b)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
            optim.step()
            loss_sum.append(loss.detach())
        score = validation_loss(net, val, device, pos)
        if not np.isfinite(score):
            raise FloatingPointError("Invalid validation loss")
        history.append(dict(epoch=epoch, classification_loss=float(torch.stack(loss_sum).mean()),
                            geometry_loss=0., val_classification_loss=score))
        print(f"Epoch {epoch}: val BCE={score:.6f}", flush=True)
        save_csv(out/"training_history.csv", history)
        if score < best - 1e-7:
            best, best_epoch = score, epoch
            state = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            torch.save(dict(state_dict=state, config=cfg, best_epoch=epoch, evidence_status=STATUS,
                            reference_not_original_mbgn=True), out/"model.pt")
        if epoch-best_epoch >= tr["patience"]:
            break
    if state is None:
        raise ValueError("No checkpoint selected")
    net.load_state_dict(state)
    info = dict(trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
                best_epoch=best_epoch, best_val_classification_loss=best, training_pos_weight=ratio,
                determinism=mode, device=str(device))
    return net, info


def linear(sets, out):
    def features(ds):
        rows = []
        for i in range(len(ds)):
            item = ds[i]
            im, sig = item["image"].numpy(), item["signal"][-1].numpy()
            rows.append(np.r_[item["thermal"][-1].numpy(), item["power"][-1].numpy(),
                       item["condition"].numpy(), sig.mean(1), sig.std(1),
                       im.mean(axis=(1,2)), im.std(axis=(1,2))])
        return np.asarray(rows)
    train = sets["train"]
    x = features(train)
    q = np.array([r["y_soft"] for r in train.records])
    scale = StandardScaler().fit(x)
    z = scale.transform(x)
    clf = LogisticRegression(C=1., max_iter=500, random_state=42)
    clf.fit(np.vstack((z,z)), np.r_[np.zeros(len(q)), np.ones(len(q))], sample_weight=np.r_[1-q,q])
    write_json(out/"linear_model.json", dict(mean=scale.mean_, scale=scale.scale_,
        coefficient=clf.coef_[0], intercept=clf.intercept_[0]))
    def predict(ds):
        df = pd.DataFrame(ds.records)
        df["p_defect"] = clf.predict_proba(scale.transform(features(ds)))[:,1]
        return df
    return predict


def stress(ds, net, cfg, device, threshold, out):
    common = [e for e in ds.entries if all(supports(e["segment"], e["k"], d, ds.dc) for d in DELAYS)]
    out.mkdir()
    write_json(out/"common_coverage.json", dict(total=len(ds), common=len(common), delays=DELAYS,
               frozen_threshold=threshold, evidence_status=STATUS))
    if not common:
        return
    summary = []
    for d in DELAYS:
        view = SparseDataset(common, ds.events.to_dict("records"), ds.dc, delay=d)
        frame = predict_loader(net, loader(view,cfg), view, device)
        frame["electrical_age_s"] = [(e["segment"]["daq"]["samples"][e["k"]] -
                               e["segment"]["daq"]["samples"][e["k"]-d])/e["segment"]["daq"]["rate"] for e in common]
        frame.to_csv(out/f"predictions_delay_{d}.csv", index=False)
        m = evaluate_predictions(frame, view.events, threshold, **options(cfg))
        m["evidence_status"] = STATUS
        write_json(out/f"metrics_delay_{d}.json", m)
        summary.append(dict(delay_frames=d, median_age_s=frame.electrical_age_s.median(),
             n=len(view), threshold=threshold, event_f1_proxy=m["events"]["f1"],
             frame_macro_f1=m["frame"]["macro_f1"]))
    save_csv(out/"stress_summary.csv", summary)


def log_run(out, cfg, exp, info, metrics, selection):
    log = read_config(PACK/"templates/experiment_log.yaml")
    log.update(record_status="completed_exploratory", experiment_id=exp, experiment_date=date.today().isoformat(),
               hypothesis="Compare frame and weak event recognition on the frozen weld split",
               primary_comparison="P_full vs A1/A2/A3; geometry effect unavailable",
               evidence_type="real_weld_experiment")
    log["data"].update(root=info["data_root"], manifest_sha256=digest(out.parents[1]/"selection.csv"),
        native_file_hash_manifest="../../signal_hashes.json", split_freeze_date="2026-12-05",
        **{s+"_seams":[r["seam_id"] for r in read_csv(SPLIT) if r["split"]==s] for s in SPLITS})
    log["method"].update(original_mbgn_or_reference="reference", resolved_config_path="resolved_config.yaml",
        seed=cfg["seed"], trainable_parameters=info.get("trainable_parameters"), future_input_allowed_s=0.,
        auxiliary_observation_coverage=0., **{k:cfg["model"][k] for k in ("use_heat","use_alignment","use_aux")})
    log["selection"].update(checkpoint_selection_rule="minimum validation classification loss" if exp!="linear" else "single fit",
        threshold_policy=selection["reason"], threshold_selection_split="val", frozen_before_test=True,
        threshold_json_path="threshold_selection.json", event_iou_threshold=cfg["evaluation"]["iou_threshold"],
        merge_gap_mm=cfg["evaluation"]["merge_gap_mm"], min_length_mm=cfg["evaluation"]["min_length_mm"])
    log["results"].update(run_directory=str(out),prediction_csv="predictions_test.csv",
        metrics_json="metrics_test.json", evidence_limits=LIMITS,
        failed_or_unobserved_events=metrics["events"]["fn"]+metrics["events"]["unobserved_gt_events"])
    (out/"experiment_log.yaml").write_text(yaml.safe_dump(log,allow_unicode=True,sort_keys=False), encoding="utf8")


def one(sets, cfg, exp, source, out, device):
    start = time.monotonic()
    out.mkdir(parents=True,exist_ok=False)
    print(f"\n{exp}, seed={cfg['seed']}", flush=True)
    (out/"resolved_config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False),encoding="utf8")
    if exp == "linear":
        info = dict(device="cpu")
        predict = linear(sets, out)
    else:
        net, info = fit(sets, cfg, out, device)
        def predict(ds):
            return predict_loader(net, loader(ds,cfg), ds, device)
    val = predict(sets["val"])
    val["split"] = "val"
    selection = select_threshold(val, sets["val"].events, **options(cfg))
    selection["evaluation_parameters"] = options(cfg)
    write_json(out/"threshold_selection.json", selection)
    test = predict(sets["test"])
    test["split"] = "test"
    for s, frame in [("val",val), ("test",test)]:
        frame.to_csv(out/f"predictions_{s}.csv", index=False)
        sets[s].events.to_csv(out/f"events_{s}.csv",index=False)
    threshold = selection["threshold"]
    metrics = evaluate_predictions(test, sets["test"].events,threshold,**options(cfg))
    metrics.update(evidence_status=STATUS, limitations=LIMITS, geometry_mae_roi_fraction=None)
    write_json(out/"metrics_test.json",metrics)
    if exp == "P_full":
        stress(sets["test"], net, cfg, device, threshold, out/"stress")
    info.update(data_root=str(source),seed=cfg["seed"],model=cfg["model"],evidence_status=STATUS,
            samples={s:len(ds) for s,ds in sets.items()},versions=_versions(),
            selected_threshold=threshold,elapsed_s=time.monotonic()-start)
    write_json(out/"run_info.json", info)
    log_run(out,cfg,exp,info,metrics,selection)
    return dict(experiment=exp,seed=cfg["seed"],threshold=threshold,
        best_epoch=info.get("best_epoch"),frame_macro_f1=metrics["frame"]["macro_f1"],
        frame_average_precision=metrics["frame"]["average_precision"],
        event_f1_proxy=metrics["events"]["f1"], event_recall_proxy=metrics["events"]["recall"],
        sampled_m_nominal=metrics["coverage"]["total_evaluated_m"],
        fp_per_sampled_m_proxy=metrics["events"]["false_positive_events_per_evaluated_m"],
        evidence=STATUS)


def run(source, out, items, segments, images):
    base = read_config(PACK/"configs/research.yaml")
    matrix = read_config(PACK/"configs/experiments.yaml")["experiments"]
    device = choose_device(base["train"]["device"])
    initialize(base["seed"], base["train"]["torch_threads"])
    print("Device:",device,torch.__version__)
    for note in LIMITS:
        print(note)
    write_json(out/"protocol.json",dict(time_method=items[0]["time_method"],assumptions=LIMITS,seeds=SEEDS,matrix=matrix,
         delays=DELAYS, config=base, evidence_status=STATUS, versions=_versions(),
         code_hashes={str(p.relative_to(ROOT)):digest(p) for folder in (ROOT/"mbgn_real",PACK/"gmaw_phys")
                      for p in folder.glob("*.py")}))
    sets = build(source,out,items,segments,images,base["data"])
    results = []
    for row in matrix+[dict(id="linear", model="fixed_thermal_logistic",use_heat=True,use_alignment=False,use_aux=False)]:
        name = row["id"]
        for seed in (SEEDS if name!="linear" else (42,)):
            cfg = deepcopy(base)
            cfg["seed"] = seed
            cfg["model"].update(name=row["model"],**{k:row[k] for k in ("use_heat","use_alignment","use_aux")})
            results.append(one(sets,cfg,name,source,out/name/f"seed_{seed}",device))
            save_csv(out/"summary.csv",results)
    # Apply the package's paired seam bootstrap to the three prespecified ablations.
    for seed in SEEDS:
        def frozen(name):
            folder = out/name/f"seed_{seed}"
            sel = json.loads((folder/"threshold_selection.json").read_text(encoding="utf8"))
            if sel["selection_split"]!="validation" or not sel["split_column_verified"]:
                raise ValueError("Threshold provenance failed")
            return pd.read_csv(folder/"predictions_test.csv"),pd.read_csv(folder/"events_test.csv"),sel["threshold"]
        b,gb,tb = frozen("P_full")
        for name in ("A1_no_heat","A2_no_alignment","A3_no_aux"):
            print(f"Paired comparison: {name} vs P_full, seed {seed}",flush=True)
            a,ga,ta = frozen(name)
            comp = compare_predictions(a,ga,b,gb,ta,tb,**options(base),label_a=name,label_b="P_full",
                    seed=seed,n_bootstrap=base["evaluation"]["bootstrap_repeats"])
            comp.update(evidence_status=STATUS, limitations=LIMITS)
            write_json(out/f"compare_{name}_{seed}.json",comp)
    write_json(out/"complete.json",dict(experiments=len(results),paired_comparisons=9,evidence_status=STATUS))

