"""Independent, resumable Thermal-MBGN frame classification experiment."""
import argparse,csv,json,time,sys,os,datetime,traceback
from pathlib import Path
from engine_v2 import (DEVICE,AMP,BATCH,MAX_EPOCH,MIN_EPOCH,PATIENCE,SEEDS,MODES,TAUS,
    ROOT,HERE,DATA,PAIRS,BASE,HASHES,torch,np,F,pretrain,load_data,valid,cache_dir,
    check_ready,exclusive,digest,write_json,new_model,train_epoch,predict,metrics,score_threshold,
    precision_recall_curve,roc_curve)
import yaml
from engine_v2 import publish
import mixed_split

TEMPLATE=ROOT/"GMAW_Physics_Event_Research_Pack_v1/gmaw_phys_event_v1/templates/experiment_log.yaml"
STATE=dict(phase="loading",runs=[],history=[],done=0)
OUT=None

def save_csv(path,records):
    temp=path.with_suffix(".tmp")
    with temp.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    temp.replace(path)

def save_pt(path,payload):
    temp=path.with_suffix(".tmp")
    torch.save(payload,temp)
    temp.replace(path)

def stamp():
    return datetime.datetime.now().isoformat(timespec="seconds")

def show():
    write_json(OUT/"status.json",STATE)
    publish(STATE,OUT)

def rows_at(rows,ids,y,p,t):
    return [dict(sample_id=rows[i]["sample_id"],seam_id=rows[i]["seam_id"],y=int(a),
             p_undercut=float(b),predicted=int(b>=t)) for i,a,b in zip(ids.tolist(),y,p)]

def one(rows,x,indices,group,seed,weights,cfg,norm):
    folder=OUT/f"{group}_{seed}"
    folder.mkdir(exist_ok=True)
    if (folder/"complete.json").exists():
        return json.loads((folder/"complete.json").read_text("utf8"))
    train,val,test=(indices[s] for s in ("train","val","test"))
    net,opt,scaler=new_model(group,seed,weights)
    tr_y=x["label"][train]
    pos=(1-tr_y).sum()/tr_y.sum()
    dev_pos=pos.to(DEVICE)
    yv=x["label"][val].numpy().astype(int)
    conf=dict(group=group,seed=seed,mode=MODES[group],pos_weight=float(pos),
              normalization=norm,zeroed_tau=TAUS[int(group[1])-4] if group in ("M4","M5","M6","M7") else None,
              trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
              total=sum(p.numel() for p in net.parameters()),protocol=cfg)
    write_json(folder/"config.json",conf)
    best,best_ep,history=float("inf"),0,[]
    checkpoint=folder/"last.pt"
    if checkpoint.exists():
        ck=torch.load(str(checkpoint),map_location="cpu")
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["amp"])
        history,best,best_ep=ck["history"],ck["best"],ck["best_ep"]
        del ck
    STATE.update(group=group,seed=seed,history=history,best_epoch=best_ep,phase="training",eta=None)
    show()
    print(f"{group} seed={seed}, resume at {len(history)+1}, trainable={conf['trainable']}",flush=True)
    for epoch in range(len(history)+1,MAX_EPOCH+1):
        if epoch>MIN_EPOCH and epoch-1-best_ep>=PATIENCE:
            break
        st=time.monotonic()
        loss=train_epoch(net,opt,scaler,x,train,group,seed,epoch,weights,dev_pos)
        logits=predict(net,x,val,group)
        vloss=float(F.binary_cross_entropy_with_logits(logits,x["label"][val],pos_weight=pos))
        if not np.isfinite(vloss):
            raise ValueError("Validation loss not finite")
        v=metrics(yv,logits.sigmoid().numpy(),.5)
        if vloss<best-1e-6:
            best,best_ep=vloss,epoch
            save_pt(folder/"best.pt",dict(model=net.state_dict(),config=conf,epoch=epoch))
        rec=dict(epoch=epoch,train_loss=loss,val_loss=vloss,ap=v["ap"],auc=v["auc"],
                 macro_f1=v["macro_f1"],lr=opt.param_groups[-1]["lr"],seconds=time.monotonic()-st)
        history.append(rec)
        save_pt(checkpoint,dict(model=net.state_dict(),optimizer=opt.state_dict(),amp=scaler.state_dict(),
                                history=history,best=best,best_ep=best_ep))
        rec["seconds"]=time.monotonic()-st
        save_csv(folder/"history.csv",history)
        per=float(np.median([h["seconds"] for h in history[-5:]]))
        earliest=max(0,min(MAX_EPOCH,max(best_ep+PATIENCE,MIN_EPOCH))-epoch)
        pending=STATE["total"]-STATE["done"]-1
        STATE.update(best_epoch=best_ep,eta=[round(per*(earliest+pending*MIN_EPOCH)/60,1),
                          round(per*(MAX_EPOCH-epoch+pending*MAX_EPOCH)/60,1)])
        show()
        print(f"epoch {epoch}/{MAX_EPOCH} train={loss:.4f} val={vloss:.4f} AP={v['ap']:.4f} best={best_ep} ETA(min)={STATE['eta']}",flush=True)
    ck=torch.load(str(folder/"best.pt"),map_location="cpu")
    if ck["epoch"]!=best_ep:
        raise ValueError("Checkpoint / epoch mismatch")
    net.load_state_dict(ck["model"])
    del ck
    pv=predict(net,x,val,group).sigmoid().numpy()
    threshold=score_threshold(yv,pv)
    write_json(folder/"threshold.json",dict(split="val",rule="maximum validation macro F1; tie closest to 0.5",
               threshold=threshold,epoch=best_ep,validation=metrics(yv,pv,threshold),frozen_at=stamp()))
    save_csv(folder/"predictions_val.csv",rows_at(rows,val,yv,pv,threshold))
    # Only the validation-selected checkpoint and frozen threshold see the test set.
    yt=x["label"][test].numpy().astype(int)
    pt=predict(net,x,test,group).sigmoid().numpy()
    preds=rows_at(rows,test,yt,pt,threshold)
    save_csv(folder/"predictions_test.csv",preds)
    sm=metrics(yt,pt,threshold)
    seam_ids=np.array([r["seam_id"] for r in preds])
    by_seam=[]
    for s in sorted(set(seam_ids)):
        mask=seam_ids==s
        npos=int(yt[mask].sum())
        by_seam.append(dict(seam=s,n=int(mask.sum()),positives=npos,pairs=npos*(int(mask.sum())-npos),
                            **metrics(yt[mask],pt[mask],threshold)))
    sm["within_auc"]=sum(s["pairs"]*(s["auc"] or 0.) for s in by_seam)/sum(s["pairs"] for s in by_seam)
    save_csv(folder/"per_seam.csv",by_seam)
    pr,re,_=precision_recall_curve(yt,pt)
    fp,tp,_=roc_curve(yt,pt)
    result=dict(group=group,seed=seed,epochs=len(history),best_epoch=best_ep,threshold=threshold,
                val_loss=best,**sm)
    write_json(folder/"metrics.json",result)
    log=yaml.safe_load(TEMPLATE.read_text("utf8"))
    log.update(record_status="completed_exploratory",experiment_id=folder.name,experiment_date=stamp()[:10],
        hypothesis="Thermal history before the waveform adds discrimination",
        primary_comparison="M2 vs M1, frame AP and within-weld AUROC",evidence_type="real_weld_experiment")
    log["data"].update(root=str(cache_dir()),manifest_sha256=cfg["data_hash"],
        native_file_hash_manifest=str(HASHES),split_freeze_date=cfg["split_date"],
        split_policy=cfg["split_policy"],split_seed=cfg["split_seed"],
        **{s+"_seams":sorted({rows[i]["seam_id"] for i in ids.tolist()}) for s,ids in indices.items()})
    log["method"].update(code_commit_or_archive_sha256=cfg["code_digest"],original_mbgn_or_reference="reference",
        resolved_config_path="config.json",seed=seed,trainable_parameters=conf["trainable"],
        use_heat=group not in ("M0","M1"),use_alignment=False,use_aux=False,future_input_allowed_s=0.)
    log["selection"].update(checkpoint_selection_rule="minimum validation weighted BCE",threshold_policy="validation macro F1",
        threshold_selection_split="val",frozen_before_test=True,threshold_json_path="threshold.json")
    log["results"].update(run_directory=str(folder),prediction_csv="predictions_test.csv",metrics_json="metrics.json",
        evidence_limits=["offline estimated duration scaling","frame labels only","previously inspected test seams"]+
            (["shared welds and overlapping signal windows; no unseen-weld inference"] if cfg["mixed"] else []))
    log["deviations"].update(test_results_seen_before_changes=True,next_independent_validation_required=True)
    (folder/"experiment_log.yaml").write_text(yaml.safe_dump(log,allow_unicode=True,sort_keys=False),encoding="utf8")
    final=dict(result,history=history,by_seam=by_seam,pr=list(zip(re.tolist(),pr.tolist())),
               roc=list(zip(fp.tolist(),tp.tolist())))
    write_json(folder/"complete.json",final)
    if checkpoint.exists():
        checkpoint.unlink()
    return final

def execute():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument("--weld-split",action="store_true",help="Use archived V2 whole-weld split instead of the default pooled split")
    parser.add_argument("--extended",action="store_true",help="Add M3 rectangular control and M4-M7 scale ablations")
    args=parser.parse_args()
    groups=list(MODES) if args.extended else ["M2","M0","M1"]
    jobs=[(g,s) for s in SEEDS for g in groups]
    weights=pretrain()
    check_ready()
    mixed=not args.weld_split
    split_cfg=mixed_split.validate()[1] if mixed else None
    manifest=mixed_split.PAIRS if mixed else PAIRS
    print("Manifest:",manifest,flush=True)
    files=[HERE/n for n in ('runner_v2.py','engine_v2.py','plan_v2.py','crops_v2.py','stage_v2.py','mixed_split.py')]
    files += [BASE/'thermal_mbgn'/n for n in ('engine.py','model.py','inputs.py','prepare.py')]
    code={p.name:digest(p) for p in files}
    code['manifest']=digest(manifest)
    code_id=__import__("hashlib").sha256(json.dumps(code,sort_keys=True).encode()).hexdigest()
    label="imagenet" if weights else "scratch"
    OUT=(mixed_split.OUT if mixed else DATA)/("run_"+cache_dir().name[8:]+"_"+code_id[:8]+"_"+label+("_extended" if args.extended else ""))
    OUT.mkdir(exist_ok=True,parents=True)
    print("Output:",OUT,flush=True)
    print("Initialization:",label, "Device:",DEVICE,flush=True)
    cfg=dict(jobs=jobs,batch=BATCH,max_epochs=MAX_EPOCH,min_epochs=MIN_EPOCH,patience=PATIENCE,amp=AMP,
             weights=label,weights_sha256=digest(weights) if weights else None,code_digest=code_id,files=code,
             data_hash=digest(manifest),clock="frozen normalized duration",model="ThermalMBGN-rect",
             mixed=mixed,split_policy=split_cfg['method'] if mixed else "whole welds",
             split_seed=split_cfg['seed'] if mixed else None,split_date=split_cfg['split_date'] if mixed else '2026-12-05',
             split_counts=split_cfg['summary'] if mixed else None,
             crop="native +/- 50 px clipped",resize="long side 224 px, preserve ratio, no padding",
             sampling_hz=100000,window_ms=100,taus_s=TAUS,temporal_overlap=mixed,
             heat_overlaps_own_short_window=False,shared_welds_across_splits=mixed,task="Normal/Undercut",
             alignment=False,auxiliary=False,optimizer="AdamW",weight_decay=.001,lr_head=.0002,
             lr_vision=.00003 if weights else .0002,schedule="3 epoch warmup, cosine to 10%",
             loss="train class ratio weighted BCE",torch=str(torch.__version__),device=str(DEVICE))
    STATE.update(total=len(jobs),weights=label,device=str(DEVICE),folder=OUT.name,started=stamp(),mixed=mixed)
    write_json(OUT/"protocol.json",cfg)
    show()
    rows,x,norm=load_data(mixed=mixed)
    save_csv(OUT/"split.csv",[{k:r[k] for k in ("sample_id","seam_id","split","label","camera_time","a","b","added","image_path","width","height","confidence")} for r in rows])
    indices={s:torch.tensor([i for i,r in enumerate(rows) if r["split"]==s]) for s in ("train","val","test")}
    for g,seed in jobs:
        result=one(rows,x,indices,g,seed,weights,cfg,norm)
        STATE["runs"].append(result)
        STATE.update(done=len(STATE["runs"]),phase="evaluated",group=g,seed=seed,eta=None,
                     history=result["history"],best_epoch=result["best_epoch"])
        save_csv(OUT/"summary.csv",[{k:v for k,v in r.items() if k not in ("history","by_seam","pr","roc")}
                                    for r in STATE["runs"]])
        show()
    STATE.update(phase="complete",finished=stamp())
    show()
    write_json(OUT/"complete.json",dict(runs=STATE["done"],finished=stamp()))
    print("Completed",STATE["done"],"runs",flush=True)

def main():
    try:
        execute()
    except (Exception,KeyboardInterrupt) as exc:
        if OUT:
            STATE.update(phase="stopped",error=str(exc)[:350])
            show()
        raise



if __name__=="__main__":
    with exclusive(DATA/"v2.lock"):main()
