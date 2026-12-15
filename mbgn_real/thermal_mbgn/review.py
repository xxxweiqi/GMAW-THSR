"""Read-only replay of frozen Thermal-MBGN outputs. Run: python review.py <run-dir>"""
from pathlib import Path
import json, hashlib, sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, confusion_matrix

HERE = Path(__file__).absolute().parent
ROOT = HERE.parents[1]
INDEX = ROOT/"data/mbgn_runs/archived_20261214_160632_585684/matched_images.csv"
MANIFEST = ROOT/"data/roi_v1/run_20261214_pool/training_manifest.csv"
METRICS = ["ap","within_auc","auc","macro_f1","accuracy","precision","recall","fp","fn"]
def read(p):
    return json.loads(p.read_text(encoding="utf8"))
def csv(p):
    return pd.read_csv(p,float_precision="round_trip",encoding="utf-8-sig")
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def output(df,path):
    df.to_csv(path,index=False,encoding="utf-8-sig",float_format="%.10g")
def check_index(run):
    cfg=read(run/"protocol.json")
    for k,h in cfg["files"].items():
        assert sha(HERE/k)==h, k
    assert cfg["data_hash"]==sha(INDEX)
    assert not cfg["alignment"] and not cfg["auxiliary"] and not cfg["temporal_overlap"]
    split=csv(run/"split.csv")
    frames=csv(INDEX)
    meta=csv(MANIFEST)
    assert len(split)==len(frames)==len(meta)==1515 and split.sample_id.nunique()==1515
    assert len(set(meta.sha256))==1515
    assert (split.sample_id==frames.sample_id).all()
    assert (split.a==frames.first_row_1based-1).all() and (split.b==frames.last_row_1based).all()
    assert ((split.b-split.a)==10000).all()
    assert (split.groupby("seam_id").split.nunique()==1).all()
    cols=["seam_id","label","split"]
    pd.testing.assert_frame_equal(split.set_index("sample_id")[cols].sort_index(),
                                  meta.set_index("sample_id")[cols].sort_index())
    assert split.split.value_counts().to_dict()==dict(train=929,val=331,test=255)
    return cfg,split

def verify_predictions(run,split,group,seed):
    base=run/f"{group}_{seed}"
    saved=read(base/"metrics.json")
    config=read(base/"config.json")
    history=csv(base/"history.csv")
    freeze=read(base/"threshold.json")
    assert freeze["split"]=="val" and freeze["epoch"]==saved["best_epoch"]
    assert (base/"best.pt").stat().st_size>0
    best=history[history.epoch==freeze["epoch"]].iloc[0]
    assert best.val_loss<=history.val_loss.min()+1.01e-6
    assert len(history)==saved["epochs"]
    threshold=freeze["threshold"]
    assert threshold==saved["threshold"]
    for s in ("val","test"):
        ref=split[split.split==s].reset_index(drop=True)
        x=csv(base/f"predictions_{s}.csv")
        assert x.sample_id.tolist()==ref.sample_id.tolist() and x.seam_id.tolist()==ref.seam_id.tolist()
        assert (x.y.to_numpy()==(ref.label=="Undercut").astype(int).to_numpy()).all()
        y,p=x.y.to_numpy(),x.p_undercut.to_numpy()
        assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
        z=(p>=threshold).astype(int)
        assert (z==x.predicted).all()
        if s=="val":
            # Independent threshold sweep in descending probability order.
            v=np.unique(p)
            cuts=np.unique(np.r_[0.,(v[1:]+v[:-1])/2.,.5,1.])
            target=f1_score(y,z,average="macro")
            assert abs(target-freeze["validation"]["macro_f1"])<1e-8
            order=np.argsort(p)
            cum=np.r_[0,y[order].cumsum()]
            k=np.searchsorted(p[order],cuts,side="left")
            tn=k-cum[k]
            tp=y.sum()-cum[k]
            scores=tp/(len(y)+tp-tn)+tn/(len(y)+tn-tp)
            assert np.isclose(target,scores.max(),atol=1e-8)
    cm=confusion_matrix(y,z,labels=[0,1]).ravel()
    assert cm.tolist()==saved["cm"]
    seams=[]
    for seam,g in x.groupby("seam_id"):
        npos=int(g.y.sum())
        pairs=npos*(len(g)-npos)
        ii=confusion_matrix(g.y,g.predicted,labels=[0,1]).ravel()
        seams.append(dict(group=group,seed=seed,seam=seam,n=len(g),positives=npos,pairs=pairs,
                          auc=roc_auc_score(g.y,g.p_undercut) if pairs else None,
                          ap=average_precision_score(g.y,g.p_undercut) if npos else None,
                          tp=ii[3],fp=ii[1],fn=ii[2],tn=ii[0],mean_score=g.p_undercut.mean()))
    same=sum(r["pairs"]*(r["auc"] or 0) for r in seams)/sum(r["pairs"] for r in seams)
    values=dict(ap=average_precision_score(y,p),within_auc=same,auc=roc_auc_score(y,p),
        macro_f1=f1_score(y,z,average="macro"),accuracy=(y==z).mean(),
        precision=cm[3]/max(1,cm[3]+cm[1]),recall=cm[3]/max(1,cm[3]+cm[2]))
    for key,vv in values.items():
        assert abs(saved[key]-vv)<1e-7,(key,saved[key],vv)
    row=dict(group=group,seed=seed,**values,tn=cm[0],fp=cm[1],fn=cm[2],tp=cm[3],
             best_epoch=freeze["epoch"],epochs=len(history),threshold=threshold,trainable=config["trainable"],
             val_best=best.val_loss,train_at_best=best.train_loss,val_end=history.val_loss.iloc[-1],
             train_end=history.train_loss.iloc[-1],seconds=history.seconds.sum(),score_std=p.std())
    return row,seams

def review(run,partial=False):
    cfg,split=check_index(run)
    rows,ss=[],[]
    for group,seed in cfg["jobs"]:
        if partial and not (run/f"{group}_{seed}/complete.json").exists():
            continue
        row,seams=verify_predictions(run,split,group,seed)
        rows.append(row)
        ss.extend(seams)
    if not rows:
        print("No finished runs")
        return
    a=pd.DataFrame(rows)
    s=pd.DataFrame(ss)
    print(a[["group","seed","epochs","best_epoch","ap","within_auc","auc","macro_f1","fp","fn"]].round(4).to_string(index=False))
    if partial:
        return
    assert len(a)==read(run/"complete.json")["runs"]==len(cfg["jobs"])
    out=run/"review"
    out.mkdir(exist_ok=True)
    output(a,out/"by_seed.csv")
    output(s,out/"by_seam.csv")
    stats=a.groupby("group")[METRICS].agg(["mean","std"])
    stats.columns=[k+"_"+v for k,v in stats.columns]
    output(stats.reset_index(),out/"models.csv")
    differences=[]
    for name in sorted(set(a.group)-{"M2"}):
        for seed,g in a.groupby("seed"):
            x=g.set_index("group")[METRICS]
            d=x.loc["M2"]-x.loc[name]
            differences.append(dict(contrast="M2 - "+name,seed=seed,**d.to_dict()))
    delta=pd.DataFrame(differences)
    output(delta,out/"paired.csv")
    print(stats.filter(regex="_mean$").round(4).to_string())
    print(delta.groupby("contrast")[METRICS].mean().round(4).to_string())
    print(s.groupby(["group","seam"])[["auc","ap","fp","fn","tp","tn"]].mean().round(4).to_string())
    print("Epochs",a.epochs.sum(),"Training + validation seconds",round(a.seconds.sum()))
    return a,s,delta

if __name__=="__main__":
    review(Path(sys.argv[1]).absolute(),"--partial" in sys.argv)

