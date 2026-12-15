"""Shared training, evaluation and timing routines for Thermal-MBGN."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from prepare import (ROOT,DATA,HERE,PAIRS,HASHES,ROI,SPANS,cache_dir,valid,audit,digest,
                     pretrain,write_json)
from inputs import read_image, standardize, TAUS
from model import ThermalMBGN
import numpy as np
import torch
import torch.nn.functional as F
import math,time,random
from torchvision.models import resnet18
from sklearn.metrics import (roc_auc_score,average_precision_score,confusion_matrix,
                              f1_score,precision_recall_curve,roc_curve)
from pathlib import Path

BATCH=16
MAX_EPOCH=40
MIN_EPOCH=12
PATIENCE=8
SEEDS=(42,17,73)
MODES={"M2":"history","M0":"none","M1":"short_power","M3":"box",
       **{"M"+str(i+4):"history" for i in range(4)}}
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP=DEVICE.type=="cuda"
torch.set_num_threads(4)

def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True

def load_data(bench=False):
    rows=audit()
    if bench:
        rows=[r for r in rows if r["seam_id"]=="LC0190125011"]
    arrays={k:np.empty((len(rows),*dims),dtype=np.float32) for k,dims in
            [("signal",(2,10000)),("history",(4,)),("short_power",(4,)),("box",(4,))]}
    for seam in sorted({r["seam_id"] for r in rows}):
        idx=[i for i,r in enumerate(rows) if r["seam_id"]==seam]
        f=cache_dir()/(seam+".npz")
        if not valid(f,[rows[i] for i in idx]):
            raise RuntimeError(f"Missing verified real data: {seam}. Use Run_Thermal_MBGN.cmd")
        with np.load(f,allow_pickle=False) as d:
            for k in arrays:
                arrays[k][idx]=d[k]
    norm={}
    if not bench:
        for k in ("history","short_power","box"):
            arrays[k],norm[k]=standardize(arrays[k],rows)
    x={k:torch.from_numpy(a) for k,a in arrays.items()}
    x["image"]=torch.empty((len(rows),3,224,224))
    for i,r in enumerate(rows):
        x["image"][i]=read_image(r)
    if not bench:
        x["label"]=torch.tensor([float(r["label"]=="Undercut") for r in rows])
    return rows,x,norm

def new_model(group,seed,weights):
    seed_all(seed)
    mode=MODES[group]
    net=ThermalMBGN(mode="history" if mode=="box" else mode)
    if weights is not None:
        ref=resnet18()
        ref.load_state_dict(torch.load(str(weights),map_location="cpu"))
        net.vision.to3.load_state_dict(torch.nn.Sequential(*list(ref.children())[:7]).state_dict())
        net.vision.stage4.load_state_dict(ref.layer4.state_dict())
        del ref
        for layer in list(net.vision.to3.children())[:6]:
            layer.requires_grad_(False)
    net.to(DEVICE)
    groups=[dict(params=[p for name,p in net.named_parameters() if name.startswith("vision.")==isvision and p.requires_grad],
                 lr=lr,peak=lr) for isvision,lr in [(True,3e-5 if weights else 2e-4),(False,2e-4)]]
    opt=torch.optim.AdamW(groups,weight_decay=1e-3)
    scaler=torch.cuda.amp.GradScaler(enabled=AMP,init_scale=1024)
    return net,opt,scaler

def forward(net,x,idx,group):
    image=x["image"][idx].to(DEVICE)
    signal=x["signal"][idx].to(DEVICE)
    c=MODES[group]
    ctx=None if c=="none" else x[c][idx].to(DEVICE)
    if group in ("M4","M5","M6","M7"):
        ctx=ctx.clone()
        ctx[:,int(group[1])-4]=0
    with torch.cuda.amp.autocast(enabled=AMP):
        return net(image,signal,ctx).float()

def train_epoch(net,opt,scaler,x,ids,group,seed,epoch,weights,pos,bench=False):
    factor=min(1.,epoch/3)*(.1+.9*(1+math.cos(math.pi*max(0,epoch-3)/(MAX_EPOCH-3)))/2)
    for pars in opt.param_groups:
        pars["lr"]=pars["peak"]*factor
    net.train()
    if weights:
        for layer in list(net.vision.to3.children())[:6]:
            layer.eval()
    seed_all(seed*100+epoch)
    order=ids[torch.randperm(len(ids))]
    loss_sum=0.
    for idx in order.split(BATCH):
        opt.zero_grad(set_to_none=True)
        logits=forward(net,x,idx,group)
        if bench:
            # No validation labels, no weight transfer to the experiment.
            loss=F.softplus(logits).mean()
        else:
            loss=F.binary_cross_entropy_with_logits(logits,x["label"][idx].to(DEVICE),pos_weight=pos)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
        scaler.step(opt)
        scaler.update()
        loss_sum+=loss.detach()*len(idx)
    return float(loss_sum)/len(order)

@torch.no_grad()
def predict(net,x,ids,group):
    net.eval()
    return torch.cat([forward(net,x,b,group) for b in ids.split(BATCH)]).cpu()

def score_threshold(y,p):
    # All distinct validation cuts (ties kept together), plus 0.5.
    v=np.unique(p.astype(float))
    cuts=np.unique(np.r_[0.,(v[1:]+v[:-1])*.5,0.5,1.])
    z=p[None,:]>=cuts[:,None]
    tp=z[:,y==1].sum(1)
    tn=(~z[:,y==0]).sum(1)
    err=len(y)-tp-tn
    f=tp/np.maximum(1,2*tp+err)+tn/np.maximum(1,2*tn+err)
    return float(cuts[np.lexsort((abs(cuts-.5),-f))[0]])

def metrics(y,p,t):
    z=p>=t
    tn,fp,fn,tp=confusion_matrix(y,z,labels=[0,1]).ravel()
    return dict(macro_f1=float(f1_score(y,z,average="macro",labels=[0,1],zero_division=0)),
          ap=float(average_precision_score(y,p)) if y.sum()>0 else None,
          auc=float(roc_auc_score(y,p)) if len(np.unique(y))>1 else None,
          accuracy=float((y==z).mean()),precision=float(tp/max(1,tp+fp)),recall=float(tp/max(1,tp+fn)),
          cm=[int(k) for k in (tn,fp,fn,tp)])

def benchmark():
    if not AMP:
        raise RuntimeError("CUDA unavailable")
    rows,x,_=load_data(bench=True)
    results=[]
    for frozen in (False,True):
        net,opt,scaler=new_model("M2",42,None)
        if frozen:
            for layer in list(net.vision.to3.children())[:6]:
                layer.requires_grad_(False)
        ids=torch.arange(len(rows))
        torch.cuda.reset_peak_memory_stats()
        for i in range(3):
            start=time.monotonic()
            train_epoch(net,opt,scaler,x,ids,"M2",42,i+1,frozen,None,bench=True)
            train_s=time.monotonic()-start
            st=time.monotonic()
            predict(net,x,ids,"M2")
            eval_s=time.monotonic()-st
            if i:
                results.append(dict(frozen=frozen,n=len(rows),train_s=train_s,eval_s=eval_s,
                    equivalent_epoch_s=(59*train_s+21*eval_s)/11,
                    peak_mib=torch.cuda.max_memory_allocated()//1048576))
                print(results[-1],flush=True)
        del net,opt,scaler
    write_json(DATA/"benchmark.json",dict(gpu=torch.cuda.get_device_name(),batch=BATCH,results=results,
            label_free=True,persisted_weights=False))

if __name__=="__main__":
    benchmark()

