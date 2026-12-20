"""Opt-in B2/B3 trial. One epoch each on Fold 1 only. No fold suite or epoch selection."""
import argparse
import ctypes as C
import gc
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from threading import Event, Thread

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
PACK = Path(__file__).resolve().parents[1]
ROOT = PACK.parents[1]
sys.path.insert(0,str(PACK))

import numpy as np
import torch
from gmaw_phys.cv5 import Cohort, TAUS, check, digest
from gmaw_phys.train_cv5 import (setup, train_epoch, evaluate, weight, metrics, batches,
                                  write_json, write_table, CLIP, LR, DECAY)

MIB = 1024**2
clock = time.perf_counter
SEED, BS = 42, 8


class Board(Thread):
    """Sample device-wide usage, including the desktop and any suspended programs."""
    def __init__(self):
        super().__init__(daemon=True)
        self.lib = C.CDLL("nvml.dll")
        self.gpu = C.c_void_p()
        check(self.lib.nvmlInit_v2()==0 and
              self.lib.nvmlDeviceGetHandleByIndex_v2(0,C.byref(self.gpu))==0,"NVML init")
        self.samples, self.phase, self.done = [],"startup",Event()
        self.origin = clock()
        self.sample()

    def sample(self):
        mem = (C.c_ulonglong*3)()
        util = (C.c_uint*2)()
        if self.lib.nvmlDeviceGetMemoryInfo(self.gpu,C.byref(mem))==0:
            ok = self.lib.nvmlDeviceGetUtilizationRates(self.gpu,C.byref(util))==0
            self.samples.append(dict(t=clock()-self.origin,phase=self.phase,total_MiB=mem[0]/MIB,
                                     used_MiB=mem[2]/MIB,gpu_percent=util[0] if ok else ""))

    def run(self):
        while not self.done.wait(.05):
            self.sample()

    def close(self, out):
        self.done.set()
        self.join()
        self.lib.nvmlShutdown()
        write_table(out/"board.csv",self.samples)


def cpu_state(model):
    return {k:t.detach().cpu().clone() for k,t in model.state_dict().items()}


class StepAudit:
    """Observe the stock optimizer and clipping path without changing gradients."""
    def __init__(self,model,opt):
        self.opt = opt
        self.named = dict(model.named_parameters())
        check({id(p) for p in self.named.values()}==
              {id(p) for g in opt.param_groups for p in g["params"]},"optimizer parameters")
        self.raw, self.trace = {}, []
        self.handles = [p.register_hook(self.capture(name)) for name,p in self.named.items()]

    def capture(self,name):
        def observe(g):
            self.raw[name] = g.detach().clone()
        return observe

    def zero_grad(self,**kw):
        self.raw.clear()
        self.opt.zero_grad(**kw)

    @torch.no_grad()
    def step(self):
        check(self.raw.keys()==self.named.keys(),"missing gradient")
        def flatten(ts):
            return torch.cat([p.flatten() for p in ts])
        raw = flatten(self.raw[k] for k in self.named)
        clipped = flatten(p.grad for p in self.named.values())
        before = flatten(self.named.values())
        self.opt.step()
        after = flatten(self.named.values())
        self.trace.append((raw,clipped,after-before))
        if "thermal_logits" in self.named:
            self.trace[-1] += (self.named["thermal_logits"].clone(),)

    def export(self,folder,initial,final):
        for handle in self.handles:
            handle.remove()
        n = len(self.trace)
        check(n==138,"expected 138 steps")
        raw,post,delta = [torch.stack([t[j] for t in self.trace]).cpu().numpy() for j in range(3)]
        check(all(np.isfinite(v).all() for v in (raw,post,delta)), "nonfinite step")
        norm = lambda v: np.linalg.norm(v.astype(np.float64),axis=1)
        rn, pn, dn = map(norm,(raw,post,delta))
        rows = [dict(step=k+1,pre_norm=rn[k],post_norm=pn[k],update_norm=dn[k],
                     batch_size=8 if k<n-1 else 4) for k in range(n)]
        offset = 0
        log, heat = [], []
        for key,p in self.named.items():
            sl = slice(offset,offset+p.numel())
            offset += p.numel()
            g,d = norm(raw[:,sl]),norm(delta[:,sl])
            st = self.opt.state[p]
            diff = (final[key]-initial[key]).numpy()
            log.append(dict(parameter=key,scalars=p.numel(),adam_steps=int(st["step"]),
                            nonzero_grad_steps=int((g>0).sum()),nonzero_update_steps=int((d>0).sum()),
                            grad_mean=g.mean(),grad_max=g.max(),delta_l2=float(np.linalg.norm(diff)),
                            changed_scalars=int(np.count_nonzero(diff))))
            if key=="thermal_logits":
                logits = torch.stack([initial[key]]+[t[3].cpu() for t in self.trace])
                weights = logits.softmax(1).numpy()
                check(np.allclose(weights.sum(1),1.),"mixture normalization")
                for j,tau in enumerate(TAUS):
                    grad = raw[:,sl][:,j]
                    heat.append(dict(tau_s=tau,initial_logit=float(initial[key][j]),
                                     final_logit=float(final[key][j]),initial_weight=float(weights[0,j]),
                                     final_weight=float(weights[-1,j]),delta=float(weights[-1,j]-weights[0,j]),
                                     nonzero_grad_steps=int(np.count_nonzero(grad)),
                                     mean_abs_grad=float(np.abs(grad).mean()),max_abs_grad=float(np.abs(grad).max()),
                                     changed_logit_steps=int(np.count_nonzero(delta[:,sl][:,j])),
                                     changed_weight_steps=int(np.count_nonzero(np.diff(weights[:,j])))))
                    for k,row in enumerate(rows):
                        row.update({f"{tau}_grad":grad[k],f"{tau}_post_grad":post[k,sl][j],
                                    f"{tau}_logit":float(logits[k+1,j]),f"{tau}_weight":weights[k+1,j]})
        write_table(folder/"steps.csv",rows)
        write_table(folder/"parameters.csv",log)
        if heat:
            write_table(folder/"heat.csv",heat)
        check(all(d["adam_steps"]==138 for d in log),"Adam step count")
        check(pn.max()<=CLIP+1e-4,"clipping")
        return dict(steps=n,tensors=len(log),nonzero_grad_tensors=sum(d["nonzero_grad_steps"]>0 for d in log),
                    changed_tensors=sum(d["changed_scalars"]>0 for d in log),
                    changed_scalars=sum(d["changed_scalars"] for d in log),
                    grad_max=float(rn.max()),grad_mean=float(rn.mean()),clipped=int((rn>CLIP).sum()),
                    nonzero_update_steps=int((dn>0).sum()),heat=heat)


def timed(board,phase,fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    board.phase=phase
    board.sample()
    start=clock()
    value=fn()
    torch.cuda.synchronize()
    sec=clock()-start
    board.sample()
    board.phase="checks"
    reads=[r["used_MiB"] for r in board.samples if r["phase"]==phase]
    return value,dict(seconds=sec,peak_alloc_MiB=torch.cuda.max_memory_allocated()/MIB,
                      peak_reserved_MiB=torch.cuda.max_memory_reserved()/MIB,
                      board_peak_MiB=max(reads),board_reads=len(reads))


def one(kind,out,data,board,reference):
    folder=out/kind
    folder.mkdir()
    gc.collect()
    torch.cuda.empty_cache()
    ids,valid=data.folds[1]["train"],data.folds[1]["val"]
    w=weight(data,ids)
    model,opt=setup(kind,SEED,data.device)
    initial=cpu_state(model)
    if reference is not None:
        check(all(torch.equal(initial[k],v) for k,v in reference.items()),"paired initialization")
    # Warm up the CUDA inference path without gradients or parameter changes.
    with torch.no_grad():
        model.eval()(**data.batch(ids[:BS],kind)[0])
    audit=StepAudit(model,opt)
    train_loss,train_stats=timed(board,kind+"_train",
        lambda:train_epoch(data,model,audit,ids,BS,w,SEED+1))
    final=cpu_state(model)
    (val_loss,probs),val_stats=timed(board,kind+"_val",
        lambda:evaluate(data,model,valid,BS,w))
    stats=audit.export(folder,initial,final)
    check(all(torch.equal(v,model.state_dict()[k].cpu()) for k,v in final.items()),"validation mutated model")
    write_table(folder/"predictions_val.csv",[dict(data.rows[i],p_undercut=float(p)) for i,p in zip(valid,probs)])
    path=folder/"trial.pt"
    torch.save(dict(model=final,initial=initial,optimizer=opt.state_dict(),kind=kind,epoch=1,
                    seed=SEED,fold=1,dataset=data.fingerprint),path)
    saved=torch.load(path,map_location="cpu")
    restored,adam=setup(kind,SEED,data.device)
    restored.load_state_dict(saved["model"],strict=True)
    adam.load_state_dict(saved["optimizer"])
    check(all(int(adam.state[p]["step"])==138 for p in restored.parameters()),"optimizer reload")
    _,again=evaluate(data,restored,valid,BS,w)
    check(np.array_equal(again,probs),"checkpoint replay")
    stats.update(kind=kind,parameters=sum(p.numel() for p in model.parameters()),train=train_stats,val=val_stats,
                 train_bce=train_loss,val_bce=val_loss,metrics=metrics(data.labels[valid],probs),
                 probability_min=float(probs.min()),probability_max=float(probs.max()),
                 positive_rate=float((probs>=.5).mean()),reloaded=True)
    write_json(folder/"summary.json",stats)
    print(stats,flush=True)
    return initial,stats


def main():
    ap=argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--execute-trial",action="store_true",required=True)
    ap.parse_args()
    check(torch.cuda.is_available(),"GPU required")
    out=ROOT/"data/v1_cv5_trials"/datetime.now().strftime("fold1_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    print(out,flush=True)
    board=Board()
    board.start()
    try:
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        data,load=timed(board,"load",lambda:Cohort(ROOT/"data/v1_cv5",torch.device("cuda")))
        ids=data.folds[1]["train"]
        order=np.concatenate(list(batches(ids,BS,SEED+1)))
        check(np.array_equal(np.sort(order),ids),"sample order")
        write_table(out/"order.csv",[dict(step=k//BS+1,sample_id=data.rows[i]["sample_id"]) for k,i in enumerate(order)])
        files=[Path(__file__).resolve(),PACK/"gmaw_phys/cv5.py",PACK/"gmaw_phys/train_cv5.py",PACK/"gmaw_phys/models.py"]
        write_json(out/"config.json",dict(fold=1,epochs=1,train=len(ids),val=len(data.folds[1]["val"]),
                   seed=SEED,shuffle_seed=SEED+1,dataset=data.fingerprint,source={str(p.relative_to(PACK)):digest(p) for p in files},
                   torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),batch=BS,lr=LR,decay=DECAY,
                   clip=CLIP,load=load,board_initial_MiB=board.samples[0]["used_MiB"]))
        print("Data verified",load,flush=True)
        first,a=one("B2",out,data,board,None)
        _,b=one("B3",out,data,board,first)
        write_json(out/"summary.json",dict(B2=a,B3=b))
    finally:
        board.close(out)


if __name__=="__main__":
    main()
