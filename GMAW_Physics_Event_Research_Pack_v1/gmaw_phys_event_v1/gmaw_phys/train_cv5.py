"""Paired frame-level CV for B2/B3. No geometry, test split or threshold search."""
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, confusion_matrix
from torch.nn import functional as F

from .cv5 import GrayAttention, VARIANTS, TAUS, GROUPS, check, digest

LR = 3e-4
DECAY = 1e-4
PATIENCE = 15
CLIP = 5.0


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf8")


def write_table(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def setup(kind, seed, device):
    torch.manual_seed(seed)
    model = GrayAttention(kind).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
    return model, optimizer


def weight(data, ids):
    zeros, ones = np.bincount(data.labels[ids],minlength=2)
    check(ones>0 and zeros==1.5*ones, "unexpected training class distribution")
    return torch.tensor(float(zeros/ones), device=data.device,dtype=torch.float32)


def batches(ids, size, shuffle_seed=None):
    order = ids if shuffle_seed is None else np.random.default_rng(shuffle_seed).permutation(ids)
    for start in range(0,len(order),size):
        yield order[start:start+size]


def classification(logits, labels, pos_weight):
    return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)


@torch.no_grad()
def evaluate(data, model, ids, batch_size, pos_weight):
    model.eval()
    values = []
    for indices in batches(ids,batch_size):
        features, _ = data.batch(indices,model.variant)
        logits, _ = model(**features)
        values.append(logits)
    raw = torch.cat(values)
    target = data.target[torch.as_tensor(ids,device=data.device,dtype=torch.long)]
    loss = classification(raw,target,pos_weight)
    check(raw.shape==(len(ids),) and torch.isfinite(loss).item(),"nonfinite or malformed evaluation")
    return float(loss), raw.sigmoid().cpu().numpy()


def metrics(labels, scores):
    labels = np.asarray(labels)
    pred = np.asarray(scores)>=.5
    tn,fp,fn,tp = confusion_matrix(labels,pred,labels=[0,1]).ravel()
    return dict(ap=float(average_precision_score(labels,scores)),
                auroc=float(roc_auc_score(labels,scores)),
                macro_f1=float(f1_score(labels,pred,average="macro",zero_division=0)),
                f1=float(f1_score(labels,pred,zero_division=0)),
                precision=float(tp/max(tp+fp,1)), recall=float(tp/max(tp+fn,1)),
                accuracy=float(np.mean(labels==pred)),tp=int(tp),fp=int(fp),tn=int(tn),fn=int(fn))


def train_epoch(data, model, opt, ids, size, w, seed):
    model.train()
    total = 0.
    for indices in batches(ids,size,seed):
        features, labels = data.batch(indices,model.variant)
        opt.zero_grad(set_to_none=True)
        logits, _ = model(**features)
        loss = classification(logits,labels,w)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP,error_if_nonfinite=True)
        opt.step()
        total += float(loss.detach())*len(indices)
    return total/len(ids)


def heat_weights(model):
    if model.variant=="B2":
        return {}
    return {f"weight_{tau}s":x for tau,x in zip(TAUS,model.thermal_logits.detach().softmax(0).tolist())}


def select_epoch(losses, epoch, val):
    """Return the first minimum (within the V1 tolerance) and early-stop flag."""
    best, best_epoch = losses
    if not np.isfinite(val):
        raise FloatingPointError("Nonfinite inner validation loss")
    if val < best-1e-7:
        best, best_epoch = val, epoch
    return best, best_epoch, epoch-best_epoch >= PATIENCE


def fit(data, kind, fold, args, folder):
    """Choose duration without outer labels, then start fresh on all four groups."""
    splits = data.folds[fold]
    folder.mkdir(parents=True,exist_ok=False)
    seed = args.seed+fold-1
    best, best_epoch = float("inf"), 0
    history = []
    for phase, role in [("inner","fit"),("refit","train")]:
        model, opt = setup(kind,seed,data.device)
        ids = splits[role]
        w = weight(data,ids)
        length = args.epochs if phase=="inner" else best_epoch
        for epoch in range(1,length+1):
            loss = train_epoch(data,model,opt,ids,args.batch_size,w,seed+epoch)
            row = dict(phase=phase,epoch=epoch,train_bce=loss,inner_bce="",**heat_weights(model))
            if phase=="inner":
                val, _ = evaluate(data,model,splits["select"],args.batch_size,w)
                row["inner_bce"] = val
                best, best_epoch, stop = select_epoch((best,best_epoch), epoch, val)
            history.append(row)
            write_table(folder/"history.csv",history)
            print(f"{kind} fold={fold} {phase} {epoch}/{length} loss={loss:.5f} "
                  f"inner={row['inner_bce']} chosen={best_epoch}",flush=True)
            if phase=="inner" and stop:
                break
    # Only this model, trained for the previously chosen number of epochs, sees outer validation.
    torch.save(dict(state_dict=model.state_dict(),variant=kind,fold=fold,seed=seed,epochs=best_epoch,
                    fingerprint=data.fingerprint),folder/"model.pt")
    ids = splits["val"]
    loss, prob = evaluate(data,model,ids,args.batch_size,w)
    rows = [dict(data.rows[i],fold=fold,p_undercut=float(p)) for i,p in zip(ids,prob)]
    result = dict(model=kind,fold=fold,seed=seed,epochs=best_epoch,inner_best=best,
                  val_bce=loss,**metrics(data.labels[ids],prob))
    write_json(folder/"metrics.json",dict(result,**heat_weights(model)))
    write_table(folder/"predictions_val.csv",rows)
    return result, rows


def summarize(data, results, predictions):
    summary = {}
    for kind, rows in predictions.items():
        rows.sort(key=lambda r:int(r["row_id"]))
        check([r["sample_id"] for r in rows]==[r["sample_id"] for r in data.rows], "incomplete OOF")
        y = [int(r["label"]) for r in rows]
        scores = [r["p_undercut"] for r in rows]
        summary[kind] = {"oof":metrics(y,scores),"folds":{}}
        for key in ("ap","auroc","macro_f1","f1","precision","recall","accuracy"):
            vals = [r[key] for r in results if r["model"]==kind]
            check(len(vals)==5,"five folds required")
            summary[kind]["folds"][key] = {"mean":float(np.mean(vals)),"sd":float(np.std(vals,ddof=1))}
    return summary


def run(data,args):
    if not args.execute_train:
        raise RuntimeError("Training requires --execute-train")
    base = args.out / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    base.mkdir(parents=True,exist_ok=False)
    print("Output:",base,flush=True)
    files = [Path(__file__), Path(__file__).with_name("cv5.py"), Path(__file__).with_name("models.py"),
             Path(__file__).parents[1]/"scripts/train_cv5.py"]
    write_json(base/"config.json",dict(seed=args.seed,max_inner_epochs=args.epochs,batch_size=args.batch_size,
               group_order=GROUPS,inner_selection="next group, minimum weighted BCE; reset and refit on 4 groups",
               variants=VARIANTS,thermal_taus_s=TAUS,threshold=.5,pos_weight=1.5,optimizer="AdamW",
               lr=LR,weight_decay=DECAY,patience=PATIENCE,clip=CLIP,hidden=64,embedding=32,dropout=.1,
               dtype="float32",image_channels=1,inputs="current gray + electrical + power; B3 adds heat",
               device=str(data.device),gpu=torch.cuda.get_device_name(data.device),
               torch=str(torch.__version__),dataset=str(args.data.resolve()),fingerprint=data.fingerprint,
               sources={p.name:digest(p) for p in files}))
    results = []
    predictions = {key:[] for key in VARIANTS}
    for fold, splits in data.folds.items():
        dest = base/f"fold_{fold}"
        dest.mkdir()
        write_json(dest/"membership.json",{k:[data.rows[i]["sample_id"] for i in v]
                                             for k,v in splits.items()})
        for kind in VARIANTS:
            result, rows = fit(data,kind,fold,args,dest/kind)
            predictions[kind].extend(rows)
            results.append(result)
            write_table(base/"fold_metrics.csv",results)
    summary = summarize(data,results,predictions)
    for kind,rows in predictions.items():
        write_table(base/f"oof_{kind}.csv",rows)
    delta = []
    for fold in data.folds:
        pair = {r["model"]:r for r in results if r["fold"]==fold}
        delta.append(dict(fold=fold,**{k:pair["B3"][k]-pair["B2"][k]
                                      for k in ("ap","auroc","macro_f1","f1","recall","precision")}))
    write_table(base/"B3_minus_B2.csv",delta)
    write_json(base/"summary.json",summary)
    print("Completed:",base,flush=True)
