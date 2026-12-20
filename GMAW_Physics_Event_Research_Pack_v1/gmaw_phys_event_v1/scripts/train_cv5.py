"""V1 B2/B3 GPU command. Default action is a read-only model and input check."""
import argparse
import io
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
PACK = Path(__file__).resolve().parents[1]
ROOT = PACK.parents[1]
sys.path.insert(0,str(PACK))

import numpy as np
import torch
from gmaw_phys.cv5 import Cohort, VARIANTS, check
from gmaw_phys.train_cv5 import (batches, classification, evaluate, run, setup,
                                  weight, metrics, summarize, select_epoch, PATIENCE)


@torch.no_grad()
def preflight(data, args):
    best, chosen = float("inf"), 0
    for epoch, val in enumerate([.7, .5] + [.5]*PATIENCE, 1):
        best, chosen, stop = select_epoch((best, chosen), epoch, val)
        check(stop==(epoch==PATIENCE+2), "early stopping patience")
    check(chosen==2 and best==.5, "epoch selection or tie handling")
    predictions = {key:[] for key in VARIANTS}
    results = []
    for fold, parts in data.folds.items():
        seed = args.seed + fold - 1
        models = {}
        fitting, selecting = parts["fit"],parts["select"]
        check(np.array_equal(np.union1d(fitting,selecting),parts["train"]), "inner scope")
        check(not ({data.rows[i]["seam_id"] for i in fitting} &
                   {data.rows[i]["seam_id"] for i in selecting}), "inner seam overlap")
        for name,ids in parts.items():
            order = np.concatenate(list(batches(ids,args.batch_size,seed+1)))
            check(np.array_equal(np.sort(order),ids),name+" dropped or duplicated rows")
        # Exercise both labels and all input branches on inner-training samples.
        ids = np.concatenate([parts["fit"][data.labels[parts["fit"]]==y][:4] for y in (0,1)])
        for kind in VARIANTS:
            model,opt = setup(kind,seed,data.device)
            models[kind] = model.eval()
            check(not opt.state and {id(p) for g in opt.param_groups for p in g["params"]}
                  == {id(p) for p in model.parameters() if p.requires_grad}, "optimizer wiring")
            features,labels = data.batch(ids,kind)
            logits,att = model(**features)
            check(set(features)==({"signal","image","power","thermal"} if kind=="B3" else
                                 {"signal","image","power"}), "unexpected model inputs")
            check(att.shape==(len(ids),16) and torch.allclose(att.sum(1),torch.ones_like(logits)),
                  "attention normalization")
            check(torch.isfinite(classification(logits,labels,weight(data,parts["fit"]))).item(),
                  "loss wiring")
            check(model.image_encoder.net[0].in_channels==1,"image channels")
            check(sum(p.numel() for p in model.parameters() if p.requires_grad) ==
                  {"B2":37277, "B3":37345}[kind], "unexpected parameter count")
            if kind=="B3":
                check(torch.all(model.thermal_logits.softmax(0)==.25).item(),"heat initialization")
            if fold==1:
                print(kind,"parameters",sum(p.numel() for p in model.parameters()),
                      {k:list(v.shape) for k,v in features.items()},flush=True)
                for key in features:
                    changed = {**features,key:torch.zeros_like(features[key])}
                    check(not torch.equal(model(**changed)[0],logits),key+" disconnected")
                stream = io.BytesIO()
                torch.save(model.state_dict(),stream)
                stream.seek(0)
                clone,_ = setup(kind,seed+1,data.device)
                clone.load_state_dict(torch.load(stream,map_location=data.device),strict=True)
                check(torch.equal(clone.eval()(**features)[0],logits),"weight round trip")
            # Only the check action reads real held-out inputs here. No check scores
            # are persisted or used by training or by any early stopping decision.
            for split in ("select","val"):
                eval_ids = parts[split]
                _,prob = evaluate(data,model,eval_ids,args.batch_size,weight(data,parts["train"]))
                if split=="val":
                    predictions[kind].extend(dict(data.rows[i],p_undercut=float(p)) for i,p in zip(eval_ids,prob))
                    results.append(dict(model=kind,fold=fold,**metrics(data.labels[eval_ids],prob)))
            check(not opt.state and all(p.grad is None for p in model.parameters()), "unexpected update")
        common = dict(models["B2"].named_parameters())
        extended = dict(models["B3"].named_parameters())
        check(extended.keys()-common.keys()=={"thermal_logits","heat_column.weight"} and
              all(torch.equal(v,extended[k]) for k,v in common.items()),"unpaired initialization")
        zero_heat = dict(features,thermal=torch.zeros_like(features["thermal"]))
        without_heat = {k:v for k,v in features.items() if k!="thermal"}
        check(torch.equal(models["B2"](**without_heat)[0],models["B3"](**zero_heat)[0]),"ablation mismatch")
        print(f"Fold {fold}: 825/275 inner, 1100/275 outer, B2+B3 OK",flush=True)
    summarize(data,results,predictions)
    print("PASS: no gradients, no steps, no output files. CUDA peak MiB:",
          round(torch.cuda.max_memory_allocated()/2**20,1))


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--data",type=Path,default=ROOT/"data/v1_cv5")
    parser.add_argument("--out",type=Path,default=ROOT/"data/v1_b2_b3_cv5")
    parser.add_argument("--device",choices=["cuda"],default="cuda")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--epochs",type=int,default=100,help="Maximum inner selection epochs")
    parser.add_argument("--batch-size",type=int,default=8)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--execute-train",action="store_true")
    action.add_argument("--check-only",action="store_true")
    args = parser.parse_args()
    if min(args.epochs,args.batch_size)<1 or not 0<=args.seed<2**32-5:
        parser.error("invalid epochs, batch size or seed")
    if not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use the PyTorch GPU environment.")
    if args.data.resolve() in (args.out.resolve(),*args.out.resolve().parents):
        parser.error("Keep outputs outside the frozen dataset.")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    device = torch.device(args.device)
    print("GPU:",torch.cuda.get_device_name(device),"PyTorch:",torch.__version__,flush=True)
    data = Cohort(args.data,device)
    if args.execute_train:
        run(data,args)
    else:
        preflight(data,args)


if __name__=="__main__":
    main()
