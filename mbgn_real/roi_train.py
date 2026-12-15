"""Offline single-region YOLOv8n training on the independent manual seam."""
from pathlib import Path
import json, time, random, os
from copy import deepcopy
import numpy as np
import torch
import torch.nn.functional as F
from source import read_csv,save_csv,digest
from stage_roi import LOCAL
from roi_pairs import decode,cv2
from yolov8_pool import YOLOv8n,loss,best,overlap

W,H=320,256


def tensor(im):
    return torch.from_numpy(cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()).permute(2,0,1)


def augment(x,b):
    n=x.shape[0]
    uniform=lambda a,b:torch.empty(n,1,device=x.device).uniform_(a,b)
    # Affine transformations are clipped to retain the entire annotated ROI.
    scale=uniform(.80,1.12)
    extent=x.new_tensor([W,H])
    delta=extent*(1-scale)*.5+torch.cat((uniform(-.16,.16),uniform(-.16,.16)),1)*extent
    delta=torch.maximum(-b[:,:2]*scale,torch.minimum(extent-b[:,2:]*scale,delta))
    boxes=b*scale+delta.repeat(1,2)
    A=x.new_zeros(n,2,3)
    A[:,0,0]=A[:,1,1]=(1/scale).squeeze(1)
    A[:,:,2]=(1-scale-2*delta/extent)/scale
    grid=F.affine_grid(A,x.shape,align_corners=False)
    image=F.grid_sample(x,grid,align_corners=False,padding_mode="border")
    flip=uniform(0,1)<.5
    image=torch.where(flip[:,:,None,None],image.flip(3),image)
    boxes[:,[0,2]]=torch.where(flip,W-boxes[:,[2,0]],boxes[:,[0,2]])
    return (image*uniform(.65,1.35)[:,:,None,None]+uniform(-.08,.08)[:,:,None,None]).clamp(0,1),boxes


def validate(net,x,b):
    net.eval()
    with torch.no_grad():
        pred=[best(net(z)) for z in x.split(8)]
        boxes=torch.cat([r[0] for r in pred])
        conf=torch.cat([r[1] for r in pred])
        iou=overlap(boxes,b)
        return dict(mean_iou=float(iou.mean()),min_iou=float(iou.min()),
                    top1_iou50=float((iou>=.5).float().mean()),mean_conf=float(conf.mean())),boxes,conf,iou


def train(root,run,epochs=60,batch=8):
    run.mkdir(parents=True,exist_ok=True)
    rows=list(read_csv(root/"manual_boxes.csv"))
    device=os.getenv("ROI_DEVICE","cpu")
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Unset ROI_DEVICE for CPU mode.")
    torch.set_num_threads(4)
    random.seed(42)
    torch.manual_seed(42)
    np.random.seed(42)
    data={}
    for split in ("train","val"):
        group=[r for r in rows if r["split"]==split]
        images,boxes=[],[]
        for row in group:
            im=decode(root/"origin"/(row["sample_id"]+".jpg"))
            images.append(tensor(im))
            boxes.append([float(row[k])*s/float(row[dim]) for k,s,dim in
                          (("x1",W,"width"),("y1",H,"height"),("x2",W,"width"),("y2",H,"height"))])
        data[split]=(torch.stack(images).to(device).float()/255.,torch.tensor(boxes,device=device))
    x,b=data["train"]
    net=YOLOv8n().to(device)
    ema=deepcopy(net).eval().requires_grad_(False)
    optim=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0005)
    steps=epochs*((len(x)+batch-1)//batch)
    schedule=torch.optim.lr_scheduler.OneCycleLR(optim,.002,total_steps=steps,pct_start=.12,
                                                div_factor=10,final_div_factor=10)
    print("Training YOLOv8n on", device, "train",len(x),"val",len(data["val"][0]),flush=True)
    config=dict(architecture="YOLOv8n",implementation="local PyTorch",seed=42,device=device,
                torch=str(torch.__version__),batch=batch,epochs=epochs,learning_rate_max=.002,
                train=len(x),validation=len(data["val"][0]),input_wh=[W,H],reference_seam="LC1700225003",
                annotations_sha256=digest(root/"manual_boxes.csv"),pretrained=False,
                selection="largest validation mean IoU of highest-confidence box",
                limitations="One seam, temporally blocked validation only. No independent cross-seam detection ground truth.")
    (run/"detector_config.json").write_text(json.dumps(config,indent=2),encoding="utf8")
    history=[]
    start=time.monotonic()
    best_iou=-1
    steps_done=0
    for epoch in range(1,epochs+1):
        net.train()
        losses=[]
        for ids in torch.randperm(len(x),device=device).split(batch):
            im,gt=augment(x[ids],b[ids])
            optim.zero_grad(set_to_none=True)
            err=loss(net(im),gt)
            if not torch.isfinite(err):
                raise FloatingPointError("Invalid detector loss")
            err.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),10.)
            optim.step()
            schedule.step()
            losses.append(err.detach())
            steps_done+=1
            with torch.no_grad():
                alpha=max(.045,2/(steps_done+2))
                for p,q in zip(ema.parameters(),net.parameters()):
                    p.lerp_(q,alpha)
                for p,q in zip(ema.buffers(),net.buffers()):
                    if p.is_floating_point():p.lerp_(q,alpha)
                    else:p.copy_(q)
        metrics,boxes,conf,iou=validate(ema,*data["val"])
        summary=dict(epoch=epoch,loss=float(torch.stack(losses).mean()),**metrics,seconds=round(time.monotonic()-start,2))
        history.append(summary)
        save_csv(run/"detector_history.csv",history)
        print(summary,flush=True)
        if metrics["mean_iou"]>best_iou:
            best_iou=metrics["mean_iou"]
            state={k:v.detach().cpu().clone() for k,v in ema.state_dict().items()}
            torch.save(state,run/"yolov8n_pool.pt")
            (run/"validation.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
            val=[r for r in rows if r["split"]=="val"]
            save_csv(run/"validation_boxes.csv",[dict(sample_id=r["sample_id"],iou=float(iou[i]),
                confidence=float(conf[i]),xyxy_input_px=boxes[i].tolist()) for i,r in enumerate(val)])
    net.load_state_dict(state)
    return net.eval()


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=60)
    p.add_argument("--batch",type=int,default=8)
    args=p.parse_args()
    train(LOCAL,args.run,args.epochs,args.batch)

