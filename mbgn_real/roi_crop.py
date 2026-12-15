"""Prepare one independent, reproducible set of pool & arc crops."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import math
import numpy as np
import torch
from source import read_csv, save_csv, digest, ROOT
from stage_roi import LOCAL
from roi_pairs import decode, write_image, recover, cv2
from roi_train import W,H,tensor,train
from yolov8_pool import best,YOLOv8n


def geometry(box,w,h):
    x,y,r,b=box
    raw=(max(0,math.floor(x)),max(0,math.floor(y)),min(w,math.ceil(r)),min(h,math.ceil(b)))
    if raw[0]>=raw[2] or raw[1]>=raw[3]:
        raise ValueError("Detector returned a box outside the frame")
    padded=(max(0,raw[0]-50),max(0,raw[1]-50),min(w,raw[2]+50),min(h,raw[3]+50))
    return raw,padded


def fit640(crop):
    h,w=crop.shape[:2]
    scale=min(640/w,480/h)
    nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
    x,y=(640-nw)//2,(480-nh)//2
    canvas=np.full((480,640,3),114,dtype=np.uint8)
    canvas[y:y+nh,x:x+nw]=cv2.resize(crop,(nw,nh),interpolation=cv2.INTER_AREA if scale<=1 else cv2.INTER_LINEAR)
    return canvas,(x,y,nw,nh)


def montage(rows,root,run):
    tiles=[]
    for seam in sorted(set(r["seam_id"] for r in rows)):
        group=[r for r in rows if r["seam_id"]==seam]
        row=min(group,key=lambda r:r["confidence"])
        name=row["sample_id"]
        im=decode(root/"targets"/(name+".jpg"))
        for prefix,color in (("box",(0,255,120)),("crop",(0,180,255))):
            x,y,r,b=[row[prefix+"_"+k] for k in ("x1","y1","x2","y2")]
            cv2.rectangle(im,(x,y),(r-1,b-1),color,4)
        left=cv2.resize(im,(300,240))
        right=cv2.resize(decode(run/"weld_cut_img"/(name+".png")),(320,240))
        preview=np.hstack((left,right))
        cv2.putText(preview,seam+"   %.3f"%row["confidence"],(6,23),cv2.FONT_HERSHEY_SIMPLEX,.54,(0,210,255),1,cv2.LINE_AA)
        tiles.append(preview)
    while len(tiles)%2:tiles.append(np.zeros_like(tiles[0]))
    write_image(run/"review_by_seam.jpg",np.vstack([np.hstack(tiles[j:j+2]) for j in range(0,len(tiles),2)]))


@torch.no_grad()
def infer(net,root,run,batch=8):
    net.eval()
    device=next(net.parameters()).device
    items=list(read_csv(root/"selected.csv"))
    results=[]
    if (run/"weld_cut_img").exists():
        raise FileExistsError("Use a new output directory")
    for j in range(0,len(items),batch):
        rows=items[j:j+batch]
        imgs=[decode(root/"targets"/(r["sample_id"]+".jpg")) for r in rows]
        x=torch.stack([tensor(im) for im in imgs]).to(device).float()/255.
        xyxy,probs=best(net(x))
        for r,im,box,score in zip(rows,imgs,xyxy.cpu().tolist(),probs.cpu().tolist()):
            h,w=im.shape[:2]
            key=r["sample_id"]
            coords=np.array(box)*np.array([w/W,h/H,w/W,h/H])
            raw,padded=geometry(coords,w,h)
            x1,y1,x2,y2=padded
            crop=im[y1:y2,x1:x2]
            output,pad=fit640(crop)
            path=run/"weld_cut_img"/(key+".png")
            write_image(path,output)
            write_image(run/"native_crops"/(key+".png"),crop)
            check=decode(path)
            if check.shape!=(480,640,3) or not np.array_equal(check,output):
                raise IOError(path)
            reason=[]
            if score<.25:reason.append("low_confidence")
            if x1==0 or y1==0 or x2==w or y2==h:reason.append("edge")
            if not .04<(raw[2]-raw[0])*(raw[3]-raw[1])/(w*h)<.80:reason.append("size")
            record=dict(sample_id=key,seam_id=r["seam_id"],split=r["split"],label=r["label"],
                        confidence=score,review="|".join(reason),source_width=w,source_height=h)
            for prefix,vals in (("box",raw),("crop",padded)):
                record.update({prefix+"_"+k:v for k,v in zip(("x1","y1","x2","y2"),vals)})
            record.update(pad_left=pad[0],pad_top=pad[1],resized_w=pad[2],resized_h=pad[3],
                          file="weld_cut_img/"+key+".png",sha256=digest(path))
            results.append(record)
        if j%(batch*10)==0 or len(results)==len(items):
            save_csv(run/"boxes.csv",results)
            print("Cropped",len(results),"/",len(items),flush=True)
    if {r["sample_id"] for r in results}!=set(p.stem for p in (run/"weld_cut_img").glob("*.png")):
        raise ValueError("Crop identity check failed")
    review=[r for r in results if r["review"]]
    if review:save_csv(run/"review.csv",review)
    montage(results,root,run)
    val=json.loads((run/"validation.json").read_text("utf8"))
    summary=dict(n=len(results),by_split=dict(Counter(r["split"] for r in results)),
                 flagged=len(review),median_confidence=float(np.median([r["confidence"] for r in results])),
                 validation=val,selection_sha256=digest(root/"selected.csv"),detector_sha256=digest(run/"yolov8n_pool.pt"),
                 margin_per_side_px=50,canvas_wh=[640,480],resize="letterbox",
                 note="Registration and detector validation use one separate weld. Inspect review_by_seam.jpg for transfer errors.")
    (run/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    print(json.dumps(summary,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,default=45)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--run",type=Path)
    args=p.parse_args()
    root=LOCAL
    if not (root/"copied.csv").is_file():
        raise FileNotFoundError("Run Stage_ROI.cmd first")
    copies=list(read_csv(root/"copied.csv"))
    if len(copies)!=1809 or len({t["local"] for t in copies})!=1809:
        raise ValueError("Unexpected source inventory")
    for t in copies:
        if digest(root/t["local"])!=t["sha256"]:
            raise ValueError("Changed file: "+t["local"])
    run=args.run or root/datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run.mkdir(parents=True,exist_ok=False)
    print("Output",run,flush=True)
    recover(root)
    net=train(root,run,args.epochs,args.batch)
    infer(net,root,run,args.batch)
    from roi_check import qa
    qa(root,run)
    from roi_report import report
    report(root,run)
    print("Finished:",run/"weld_cut_img")


if __name__=="__main__":
    main()

