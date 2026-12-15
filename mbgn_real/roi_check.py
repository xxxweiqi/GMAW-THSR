"""Independent image content and coverage diagnostics. No defect label is used to tune the detector."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
import cv2
from roi_pairs import decode,write_image
from source import read_csv,save_csv,digest
from stage_roi import LOCAL


def bright(im):
    # A local average limits the influence of individual hot pixels. This is not an arc label.
    mono=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    small=cv2.resize(mono,(320,256),interpolation=cv2.INTER_AREA)
    average=cv2.blur(small,(9,9))
    _,value,_,(px,py)=cv2.minMaxLoc(average)
    return dict(peak_x=int((px+.5)*im.shape[1]/320),peak_y=int((py+.5)*im.shape[0]/256),
                local_brightness=round(value,2),full_mean=round(float(small.mean()),2))


def scan(root=LOCAL):
    rows=[]
    for row in read_csv(root/"selected.csv"):
        key=row["sample_id"]
        im=decode(root/"targets"/(key+".jpg"))
        rows.append(dict(sample_id=key,**bright(im),width=im.shape[1],height=im.shape[0],
             grayscale=bool(np.array_equal(im[:,:,0],im[:,:,1]) and np.array_equal(im[:,:,1],im[:,:,2]))))
    save_csv(root/"intensity_audit.csv",rows)
    print(len(rows),Counter((r["width"],r["height"],r["grayscale"]) for r in rows))
    for k in ["peak_x","peak_y","local_brightness","full_mean"]:
        print(k,np.percentile([r[k] for r in rows],[0,5,50,95,100]))


def qa(root,run):
    from roi_crop import fit640
    if not (root/"intensity_audit.csv").is_file():
        scan(root)
    intensity={r["sample_id"]:r for r in read_csv(root/"intensity_audit.csv")}
    rows=list(read_csv(run/"boxes.csv"))
    selected={r["sample_id"]:r for r in read_csv(root/"selected.csv")}
    if len(rows)!=len(selected) or set(r["sample_id"] for r in rows)!=set(selected):
        raise ValueError("Incomplete output")
    hashes,items={},[]
    for i,r in enumerate(rows):
        key=r["sample_id"]
        if r["split"]!=selected[key]["split"] or r["label"]!=selected[key]["label"]:
            raise ValueError("Changed identity: "+key)
        coord=lambda prefix: [int(r[prefix+"_"+k]) for k in ("x1","y1","x2","y2")]
        x,y,a,b=coord("box")
        l,t,u,v=coord("crop")
        w,h=int(r["source_width"]),int(r["source_height"])
        if [l,t,u,v]!=[max(0,x-50),max(0,y-50),min(w,a+50),min(h,b+50)]:
            raise ValueError("Margin mismatch: "+key)
        orig=decode(root/"targets"/(key+".jpg"))
        native=decode(run/"native_crops"/(key+".png"))
        if not np.array_equal(native,orig[t:v,l:u]):
            raise ValueError("Mismatched native ROI: "+key)
        path=run/r["file"]
        output=decode(path)
        if output.shape!=(480,640,3) or not np.array_equal(output,fit640(native)[0]) or digest(path)!=r["sha256"]:
            raise ValueError("Mismatched training file: "+key)
        if hashes.setdefault(r["sha256"],r["split"])!=r["split"]:
            raise ValueError("Duplicate image across splits: "+key)
        peak=intensity[key]
        px,py=int(peak["peak_x"]),int(peak["peak_y"])
        margin=min(px-l,py-t,u-1-px,v-1-py)
        inside=margin>=0
        flags=[]
        if float(r["confidence"])<.25: flags.append("low_confidence")
        if not inside: flags.append("bright_region_outside")
        elif margin<25: flags.append("bright_region_near_edge")
        if "size" in r["review"]:flags.append("size")
        items.append(dict(sample_id=key,seam_id=r["seam_id"],split=r["split"],
            confidence=float(r["confidence"]),peak_inside=inside,peak_margin=margin,local_brightness=peak["local_brightness"],
            touches_edge="edge" in r["review"],native_width=u-l,native_height=v-t,
            priority_review="|".join(flags)))
        if (i+1)%300==0:print("Verified",i+1,flush=True)
    save_csv(run/"coverage.csv",items)
    priority=[r for r in items if r["priority_review"]]
    if priority:save_csv(run/"priority_review.csv",priority)
    grouped=[]
    for s in sorted(set(r["seam_id"] for r in items)):
        g=[r for r in items if r["seam_id"]==s]
        grouped.append(dict(seam_id=s,split=g[0]["split"],frames=len(g),peak_inside=sum(r["peak_inside"] for r in g),
             clipped=sum(r["touches_edge"] for r in g),min_confidence=min(r["confidence"] for r in g),
             median_confidence=np.median([r["confidence"] for r in g]),priority_review=sum(bool(r["priority_review"]) for r in g)))
    save_csv(run/"qc_by_seam.csv",grouped)
    qc=dict(verified=len(items),unique_training_hashes=len(hashes),by_split=dict(Counter(r["split"] for r in items)),
            peak_inside=sum(r["peak_inside"] for r in items),priority_review=len(priority),
            border_clipped=sum(r["touches_edge"] for r in items),low_confidence=sum(r["confidence"]<.25 for r in items),
            median_native_wh=np.median([[r["native_width"],r["native_height"]] for r in items],axis=0).tolist(),
            note="Brightest 9x9 patch on 320x256 grayscale is a sanity check, not annotated ground truth.")
    (run/"qc.json").write_text(json.dumps(qc,indent=2),encoding="utf8")
    print(qc)


if __name__=="__main__":
    import sys
    if len(sys.argv)==1:scan()
    else:qa(LOCAL,Path(sys.argv[1]))

