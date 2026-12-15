"""Recover the user-supplied manual ROI by registration, independent of defect labels."""
from pathlib import Path
import json
import numpy as np
import cv2
from source import save_csv, read_csv, digest
from stage_roi import LOCAL, REF

cv2.setNumThreads(2)


def decode(path, mode=cv2.IMREAD_COLOR):
    im=cv2.imdecode(np.fromfile(str(path),dtype=np.uint8),mode)
    if im is None:
        raise ValueError(f"Cannot decode {path}")
    return im


def write_image(path, image):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.suffix==".png" and image.ndim==3 and np.array_equal(image[:,:,0],image[:,:,1]) and np.array_equal(image[:,:,0],image[:,:,2]):
        image=image[:,:,0].copy()
    ok,buf=cv2.imencode(path.suffix,image)
    if not ok:
        raise IOError(path)
    buf.tofile(str(path))


def register(full, patch):
    h,w=patch.shape
    H,W=full.shape
    if patch.std()<3:
        raise ValueError("blank crop")
    attempts=[]
    def verify(x,y,bw,bh,method):
        if min(bw,bh)<30 or bw>W or bh>H or x<0 or y<0 or x+bw>W or y+bh>H:
            return
        q=cv2.resize(full[y:y+bh,x:x+bw], (w,h))
        corr=float(cv2.matchTemplate(q,patch,cv2.TM_CCOEFF_NORMED)[0,0])
        err=float(cv2.absdiff(patch,q).mean())
        attempts.append((corr,err,(x,y,x+bw,y+bh),method))
    if h<=H and w<=W and (h<H or w<W):
        match=cv2.matchTemplate(full,patch,cv2.TM_CCOEFF_NORMED)
        _,peak,_,(x,y)=cv2.minMaxLoc(match)
        verify(x,y,w,h,"translation")
        match[max(y-16,0):y+17,max(x-16,0):x+17]=-1
        if peak>.96 and peak-match.max()>.005 and attempts[0][1]<12:
            return attempts[0]
    # If the saved crop was rescaled, recover an axis-aligned transformation from keypoints.
    sift=cv2.SIFT_create(nfeatures=2500)
    k1,d1=sift.detectAndCompute(patch,None)
    k2,d2=sift.detectAndCompute(full,None)
    if d1 is not None and d2 is not None and len(k2)>=2:
        good=[m for m,n in cv2.BFMatcher().knnMatch(d1,d2,k=2) if m.distance<.74*n.distance]
        if len(good)>=10:
            a=np.float32([k1[m.queryIdx].pt for m in good])
            b=np.float32([k2[m.trainIdx].pt for m in good])
            M,inlier=cv2.estimateAffine2D(a,b,ransacReprojThreshold=2.)
            if M is not None and inlier.sum()>=10 and inlier.mean()>.55 and max(abs(M[0,1]),abs(M[1,0]))<.02:
                verify(round(M[0,2]),round(M[1,2]),round(M[0,0]*w),round(M[1,1]*h),"keypoints")
                if attempts and attempts[-1][3]=="keypoints" and attempts[-1][0]>.90 and attempts[-1][1]<16:
                    return attempts[-1]
    raise ValueError("unreliable registration "+str(attempts))


def recover(root=LOCAL):
    tasks=list(read_csv(root/"copy_plan.csv"))
    imgs={t["sample_id"]:root/t["local"] for t in tasks if t["group"]=="origin"}
    crops={t["sample_id"]:root/t["local"] for t in tasks if t["group"]=="manual"}
    if set(crops)!=set(imgs) or not imgs:
        raise ValueError("Unpaired manual annotations")
    rows,bad,thumbs=[],[],[]
    for i,key in enumerate(sorted(imgs)):
        if not key.startswith(REF+"_"):
            raise ValueError("Detector data crosses downstream weld splits")
        im=decode(imgs[key])
        h,w=im.shape[:2]
        patch=decode(crops[key],cv2.IMREAD_GRAYSCALE)
        try:
            score,mae,(x,y,r,b),method=register(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),patch)
        except ValueError as exc:
            bad.append(dict(sample_id=key,reason=str(exc)))
            continue
        # Hold out a contiguous tail, leaving a temporal buffer.
        split="train" if i<int(.75*len(imgs)) else ("val" if i>=int(.80*len(imgs)) else "gap")
        rows.append(dict(sample_id=key,split=split,x1=x,y1=y,x2=r,y2=b,width=w,height=h,
                         correlation=score,mean_abs_error=mae,method=method))
        if split!="gap":
            d=root/"detector_labels"/split
            d.mkdir(exist_ok=True,parents=True)
            (d/(key+".txt")).write_text(f"0 {(x+r)/2/w:.8f} {(y+b)/2/h:.8f} {(r-x)/w:.8f} {(b-y)/h:.8f}\n",encoding="ascii")
        if i%13==0:
            cv2.rectangle(im,(x,y),(r-1,b-1),(0,240,0),4)
            thumbs.append(cv2.resize(im,(320,256)))
        if (i+1)%25==0:print("Matched",i+1,flush=True)
    if bad:save_csv(root/"registration_review.csv",bad)
    if rows:save_csv(root/"manual_boxes.csv",rows)
    if len(thumbs)>=4:
        write_image(root/"manual_preview.jpg",np.vstack([np.hstack(thumbs[j:j+4]) for j in range(0,len(thumbs)-3,4)]))
    print("Accepted",len(rows),"failed",len(bad))
    if not rows or not any(r["split"]=="val" for r in rows) or not any(r["split"]=="train" for r in rows):
        raise ValueError("No valid train/validation pairs. Check registration_review.csv")
    print("Median width & height",np.median([[r["x2"]-r["x1"],r["y2"]-r["y1"]] for r in rows],axis=0))
    return rows


if __name__=="__main__":
    recover()


