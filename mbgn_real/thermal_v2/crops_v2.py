"""Use only decoded original pixels (no canvas, stretch, or replicated borders)."""
from plan_v2 import *
import numpy as np
import site
sys.path.append(site.getusersitepackages())
import cv2
cv2.setNumThreads(2)
def decode(p):
    im=cv2.imdecode(np.fromfile(str(p),np.uint8),cv2.IMREAD_COLOR)
    if im is None: raise IOError(str(p))
    return im
def crop_row(r,original,image,box,score,dst,old=None):
    x,y,u,v=box
    h,w=image.shape[:2]
    assert 0<=x<u<=w and 0<=y<v<=h and 0<=score<=1
    a,b,c,d=max(0,x-50),max(0,y-50),min(w,u+50),min(h,v+50)
    crop=image[b:d,a:c]
    if old:
        assert (a,b,c,d)==tuple(int(old['crop_'+z]) for z in ('x1','y1','x2','y2'))
    else:
        dst.parent.mkdir(parents=True,exist_ok=True)
        ok,buf=cv2.imencode('.png',crop,[cv2.IMWRITE_PNG_COMPRESSION,2])
        if not ok: raise IOError(str(dst))
        tmp=dst.with_suffix('.tmp')
        buf.tofile(str(tmp))
        tmp.replace(dst)
    if not np.array_equal(crop,decode(dst)):raise ValueError('Pixel mismatch '+r['sample_id'])
    return dict(sample_id=r['sample_id'],image_path=dst.relative_to(ROOT).as_posix(),sha256=digest(dst),
                source_path=original.relative_to(ROOT).as_posix(),source_sha256=digest(original),
                confidence=score,review=int(score<.25),box_x1=x,box_y1=y,box_x2=u,box_y2=v,
                crop_x1=a,crop_y1=b,crop_x2=c,crop_y2=d,width=c-a,height=d-b,
                touches_edge=int(a==0 or b==0 or c==w or d==h))
def previous(rows):
    old={r['sample_id']:r for r in read_csv(OLD/'boxes.csv')}
    meta={r['sample_id']:r for r in read_csv(OLD/'training_manifest.csv')}
    out=[]
    for r in rows:
        if r['added']: continue
        k=r['sample_id']
        m=old[k]
        path=ROI/'targets'/(k+'.jpg')
        dest=OLD/'native_crops'/(k+'.png')
        box=tuple(int(m['box_'+z]) for z in ('x1','y1','x2','y2'))
        result=crop_row(r,path,decode(path),box,float(m['confidence']),dest,m)
        assert result['source_sha256']==meta[k]['source_sha256'] and m['confidence']==meta[k]['confidence']
        out.append(result)
        if len(out)%300==0:print('Verified native ROIs:',len(out),flush=True)
    assert len(out)==1515
    atomic(DATA/'native_1515.csv',out)
    return out
def detector():
    import torch
    from yolov8_pool import YOLOv8n
    weight=OLD/'yolov8n_pool.pt'
    assert digest(weight)==read(OLD/'summary.json')['detector_sha256']
    net=YOLOv8n()
    net.load_state_dict(torch.load(str(weight),map_location='cpu'))
    net.eval()
    return net
def detect(net,rows,paths,folder):
    import torch
    from yolov8_pool import best
    from roi_crop import geometry
    from roi_train import tensor,W,H
    out=[]
    for j in range(0,len(rows),8):
        group=rows[j:j+8]
        frames=[decode(paths[r['sample_id']]) for r in group]
        with torch.no_grad():
            boxes,scores=best(net(torch.stack([tensor(i) for i in frames]).float()/255.))
        for r,im,box,score in zip(group,frames,boxes.tolist(),scores.tolist()):
            h,w=im.shape[:2]
            raw,_=geometry(np.array(box)*np.array([w/W,h/H,w/W,h/H]),w,h)
            k=r['sample_id']
            out.append(crop_row(r,paths[k],im,raw,score,folder/(k+'.png')))
        if len(out)%80==0: print('New detections:',len(out),'/',len(rows),flush=True)
    return out
if __name__=='__main__':
    previous(plan())
