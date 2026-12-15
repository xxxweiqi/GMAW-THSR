"""YOLOv8n, one pool+arc per image. Independent PyTorch implementation.
Model layout: https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/v8/yolov8.yaml
C2f + SPPF, PAN, decoupled anchor-free 8/16/32 stride heads, 16-bin DFL, CIoU,
single-target task-aligned assignment. No external checkpoints are loaded.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F


def conv(a,b,k=3,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,k,stride,k//2,bias=False),
                         nn.BatchNorm2d(b,eps=1e-3,momentum=.03),nn.SiLU())


class C2f(nn.Module):
    def __init__(self,a,b,n=1,skip=False):
        super().__init__()
        self.split=conv(a,b,1)
        self.blocks=nn.ModuleList(nn.Sequential(conv(b//2,b//2),conv(b//2,b//2)) for _ in range(n))
        self.merge=conv(b//2*(n+2),b,1)
        self.skip=skip

    def forward(self,x):
        path=list(self.split(x).chunk(2,dim=1))
        for layer in self.blocks:
            z=layer(path[-1])
            path.append(z+path[-1] if self.skip else z)
        return self.merge(torch.cat(path,1))


class SPPF(nn.Module):
    def __init__(self):
        super().__init__()
        self.reduce=conv(256,128,1)
        self.fuse=conv(512,256,1)
        self.pool=nn.MaxPool2d(5,1,2)

    def forward(self,x):
        levels=[self.reduce(x)]
        for _ in range(3):
            levels.append(self.pool(levels[-1]))
        return self.fuse(torch.cat(levels,1))


class YOLOv8n(nn.Module):
    def __init__(self):
        super().__init__()
        self.p3=nn.Sequential(conv(3,16,3,2),conv(16,32,3,2),C2f(32,32,1,True),
                              conv(32,64,3,2),C2f(64,64,2,True))
        self.p4=nn.Sequential(conv(64,128,3,2),C2f(128,128,2,True))
        self.p5=nn.Sequential(conv(128,256,3,2),C2f(256,256,1,True),SPPF())
        self.top4=C2f(384,128)
        self.top3=C2f(192,64)
        self.down3=conv(64,64,3,2)
        self.down4=conv(128,128,3,2)
        self.out4=C2f(192,128)
        self.out5=C2f(384,256)
        self.reg=nn.ModuleList()
        self.cls=nn.ModuleList()
        for c,s in zip((64,128,256),(8,16,32)):
            self.reg.append(nn.Sequential(conv(c,64),conv(64,64),nn.Conv2d(64,64,1)))
            self.cls.append(nn.Sequential(conv(c,64),conv(64,64),nn.Conv2d(64,1,1)))
            nn.init.constant_(self.reg[-1][-1].bias,1.)
            nn.init.constant_(self.cls[-1][-1].bias,math.log(5*(s/640)**2))
        self.register_buffer("bins",torch.arange(16,dtype=torch.float32))

    def forward(self,im):
        a=self.p3(im)
        b=self.p4(a)
        c=self.p5(b)
        mid=self.top4(torch.cat((F.interpolate(c,scale_factor=2),b),1))
        small=self.top3(torch.cat((F.interpolate(mid,scale_factor=2),a),1))
        medium=self.out4(torch.cat((self.down3(small),mid),1))
        large=self.out5(torch.cat((self.down4(medium),c),1))
        regs,logits,centers,strides=[],[],[],[]
        for i,p in enumerate((small,medium,large)):
            batch,_,h,w=p.shape
            s=8<<i
            y,x=torch.meshgrid(torch.arange(h,device=p.device),torch.arange(w,device=p.device),indexing="ij")
            centers.append((torch.stack([x,y],-1).reshape(-1,2).float()+.5)*s)
            strides.append(torch.full((h*w,1),float(s),device=p.device))
            regs.append(self.reg[i](p).reshape(batch,4,16,-1).permute(0,3,1,2))
            logits.append(self.cls[i](p).reshape(batch,-1))
        point=torch.cat(centers)
        stride=torch.cat(strides)
        raw=torch.cat(regs,1).float()
        dist=(raw.softmax(-1)*self.bins).sum(-1)*stride
        box=torch.cat([point-dist[:,:,:2],point+dist[:,:,2:]],-1)
        return box,torch.cat(logits,1).float(),raw,point,stride


def overlap(box,gt,complete=False):
    lo,hi=box.split(2,-1)
    left,right=gt.split(2,-1)
    sizes=(hi-lo).clamp_min(1e-6)
    truth=(right-left).clamp_min(1e-6)
    inter=(torch.minimum(hi,right)-torch.maximum(lo,left)).clamp_min(0).prod(-1)
    iou=inter/(sizes.prod(-1)+truth.prod(-1)-inter+1e-7)
    if not complete:
        return iou
    diag=(torch.maximum(hi,right)-torch.minimum(lo,left)).square().sum(-1)+1e-7
    diff=(hi+lo-right-left).square().sum(-1)/4.
    theta=lambda x: torch.atan(x[...,0]/x[...,1])
    v=(2/math.pi)**2*(theta(sizes)-theta(truth)).square()
    alpha=(v/(1-iou+v+1e-7)).detach()
    return iou-diff/diag-alpha*v


def loss(out,gt):
    box,logit,raw,point,stride=out
    target=gt[:,None,:]
    with torch.no_grad():
        d=torch.cat([point-target[:,:,:2],target[:,:,2:]-point],-1)
        inside=d.amin(-1)>0.
        qual=overlap(box,target,True).clamp_min(0)*inside
        metric=logit.sigmoid().sqrt()*qual.pow(6)
        v,idx=metric.topk(10,dim=1)
        weight=v/(v[:,:1]+1e-9)*qual.gather(1,idx).amax(1,keepdim=True)
        cls=torch.zeros_like(logit).scatter_(1,idx,weight)
        batch=torch.arange(len(gt),device=gt.device)[:,None]
        scaled=(d[batch,idx]/stride[idx]).clamp(0,14.99)
        low=scaled.long()
        frac=scaled-low
    norm=weight.sum().clamp_min(1)
    bce=F.binary_cross_entropy_with_logits(logit,cls,reduction="sum")/norm
    ciou=((1-overlap(box[batch,idx],target,True))*weight).sum()/norm
    logp=raw[batch,idx].log_softmax(-1)
    costs=lambda j: -logp.gather(-1,j[...,None]).squeeze(-1)
    dfl=(((1-frac)*costs(low)+frac*costs(low+1)).mean(-1)*weight).sum()/norm
    return .5*bce+7.5*ciou+1.5*dfl


def best(out):
    boxes,logits=out[:2]
    # One combined ROI per frame. The highest-scoring box also survives greedy NMS.
    scores,idx=logits.sigmoid().max(1)
    return boxes[torch.arange(len(idx),device=idx.device),idx],scores

