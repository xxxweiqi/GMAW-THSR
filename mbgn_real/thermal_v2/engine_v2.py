"""Read full 50px native crops as rectangles. No letterbox or square warp."""
from stage_v2 import DATA,ROOT,BASE,HERE,HASHES,signature,cache_dir,read,read_csv,digest,valid,write_json,torch,np,exclusive
from engine import (DEVICE,AMP,BATCH,MAX_EPOCH,MIN_EPOCH,PATIENCE,SEEDS,MODES,TAUS,
                    F,pretrain,train_epoch,predict,metrics,score_threshold,precision_recall_curve,roc_curve,
                    new_model as create_base_model)
from inputs import standardize
from model import WIDTH
from io import BytesIO
from collections import defaultdict
from PIL import Image
import json,datetime
import mixed_split
PAIRS=DATA/'training_manifest.csv'

def check_ready():
    status=DATA/'stage.json'
    if not status.exists() or read(status)['phase']!='ready':
        raise RuntimeError('Run Prepare_Thermal_V2.cmd first. Dataset not complete.')
    meta=read(status)
    if meta['n']!=2100 or meta['cache']!=signature() or digest(PAIRS)!=meta['manifest']:
        raise ValueError('V2 index changed. Run preparation again.')

def read_image(row):
    p=ROOT/row['image_path']
    raw=p.read_bytes()
    if __import__('hashlib').sha256(raw).hexdigest()!=row['sha256']: raise IOError(p)
    with Image.open(BytesIO(raw)) as im:
        w,h=im.size
        if (w,h)!=(int(row['width']),int(row['height'])):raise IOError(p)
        scale=224/max(w,h)
        dims=(round(w*scale),round(h*scale))
        if min(dims)<32:raise ValueError('Extremely narrow detection: '+str(p))
        rgb=im.convert('RGB').resize(dims,Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(rgb)).permute(2,0,1).contiguous()

class Rectangles(list):
    """Keep CPU images as uint8. The existing runner calls batch.to(device)."""
    def __getitem__(self,indices):
        if not torch.is_tensor(indices):return super().__getitem__(indices)
        return Rectangles(self[i] for i in indices.tolist())
    def to(self,device):
        groups=defaultdict(list)
        for i,im in enumerate(self):groups[im.shape].append(i)
        mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
        std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
        batches=[]
        for ids in groups.values():
            x=torch.stack([self[i] for i in ids]).to(device).float()/255.
            batches.append((ids,(x-mean)/std))
        return batches

class RectangularModel(torch.nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base
    @property
    def vision(self):
        return self.base.vision
    def forward(self,groups,signal,context=None):
        net=self.base
        b=signal.size(0)
        if signal.shape!=(b,2,10000) or (net.conditioner is None)!=(context is None):
            raise ValueError('Signal or context inputs do not match the model')
        # Recombine only maps with equal spatial dimensions. Restore sample order
        # before fusing with the electrical stream. No padding, including in attention.
        tokens=torch.stack([p(s) for p,s in zip(net.s_proj,net.wave(signal))],1)
        features=defaultdict(list)
        for ids,images in groups:
            v3,v4=net.vision(images)
            features[(v3.shape[2:],v4.shape[2:])].append((ids,v3,v4))
        scores=[]; pyramids=[]; ids_out=[]
        for parts in features.values():
            ids=[i for g in parts for i in g[0]]
            ids_out.extend(ids)
            visual=[p(torch.cat([g[j] for g in parts]).flatten(2).transpose(1,2))
                    for j,p in enumerate(net.v_proj,1)]
            keys=torch.cat(visual,1)
            s=tokens[ids]
            scores.append(net.attention(s,keys,keys,need_weights=False)[0])
            pyramids.append(net.bifpn(s,[v.mean(1) for v in visual]))
        if sorted(ids_out)!=list(range(b)):raise ValueError('Lost or repeated sample')
        order=np.argsort(ids_out).tolist()
        score=torch.cat(scores)[order]
        pyramid=torch.cat(pyramids)[order]
        if context is not None:
            score=score+net.conditioner(context).reshape(b,2,WIDTH)
        gated=(tokens*score.sigmoid()).mean(1)
        return net.head(torch.cat((pyramid,gated),1)).squeeze(-1)

def new_model(group,seed,weights):
    net,opt,scaler=create_base_model(group,seed,weights)
    return RectangularModel(net),opt,scaler

def load_data(mixed=True):
    check_ready()
    rows=mixed_split.validate()[0] if mixed else list(read_csv(PAIRS))
    assert len(rows)==len({r['sample_id'] for r in rows})==2100
    assert [sum(r['split']==s for r in rows) for s in ('train','val','test')]==[1303,427,370]
    x={k:np.empty((len(rows),*shape),np.float32) for k,shape in
       [('signal',(2,10000)),('history',(4,)),('short_power',(4,)),('box',(4,))]}
    for s in sorted(set(r['seam_id'] for r in rows)):
        ids=[i for i,r in enumerate(rows) if r['seam_id']==s]
        assert len({rows[i]['split'] for i in ids})==(3 if mixed else 1)
        path=cache_dir()/(s+'.npz')
        if not valid(path,[rows[i] for i in ids]):raise IOError(path)
        with np.load(path,allow_pickle=False) as z:
            for k in x:x[k][ids]=z[k]
    norm={}
    for k in ('history','short_power','box'):
        x[k],norm[k]=standardize(x[k],rows)
    x={k:torch.from_numpy(v) for k,v in x.items()}
    x['image']=Rectangles(read_image(r) for r in rows)
    x['label']=torch.tensor([float(r['label']=='Undercut') for r in rows])
    return rows,x,norm

def publish(state,folder):
    html=(BASE/'thermal_mbgn/dashboard.html').read_text('utf8')
    html=html.replace('训练 929 帧 / 验证 331 帧 / 测试 255 帧','训练 1303 帧 / 验证 427 帧 / 测试 370 帧')
    html=html.replace('1515','2100').replace('100/255','138/370').replace('Thermal-MBGN ·','Thermal-MBGN V2 ·')
    if state.get('mixed'):
        html=html.replace('按焊缝划分','按类别分层随机抽帧 · 15 条焊缝均参与各组 · 划分种子 42')
        html=html.replace('独立焊缝测试结果','混合焊缝帧级测试结果').replace('138/370','163/370')
        html=html.replace('每组采用验证集损失最低的权重','28 张测试帧的电信号短窗与训练帧有重叠。每组采用验证集损失最低的权重')
    state['updated']=datetime.datetime.now().isoformat(timespec='seconds')
    html=html.replace('/*STATE*/{}',json.dumps(state,ensure_ascii=False,allow_nan=False).replace('</','<\\/'))
    for d in (DATA,folder):
        p=d/'dashboard.html'
        tmp=d/'dashboard.tmp'
        tmp.write_text(html,encoding='utf8')
        try:tmp.replace(p)
        except PermissionError:print('Dashboard busy',p)

