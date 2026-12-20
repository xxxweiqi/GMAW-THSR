"""Thermal-MBGN V3. V2 signal, crop and initialization contracts are unchanged."""
from collections import Counter, defaultdict
import csv
import numpy as np
import torch
from torch import nn
import engine_v2 as v
from inputs import standardize
from model import WIDTH
from pathlib import Path

HERE = Path(__file__).absolute().parent
FOLDS = HERE.parent / 'thermal_v2/weld_folds_v2.csv'
STAGES = {
    'main': ['M2','M1','M0','M3'],
    'mechanism': ['H2','H4','D3'],
    'single': ['T3','T4','T5','T6'],
    'remove': ['M4','M5','M6','M7'],
    'fusion': ['F1','F2','F4'],
    'extra': ['B1','B2','C1','C2','C3','C4','C5','H3','D2','D4','D5'],
    'native': ['M0','M1','M2','M3','BOX2','T1','T2','T3','T4','T5','T6','T7','INIT']
}
DEFAULT = ['main','mechanism','single','remove','fusion']
MASKS = {'C1':[0,1],'C2':[2,3],'C3':[0,3],'C4':[0,1,2],'C5':[1,2,3]}
for i in range(4):
    MASKS['T'+str(i+3)] = [i]
    MASKS['M'+str(i+4)] = [j for j in range(4) if i!=j]
ROLES = ('train','val','test')

def read_data(native=None):
    v.check_ready()
    with v.PAIRS.open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    with FOLDS.open(encoding='utf-8-sig') as f:
        fold_rows = list(csv.DictReader(f))
    alloc = {r['seam_id']:r for r in fold_rows}
    if len(alloc)!=15 or len(fold_rows)!=15 or {r['source_manifest_sha256'] for r in fold_rows}!={v.digest(v.PAIRS)}:
        raise ValueError('Invalid fold / V2 manifest identity')
    if len(rows)!=2100 or any(len({r[k] for r in rows})!=2100 for k in ('sample_id','sha256')):
        raise ValueError('Duplicate images or sample keys')
    if any(int(r['a'])<750000 or int(r['b'])-int(r['a'])!=10000 for r in rows):
        raise ValueError('Bad causal support')
    data = {k:np.empty((len(rows),*dims),np.float32) for k,dims in
            [('signal',(2,10000)),('short_power',(4,)),('history',(4,)),('box',(4,))]}
    cache = v.cache_dir()
    for seam,record in alloc.items():
        ids = [i for i,r in enumerate(rows) if r['seam_id']==seam]
        if Counter(rows[i]['label'] for i in ids)!=+Counter(Normal=int(record['normal']),Undercut=int(record['undercut'])):
            raise ValueError('Changed class membership '+seam)
        if Counter(record['fold_'+str(i)] for i in range(1,6))!=Counter(train=3,val=1,test=1):
            raise ValueError('Invalid fold rotation')
        path = cache/(seam+'.npz')
        if not v.valid(path,[rows[i] for i in ids]):
            raise IOError(path)
        with np.load(path,allow_pickle=False) as z:
            for k in data:
                data[k][ids] = z[k]
    for r in rows:
        del r['split']
        r.update({k:val for k,val in alloc[r['seam_id']].items() if k.startswith('fold_')})
    if native:
        with np.load(native,allow_pickle=False) as z:
            if z['keys'].tolist()!=[r['sample_id'] for r in rows] or str(z['manifest'])!=v.digest(v.PAIRS):
                raise ValueError('Native feature keys mismatch')
            for key in ['extended','initial','box2']:
                data[key] = z[key]
                if not np.isfinite(data[key]).all():
                    raise ValueError(key)
        keep = np.array([int(r['a'])>=1500000 for r in rows])
        rows = [r for i,r in enumerate(rows) if keep[i]]
        data = {k:a[keep] for k,a in data.items()}
    base = dict(signal=torch.from_numpy(data.pop('signal')),
                label=torch.tensor([float(r['label']=='Undercut') for r in rows]),
                image=v.Rectangles(v.read_image(r) for r in rows))
    return rows,base,data

def split(rows,fold):
    records = [dict(r,split=r['fold_'+str(fold)]) for r in rows]
    ids = {}
    for name,count in zip(ROLES,[9,3,3]):
        subset = [i for i,r in enumerate(records) if r['split']==name]
        if len({rows[i]['seam_id'] for i in subset})!=count or len({rows[i]['label'] for i in subset})!=2:
            raise ValueError('Bad fold '+str(fold))
        ids[name] = torch.tensor(subset)
    return records,ids

def within(rows,action,seed):
    order = np.arange(len(rows))
    rng = np.random.default_rng(seed)
    for seam in sorted({r['seam_id'] for r in rows}):
        j = sorted((i for i,r in enumerate(rows) if r['seam_id']==seam),key=lambda i:int(rows[i]['a']))
        if action=='H2':
            order[j] = rng.permutation(j)
        elif action=='H3':
            order[j] = np.roll(j,len(j)//2)
        elif action=='H4':
            order[j] = j[0]
        elif action=='previous':
            order[j] = [j[0]]+j[:-1]
        else:
            raise ValueError(action)
    return order

def inputs(rows,base,data,group,seed):
    if group in ('M0','B1','B2'):
        return base,'M0',{}
    h = data['history']
    a = h
    norm = dict(feature=group)
    if group=='M1':
        a = data['short_power']
    elif group=='M3':
        a = data['box']
    elif group in ('H2','H3','H4'):
        ix = within(rows,group,seed)
        a = h[ix]
        norm['source_index'] = ix.tolist()
    elif group=='D3':
        a = np.column_stack((h[:,:3]-h[:,1:],h[:,3]))
    elif group=='D4':
        a = (h-h[:,3:4])/(h[:,3:4]+1e-6)
        a[:,3] = (h[:,0]-h[:,2])/(h[:,2]+1e-6)
    elif group in ('D2','D5'):
        ix = within(rows,'previous',seed)
        t = np.array([int(r['a']) for r in rows])
        rate = (h-h[ix])/np.maximum((t-t[ix])/100000.,1e-5)[:,None]
        a = rate if group=='D2' else np.column_stack((h[:,0],h[:,3],h[:,0]-h[:,3],rate[:,0]))
    elif group in ('T1','T2','T7'):
        a = np.zeros_like(h)
        a[:,0] = data['extended'][:,{'T1':0,'T2':1,'T7':2}[group]]
    elif group=='BOX2':
        a = data['box2']
    elif group=='INIT':
        a = data['initial']
    elif group not in MASKS and group not in ('M2','F1','F2','F4'):
        raise ValueError(group)
    z,stats = standardize(a.astype(np.float64),rows)
    if group in MASKS:
        norm['active_channels'] = MASKS[group]
        z[:,[i for i in range(4) if i not in MASKS[group]]] = 0.
    if not np.isfinite(z).all():
        raise ValueError('Non-finite context')
    return dict(base,history=torch.from_numpy(z.astype(np.float32))),'M2',dict(norm,**stats)

class Alternative(v.RectangularModel):
    """Matched conditioned variants. 512 outputs also suffice for shared-channel FiLM."""
    def __init__(self,net,group):
        super().__init__(net)
        self.group = group

    def forward(self,groups,signal,context=None):
        net,g = self.base,self.group
        n = len(signal)
        if g!='B1':
            tokens = torch.stack([p(x) for p,x in zip(net.s_proj,net.wave(signal))],1)
            if g=='B2':
                return net.head(tokens.flatten(1)).squeeze(-1)
            offset = net.conditioner(context).reshape(n,2,WIDTH)
            if g=='F2':
                # Linear projection of concatenated features with an identity residual.
                tokens = tokens + offset
            if g=='F4':
                tokens = tokens*(1+offset[:,0:1])+offset[:,1:2]
        parts = defaultdict(list)
        for ids,images in groups:
            v3,v4 = net.vision(images)
            parts[v3.shape[2:],v4.shape[2:]].append((ids,v3,v4))
        features,order = [],[]
        for items in parts.values():
            ids = [i for q in items for i in q[0]]
            order.extend(ids)
            vis = [p(torch.cat([q[j] for q in items]).flatten(2).transpose(1,2))
                   for j,p in enumerate(net.v_proj,1)]
            means = [x.mean(1) for x in vis]
            if g=='B1':
                features.append(torch.cat(means,1))
                continue
            keys = torch.cat(vis,1)
            s = tokens[ids]
            score = net.attention(s,keys,keys,need_weights=False)[0]
            features.append(torch.cat((net.bifpn(s,means),(s*score.sigmoid()).mean(1)),1))
        if sorted(order)!=list(range(n)):
            raise ValueError('Image permutation')
        z = torch.cat(features)[np.argsort(order).tolist()]
        if g=='F1':
            # Equivalent to a late concatenation with constrained projection [I I].
            z = z + offset.flatten(1)
        return net.head(z).squeeze(-1)

def model(group,mode,seed,weights):
    net,opt,scaler = v.new_model(mode,seed,weights)
    if group in ('B1','B2','F1','F2','F4'):
        net = Alternative(net.base,group)
        if group in ('B1','B2'):
            for name in (['wave','s_proj'] if group=='B1' else ['vision','v_proj'])+['attention','bifpn']:
                getattr(net.base,name).requires_grad_(False)
    return net,opt,scaler
