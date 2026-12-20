"""Torch-only consumer of verified V4 indices. No label history in model fields."""
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from PIL import Image,ImageOps
import torch
from torch.utils.data import Dataset,DataLoader
if __package__:
    from .sampler import BalancedEpoch
else:
    from sampler import BalancedEpoch

ROOT=Path(__file__).resolve().parents[2]/'data/sequence_dataset_v4'
Z=['z_0.15','z_0.35','z_0.75','z_1.5']
INPUTS=['images','signals','thermal','power','delta_t']


@lru_cache(maxsize=8)
def waveform(seam):
    return [np.memmap(ROOT/'features/electrical'/f'{seam}_{k}.f64',mode='r',dtype='<f8')
            for k in ['current','voltage']]


def picture(path):
    with Image.open(path) as im:
        padded=ImageOps.pad(im.convert('L'),(224,224),method=Image.Resampling.BILINEAR,color=0)
        return np.array(padded,dtype=np.uint8)


class WeldDataset(Dataset):
    def __init__(self,fold=1,role='train',length=8,common=False,augment=False,seed=42,metadata=True):
        if role not in ('train','val','test') or fold not in range(1,6) or length not in (1,4,8,16):
            raise ValueError('Bad split or length')
        self.role,self.augment,self.seed,self.epoch,self.metadata=role,augment and role=='train',seed,0,metadata
        groups=pd.read_csv(ROOT/'metadata/folds.csv').set_index('seam_id')[f'fold_{fold}']
        samples=pd.read_csv(ROOT/'sequences'/f'sequence_L{length:02}.csv',keep_default_na=False)
        samples=samples[samples.seam_id.map(groups)==role]
        if common:
            anchors=pd.read_csv(ROOT/'sequences/common_anchors.csv').frame_id
            samples=samples[samples.anchor.isin(anchors)]
        self.samples=samples.reset_index(drop=True)
        pos=self.samples.label.eq(1)
        # Each represented event receives equal total positive loss mass.
        self.weights=np.ones(len(self.samples),np.float32)
        if role=='train' and pos.any():
            sizes=self.samples.loc[pos,'event_id'].value_counts()
            self.weights[pos.to_numpy()]=pos.sum()/len(sizes)/self.samples.loc[pos,'event_id'].map(sizes)
        cols=['frame_id','ms','timestamp','a','b','frame_path','review','power_W','verification',*Z]
        self.frames=pd.read_csv(ROOT/'metadata/frame_manifest.csv',usecols=cols,keep_default_na=False,
                                low_memory=False)
        if not self.frames.verification.eq('decoded_audit').all():
            raise ValueError('Unverified images')
        if not len(samples):
            raise ValueError('Empty split')

    def __len__(self):
        return len(self.samples)

    def _images(self,rows):
        return np.stack([picture(p) for p in rows.frame_path])

    def __getitem__(self,idx):
        r=self.samples.iloc[idx]
        rows=self.frames.iloc[r['first']:r.anchor+1]
        images=self._images(rows)
        if self.augment and np.random.default_rng([self.seed,self.epoch,int(r.anchor)]).random()<.5:
            images=images[:,:,::-1].copy()
        raw=waveform(r.seam_id)
        signals=np.stack([[c[a:b] for c in raw] for a,b in zip(rows.a,rows.b)]).astype('float32')
        ms=rows.ms.to_numpy()
        pixels=torch.from_numpy(images)
        out=dict(images=pixels.float().div_(255),
            signals=torch.from_numpy(signals),thermal=torch.from_numpy(rows[Z].to_numpy(np.float32)),
            power=torch.from_numpy(rows[['power_W']].to_numpy(np.float32)),
            delta_t=torch.tensor(np.diff(ms,prepend=ms[0])/1000,dtype=torch.float32),
            label=torch.tensor(int(r.label)),loss_weight=torch.tensor(self.weights[idx]))
        if self.metadata:
            out['meta']=dict(sample_id=r.sample_id,seam_id=r.seam_id,segment_id=r.segment_id,
                event_id=r.event_id,timestamps=rows.timestamp.tolist(),frame_paths=rows.frame_path.tolist(),
                signal_start_indices=rows.a.tolist(),signal_end_indices=rows.b.tolist(),
                quality_flags=rows.review.replace('','detected').tolist(),boundary=bool(r.boundary))
        return out


def collate(batch):
    data={k:torch.stack([x[k] for x in batch]) for k in batch[0] if k!='meta'}
    if 'meta' in batch[0]:
        data['meta']=[x['meta'] for x in batch]
    return data


def make_loader(fold=1,role='train',length=8,batch_size=4,workers=0,ratio=2.,seed=42,**kwargs):
    ds=WeldDataset(fold,role,length,seed=seed,**kwargs)
    sampler=BalancedEpoch(ds,ratio,seed) if role=='train' and ratio is not None else None
    return DataLoader(ds,batch_size=batch_size,num_workers=workers,sampler=sampler,
                      shuffle=role=='train' and sampler is None,collate_fn=collate,
                      generator=torch.Generator().manual_seed(seed))


def set_epoch(loader,epoch):
    loader.dataset.epoch=epoch
    if hasattr(loader.sampler,'set_epoch'):
        loader.sampler.set_epoch(epoch)


def smoke():
    torch.set_num_threads(2)
    log={'torch':torch.__version__}
    for role in ['train','val','test']:
        loader=make_loader(role=role,batch_size=4,augment=True)
        ds=loader.dataset
        if role=='train':
            a=list(loader.sampler)
            assert a==list(loader.sampler) and len(set(a))==len(a)
            set_epoch(loader,1)
            b=list(loader.sampler)
            assert set(a)!=set(b)
            selected=ds.samples.iloc[a]
            assert len(a)==3*selected.label.sum() and selected.label.sum()==ds.samples.label.sum()
            pos=ds.samples.label==1
            totals=pd.Series(ds.weights[pos]).groupby(ds.samples.loc[pos,'event_id'].to_numpy()).sum()
            assert np.allclose(totals,totals.iloc[0])
            log['epoch0']=selected.phase.value_counts().to_dict()
            set_epoch(loader,0)
        else:
            assert not ds.augment and len(loader.sampler)==len(ds)
        batch=next(iter(loader))
        shapes={k:list(x.shape) for k,x in batch.items() if k!='meta'}
        assert [shapes[k] for k in INPUTS+['label']]==[[4,8,224,224],[4,8,2,10000],
            [4,8,4],[4,8,1],[4,8],[4]]
        assert all(torch.isfinite(batch[k]).all() for k in INPUTS)
        log[role]=dict(shapes=shapes,samples=[r['sample_id'] for r in batch['meta']])
    ids=None
    for length in (1,4,8,16):
        common=make_loader(role='val',length=length,common=True,batch_size=1)
        anchors=common.dataset.samples.anchor.tolist()
        assert ids is None or ids==anchors
        ids=anchors
        batch=next(iter(common))
        assert batch['signals'].shape==(1,length,2,10000)
        assert batch['images'].shape==(1,length,224,224)
    log['fold1_common_val']=len(ids)
    (ROOT/'reports/batch.json').write_text(json.dumps(log,indent=2),encoding='utf8')


if __name__=='__main__':
    smoke()
