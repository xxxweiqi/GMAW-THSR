"""Read-only adapter. No calls to the V4 selection/export routines."""
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from ..sequence_dataset_v4.balanced_train import make_train_loader
from ..sequence_dataset_v4.dataset import make_loader, WeldDataset, collate, waveform, Z
from .utils import DATA, digest, read_json

RECT = ['rect_W_'+z[2:] for z in Z]
ROLES = ('train','val','test')


def csv(path):
    return pd.read_csv(DATA/path,keep_default_na=False,dtype={'history_qc':str},low_memory=False)


def source(fold, role):
    return ('train_2to1' if role=='train' else 'splits')+f'/fold_{fold}/{role}.csv'


@lru_cache(None)
def common_set():
    return frozenset(csv('sequences/common_anchors.csv').frame_id)


def membership(fold):
    groups = csv('metadata/folds.csv').set_index('seam_id')[f'fold_{fold}']
    ref = read_json(DATA/'train_2to1/validation.json')[str(fold)]
    checks = {k.replace(chr(92),'/'):v for k,v in read_json(DATA/'reports/checksums.json').items()}
    report = {}
    train_counts = [(752,376),(896,448),(884,442),(884,442),(802,401)]
    for role in ROLES:
        name = source(fold,role)
        sha = digest(DATA/name)
        expected = ref['sha256'] if role=='train' else checks['data/sequence_dataset_v4/'+name]
        if sha != expected:
            raise ValueError('Changed split '+name)
        x = csv(name)
        if not (x.anchor.is_unique and x.sample_id.is_unique and x.length.eq(8).all()
                and set(x.seam_id)==set(groups.index[groups==role])):
            raise ValueError('Invalid roles or duplicates')
        def counts(rows):
            return dict(normal=int((rows.label==0).sum()), undercut=int((rows.label==1).sum()),
                        windows=len(rows), seams=rows.seam_id.nunique())
        total = counts(x)
        if role=='train' and (total['normal'],total['undercut']) != train_counts[fold-1]:
            raise ValueError('Unexpected fixed subset')
        report[role] = dict(sha256=sha, main=total, common=counts(x[x.anchor.isin(common_set())]))
    return report


@lru_cache(None)
def rectangle_table():
    frame = pd.read_csv(DATA/'metadata/frame_manifest.csv',usecols=['frame_id']+RECT)
    if not np.array_equal(frame.frame_id,np.arange(len(frame))):
        raise ValueError('Broken frame lookup')
    return frame[RECT].to_numpy(np.float32)


def frame_ids(samples, length):
    return samples.anchor.to_numpy()[:,None] + np.arange(1-length,1)


def thermal_ids(samples, c):
    ids = frame_ids(samples,c['length'])
    if c['heat']!='shuffle':
        return ids
    # Random past-only donor per window. Strict permutation with no later
    # sources is impossible except identity. Keep initial windows unchanged.
    donor = ids.copy()
    rng = np.random.default_rng(c['seed'])
    for _,part in samples.groupby('seam_id'):
        order = part.sort_values('anchor').index.to_numpy()
        stops = ids[order,-1]
        for i in order:
            n = np.searchsorted(stops,ids[i,0])
            if n:
                donor[i] = ids[order[rng.integers(n)]]
    if (donor>ids).any():
        raise ValueError('Noncausal heat control')
    return donor


class Adapted(Dataset):
    def __init__(self,base,c):
        self.base, self.samples, self.c = base,base.samples,c
        self.ids = thermal_ids(self.samples,c)
        self.replace = None
        if c['heat']=='rectangle':
            self.replace = rectangle_table()[self.ids]
        elif c['heat']=='shuffle':
            self.replace = base.frames[Z].apply(pd.to_numeric, errors='coerce').to_numpy(np.float32)[self.ids]
        if self.replace is not None and not np.isfinite(self.replace).all():
            raise ValueError('Bad replacement feature')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self,index):
        data = self.base[index]
        if self.replace is not None:
            data['thermal'] = torch.from_numpy(self.replace[index])
        data['meta']['anchor'] = int(self.samples.anchor.iloc[index])
        data['meta']['ms'] = int(self.base.frames.ms.iloc[data['meta']['anchor']])
        if self.c['heat']=='shuffle':
            data['meta']['heat_anchor'] = int(self.ids[index,-1])
        return data


def loader(c,role):
    if role not in ROLES:
        raise ValueError(role)
    fold = c['fold']
    expected = csv(source(fold,role))
    if role=='train':
        # The existing fixed adapter validates the saved CSV, never iterates a sampler.
        fixed = make_train_loader(fold=fold,batch_size=c['batch_size'],dynamic=False,
                                  workers=0,augment=c['augment']).dataset
        base = fixed
    else:
        base = make_loader(fold=fold,role=role,length=8,batch_size=c['batch_size'],workers=0).dataset
    pd.testing.assert_frame_equal(base.samples.drop(columns='history_qc'),
                                  expected.drop(columns='history_qc'),check_dtype=False)
    if c['common']:
        expected = expected[expected.anchor.isin(common_set())].reset_index(drop=True)
        base = WeldDataset(fold, role, c['length'], common=True, augment=c['augment'],seed=c['seed'])
        idx = pd.Index(base.samples.anchor).get_indexer(expected.anchor)
        if (idx<0).any():
            raise ValueError('Missing common window')
        base.samples = base.samples.iloc[idx].reset_index(drop=True)
        for k in ['anchor','seam_id','segment_id','event_id','label','timestamp']:
            if not np.array_equal(base.samples[k],expected[k]):
                raise ValueError('Anchor mismatch '+k)
        # Preserve L8 event weights on the intersection. No reselection.
        base.weights = (fixed.weights[fixed.samples.anchor.isin(common_set()).to_numpy()]
                        if role=='train' else np.ones(len(idx),np.float32))
    base.seed = c['seed']
    return DataLoader(Adapted(base,c),batch_size=c['batch_size'],shuffle=role=='train',
                      num_workers=c['num_workers'],collate_fn=collate,
                      generator=torch.Generator().manual_seed(c['seed']))


def fit_normalization(ds):
    """Fixed train window occurrences only. No fitted image parameters."""
    if ds.base.role!='train':
        raise ValueError('Training rows required')
    c = ds.c
    result = {'images':{'mean':c['image_mean'],'std':c['image_std'],'fixed':True}}
    ids = frame_ids(ds.samples,c['length'])
    def record(name,values):
        v = np.asarray(values,dtype=np.float64)
        if not np.isfinite(v).all():
            raise ValueError(name)
        result[name] = dict(mean=v.mean(0).tolist(),std=v.std(0).clip(1e-8).tolist())
    frames = ds.base.frames
    if c['power']:
        record('power',frames.iloc[ids.ravel()][['power_W']])
    if c['heat']:
        x = ds.replace if ds.replace is not None else frames.iloc[ids.ravel()][Z]
        record('thermal', np.asarray(x).reshape(-1,4))
    if c['signal']:
        sums = np.zeros(2)
        squares = np.zeros(2)
        n = 0
        for s,x in ds.samples.groupby('seam_id'):
            subset = ids[x.index]
            if c['signal']=='current':
                subset = subset[:,-1:]
            starts = frames.a.to_numpy()[subset.ravel()]
            raw = waveform(s)
            for start in range(0,len(starts),64):
                loc = starts[start:start+64,None]+np.arange(10000)
                for j,ch in enumerate(raw):
                    wave = ch[loc]
                    sums[j] += wave.sum()
                    squares[j] += np.square(wave).sum()
                n += loc.size
        mu = sums/n
        std = np.sqrt(np.maximum(squares/n-mu**2,1.e-16))
        if not np.isfinite(std).all():
            raise ValueError('Bad waveform')
        result['signals'] = dict(mean=mu.tolist(),std=std.tolist())
    return result


def inputs(batch,model,stats,device):
    result = {}
    for key in model.branches:
        x = batch[key].to(device)
        if key in ('signals','power','thermal'):
            shape = (1,1,2,1) if key=='signals' else (1,1,-1)
            mean,std = [x.new_tensor(stats[key][k]).view(*shape) for k in ('mean','std')]
            x = (x-mean)/std
        result[key] = x
    return result
