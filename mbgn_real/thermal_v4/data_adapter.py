"""Read-only adapter. No calls to the V4 selection/export routines."""
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from ..mixed_v4.build import OUT as SPLIT, ROLES
from ..sequence_dataset_v4.dataset import waveform, Z
from .utils import DATA, digest, read_json, PROTOCOL

RECT = ['rect_W_'+z[2:] for z in Z]



def csv(path):
    return pd.read_csv(DATA/path,keep_default_na=False,dtype={'history_qc':str},low_memory=False)


@lru_cache(None)
def common_set():
    return frozenset(csv('sequences/common_anchors.csv').frame_id)


def membership(c):
    from ..mixed_v4.adapter import selected, membership as verify_split
    audit = verify_split()
    if c.get('protocol')!=PROTOCOL or audit['protocol']!=PROTOCOL or 'fold' in c:
        raise ValueError('Expected fixed mixed_41_L8, no fold or legacy checkpoint')
    sets = {role:selected(role) for role in ROLES}
    def counts(x):
        return dict(normal=int((x.label==0).sum()),undercut=int(x.label.sum()),
                    windows=len(x),seams=x.seam_id.nunique(),events=x.loc[x.label==1,'event_id'].nunique())
    report = dict(protocol=PROTOCOL,manifest_sha256=digest(SPLIT/'validation.json'),
                  overlap=audit['overlap'],shared_welds=audit['shared_welds'],
                  min_cross_role_signal_gap_s=audit['min_cross_role_signal_gap_s'])
    for role,x in sets.items():
        shared = x[x.anchor.isin(common_set())]
        active = selected(role,c['length'],True) if c['common'] else x
        report[role] = dict(sha256=digest(SPLIT/(role+'.csv')),main=counts(x),
                            common=counts(shared),active=counts(active),
                            welds=sorted(active.seam_id.unique().tolist()),sample_ids=active.sample_id.tolist())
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
    from ..mixed_v4.adapter import loader as fixed_loader
    if c.get('protocol')!=PROTOCOL or 'fold' in c:
        raise ValueError('Wrong data protocol')
    return fixed_loader(c,role)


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
        x = batch[key].to(device, non_blocking=batch[key].is_pinned())
        if key in ('signals','power','thermal'):
            shape = (1,1,2,1) if key=='signals' else (1,1,-1)
            mean,std = [x.new_tensor(stats[key][k]).view(*shape) for k in ('mean','std')]
            x = (x-mean)/std
        result[key] = x
    return result
