"""Fixed balanced holdout. Reuse V4 decoding and the Thermal V4 batch interface."""
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..sequence_dataset_v4.dataset import WeldDataset, collate, Z
from ..thermal_v4.data_adapter import Adapted
from ..thermal_v4.utils import DATA, digest, read_json
from .build import COMMON, FRAMES, OUT, ROLES, require, table


@lru_cache(maxsize=1)
def frames(expected):
    require(digest(DATA/FRAMES)==expected, 'Frame manifest changed')
    cols = ['frame_id','ms','timestamp','a','b','frame_path','review','power_W','verification',*Z]
    f = pd.read_csv(DATA/FRAMES, usecols=cols, keep_default_na=False, low_memory=False)
    require(f.verification.eq('decoded_audit').all() and np.array_equal(f.frame_id,np.arange(len(f))),
            'Unverified frame index')
    return f


def selected(role, length=8, common=False):
    require(role in ROLES and length in (1,4,8,16), 'Invalid role or length')
    require(length==8 or common, 'Other lengths require shared anchors')
    audit = read_json(OUT/'validation.json')
    file = OUT/(role+'.csv')
    require(digest(file)==audit['sha256'][file.name], 'Changed selection '+role)
    x = table(file)
    welds = {s for s,r in audit['weld_roles'].items() if r==role}
    require(set(x.seam_id)==welds and x.sample_id.is_unique and x.anchor.is_unique, 'Bad role')
    if common:
        require(digest(DATA/COMMON)==audit['source_sha256'][COMMON], 'Changed common anchors')
        x = x[x.anchor.isin(table(DATA/COMMON).frame_id)].reset_index(drop=True)
        if length!=8:
            key = f'sequences/sequence_L{length:02}.csv'
            hashes = {k.replace(chr(92),'/'):v for k,v in read_json(DATA/'reports/checksums.json').items()}
            require(digest(DATA/key)==hashes['data/sequence_dataset_v4/'+key], 'Length source changed')
            seq = table(DATA/key).set_index('anchor',drop=False).loc[x.anchor].reset_index(drop=True)
            for col in ('anchor','timestamp','seam_id','segment_id','event_id','label'):
                require(seq[col].equals(x[col]), 'Mismatched anchor '+col)
            x = seq
    return x


class FixedDataset(WeldDataset):
    """Inherit only the existing sample decoder. No legacy role filter or resampling."""
    def __init__(self, c, role):
        self.role = role
        self.seed, self.epoch, self.metadata = c['seed'],0,True
        self.augment = role=='train' and c['augment']
        self.samples = selected(role,c['length'],c['common'])
        self.frames = frames(read_json(OUT/'validation.json')['source_sha256'][FRAMES])
        self.weights = np.ones(len(self.samples),np.float32)
        if role=='train':
            pos = self.samples.label.eq(1)
            events = self.samples.loc[pos,'event_id']
            sizes = events.value_counts()
            self.weights[pos.to_numpy()] = len(events)/len(sizes)/events.map(sizes)


def loader(c,role):
    """Use config from thermal_v4.utils.config. Never combine with a five-fold sampler."""
    ds = Adapted(FixedDataset(c,role),c)
    return DataLoader(ds, batch_size=c['batch_size'], num_workers=c['num_workers'],
                      collate_fn=collate, shuffle=(role=='train'),drop_last=False,
                      generator=torch.Generator().manual_seed(c['seed']))
