"""Mixed-weld segment holdout. Reuse V4 decoding and the Thermal V4 batch interface."""
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..sequence_dataset_v4.dataset import WeldDataset, collate, Z
from ..thermal_v4.data_adapter import Adapted
from ..thermal_v4.utils import DATA, digest, read_json, config as model_config
from .build import COMMON, FRAMES, OUT, ROLES, require, table, inputs, validate, SOURCE, frames as metadata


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
    welds = set(table(OUT/'by_weld.csv').seam_id)
    require(len(welds)==15 and set(x.seam_id)==welds and x.sample_id.is_unique and x.anchor.is_unique, 'Bad role')
    if common:
        require(digest(DATA/COMMON)==audit['source_sha256'][COMMON], 'Changed common anchors')
        x = x[x.anchor.isin(table(DATA/COMMON).frame_id)].reset_index(drop=True)
        if length!=8:
            key = f'sequences/sequence_L{length:02}.csv'
            require(digest(DATA/key)==audit['source_sha256'][key], 'Length source changed')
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
        self.cache = None
        if c.get('image_cache', False):
            from .image_cache import prepare
            self.cache = prepare(c['length'], c['common'])
        self.weights = np.ones(len(self.samples),np.float32)
        if role=='train':
            pos = self.samples.label.eq(1)
            events = self.samples.loc[pos,'event_id']
            sizes = events.value_counts()
            self.weights[pos.to_numpy()] = len(events)/len(sizes)/events.map(sizes)

    def _images(self, rows):
        if self.cache is None:
            return super()._images(rows)
        return self.cache.read(rows.frame_id.to_numpy())


class FixedLoader(DataLoader):
    def __iter__(self):
        # PyTorch 1.10 draws a base seed on each fresh iterator, but skips
        # that draw on persistent resets. Preserve the original sampler RNG
        # stream, including the generator state saved at epoch boundaries.
        if self.persistent_workers and self._iterator is not None:
            torch.empty((), dtype=torch.int64).random_(generator=self.generator)
        return super().__iter__()


def config(experiment='E6',seed=42,variant=None):
    """Use the same model and input sizes, with a distinct dataset identity."""
    return dict(model_config(experiment,seed=seed,variant=variant),protocol='mixed_41_L8')


def membership():
    audit = read_json(OUT/'validation.json')
    require(inputs()==audit['source_sha256'],'Source hash mismatch')
    sets = {r:selected(r) for r in ROLES}
    result = validate(table(DATA/SOURCE),sets,metadata())
    require(all(audit[k]==v for k,v in result.items()),'Recomputed audit mismatch')
    return audit


def loader(c,role):
    require(role in ROLES, 'Mixed holdout has train and val only')
    require(c.get('protocol')=='mixed_41_L8','Expected mixed_41_L8 config')
    ds = Adapted(FixedDataset(c,role),c)
    workers = c['num_workers']
    options = {}
    if workers:
        # Augmentation depends on the epoch stored in the parent dataset.
        options.update(prefetch_factor=c.get('prefetch_factor', 2),
                       persistent_workers=c.get('persistent_workers', False) and not ds.base.augment)
    return FixedLoader(ds, batch_size=c['batch_size'], num_workers=workers,
                       collate_fn=collate, shuffle=(role=='train'), drop_last=False,
                       pin_memory=c.get('pin_memory', False) and str(c['device']).startswith('cuda'),
                       generator=torch.Generator().manual_seed(c['seed']), **options)
