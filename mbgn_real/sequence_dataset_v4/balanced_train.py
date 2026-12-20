"""Export exact 2:1 L8 train subsets, preserving all nine training seams.

Run in the V4 torch environment. The original splits stay untouched.
"""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
if __package__:
    from .dataset import ROOT, WeldDataset, BalancedEpoch, collate, set_epoch
else:
    from dataset import ROOT, WeldDataset, BalancedEpoch, collate, set_epoch

OUT = ROOT / 'train_2to1'
SEED = 42


class WeldBalancedEpoch(BalancedEpoch):
    """Keep the existing phase quotas and repair missing welds by same-phase swaps."""
    def __iter__(self):
        ids = np.asarray(list(super().__iter__()))
        t = self.table
        rng = np.random.default_rng([self.seed, self.epoch, 1])
        missing = sorted(set(t.seam_id) - set(t.seam_id.iloc[ids]))
        for seam in missing:
            selected = t.iloc[ids]
            counts = selected.seam_id.value_counts()
            options = t[(t.seam_id == seam) & (t.label == 0)]
            donors = selected[(selected.label == 0) &
                              (selected.seam_id.map(counts) > 1) &
                              selected.phase.isin(options.phase)]
            if donors.empty:
                raise ValueError(f'Cannot preserve phase quota for {seam}')
            donor = rng.choice(donors.index)
            pool = options[options.phase == t.at[donor, 'phase']]
            ids[ids == donor] = rng.choice(pool.index)
        return iter(ids.tolist())

    def __init__(self, dataset):
        super().__init__(dataset, ratio=2, seed=SEED)
        self.table = dataset.samples


def read_csv(path):
    return pd.read_csv(path, keep_default_na=False, dtype={'history_qc': str})


def checked(ds, ids, fold):
    table = ds.samples
    picked = table.iloc[ids].reset_index(drop=True)
    pos = picked[picked.label == 1]
    if (not picked.sample_id.is_unique or not picked.anchor.is_unique
            or len(picked) != 3 * len(pos) or not picked.label.isin([0, 1]).all()
            or set(pos.sample_id) != set(table.sample_id[table.label == 1])
            or set(picked.seam_id) != set(table.seam_id) or picked.seam_id.nunique() != 9):
        raise ValueError(f'Fold {fold}: invalid training selection')
    return picked


def make_train_loader(fold=1, batch_size=4, dynamic=True, workers=0, augment=False):
    """Dynamic uses a new selection on set_epoch. Fixed reads the exported subset."""
    ds = WeldDataset(fold=fold, role='train', length=8, seed=SEED, augment=augment)
    sampler = WeldBalancedEpoch(ds)
    if not dynamic:
        saved = read_csv(OUT / f'fold_{fold}' / 'train.csv')
        ids = pd.Index(ds.samples.sample_id).get_indexer(saved.sample_id)
        if (ids < 0).any():
            raise ValueError('Stale selection. Re-run balanced_train.py')
        current = checked(ds, ids, fold)
        current['history_qc'] = current.history_qc.astype(str).str.zfill(8)
        pd.testing.assert_frame_equal(saved, current)
        ds.samples = current
        ds.weights = ds.weights[ids]
        sampler = None
    return DataLoader(ds, batch_size=batch_size, num_workers=workers, sampler=sampler,
                      shuffle=not dynamic, collate_fn=collate,
                      generator=torch.Generator().manual_seed(SEED))


def export():
    torch.set_num_threads(2)
    records, by_seam, checks = [], [], {}
    for fold in range(1, 6):
        src = ROOT / 'splits' / f'fold_{fold}'
        dst = OUT / f'fold_{fold}'
        dst.mkdir(parents=True, exist_ok=True)
        loader = make_train_loader(fold)
        ds = loader.dataset
        original = read_csv(src / 'train.csv')
        pd.testing.assert_frame_equal(original.drop(columns='history_qc'),
                                      ds.samples.drop(columns='history_qc'))
        forbidden = set()
        for role in ('val', 'test'):
            forbidden.update(read_csv(src / f'{role}.csv').seam_id)
        if forbidden.intersection(ds.samples.seam_id):
            raise ValueError('Held-out weld in training source')
        ids = list(loader.sampler)
        x = checked(ds, ids, fold)
        if ids != list(loader.sampler):
            raise ValueError('Epoch is not deterministic')
        set_epoch(loader, 1)
        y = checked(ds, list(loader.sampler), fold)
        if set(x.sample_id) == set(y.sample_id):
            raise ValueError('Epoch did not refresh normal samples')
        # Restore QC strings verbatim, including leading zeros. Never use them as inputs.
        original.iloc[ids].to_csv(dst / 'train.csv', index=False, encoding='utf-8-sig')
        fixed = make_train_loader(fold, dynamic=False)
        batch = next(iter(fixed))
        if tuple(batch['images'].shape) != (4, 8, 224, 224) or not torch.isfinite(batch['signals']).all():
            raise ValueError('Invalid real batch')
        normal = x[x.label == 0]
        pos = x[x.label == 1]
        records.append(dict(fold=fold, source=len(original), selected=len(x),
                            normal=len(normal), undercut=len(pos), events=pos.event_id.nunique(),
                            seams=x.seam_id.nunique(), **{key:int((normal.phase==key).sum())
                            for key in ('pre','recovery','stable')}))
        for seam, rows in x.groupby('seam_id'):
            by_seam.append(dict(fold=fold,seam_id=seam,normal=int((rows.label==0).sum()),
                                undercut=int(rows.label.sum()),samples=len(rows)))
        checks[fold] = dict(seed=SEED, epoch=0, image_shape=list(batch['images'].shape),
                            all_positive_preserved=True, held_out_welds_in_train=0,
                            new_normals_epoch1=len(set(y.sample_id)-set(x.sample_id)),
                            sha256=hashlib.sha256((dst/'train.csv').read_bytes()).hexdigest())
        print(records[-1], flush=True)
    pd.DataFrame(records).to_csv(OUT/'summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(by_seam).to_csv(OUT/'by_weld.csv',index=False,encoding='utf-8-sig')
    (OUT/'validation.json').write_text(json.dumps(checks,indent=2),encoding='utf8')


if __name__ == '__main__':
    export()

