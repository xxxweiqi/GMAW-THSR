"""Reproduce the V4 L8 fixed holdout. No image copying or training."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ..thermal_v4.utils import DATA, digest, read_json

OUT = DATA / 'balanced_411'
SOURCE = 'sequences/sequence_L08.csv'
COMMON = 'sequences/common_anchors.csv'
FRAMES = 'metadata/frame_manifest.csv'
ROLES = ('train', 'val', 'test')
SEED = 42


def table(path):
    return pd.read_csv(path, keep_default_na=False, dtype={'history_qc': str}, low_memory=False)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inputs():
    refs = {k.replace(chr(92), '/'): v for k, v in read_json(DATA/'reports/checksums.json').items()}
    hashes = {}
    for key in (SOURCE, COMMON, FRAMES):
        hashes[key] = digest(DATA/key)
        require(hashes[key] == refs['data/sequence_dataset_v4/'+key], 'Changed V4 source '+key)
    return hashes


def split_welds(src):
    """Search whole-weld holdouts. Match counts before considering event coverage."""
    counts = src.groupby('seam_id').label.agg(['size', 'sum'])
    counts['events'] = src[src.label == 1].groupby('seam_id').event_id.nunique().reindex(counts.index, fill_value=0)
    p = int(counts['sum'].sum())
    # 703 positives imply 351.5 per holdout. Break the tie by rounding down.
    k = (3*p)//6
    sizes = (4*k, k, k)
    choices = []
    for seams in itertools.combinations(sorted(counts.index), 3):
        part = counts.loc[list(seams)]
        n = int(part['sum'].sum())
        if n and int(part['size'].sum()) >= k:
            choices.append((seams, frozenset(seams), n, int(part['events'].sum()), int(part['size'].sum())))
    best = None
    for a,b in itertools.combinations(choices, 2):
        if a[1] & b[1]:
            continue
        pos = (p-a[2]-b[2], a[2], b[2])
        if min(pos) < 1 or any(n > s for n,s in zip(pos,sizes)):
            continue
        err = [abs(s/n-3) for s,n in zip(sizes,pos)]
        score = (max(err), sum(err), -min(a[3],b[3]), abs(a[4]-b[4]), a[0], b[0])
        if best is None or score < best[0]:
            best = score,a,b
    require(best is not None, 'Cannot construct disjoint holdouts')
    # Give test the more diverse set of represented events. No predictions used.
    val,test = sorted(best[1:], key=lambda item: (item[3],item[0]))
    return {s: 'val' if s in val[1] else 'test' if s in test[1] else 'train'
            for s in counts.index}, dict(zip(ROLES,sizes))


def select(x, target):
    pos = x[x.label == 1]
    neg = x[x.label == 0].copy()
    # Reserve one per non-empty weld/phase, then distribute remaining slots
    # proportionally by largest remainder. Stable hashes avoid RNG version drift.
    groups = ['seam_id','phase']
    cap = neg.groupby(groups, sort=True).size()-1
    slots = target-len(pos)-len(cap)
    total = int(cap.sum())
    require(0 <= slots <= total and total > 0, 'Insufficient normal stratum capacity')
    quota = (cap*slots)//total + 1
    remainder = (cap*slots)%total
    extra = target-len(pos)-int(quota.sum())
    for key in remainder.sort_values(ascending=False,kind='mergesort').index[:extra]:
        quota.at[key] += 1
    neg['_rank'] = neg.sample_id.map(lambda s: hashlib.sha256(f'{SEED}|{s}'.encode()).hexdigest())
    pieces = [pos]
    for key,g in neg.groupby(groups,sort=True):
        pieces.append(g.sort_values('_rank').iloc[:int(quota.at[key])].drop(columns='_rank'))
    return pd.concat(pieces).sort_values('anchor').reset_index(drop=True)


def summary(role, x):
    p = int(x.label.sum())
    return dict(role=role, windows=len(x), normal=len(x)-p, undercut=p,
                normal_per_undercut=(len(x)-p)/p, seams=x.seam_id.nunique(),
                events=x.loc[x.label==1,'event_id'].nunique(),
                **{k:int(((x.label==0)&(x.phase==k)).sum()) for k in ('pre','recovery','stable')})


def validate(src, sets, roles, sizes):
    """Check full source rows and every frame in each window, not just anchors."""
    frames = pd.read_csv(DATA/FRAMES, usecols=['frame_id','seam_id','segment_id','label','ms'],
                         keep_default_na=False,low_memory=False)
    require(np.array_equal(frames.frame_id,np.arange(len(frames))), 'Frame index drift')
    seen = {k:set() for k in ('seams','frames','events','samples')}
    original = src.set_index('sample_id',drop=False)
    for name,x in sets.items():
        require(len(x)==sizes[name] and x.sample_id.is_unique and x.anchor.is_unique, name+' size/duplicates')
        require(set(x.seam_id)=={s for s in roles if roles[s]==name}, name+' weld assignment')
        require(x.anchor.is_monotonic_increasing and (x.anchor-x['first']==7).all(), name+' window order')
        pd.testing.assert_frame_equal(x,original.loc[x.sample_id].reset_index(drop=True),check_exact=True)
        idx = x['first'].to_numpy()[:,None]+np.arange(8)
        require((frames.seam_id.to_numpy()[idx]==x.seam_id.to_numpy()[:,None]).all(), 'Mixed weld window')
        require((frames.segment_id.to_numpy()[idx]==x.segment_id.to_numpy()[:,None]).all(), 'Mixed segment')
        dt = np.diff(frames.ms.to_numpy()[idx],axis=1)
        require(((dt>0)&(dt<=200)).all(), 'Invalid image interval')
        require(np.array_equal(frames.label.to_numpy()[idx[:,-1]].astype(int), x.label), 'Label drift')
        for key,items in dict(seams=set(x.seam_id), frames=set(idx.ravel()), samples=set(x.sample_id),
                              events=set(x.loc[x.label==1,'event_id'])).items():
            require(not seen[key].intersection(items), 'Cross-split overlap '+key)
            seen[key].update(items)
    all_rows = pd.concat(sets.values())
    require(set(all_rows.loc[all_rows.label==1,'sample_id'])==set(src.loc[src.label==1,'sample_id']),
            'Lost positive window')
    require([len(sets[r]) for r in ROLES]==[1404,351,351], 'Unexpected V4 split sizes')
    require(max(abs(summary(r,sets[r])['normal_per_undercut']-2) for r in ROLES)<0.03,'Class ratio drift')
    return {k:len(v) for k,v in seen.items()}


def export(folder):
    hashes = inputs()
    src = table(DATA/SOURCE)
    require(len(src)==58892 and src.label.sum()==703 and src.sample_id.is_unique and src.anchor.is_unique
            and src.length.eq(8).all() and src.label.isin([0,1]).all() and src.seam_id.nunique()==15,
            'Unexpected L8 source')
    roles,sizes = split_welds(src)
    common = set(table(DATA/COMMON).frame_id)
    records,by_weld,intersection,sets = [],[],[],{}
    for role in ROLES:
        pool = src[src.seam_id.map(roles)==role]
        x = select(pool,sizes[role])
        records.append(dict(**summary(role,x), source_windows=len(pool)))
        intersection.append(summary(role,x[x.anchor.isin(common)]))
        for seam,g in x.groupby('seam_id'):
            by_weld.append(dict(role=role,seam_id=seam,original_group=g.group.iloc[0],
                                source_windows=int((pool.seam_id==seam).sum()),windows=len(g),
                                normal=int((g.label==0).sum()),undercut=int(g.label.sum()),
                                events=g.loc[g.label==1,'event_id'].nunique()))
        file = folder/(role+'.csv')
        x.to_csv(file,index=False,encoding='utf-8-sig')
        sets[role] = table(file)
    unique = validate(src,sets,roles,sizes)
    for name,rows in [('summary',records),('by_weld',by_weld),('common_summary',intersection)]:
        pd.DataFrame(rows).to_csv(folder/(name+'.csv'),index=False,encoding='utf-8-sig')
    audit = dict(protocol='balanced_411_L8', seed=SEED, source_sha256=hashes, weld_roles=roles,
                 source_windows=len(src), normal_excluded=int(len(src)-sum(sizes.values())),
                 unique_selected=unique, all_703_undercut_retained=True,
                 cross_split_overlap={k:0 for k in unique}, source_rows_verified=True,
                 sha256={p.name:digest(p) for p in sorted(folder.glob('*.csv'))})
    (folder/'validation.json').write_text(json.dumps(audit,indent=2,sort_keys=True),encoding='utf8')
    print(pd.DataFrame(records).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true',help='Rebuild in temp and compare all saved files')
    args = parser.parse_args()
    if args.verify:
        require(OUT.is_dir(),'Missing export')
    with TemporaryDirectory(dir=DATA,prefix='tmp_411_') as temp:
        tmp = Path(temp)
        export(tmp)
        if OUT.exists():
            for f in tmp.iterdir():
                require(digest(f)==digest(OUT/f.name),'Existing output differs: '+f.name)
            print('Reproduction verified. No changes.', OUT)
        else:
            tmp.rename(OUT)
            print('Created',OUT)


if __name__ == '__main__':
    main()
