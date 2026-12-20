"""Select real L8 windows by disjoint time segments within every weld."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from ..thermal_v4.utils import DATA, digest, read_json

OUT = DATA/'mixed_41'
SOURCE = 'sequences/sequence_L08.csv'
COMMON = 'sequences/common_anchors.csv'
FRAMES = 'metadata/frame_manifest.csv'
ROLES = ('train','val')
SEED = 42
GUARD = 750000  # 7.5 s at 100 kHz between raw signal windows of different roles.
TARGET = {'train':(1126,562),'val':(281,141)}


def require(condition,message):
    if not condition:
        raise ValueError(message)


def table(path):
    return pd.read_csv(path,keep_default_na=False,dtype={'history_qc':str},low_memory=False)


def inputs():
    refs = {k.replace(chr(92),'/'):v for k,v in read_json(DATA/'reports/checksums.json').items()}
    checks = {}
    for key in [FRAMES,COMMON]+[f'sequences/sequence_L{n:02}.csv' for n in (1,4,8,16)]:
        checks[key] = digest(DATA/key)
        require(checks[key]==refs['data/sequence_dataset_v4/'+key],'Changed input '+key)
    return checks


def frames():
    cols = 'frame_id seam_id segment_id ms timestamp a b label event_id valid frame_path crop_sha256'.split()
    f = pd.read_csv(DATA/FRAMES,usecols=cols,keep_default_na=False,low_memory=False)
    require(np.array_equal(f.frame_id,np.arange(len(f))),'Nonsequential frame IDs')
    return f


def rank(s):
    return hashlib.sha256(f'{SEED}|{s}'.encode()).hexdigest()


def components(x,f):
    # Use every event seen anywhere in a contributing segment, even before the first L8 anchor.
    parent = {key:key for key in sorted(x.segment_id.unique())}
    def root(a):
        while parent[a]!=a:
            a = parent[a]
        return a
    def link(a,b):
        a,b = sorted([root(a),root(b)])
        parent[b] = a
    relevant = f[f.segment_id.isin(parent) & f.event_id.ne('')]
    for _,g in relevant.groupby('event_id'):
        for seg in g.segment_id.unique():
            link(g.segment_id.iloc[0],seg)
    for _,g in x[x.label==1].groupby('seam_id'):
        a = f.a.to_numpy()[g['first']]
        b = f.b.to_numpy()[g.anchor]
        ids = g.segment_id.to_numpy()
        for i in np.flatnonzero(a[1:]-b[:-1]<GUARD):
            link(ids[i],ids[i+1])
    return x.segment_id.map({s:root(s) for s in parent})


def positive_split(x,groups):
    # Dynamic programming first within a weld and then across all welds.
    # Minimize deviation from 20% for both positive windows and represented events.
    p = x[x.label==1].assign(unit=groups)
    target = TARGET['val'][1]
    states = {0:(0.,())}
    for _,g in p.groupby('seam_id'):
        totals = g.groupby('unit').event_id.agg(['size','nunique'])
        windows,events = len(g),g.event_id.nunique()
        local = {(0,0):()}
        for unit in sorted(totals.index,key=rank):
            count,n = map(int,totals.loc[unit])
            for (w,e),ids in list(local.items()):
                if w+count<=target:
                    local.setdefault((w+count,e+n),ids+(unit,))
        options = {}
        for (w,e),units in local.items():
            if w==windows or (len(totals)>1 and not w):
                continue
            cost = (5*w-windows)**2/windows + (5*e-events)**2/events
            if w not in options or options[w][0]>cost:
                options[w] = cost,units
        nxt = {}
        for prev,(cost,used) in states.items():
            for w,(extra,units) in options.items():
                k = prev+w
                if k<=target and (k not in nxt or cost+extra<nxt[k][0]):
                    nxt[k] = cost+extra,used+units
        states = nxt
    require(target in states,'Cannot allocate complete positive segments')
    validation = set(states[target][1])
    roles = {s:('val' if s in validation else 'train') for s in p.unit.unique()}
    for _,g in x.groupby('seam_id'):
        free = sorted(set(groups.loc[g.index])-set(roles),key=rank)
        cutoff = max(1,round(len(free)/5))
        for i,s in enumerate(free):
            roles[s] = 'val' if i<cutoff else 'train'
    return groups.map(roles)


def distance(x,other,f):
    """Signed gap to nearest other-role window in raw 100 kHz samples, within weld."""
    out = pd.Series(2**50,index=x.index,dtype='int64')
    for seam,g in x.groupby('seam_id'):
        h = other[other.seam_id==seam].sort_values('anchor')
        if not len(h):
            continue
        a,b = f.a.to_numpy(),f.b.to_numpy()
        left,right = a[h['first']],b[h.anchor]
        start,stop = a[g['first']],b[g.anchor]
        i = np.searchsorted(left,start)
        prev = np.r_[-2**50,right][i]
        following = np.r_[left,2**50][i]
        out.loc[g.index] = np.minimum(start-prev,following-stop)
    return out


def allocate(sizes,total):
    # Minimum one per nonempty group; distribute the rest by largest remainder.
    free = total-len(sizes)
    capacity = sizes-1
    require(0<=free<=capacity.sum(),'Exhausted sample pool')
    if free==0:
        return sizes*0+1
    whole = 1+capacity*free//capacity.sum()
    order = (capacity*free%capacity.sum()).sort_values(ascending=False,kind='mergesort')
    whole.loc[order.index[:int(total-whole.sum())]] += 1
    return whole


def choose(x,f):
    groups = components(x,f)
    role = positive_split(x,groups)
    neg = x[x.label==0]
    positive = {r:x[(role==r)&(x.label==1)] for r in ROLES}
    result = {}
    for r in ROLES:
        normal = neg[role.loc[neg.index]==r]
        other = positive['val'] if r=='train' else result['train']
        normal = normal[distance(normal,other,f)>=GUARD]
        quotas = allocate(neg.groupby('seam_id').size(),TARGET[r][0])
        pieces = [positive[r]]
        for seam,n in quotas.items():
            pool = normal[normal.seam_id==seam]
            require(len(pool)>=n,f'Insufficient eligible samples for {r} {seam} ({len(pool)}/{n})')
            phases = allocate(pool.groupby('phase').size(),n)
            for phase,count in phases.items():
                part = pool[pool.phase==phase]
                ids = part.sample_id.map(rank).sort_values().index[:count]
                pieces.append(part.loc[ids])
        result[r] = pd.concat(pieces).sort_values('anchor').reset_index(drop=True)
    return result


def stats(r,x):
    return dict(role=r,windows=len(x),normal=int((x.label==0).sum()),undercut=int(x.label.sum()),
                seams=x.seam_id.nunique(),events=x.loc[x.label==1,'event_id'].nunique(),
                segments=x.segment_id.nunique())


def validate(src,sets,f):
    require(set(sets)==set(ROLES) and src.seam_id.nunique()==15,'Wrong dataset')
    original = src.set_index('sample_id',drop=False)
    seen = {k:set() for k in ['sample_ids','frame_ids','segments','input_events','image_hashes']}
    gaps = []
    for role,x in sets.items():
        require(x.sample_id.is_unique and x.anchor.is_unique and x.anchor.is_monotonic_increasing,'Order')
        require(set(x.seam_id)==set(src.seam_id),'A weld is missing')
        require((int((x.label==0).sum()),int(x.label.sum()))==TARGET[role],'Class totals')
        pd.testing.assert_frame_equal(x,original.loc[x.sample_id].reset_index(drop=True),check_exact=True)
        idx = x['first'].to_numpy()[:,None]+np.arange(8)
        require(x.length.eq(8).all() and np.array_equal(idx[:,-1],x.anchor),'Wrong window length')
        require(f.valid.to_numpy()[idx].all(),'Invalid input frame')
        for key in ('seam_id','segment_id'):
            require((f[key].to_numpy()[idx]==x[key].to_numpy()[:,None]).all(),'Cross-boundary '+key)
        for key in ('label','event_id','timestamp'):
            require(np.array_equal(f[key].to_numpy()[idx[:,-1]],x[key]),'Anchor mismatch '+key)
        dt = np.diff(f.ms.to_numpy()[idx],axis=1)
        require(((dt>0)&(dt<=200)).all() and np.array_equal(dt.sum(1),x.span_ms),'Discontinuous input')
        gaps.append(dt.ravel())
        used = f.iloc[np.unique(idx)]
        for k,ids in dict(sample_ids=set(x.sample_id),frame_ids=set(used.frame_id),
                          segments=set(used.segment_id),input_events=set(used.event_id)-{''},
                          image_hashes=set(used.crop_sha256)).items():
            require(not seen[k].intersection(ids),'Overlap '+k)
            seen[k].update(ids)
    all_rows = pd.concat(sets.values())
    require(set(all_rows.loc[all_rows.label==1,'sample_id'])==set(src.loc[src.label==1,'sample_id']),
            'Positive window loss')
    minimum = int(distance(sets['val'],sets['train'],f).min())
    require(minimum>=GUARD,'Insufficient time separation')
    return dict(overlap={k:0 for k in seen},shared_welds=15,unique_frames=len(seen['frame_ids']),
                checked_windows=len(all_rows),checked_frame_pairs=sum(len(z) for z in gaps),
                min_dt_ms=int(np.min(np.concatenate(gaps))),max_dt_ms=int(np.max(np.concatenate(gaps))),
                min_cross_role_signal_gap_s=minimum/1e5,all_positives_retained=True)


def export(folder):
    hashes = inputs()
    src = table(DATA/SOURCE)
    require(len(src)==58892 and src.label.sum()==703 and src.anchor.is_monotonic_increasing,'V4 source mismatch')
    f = frames()
    sets = choose(src,f)
    def save(name,x):
        path = folder/(name+'.csv')
        x.to_csv(path,index=False,encoding='utf-8-sig')
        return table(path)
    sets = {r:save(r,x) for r,x in sets.items()}
    summary = pd.DataFrame([stats(r,x) for r,x in sets.items()])
    save('summary',summary)
    save('by_weld',pd.DataFrame([dict(seam_id=s,**stats(r,g)) for r,x in sets.items()
                                  for s,g in x.groupby('seam_id')]))
    common = set(table(DATA/COMMON).frame_id)
    save('common_summary',pd.DataFrame([stats(r,x[x.anchor.isin(common)]) for r,x in sets.items()]))
    audit = dict(protocol='mixed_41_L8',seed=SEED,source_sha256=hashes,
                 sha256={p.name:digest(p) for p in folder.glob('*.csv')},**validate(src,sets,f))
    (folder/'validation.json').write_text(json.dumps(audit,sort_keys=True,indent=2),encoding='utf8')
    print(summary.to_string(index=False),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    args = parser.parse_args()
    if args.verify:
        require(OUT.is_dir(),'Missing output')
    with TemporaryDirectory(dir=DATA,prefix='tmp_mixed_') as name:
        folder = Path(name)
        export(folder)
        if OUT.exists():
            for p in folder.iterdir():
                require(digest(p)==digest(OUT/p.name),'Output drift '+p.name)
            print('Verified',OUT)
        else:
            folder.rename(OUT)
            print('Created',OUT)


if __name__=='__main__':
    main()
