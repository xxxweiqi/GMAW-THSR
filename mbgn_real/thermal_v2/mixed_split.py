"""Label-stratified frame split across all welds. Keep the verified cache order."""
from pathlib import Path
from collections import Counter
from bisect import bisect_left
import csv,hashlib,json
import numpy as np

DATA=Path(__file__).absolute().parents[2]/'data/thermal_v2'
SOURCE=DATA/'training_manifest.csv'
OUT=DATA/'mixed_42'
PAIRS=OUT/'training_manifest.csv'
SEED=42
SIZES={'train':1303,'val':427,'test':370}
DATE='2026-12-15'

def read_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,rs):
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)
    tmp.replace(p)

def assignments(rows):
    n=len(rows)
    assert n==sum(SIZES.values())==len({r['sample_id'] for r in rows})
    assert {r['label'] for r in rows}=={'Normal','Undercut'}
    # Largest remainder allocation keeps the exact total of each class.
    pos=sum(r['label']=='Undercut' for r in rows)
    counts={s:pos*k//n for s,k in SIZES.items()}
    for s in sorted(SIZES,key=lambda s:-(pos*SIZES[s]%n))[:pos-sum(counts.values())]:
        counts[s]+=1
    rng=np.random.RandomState(SEED)
    group={}
    for label in ('Normal','Undercut'):
        keys=sorted(r['sample_id'] for r in rows if r['label']==label)
        rng.shuffle(keys)
        i=0
        for s,k in SIZES.items():
            m=counts[s] if label=='Undercut' else k-counts[s]
            group.update({key:s for key in keys[i:i+m]})
            i+=m
        assert i==len(keys)
    return [dict(r,split=group[r['sample_id']]) for r in rows]

def validate():
    base=read_csv(SOURCE)
    rows=read_csv(PAIRS)
    cfg=json.loads((OUT/'protocol.json').read_text('utf8'))
    if (cfg['source_sha256']!=sha(SOURCE) or cfg['manifest_sha256']!=sha(PAIRS)
        or cfg['seed']!=SEED or rows!=assignments(base)):
        raise ValueError('Mixed assignments or cached input order differ from the frozen split.')
    return rows,cfg

def generate():
    status=json.loads((DATA/'stage.json').read_text('utf8'))
    if status['phase']!='ready' or status['manifest']!=sha(SOURCE):
        raise ValueError('Verify V2 inputs before splitting')
    base=read_csv(SOURCE)
    rows=assignments(base)
    assert len({r['sha256'] for r in rows})==len({r['source_sha256'] for r in rows})==len(rows)
    seams=sorted({r['seam_id'] for r in rows})
    assert len(seams)==15
    OUT.mkdir(parents=True,exist_ok=True)
    save(PAIRS,rows)
    summary={}
    for s,k in SIZES.items():
        group=[r for r in rows if r['split']==s]
        assert len(group)==k and {r['seam_id'] for r in group}==set(seams)
        save(OUT/(s+'.csv'),group)
        summary[s]=dict(n=k,**Counter(r['label'] for r in group),welds=len(seams),
                        low_score=sum(float(r['confidence'])<.25 for r in group))
    save(OUT/'low_train.csv',[r for r in rows if r['split']=='train' and float(r['confidence'])<.25])
    by_seam=[];near=[]
    for seam in seams:
        subset=[r for r in rows if r['seam_id']==seam]
        counts=Counter((r['split'],r['label']) for r in subset)
        row=dict(seam_id=seam,total=len(subset))
        for s in SIZES:
            row[s]=sum(r['split']==s for r in subset)
            for c in ('Normal','Undercut'):row[s+'_'+c]=counts[s,c]
        by_seam.append(row)
        train=sorted((int(r['b']),r['sample_id']) for r in subset if r['split']=='train')
        for r in subset:
            if r['split']=='train':continue
            b=int(r['b'])
            j=bisect_left(train,(b,''))
            loc,key=min(train[max(j-1,0):j+1],key=lambda p:abs(p[0]-b))
            gap=abs(loc-b)
            near.append(dict(sample_id=r['sample_id'],seam_id=seam,split=r['split'],
                nearest_train_id=key,delta_ms=gap/100,shared_short_window_points=max(0,10000-gap)))
    save(OUT/'by_weld.csv',by_seam)
    save(OUT/'nearest_train.csv',near)
    for s in ('val','test'):
        g=[t for t in near if t['split']==s]
        summary[s].update(shared_100ms=sum(t['shared_short_window_points']>0 for t in g),
            within_1500ms=sum(t['delta_ms']<=1500 for t in g),
            median_nearest_ms=float(np.median([t['delta_ms'] for t in g])))
    cfg=dict(method='pooled frames, stratified by binary label',seed=SEED,split_date=DATE,
        shuffle='NumPy RandomState MT19937; sorted sample IDs, Normal then Undercut; largest remainder quotas',
        source_sha256=sha(SOURCE),manifest_sha256=sha(PAIRS),summary=summary,
        reassigned=sum(a['split']!=b['split'] for a,b in zip(base,rows)))
    (OUT/'protocol.json').write_text(json.dumps(cfg,indent=2),encoding='utf8')
    validate()
    print(json.dumps(cfg,indent=2))
if __name__=='__main__':generate()
