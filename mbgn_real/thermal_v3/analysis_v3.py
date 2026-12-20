"""Paired, equal-fold AP with a conditional weld-cluster bootstrap. CPU only."""
from pathlib import Path
import csv,json,sys
from itertools import combinations_with_replacement
import numpy as np
from sklearn.metrics import average_precision_score

def load(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def write(p,rows):
    if not rows:
        return
    t=p.with_suffix('.partial')
    with t.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    t.replace(p)

def draws(seam,y,fold,reps=5000):
    names,inv=np.unique(seam,return_inverse=True)
    assert len(names)==3
    rng=np.random.default_rng(20261215+fold)
    # Resample three welds with replacement in each fixed test fold. Skip no-positive draws.
    ok=np.bincount(inv,weights=y)>0
    choices=np.array([q for q in __import__('itertools').product(range(3),repeat=3) if ok[list(q)].any()])
    picks=choices[rng.integers(len(choices),size=reps)]
    counts=np.stack([(picks==i).sum(1) for i in range(3)],axis=1)
    unique,idx=np.unique(counts,axis=0,return_inverse=True)
    return unique[:,inv],idx

def report(run):
    records=load(run/'summary.csv')
    metrics=['ap','within_auc','macro_f1','auc','precision','recall','fpr']
    by={}
    for row in records:
        by.setdefault(row['group'],{})[int(row['fold']),int(row['seed'])]=row
    out=[]
    for g,rr in by.items():
        vals=np.array([[float(r[m]) for m in metrics] for r in rr.values()])
        out.append(dict(group=g,runs=len(rr),folds=len({f for f,s in rr}),
                        **{m:float(v) for m,v in zip(metrics,vals.mean(0))},
                        ap_run_sd=float(vals[:,0].std(ddof=1)) if len(vals)>1 else ''))
    write(run/'means.csv',out)
    diff,local,results=[],[],[]
    cache={}
    def predictions(g,f,s):
        if (g,f,s) not in cache:
            path=run/('fold%d_%s_%d'%(f,g,s))
            p=load(path/'predictions_test.csv')
            ids=[r['sample_id'] for r in p]
            y=np.array([int(r['y']) for r in p])
            z=np.array([float(r['p_undercut']) for r in p])
            w,ix=draws([r['seam_id'] for r in p],y,f)
            ap=np.array([average_precision_score(y[a>0],z[a>0],sample_weight=a[a>0]) for a in w])[ix]
            per={a['seam']:a for a in load(path/'per_seam.csv')}
            cache[g,f,s]=(ids,y,ap,per)
        return cache[g,f,s]
    if 'M2' not in by:
        return
    for g in by:
        if g=='M2':
            continue
        common=sorted(set(by['M2']) & set(by[g]))
        if not common:
            continue
        ds,sim=[],[]
        for f,s in common:
            a,b=by['M2'][f,s],by[g][f,s]
            delta={k:float(a[k])-float(b[k]) for k in metrics}
            diff.append(dict(control=g,fold=f,seed=s,**delta))
            ds.append(list(delta.values()))
            ia,ya,aa,sa=predictions('M2',f,s)
            ib,yb,ab,sb=predictions(g,f,s)
            if ia!=ib or not np.array_equal(ya,yb):
                raise ValueError('Unpaired test data')
            sim.append(aa-ab)
            for seam in sorted(sa):
                local.append(dict(control=g,fold=f,seed=s,seam=seam,
                    **{k:(float(sa[seam][k])-float(sb[seam][k]) if sa[seam][k] and sb[seam][k] else '')
                       for k in ('auc','ap','fpr')}))
        all_folds=set(f for f,s in common)==set(range(1,6))
        balanced=all_folds and len(common)==5*len(set(s for f,s in common))
        lo,hi=np.percentile(np.mean(sim,axis=0),[2.5,97.5]) if balanced else ('','')
        results.append(dict(contrast='M2 - '+g,runs=len(common),balanced_five_folds=balanced,
                            **dict(zip(metrics,np.mean(ds,axis=0))),ap_lower=lo,ap_upper=hi))
    write(run/'paired_runs.csv',diff)
    write(run/'paired_welds.csv',local)
    write(run/'paired_summary.csv',results)

if __name__=='__main__':
    report(Path(sys.argv[1]))
