"""Recompute all metrics from saved full-precision scores. Each AUC cell uses
positive frames of weld i against negative frames of weld j within ONE fitted model.
Ties count 1/2. No comparisons between different test folds."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
O=Path(__file__).resolve().parent
T=O/'tables'; T.mkdir(exist_ok=True)
def load(name):return pd.read_csv(O/'source'/f'{name}.csv',float_precision='round_trip')
x=load('predictions')
v2=load('reference_v2').set_index(['seed','group'])
v3=load('reference_v3').set_index('fold')
stats=[]; cells=[]; diag=[]; ids=[]
for (protocol,run,m),g in x.groupby(['protocol','run','model']):
    assert g.sample_id.is_unique and (g.predicted==g.p_undercut.ge(g.threshold)).all()
    p=g.p_undercut; y=g.y
    key=dict(protocol=protocol,run=run,model=m)
    groups=list(g.groupby('seam_id',sort=True))
    local=[]
    for i,(wi,a) in enumerate(groups):
        if m=='M2' and protocol=='V3':
            ids.append(dict(fold=run,code=f'{run}{chr(65+i)}',weld=wi,n=len(a),positive=a.y.sum(),negative=len(a)-a.y.sum()))
        for j,(wj,b) in enumerate(groups):
            pos=a.p_undercut[a.y==1].to_numpy()[:,None]
            neg=b.p_undercut[b.y==0].to_numpy()[None,:]
            n=pos.size*neg.size
            win=(pos>neg).sum()+0.5*(pos==neg).sum()
            local.append(dict(**key,i=i,j=j,weld_pos=wi,weld_neg=wj,pairs=n,wins=win,auc=win/n if n else np.nan))
    cells+=local
    a=pd.DataFrame(local); w=a[a.i==a.j]; b=a[a.i!=a.j]
    def score(t):return t.wins.sum()/t.pairs.sum()
    r=dict(**key,frames=len(g),positive=y.sum(),ap=average_precision_score(y,p),overall=score(a),
        within=score(w),across=score(b),macro=w.auc.mean(),pairs=a.pairs.sum(),within_pairs=w.pairs.sum(),
        across_share=b.pairs.sum()/a.pairs.sum(),tp=(y*g.predicted).sum(),fp=((1-y)*g.predicted).sum())
    assert r['pairs']==y.sum()*(1-y).sum()
    np.testing.assert_allclose(r['overall'],roc_auc_score(y,p),atol=1e-12)
    np.testing.assert_allclose(r['overall'],r['within']*(1-r['across_share'])+r['across']*r['across_share'],atol=1e-12)
    if protocol=='V3':
        ref=v3.loc[run,[m+'_'+k for k in ('ap','auc','within_auc','across_auc','tp','fp')]].astype(float)
        np.testing.assert_allclose([r[k] for k in ('ap','overall','within','across','tp','fp')],ref,atol=1e-10)
        if m=='M2':
            for h in ['H2','H3']:
                diag.append(dict(fold=run,action=h,flips=(g[h].ge(g.threshold)!=g.predicted).sum(),delta_ap=average_precision_score(y,g[h])-r['ap']))
    else:
        np.testing.assert_allclose([r['ap'],r['overall'],r['within']],v2.loc[(run,m),['ap','auc','within_auc']].astype(float),atol=1e-10)
    stats.append(r)
s=pd.DataFrame(stats); c=pd.DataFrame(cells)
folds=s[s.protocol=='V3']; f=folds[folds.model=='M2']
q=c[(c.protocol=='V3')&(c.i==c.j)]
weld=q.pivot(index=['run','weld_pos'],columns='model',values='auc')
paired=s.pivot(index=['protocol','run'],columns='model',values=['ap','overall','within','tp','fp'])
delta=paired.xs('M2',axis=1,level=1)-paired.xs('M1',axis=1,level=1)
mean=s.groupby(['protocol','model']).mean(numeric_only=True).drop(columns='run')
for name,df in [('by_run',s),('matrix',c),('weld_key',pd.DataFrame(ids)),('per_weld',weld.reset_index()),('deltas',delta.reset_index()),('perturbations',pd.DataFrame(diag)),('means',mean.reset_index())]:
    df.to_csv(T/f'{name}.csv',index=False)
print(mean.round(6).to_string());print(f.round(5).to_string(index=False))
print('M2 overall > within:',(f.overall>f.within).sum(),'mean gap:',(f.overall-f.within).mean())
print('M2 eligible weld counts, equal-weld means, M2 improved',weld.count().to_dict(),weld.mean().to_dict(),(weld.M2>weld.M1).sum())
print('M2 all pairs / within',f.pairs.sum(),f.within_pairs.sum())
print('fold weighted by pair count, not primary')
for m in ['M1','M2']:
    a=c[(c.protocol=='V3')&(c.model==m)]
    print(m,score(a),score(a[a.i==a.j]),score(a[a.i!=a.j]))
print(delta.to_string());print('diagnostic',pd.DataFrame(diag).groupby('action').agg({'flips':'sum','delta_ap':'mean'}))
print('AP difference original bootstrap, 2.5th and 97.5th percentiles',load('bootstrap').delta_ap.quantile([.025,.975]).to_list())
print(c[(c.protocol=='V3')&(c.model=='M2')&(c.run==2)].round(5).to_string(index=False))
print('V3 count',folds.groupby('model')[['tp','fp']].sum())

