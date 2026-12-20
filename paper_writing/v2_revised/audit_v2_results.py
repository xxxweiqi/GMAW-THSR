"""Rebuild numerical source tables from local V2 files. No training or model selection."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,f1_score,confusion_matrix
out=Path(__file__).resolve().parent/'source_data'
root=out.parents[2]
d=root/'data/thermal_v2/mixed_42'
r=d/'run_602800d60a8f64ea_1eeda668_imagenet'
t=root/'data_inventory/figures/Thermal_MBGN_V2/tables'
read=lambda p:pd.read_csv(p,encoding='utf-8-sig',float_precision='round_trip')
js=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
def save(df,name): df.to_csv(out/(name+'.csv'),index=False,float_format='%.12g')
def same(a,b): np.testing.assert_allclose(a,b,atol=1e-8,rtol=0)
cfg=js(r/'protocol.json')
assert cfg['mixed'] and cfg['split_seed']==42 and js(r/'complete.json')['runs']==9
assert hashlib.sha256((d/'training_manifest.csv').read_bytes()).hexdigest()==cfg['data_hash']
f=read(d/'training_manifest.csv')
assert f.sample_id.nunique()==f.sha256.nunique()==len(f)==2100 and (f.b-f.a).eq(10000).all()
test=f[f.split=='test'].reset_index(drop=True)
assert len(test)==370
print(f.groupby(['split','label']).size(),f[['width','height']].median(),f.touches_edge.sum(),f.added.sum())
train=f[f.split=='train']
near=f[f.split!='train'].copy()
near['gap']=[np.min(np.abs(train[train.seam_id==w].b-b))/100 for w,b in zip(near.seam_id,near.b)]
g=near[near.split=='test'].reset_index(drop=True)
assert g.sample_id.equals(test.sample_id)
print(near[near.gap<100].groupby(['label','split']).size(),g.groupby('label').gap.median(),g[g.gap>1500].label.value_counts())
save(g.groupby(['label','gap']).size().reset_index(name='count'),'gaps')
save(pd.crosstab(f.seam_id,f.label).reset_index(),'composition')
save(pd.crosstab(f.split,f.label).loc[['train','val','test']].reset_index(),'split')
stats=read(t/'05_runs.csv').set_index(['model','seed'])
sens=read(t/'08_sensitivity.csv').set_index(['model','seed','subset'])
rows=[];by=[];logs=[]
for model,seed in cfg['jobs']:
    p=r/f'{model}_{seed}'
    s=stats.loc[model,seed]
    h=read(p/'history.csv')
    assert h.val_loss.idxmin()+1==s.selected and len(h)==s.epochs
    logs.append(h[['epoch','train_loss','val_loss','ap']].assign(model=model,seed=seed,selected=h.epoch==s.selected))
    th=js(p/'threshold.json')['threshold']
    same(th,s.threshold)
    a=read(p/'predictions_test.csv')
    assert a.sample_id.equals(test.sample_id) and a.seam_id.equals(test.seam_id)
    assert (a.y==(test.label=='Undercut')).all() and (a.predicted==(a.p_undercut>=th)).all()
    for sub,b in [('all',a),('no_short_overlap',a[g.gap>=100])]:
        vals=[];weights=[]
        for key,x in b.groupby('seam_id'):
            tn,fp,fn,tp=confusion_matrix(x.y,x.predicted,labels=[0,1]).ravel()
            m=(tn+fp)*(fn+tp)
            auc=roc_auc_score(x.y,x.p_undercut) if m else np.nan
            if m: vals.append(auc);weights.append(m)
            if sub=='all': by.append([key,model,seed,tn+fp,tp+fn,m,auc,fp/(tn+fp),tp/(tp+fn) if tp+fn else np.nan])
        tn,fp,fn,tp=confusion_matrix(b.y,b.predicted,labels=[0,1]).ravel()
        if sub=='all':same([tn,fp,fn,tp],s[['TN','FP','FN','TP']].to_numpy(float))
        n=(tn+fp)*(tp+fn); k=sum(weights)
        auc=roc_auc_score(b.y,b.p_undercut);within=np.average(vals,weights=weights)
        v=dict(ap=average_precision_score(b.y,b.p_undercut),auc=auc,within_auc=within,
               macro_f1=f1_score(b.y,b.predicted,average='macro'),precision=tp/(tp+fp),recall=tp/(tp+fn),accuracy=(tn+tp)/len(b))
        for key,value in v.items():same(value,sens.loc[(model,seed,sub),key])
        rows.append(dict(subset=sub,model=model,seed=seed,n=len(b),positive=tp+fn,**v,between=(auc*n-within*k)/(n-k),
                         equal=np.mean(vals),pairs=k,fpr=fp/(fp+tn),tn=tn,fp=fp,fn=fn,tp=tp,cutoff=th,stop=len(h),best=int(s.selected)))
a=pd.DataFrame(rows);save(a,'runs')
logs=pd.concat(logs);save(logs,'history')
print(logs[logs.selected].groupby('model').mean(numeric_only=True),logs.groupby(['model','seed']).tail(1).groupby('model').mean(numeric_only=True))
w=pd.DataFrame(by,columns=['weld','model','seed','normal','undercut','pairs','auc','fpr','recall'])
save(w,'by_weld')
z=w.groupby(['weld','normal','undercut','pairs','model']).auc.mean().unstack().dropna().reset_index().sort_values('pairs',ascending=False)
z['delta']=z.M2-z.M1
z['omit']=(sum(z.pairs*z.delta)-z.pairs*z.delta)/(z.pairs.sum()-z.pairs)
save(z,'influence')
print(z.to_string(index=False))
for name,b in a.groupby('subset'):
    print(name,b.groupby('model').mean(numeric_only=True).T)
    q=b.set_index(['model','seed']).select_dtypes('number')
    print((q.loc['M2']-q.loc['M1'])[['ap','macro_f1','within_auc','tp','fp']])
power=read(t/'09_training_power.csv')
assert len(power)==1303 and set(power.sample_id)==set(train.sample_id)
raw=power.filter(like='heat_')
res=raw-raw.groupby(power.seam_id).transform('mean')
frac=1-res.pow(2).sum()/(raw-raw.mean()).pow(2).sum()
same(frac,read(t/'09_variance.csv').between_weld_fraction)
for m,name in [(raw,'raw'),(res,'centred')]:
    save(m.corr().reset_index(),'correlation_'+name)
save(frac.rename('share').reset_index(),'variance')
print('Checked nine runs and both evaluation sets.')
