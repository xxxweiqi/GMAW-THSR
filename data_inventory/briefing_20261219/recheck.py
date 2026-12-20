"""Recheck saved scores only. Run from any folder with pandas, numpy, scikit-learn."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score as auc, average_precision_score as ap, f1_score

out=Path(__file__).resolve().parent
data=out.parents[1]/'data'
def read(path):
    return pd.read_csv(path,encoding='utf-8-sig',float_precision='round_trip')
def cfg(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))
rows=[]
def score(protocol,m,seed,x,thr=None):
    y=x.y.to_numpy()
    p=x.p_undercut.to_numpy()
    assert x.sample_id.is_unique and np.isfinite(p).all()
    pairs=[]; within=[]
    for _,z in x.groupby('seam_id'):
        n=int(z.y.sum())*int((1-z.y).sum())
        if n:
            pairs.append(n)
            within.append(auc(z.y,z.p_undercut))
    total=int(y.sum()*(1-y).sum())
    d=dict(protocol=protocol,model=m,seed=seed,n=len(x),pos=int(y.sum()),welds=x.seam_id.nunique(),
        eligible=len(pairs),AP=ap(y,p),AUROC=auc(y,p),pairs=total,same_pairs=sum(pairs),
        same_auc=np.average(within,weights=pairs),macro_auc=np.mean(within))
    d['cross_auc']=(total*d['AUROC']-sum(pairs)*d['same_auc'])/(total-sum(pairs))
    if thr is not None:
        pred=(p>=thr).astype(int)
        if 'predicted' in x: assert np.array_equal(pred,x.predicted)
        d.update(macro_f1=f1_score(y,pred,average='macro'),TP=int(pred@y),FP=int(pred@(1-y)))
    rows.append(d)
    return d

def check(file,ref):
    x=read(file).set_index('sample_id')
    assert set(x.index)==set(ref.sample_id) and len(ref)==len(x)
    x=x.loc[ref.sample_id].reset_index()
    assert np.array_equal(x.seam_id,ref.seam_id) and np.array_equal(x.y,ref.label.eq('Undercut'))
    return x

def prior(name,tr,te):
    score(name,'weld_rate',0,te.assign(p_undercut=te.seam_id.map(tr.groupby('seam_id').y.mean())))
v2=data/'thermal_v2/mixed_42'
run=v2/'run_602800d60a8f64ea_1eeda668_imagenet'
f=read(v2/'training_manifest.csv')
assert len(f)==f.sample_id.nunique()==2100 and f.groupby('split').seam_id.nunique().eq(15).all()
test=f.query("split=='test'").reset_index(drop=True)
tr=f.query("split=='train'")
prior('V2',tr.assign(y=tr.label.eq('Undercut')),test.assign(y=test.label.eq('Undercut')))
assert (f.b-f.a).eq(10000).all()
clean=np.array([min(abs(tr.b[tr.seam_id==r.seam_id]-r.b))>=10000 for r in test.itertuples()])
assert clean.sum()==342
for rec in read(run/'summary.csv').itertuples():
    folder=run/f'{rec.group}_{rec.seed}'
    if rec.group in ('M1','M2'):assert cfg(folder/'config.json')['trainable']==13091814
    x=check(folder/'predictions_test.csv',test)
    thr=cfg(folder/'threshold.json')
    assert thr['split']=='val'
    d=score('V2',rec.group,rec.seed,x,thr['threshold'])
    np.testing.assert_allclose([rec.ap,rec.auc,rec.within_auc,rec.macro_f1],[d['AP'],d['AUROC'],d['same_auc'],d['macro_f1']],atol=1e-8)
    score('V2_clean_short',rec.group,rec.seed,x[clean],thr['threshold'])
v3=data/'thermal_v3/V3_2bbc2b3d7d8d'
v2cfg,v3cfg=cfg(run/'protocol.json'),cfg(v3/'protocol.json')
assert all(v2cfg['files'][k]==v3cfg['files'][k] for k in ['engine_v2.py','inputs.py','model.py'])
assert v2cfg['weights_sha256']==v3cfg['weight_hash']
sp=read(v3/'split.csv')
keys=['seam_id','label','a','b']
pd.testing.assert_frame_equal(f.set_index('sample_id')[keys].sort_index(),sp.set_index('sample_id')[keys].sort_index())
assert (sp.filter(regex='^fold_').eq('test').sum(axis=1)==1).all()
for fold in (1,2):
    name=f'V3_F{fold}'
    col=f'fold_{fold}'
    assert sp.groupby('seam_id')[col].nunique().eq(1).all()
    assert sp.groupby(col).seam_id.nunique().to_dict()=={'train':9,'val':3,'test':3}
    t=sp[sp[col]=='test'].reset_index(drop=True)
    for m in ('M1','M2','M0','M3'):
        folder=v3/f'fold{fold}_{m}_42'
        if not (folder/'complete.json').exists():
            assert m in ('M0','M3') and fold==2
            continue
        config=cfg(folder/'config.json')
        if m in ('M1','M2'):
            assert config['normalization']['feature']==m and config['trainable']==13091814
        th=cfg(folder/'threshold.json')
        assert th['split']=='val'
        x=check(folder/'predictions_test.csv',t)
        d=score(name,m,42,x,th['threshold'])
        r=cfg(folder/'metrics.json')
        np.testing.assert_allclose([r['ap'],r['auc'],r['within_auc'],r['macro_f1']],[d['AP'],d['AUROC'],d['same_auc'],d['macro_f1']],atol=1e-8)
        if m=='M2':
            for a in ['H2','H3']:
                z=check(folder/f'diagnostic_{a}.csv',t)
                d=score(name,'M2_'+a,42,z,th['threshold'])
                d['flips_vs_M2']=int((x.predicted!=z.predicted).sum())
                d['mean_abs_dp']=np.mean(abs(x.p_undercut-z.p_undercut))
v1=data/'v1_b2_b3_cv5/run_20261219_174643_205820'
a=read(v1/'oof_B2.csv')
b=read(v1/'oof_B3.csv')
pd.testing.assert_frame_equal(a.drop(columns='p_undercut'),b.drop(columns='p_undercut'))
assert len(a)==a.sample_id.nunique()==1375 and a.groupby('seam_id').fold.nunique().eq(1).all()
for m,x in [('B2',a),('B3',b)]:
    for fold,z in x.groupby('fold'):
        score('V1_F'+str(fold),m,41+fold,z.rename(columns={'label':'y'}),.5)
v4=data/'thermal_v4/diagnostics/run_20261218_230734_647895/overfit'
tr,te=[read(v4/(s+'_windows.csv')).rename(columns={'label':'y','best_p':'p_undercut'}) for s in ['train','val']]
assert set(tr.seam_id)==set(te.seam_id) and set(tr.sample_id).isdisjoint(te.sample_id)
prior('V4_val',tr,te)
score('V4_val','E6',42,te,.5)
old=data/'mbgn_analysis/suite_20261214_135206_496844'
z=read(old/'fragmentation.csv').query("split=='test'")
assert len(z)==21 and (z.visible_frames==0).sum()==5
z=z[z.visible_frames>0]
assert (len(z),z.islands.sum(),z.consecutive_index_breaks.sum(),z.skipped_index_breaks.sum())==(16,53,37,0)
print('Label replay',2*16/(16+53))
post=read(old/'posthoc_adjacency.csv')
np.testing.assert_allclose(post.f1,2*post.tp/(2*post.tp+post.fp+post.fn))
print(post.groupby('model')[['original_f1','f1']].mean())
result=pd.DataFrame(rows)
result.to_csv(out/'metrics.csv',index=False,float_format='%.10f',encoding='utf-8-sig')
for p in ['V2','V2_clean_short','V3_F1','V3_F2']:
    tmp=result[result.protocol==p].set_index(['model','seed']).select_dtypes('number')
    print(p, (tmp.loc['M2']-tmp.loc['M1'])[['AP','macro_f1','TP','FP']].to_string())
print(result.groupby(['protocol','model'],sort=False)[['n','pos','AP','AUROC','same_auc','macro_auc','macro_f1','TP','FP','same_pairs','pairs','flips_vs_M2']].mean().round(6).to_string())

