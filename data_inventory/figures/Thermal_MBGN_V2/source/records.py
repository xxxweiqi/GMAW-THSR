"""Reconstruct figures from the archived mixed-42 V2 run. No model fitting."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score,roc_auc_score,accuracy_score,
    f1_score,precision_score,recall_score,confusion_matrix,precision_recall_curve,roc_curve)
BASE=Path(__file__).absolute().parents[1]
ROOT=BASE.parents[2]
D=ROOT/'data/thermal_v2/mixed_42'
R=D/'run_602800d60a8f64ea_1eeda668_imagenet'
TAB=BASE/'tables'
TAB.mkdir(exist_ok=True)
def csv(p):return pd.read_csv(p,encoding='utf-8-sig',float_precision='round_trip')
def js(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(df,name):
    df.to_csv(TAB/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.10g')
def check(condition,what):
    if not condition:raise RuntimeError(what)
cfg=js(R/'protocol.json')
check(cfg['mixed'] and cfg['split_seed']==42 and js(R/'complete.json')['runs']==9,'Run')
check(cfg['data_hash']==digest(D/'training_manifest.csv'),'Manifest')
for file,h in cfg['files'].items():
    if file=='manifest':continue
    p=ROOT/'mbgn_real/thermal_v2'/file
    if not p.exists():p=ROOT/'mbgn_real/thermal_mbgn'/file
    check(digest(p)==h,file)
models=['M0','M1','M2']
seeds=[42,17,73]
order=['train','val','test']
metrics=['ap','within_auc','auc','macro_f1','accuracy','precision','recall']
frame=csv(D/'training_manifest.csv')
split=csv(R/'split.csv')
for col in ['sample_id','seam_id','split','label','a','b','image_path']:
    check(frame[col].equals(split[col]),col)
check(len(frame)==frame.sample_id.nunique()==frame.sha256.nunique()==2100,'Duplicates')
check(frame.groupby('split').seam_id.nunique().eq(15).all(),'Seams')
check((frame.b-frame.a).eq(10000).all(),'Window')
seams=sorted(frame.seam_id.unique())
pairs=csv(D/'paired_inputs.csv')
check(frame.sample_id.equals(pairs.sample_id),'Pairing')
near=csv(D/'nearest_train.csv')
target=frame.query("split!='train'").merge(near,on=['sample_id','seam_id','split'],validate='1:1')
for sid,g in target.groupby('seam_id'):
    tr=frame[(frame.seam_id==sid)&(frame.split=='train')].b.to_numpy()
    gap=np.abs(g.b.to_numpy()[:,None]-tr).min(axis=1)
    check(np.array_equal(gap/100,g.delta_ms),'Nearest')
    check(np.array_equal(np.maximum(0,10000-gap),g.shared_short_window_points),'Overlap')
test=frame[frame.split=='test'].reset_index(drop=True)
val=frame[frame.split=='val'].reset_index(drop=True)
dtest=test[['sample_id']].merge(near,on='sample_id',validate='1:1')
subsets={'all':np.ones(len(test),bool),'no_short_overlap':dtest.delta_ms.to_numpy()>=100,
         'gap_gt_1.5s':dtest.delta_ms.to_numpy()>1500}
def recalc(y,p,t,s):
    z=(p>=t).astype(int)
    within=[];w=[]
    for key in np.unique(s):
        m=s==key;n=y[m].sum()
        if 0<n<m.sum():
            within.append(roc_auc_score(y[m],p[m]));w.append(n*(m.sum()-n))
    return dict(ap=average_precision_score(y,p),within_auc=np.average(within,weights=w),
                auc=roc_auc_score(y,p),macro_f1=f1_score(y,z,average='macro'),
                accuracy=accuracy_score(y,z),precision=precision_score(y,z),recall=recall_score(y,z))
scores=[];hist=[];detail=[];cm={};curves={};subs=[];predictions=[]
summary=csv(R/'summary.csv').set_index(['group','seed'])
verify=csv(R/'verified_means.csv').set_index('group')
for model in models:
    for seed in seeds:
        folder=R/f'{model}_{seed}'
        meta=js(folder/'config.json'); mt=js(folder/'metrics.json'); cutoff=js(folder/'threshold.json')
        check((folder/'complete.json').exists() and meta['protocol']['data_hash']==cfg['data_hash'],'Protocol')
        h=csv(folder/'history.csv')
        best=mt['best_epoch']
        check(h.epoch.tolist()==list(range(1,len(h)+1)) and h.val_loss.idxmin()+1==best==cutoff['epoch'],'Checkpoint')
        check(cutoff['split']=='val' and cutoff['threshold']==mt['threshold'],'Threshold')
        hist.append(h.assign(model=model,seed=seed,selected=h.epoch.eq(best)))
        for name,ix in [('val',val),('test',test)]:
            q=csv(folder/f'predictions_{name}.csv')
            check(q.sample_id.equals(ix.sample_id) and q.seam_id.equals(ix.seam_id),'Prediction IDs')
            y=q.y.to_numpy();p=q.p_undercut.to_numpy();z=q.predicted.to_numpy();t=mt['threshold']
            check(np.array_equal(y,ix.label=='Undercut') and np.array_equal(z,p>=t),'Labels')
            check(np.all((p>=0)&(p<=1)),'Score range')
            if name=='val':check(abs(f1_score(y,z,average='macro')-cutoff['validation']['macro_f1'])<1e-7,'Val F1')
        s=q.seam_id.to_numpy()
        predictions.append(q.assign(model=model,seed=seed))
        cm[model,seed]=confusion_matrix(y,z,labels=[0,1])
        check(cm[model,seed].ravel().tolist()==mt['cm'],'Confusion matrix')
        for name,mask in subsets.items():
            vals=recalc(y[mask],p[mask],t,s[mask])
            subs.append(dict(model=model,seed=seed,subset=name,n=mask.sum(),positive=y[mask].sum(),**vals))
            if name=='all':
                for k,v in vals.items():
                    check(abs(v-mt[k])<1e-7 and abs(v-summary.loc[(model,seed),k])<1e-7,k)
                scores.append(dict(model=model,seed=seed,parameters=meta['total'],trainable=meta['trainable'],
                    epochs=len(h),selected=best,threshold=t,**vals,**dict(zip(['TN','FP','FN','TP'],mt['cm']))))
        prec,rec,_=precision_recall_curve(y,p)
        fpr,tpr,_=roc_curve(y,p,drop_intermediate=False)
        curves[model,seed]=[(fpr,tpr),(rec,prec)]
        for key in seams:
            mask=s==key; n=mask.sum(); k=y[mask].sum()
            tn,fp,fn,tp=confusion_matrix(y[mask],z[mask],labels=[0,1]).ravel()
            detail.append(dict(model=model,seed=seed,seam=key,n=n,positive=k,negative=n-k,
                auc=roc_auc_score(y[mask],p[mask]) if 0<k<n else np.nan,
                recall=tp/k if k else np.nan,fpr=fp/(n-k) if k<n else np.nan,tn=tn,fp=fp,fn=fn,tp=tp))
scores=pd.DataFrame(scores)
hist=pd.concat(hist,ignore_index=True);detail=pd.DataFrame(detail);subs=pd.DataFrame(subs)
mean=scores.groupby('model')[metrics].mean();sd=scores.groupby('model')[metrics].std(ddof=1)
for k in metrics:
    check(np.allclose(mean[k],verify[k+'_mean'],atol=5.1e-7,rtol=0),'Mean '+k)
    check(np.allclose(sd[k],verify[k+'_sd'],atol=5.1e-7,rtol=0),'SD '+k)
check(len(hist)==110 and len(scores)==9,'Run coverage')
delta=scores[scores.model=='M2'].set_index('seed')[metrics]-scores[scores.model=='M1'].set_index('seed')[metrics]

dist=pd.crosstab(frame.split,frame.label).loc[order].copy()
dist['n']=dist.sum(axis=1);dist['undercut_fraction']=dist.Undercut/dist.n
dist['low_roi_score']=[(frame[frame.split==s].confidence<.25).sum() for s in order]
weld=pd.crosstab(frame.seam_id,frame.label)
weld['n']=weld.sum(axis=1)
weld=weld.join(pd.crosstab(frame.seam_id,frame.split)[order]).sort_values('n',ascending=False)
cuts=csv(D.parent/'selection_2166.csv').v2_excluded.fillna('included').value_counts()
train=pairs[pairs.split=='train']
taus=[150,350,750,1500]
thermal=train[[f'heat_{t}ms_kW' for t in taus]]
within=thermal-thermal.groupby(train.seam_id).transform('mean')
shares=1-within.var()/thermal.var()
exid=[]
for label in ('Normal','Undercut'):
    g=frame[(frame.split=='train')&(frame.seam_id=='LC0250125018')&(frame.label==label)].sort_values('camera_time')
    exid.append(g.iloc[len(g)//2].sample_id)
ex=frame.set_index('sample_id').loc[exid]
px=pairs.set_index('sample_id').loc[exid]
cache=D.parent/('samples_'+js(D.parent/'stage.json')['cache'])/'LC0250125018.npz'
check(digest(cache)==cache.with_suffix('.sha256').read_text().strip(),'Waveform data')
with np.load(cache,allow_pickle=False) as z:
    idx=[z['keys'].tolist().index(k) for k in exid]
    wave=z['signal'][idx].astype(float)*np.array([[400],[40]])
    exheat=z['history'][idx]*12
def export():
    write(dist.reset_index(),'01_split');write(weld.reset_index(),'01_welds')
    write(cuts.rename_axis('reason').reset_index(name='count'),'01_selection')
    write(px.drop(columns='crop_path').reset_index(),'02_examples')
    write(pd.concat([pd.DataFrame(dict(sample_id=k,relative_ms=(np.arange(r.a,r.b)-r.estimated_signal_s*1e5)/100,
         current_A=wave[j,0],voltage_V=wave[j,1])) for j,(k,r) in enumerate(ex.iterrows())]),'02_waveforms')
    write(scores[['model','parameters','trainable']].drop_duplicates(),'03_parameters')
    write(hist,'04_history');write(scores,'05_runs')
    write(mean.add_suffix('_mean').join(sd.add_suffix('_sd')).reset_index(),'05_means_sd')
    write(delta.reset_index(),'05_M2_minus_M1')
    write(pd.concat(predictions),'06_predictions')
    write(detail,'07_by_weld')
    write(subs,'08_sensitivity');write(near,'08_temporal_distance')
    write(thermal.corr().reset_index(),'09_correlation');write(within.corr().reset_index(),'09_within_correlation')
    write(shares.rename('between_weld_fraction').reset_index(),'09_variance')
    print('verified',len(hist),'epochs',len(scores),'runs')
    print(dist.to_string(),cuts.to_string(),sep='\n')
    print(delta.round(4).to_string())
    print(subs.groupby(['subset','model'])[['n','positive','ap','macro_f1','within_auc']].mean().round(4))
    print('range',hist[['train_loss','val_loss','ap','auc']].agg(['min','max']))
    print(thermal.corr().round(3),shares)
if __name__=='__main__':export()
