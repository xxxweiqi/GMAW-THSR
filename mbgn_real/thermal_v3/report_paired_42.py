"""CPU audit of the original V3 folds 1/2 plus the six paired jobs. Does not train."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score as auc,average_precision_score as ap,confusion_matrix,f1_score
from analysis_v3 import draws

root=Path(__file__).resolve().parents[2]/'data/thermal_v3'
src=root/'V3_2bbc2b3d7d8d'
base=root/'paired_42_20261219'
new=base/'runs'
read=lambda p:pd.read_csv(p,encoding='utf-8-sig',float_precision='round_trip')
js=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def equal(a,b):
    np.testing.assert_allclose(a,b,atol=1e-8,rtol=0)
def evaluate(x):
    y=x.y.to_numpy()
    z=x.p_undercut.to_numpy()
    a=x.predicted.to_numpy()
    nt,nf,fn,tp=[int(v) for v in confusion_matrix(y,a,labels=[0,1]).ravel()]
    pairs=int(y.sum()*(len(y)-y.sum()))
    return dict(n=len(y),positive=int(y.sum()),pairs=pairs,ap=ap(y,z) if pairs else np.nan,
                auc=auc(y,z) if pairs else np.nan,macro_f1=f1_score(y,a,average='macro',labels=[0,1],zero_division=0),
                precision=tp/max(1,tp+nf),recall=tp/(fn+tp) if fn+tp else np.nan,fpr=nf/(nt+nf),
                accuracy=(nt+tp)/len(y),tn=nt,fp=nf,fn=fn,tp=tp)
def cut(x):
    y=x.y.to_numpy()
    z=x.p_undercut.to_numpy()
    u=np.unique(z)
    a=np.unique(np.r_[0,0.5,1,(u[:-1]+u[1:])/2])
    yhat=z[None,:]>=a[:,None]
    tp=yhat[:,y==1].sum(1)
    tn=(~yhat[:,y==0]).sum(1)
    f=tp/(tp+len(y)-tn)+tn/(tn+len(y)-tp)
    return a[np.lexsort((np.abs(a-.5),-f))[0]]
def data_for(p,ref,t):
    x=read(p)
    assert x.sample_id.is_unique and np.array_equal(x.sample_id,ref.sample_id)
    assert np.array_equal(x.y,ref.label.eq('Undercut')) and np.array_equal(x.seam_id,ref.seam_id)
    assert x.p_undercut.between(0,1).all() and np.array_equal(x.predicted,x.p_undercut.ge(t))
    return x
def detail(x):
    a=evaluate(x)
    w=pd.DataFrame([dict(seam_id=s,**evaluate(z)) for s,z in x.groupby('seam_id')])
    n=w.pairs.sum()
    total=a['pairs']
    same=(w.auc*w.pairs).sum()/n
    a.update(within_auc=same,macro_weld_auc=w.auc.mean(),same_pairs=int(n),
             across_auc=(total*a['auc']-n*same)/(total-n),eligible=int((w.pairs>0).sum()))
    return a,w
def check_result(d,rec):
    for k in ('ap','auc','macro_f1','precision','recall','accuracy','fpr','within_auc'):
        if k in rec:equal(d[k],rec[k])
    assert [d[k] for k in ('tn','fp','fn','tp')]==rec['cm']
def boot(x,f):
    w,idx=draws(x.seam_id.to_numpy(),x.y.to_numpy(),f,5000)
    y=x.y.to_numpy()
    z=x.p_undercut.to_numpy()
    return np.array([ap(y[a>0],z[a>0],sample_weight=a[a>0]) for a in w])[idx.reshape(-1)]
def audit(folds):
    p=js(src/'protocol.json')
    assert p==js(new/'protocol.json') and sha(src/'split.csv')==sha(new/'split.csv')
    jobs=[(i,m,42) for i in (3,4,5) for m in ('M2','M1')]
    assert [tuple(j) for j in js(new/'execution.json')['jobs']]==jobs
    sp=read(src/'split.csv')
    assert len(sp)==sp.sample_id.nunique()==2100
    assert sp.seam_id.nunique()==15 and sp.label.value_counts().to_dict()==dict(Normal=1172,Undercut=928)
    for k in ('val','test'):
        assert sp.filter(regex='^fold_').eq(k).sum(axis=1).eq(1).all()
    records=[]; seams=[]; pert=[]; oof=[]; bs=[]; hashes=[]; sizes=[]
    for f in folds:
        col='fold_'+str(f)
        sets={s:sp[sp[col]==s] for s in ('train','val','test')}
        assert sp.groupby('seam_id')[col].nunique().eq(1).all()
        ids={k:sorted(z.seam_id.unique().tolist()) for k,z in sets.items()}
        assert list(map(len,ids.values()))==[9,3,3]
        sizes.append(dict(fold=f,**{k:len(z) for k,z in sets.items()},test_pos=sets['test'].label.eq('Undercut').sum(),test_welds=' '.join(ids['test'])))
        weight=sets['train'].label.eq('Normal').sum()/sets['train'].label.eq('Undercut').sum()
        sim={}
        for m in ['M1','M2']:
            folder=(src if f<3 else new)/f'fold{f}_{m}_42'
            c=js(folder/'config.json')
            q=js(folder/'complete.json')
            assert q==js(folder/'metrics.json')
            assert c['seams']==ids and c['normalization']['feature']==m and c['identity']==p['identity']
            assert (c['fold'],c['group'],c['seed'],c['trainable'])==(f,m,42,13091814)
            assert (q['fold'],q['group'],q['seed'])==(f,m,42)
            assert abs(c['pos_weight']-weight)<1e-6
            h=read(folder/'history.csv')
            assert np.isfinite(h.to_numpy()).all() and h.epoch.tolist()==list(range(1,len(h)+1))
            loss=float('inf'); best=0
            for e in h.itertuples():
                assert e.epoch<=p['min_epochs'] or e.epoch-1-best<p['patience']
                if e.val_loss<loss-1e-6: loss,best=e.val_loss,e.epoch
            assert len(h)==q['epochs'] and (len(h)==p['epochs'] or (len(h)>=p['min_epochs'] and len(h)-best>=p['patience']))
            equal(q['val_loss'],loss)
            th=js(folder/'threshold.json')
            assert best==th['epoch']==q['best_epoch'] and th['split']=='val' and (folder/'best.pt').stat().st_size>1000000
            t=th['threshold']
            val=data_for(folder/'predictions_val.csv',sets['val'],t)
            equal([cut(val),t],[t,q['threshold']])
            check_result(evaluate(val),th['validation'])
            x=data_for(folder/'predictions_test.csv',sets['test'],t)
            a,w=detail(x)
            check_result(a,q)
            sim[m]=boot(x,f)
            oof.append(x.assign(fold=f,model=m,threshold=t))
            seams.append(w.assign(fold=f,model=m))
            records.append(dict(fold=f,model=m,seed=42,**a,epochs=len(h),best_epoch=best,threshold=t,
                val_loss=loss,last_val_loss=h.val_loss.iloc[-1],last_train_loss=h.train_loss.iloc[-1],
                val_ap=th['validation']['ap'],last_val_ap=h.ap.iloc[-1],seconds=h.seconds.sum()))
            for filename in ['best.pt','config.json','history.csv','predictions_val.csv','threshold.json','predictions_test.csv','complete.json','experiment_log.yaml']:
                file=folder/filename
                hashes.append(dict(path=file.relative_to(root).as_posix(),sha256=sha(file)))
            if m=='M2':
                for action in ['H2','H3']:
                    z=data_for(folder/f'diagnostic_{action}.csv',sets['test'],t)
                    b,_=detail(z)
                    pert.append(dict(fold=f,action=action,n=len(z),ap=b['ap'],ap_change=b['ap']-a['ap'],
                                same_auc_change=b['within_auc']-a['within_auc'],flips=int((x.predicted!=z.predicted).sum()),
                                mean_abs_score_change=abs(x.p_undercut-z.p_undercut).mean()))
        bs.append(sim['M2']-sim['M1'])
        print('Verified',f,records[-2]['ap'],records[-1]['ap'],flush=True)
    return [pd.DataFrame(records),pd.concat(seams),pd.DataFrame(pert),pd.concat(oof),np.mean(bs,axis=0),pd.DataFrame(hashes),pd.DataFrame(sizes)]
metrics=['ap','auc','within_auc','macro_weld_auc','across_auc','macro_f1','precision','recall','fpr','accuracy','tp','fp','fn','tn']
def aggregate():
    assert js(base/'status.json')['phase']=='complete'
    jobs=[f'fold{f}_{m}_42' for f in (3,4,5) for m in ('M1','M2')]
    assert sorted(i.name for i in new.glob('fold*'))==jobs
    assert all((new/s/'complete.json').is_file() for s in jobs)
    assert len(read(new/'summary.csv'))==6
    records,w,pert,oof,bs,hashes,size=audit(range(1,6))
    out=base/'analysis'
    out.mkdir(exist_ok=True)
    def save(df,name):df.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.12g')
    by={m:records[records.model==m].set_index('fold')[metrics] for m in ('M1','M2')}
    by['delta']=by['M2']-by['M1']
    a,b,d=by.values()
    summary=pd.DataFrame(dict(metric=metrics,M1=a.mean(),M1_sd=a.std(),M2=b.mean(),M2_sd=b.std(),
                             difference=d.mean(),difference_sd=d.std(),positive_folds=(d>0).sum()))
    summary['boot_lo']=np.nan;summary['boot_hi']=np.nan
    summary.loc['ap',['boot_lo','boot_hi']]=np.percentile(bs,[2.5,97.5])
    paired=size.set_index('fold').join(pd.concat([t.add_prefix(k+'_') for k,t in by.items()],axis=1)).reset_index()
    agg=[]
    for m,x in oof.groupby('model'):
        assert len(x)==x.sample_id.nunique()==2100 and x.y.sum()==928
        s,_=detail(x)
        agg.append(dict(model=m,**s))
    pooled=pd.DataFrame(agg)
    diffs=w.pivot(index=['fold','seam_id','n','positive','pairs'],columns='model',values=['auc','ap','tp','fp','fpr','recall'])
    diffs.columns=['_'.join(col) for col in diffs.columns]
    for k in ['auc','ap','tp','fp','fpr','recall']:
        diffs['delta_'+k]=diffs[k+'_M2']-diffs[k+'_M1']
    diffs=diffs.reset_index()
    assert len(diffs)==15 and diffs.delta_auc.notna().sum()==12
    for t,name in [(summary,'summary'),(records,'metrics_by_run'),(paired,'fold_pairs'),(diffs,'weld_pairs'),(w,'weld_metrics'),
                   (oof,'oof_long'),(pooled,'pooled'),(pert,'fixed_weight_diagnostics'),(hashes,'hashes'),(size,'fold_sizes')]:
        save(t,name)
    save(pd.DataFrame({'delta_ap':bs}),'bootstrap')
    print(summary.round(6).to_string(index=False))
    print(paired[['fold','M1_ap','M2_ap','delta_ap','M1_within_auc','M2_within_auc','delta_tp','delta_fp']].round(6).to_string(index=False))
    print(pooled.round(6).to_string(index=False))
    print(diffs[['seam_id','n','positive','auc_M1','auc_M2','delta_auc','delta_tp','delta_fp']].round(4).to_string(index=False))
    print(pert.round(6).to_string(index=False))
    print(records[['fold','model','epochs','best_epoch','threshold','val_loss','last_train_loss','last_val_loss','seconds']].round(5).to_string(index=False))
    print('VERIFIED: original protocol & split, six requested directories, 10 checkpoints hashed, validation cuts, test metrics, paired 2100 OOF rows per model')

if __name__=='__main__':
    if sys.argv[1:]==['--completed-pairs']:
        folds=[1,2]+[f for f in (3,4,5) if all((new/f'fold{f}_{m}_42/complete.json').is_file() for m in ['M1','M2'])]
        audit(folds)
    else:
        aggregate()

