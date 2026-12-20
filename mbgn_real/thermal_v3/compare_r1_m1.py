"""Reproduce paired V3 BN-only analysis. No training, no threshold fitting on test."""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
from report_paired_42 import root,src,new as baseline,js,read,sha,equal,cut,data_for,detail,check_result,evaluate,boot
out=root/'R1_M1_bn_42_20261219'
dest=out/'runs'
analysis=out/'analysis'
def save(df,name):
    df.to_csv(analysis/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.12g')

def audit(folds):
    p=js(dest/'protocol.json')
    ref=js(src/'protocol.json')
    assert ref==js(baseline/'protocol.json')
    assert p['parent_identity']==ref['identity']
    assert sha(dest/'r1_m1_bn_42.py')==p['entry_sha256']
    assert sha(dest/'split.csv')==sha(src/'split.csv')==sha(baseline/'split.csv')
    assert p['jobs']==[[f,'M1',42] for f in range(1,6)]
    for k in ref.keys()-{'jobs','stages','identity','primary','secondary'}:assert ref[k]==p[k],k
    sp=read(src/'split.csv')
    assert sp.sample_id.nunique()==len(sp)==2100 and sp.seam_id.nunique()==15
    assert sp.filter(regex='^fold_').eq('test').sum(axis=1).eq(1).all()
    records=[];pooled=[];welds=[];hist=[];draws=[];hashes=[]
    for f in folds:
        col=f'fold_{f}'
        assert sp.groupby('seam_id')[col].nunique().eq(1).all()
        sets={k:sp[sp[col]==k] for k in ('train','val','test')}
        seams={k:sorted(t.seam_id.unique()) for k,t in sets.items()}
        assert [len(w) for w in seams.values()]==[9,3,3]
        sim={}
        for label,base in [('R0',src if f<3 else baseline),('R1',dest)]:
            folder=base/f'fold{f}_M1_42'
            cfg=js(folder/'config.json')
            assert cfg['identity']==(ref if label=='R0' else p)['identity']
            comparable={k:v for k,v in cfg.items() if k not in ('identity','started')}
            if label=='R0':control=comparable
            else: assert comparable==control
            assert cfg['group']=='M1' and cfg['normalization']['feature']=='M1' and cfg['seams']==seams
            assert (cfg['seed'],cfg['fold'],cfg['trainable'])==(42,f,13091814)
            q=js(folder/'complete.json')
            assert q==js(folder/'metrics.json')
            h=read(folder/'history.csv')
            assert np.isfinite(h.to_numpy()).all() and h.epoch.tolist()==list(range(1,len(h)+1))
            bestloss=1e20; best=0
            for row in h.itertuples():
                assert row.epoch<=p['min_epochs'] or row.epoch-1-best<p['patience']
                if row.val_loss<bestloss-1e-6:bestloss=row.val_loss;best=row.epoch
            assert len(h)==q['epochs'] and (len(h)==p['epochs'] or (len(h)>=p['min_epochs'] and len(h)-best>=p['patience']))
            cutfile=js(folder/'threshold.json')
            assert cutfile['split']=='val' and best==q['best_epoch']==cutfile['epoch']
            val=data_for(folder/'predictions_val.csv',sets['val'],q['threshold'])
            equal([cut(val),cutfile['threshold'],bestloss],[q['threshold'],q['threshold'],q['val_loss']])
            check_result(evaluate(val),cutfile['validation'])
            x=data_for(folder/'predictions_test.csv',sets['test'],q['threshold'])
            result,w=detail(x)
            check_result(result,q)
            sim[label]=boot(x,f)
            selected=h.iloc[best-1]
            last=h.iloc[-1]
            fixed=h.iloc[11]
            hist.append(h.assign(fold=f,variant=label,selected=h.epoch.eq(best)))
            pooled.append(x.assign(fold=f,variant=label,threshold=q['threshold']))
            welds.append(w.assign(fold=f,variant=label))
            records.append(dict(fold=f,variant=label,**result,threshold=q['threshold'],brier=np.mean((x.y-x.p_undercut)**2),
                                epochs=len(h),best=best,best_val=bestloss,best_val_ap=selected.ap,
                                train12=fixed.train_loss,val12=fixed.val_loss,log_gap12=fixed.val_loss-fixed.train_loss,
                                rise12=fixed.val_loss-bestloss,ap12=fixed.ap,tail_train=last.train_loss,tail_val=last.val_loss,
                                seconds=h.seconds.sum()))
            for n in ['config.json','threshold.json','predictions_val.csv','predictions_test.csv','best.pt','history.csv','complete.json','experiment_log.yaml']:
                hashes.append(dict(file=str((folder/n).relative_to(root).as_posix()),sha256=sha(folder/n)))
        draws.append(sim['R1']-sim['R0'])
        print(f,'verified AP',records[-2]['ap'],records[-1]['ap'])
    return pd.DataFrame(records),pd.concat(hist),pd.concat(pooled),pd.concat(welds),np.mean(draws,axis=0),pd.DataFrame(hashes)

def paired(t,k,by='variant',names=('R0','R1')):
    val={name:t[t[by]==name].drop(columns=by).set_index(k).select_dtypes('number') for name in names}
    a,b=val.values()
    assert a.index.equals(b.index)
    delta=b-a
    return pd.concat([a.add_prefix('R0_'),b.add_prefix('R1_'),delta.add_prefix('delta_')],axis=1).reset_index(),pd.DataFrame(
        dict(R0=a.mean(),R0_sd=a.std(),R1=b.mean(),R1_sd=b.std(),delta=delta.mean(),delta_sd=delta.std(),
             higher=(delta>0).sum(),lower=(delta<0).sum())).rename_axis('metric').reset_index()

def aggregate():
    analysis.mkdir(exist_ok=True)
    assert js(out/'status.json')['phase']=='complete'
    assert sorted(q.name for q in dest.glob('fold*'))==[f'fold{i}_M1_42' for i in range(1,6)]
    df,hist,oof,welds,sim,hashes=audit(range(1,6))
    pairs,summary=paired(df,'fold')
    summary.loc[summary.metric.eq('ap'),'boot_low']=np.quantile(sim,.025)
    summary.loc[summary.metric.eq('ap'),'boot_high']=np.quantile(sim,.975)
    w,_=paired(welds,['fold','seam_id','n','positive'])
    combined=[]
    for label,x in oof.groupby('variant'):
        assert len(x)==x.sample_id.nunique()==2100 and x.y.sum()==928
        result,_=detail(x)
        combined.append(dict(variant=label,**result))
    scores=pd.DataFrame(combined)
    curves=hist[hist.epoch<=12].groupby(['variant','epoch'])[['train_loss','val_loss','ap','auc']].mean().reset_index()
    for t,file in [(df,'runs'),(hist,'histories'),(curves,'curves'),(pairs,'paired_folds'),(summary,'summary'),
                   (w,'paired_welds'),(oof,'oof'),(scores,'pooled'),(hashes,'hashes'),(pd.DataFrame(dict(delta_ap=sim)),'bootstrap')]:
        save(t,file)
    print(summary.round(6).to_string(index=False))
    print(df[['fold','variant','epochs','best','best_val','train12','val12','ap','auc','within_auc','macro_f1','tp','fp']].round(5).to_string(index=False))
    print(scores.round(5).to_string(index=False))
    print(w[['fold','seam_id','positive','R0_auc','R1_auc','delta_auc','delta_tp','delta_fp']].round(4).to_string(index=False))
    if (out/'replay.csv').is_file():
        r=read(out/'replay.csv')
        assert len(r)==40
        assert r.max_error.notna().sum()==20 and r.max_error.max()<1e-6
        bp=read(out/'bn_checks.csv')
        assert len(bp)==15 and bp.loc[bp.variant.ne('R0'),'changed_buffers'].eq(0).all()
        check=r.merge(df,on=['fold','variant'],suffixes=('','_record'))
        assert len(check)==30
        for z in check[check.part.eq('val')].itertuples():
            equal(z.weighted_bce,z.best_val)
        a=r[r.variant!='R1_last'].pivot(index=['fold','variant'],columns='part',values=['ap','weighted_bce','auc','brier'])
        a.columns=[k+'_'+s for k,s in a.columns]
        for k in ('ap','weighted_bce','auc','brier'):
            for s in ['val','test']:
                a[k+'_gap_'+s]=(a[k+'_train']-a[k+'_'+s])*(1 if k in ('ap','auc') else -1)
        a=a.reset_index()
        save(a,'replayed_best')
        _,rs=paired(a,'fold')
        save(rs,'replay_summary')
        print(rs.round(6).to_string(index=False))
        print(a[['fold','variant','ap_train','ap_val','ap_test','ap_gap_val','weighted_bce_train','weighted_bce_val','weighted_bce_test']].round(5).to_string(index=False))
        print('replay errors',r.max_error.max(),r.n.sum())
if __name__=='__main__':
    if sys.argv[1:]==['--partial']:
        audit([i for i in range(1,6) if (dest/f'fold{i}_M1_42/complete.json').exists()])
    else:
        aggregate()

