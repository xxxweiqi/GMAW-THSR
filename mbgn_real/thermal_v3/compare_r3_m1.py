"""Reproduce paired V3 R0/R1/R2/R3 analysis. No training, no threshold fitting on test."""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
from report_paired_42 import root,src,new as baseline,js,read,sha,equal,cut,data_for,detail,check_result,evaluate,boot
r1=root/'R1_M1_bn_42_20261219'
r2=root/'R2_M1_frozen_drop40_42_20261219'
out=root/'R3_M1_lite130_42_20261219'
dest=out/'runs'
analysis=out/'analysis'
def save(df,name):
    df.to_csv(analysis/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.12g')

def audit(folds):
    p=js(dest/'protocol.json')
    ref=js(src/'protocol.json')
    assert ref==js(baseline/'protocol.json')
    assert p['parent_identity']==ref['identity']
    assert sha(dest/'r3_m1_lite_42.py')==p['entry_sha256']
    assert sha(dest/'split.csv')==sha(src/'split.csv')==sha(baseline/'split.csv')==sha(r1/'runs/split.csv')==sha(r2/'runs/split.csv')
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
        for label,base in [('R0',src if f<3 else baseline),('R1',r1/'runs'),('R2',r2/'runs'),('R3',dest)]:
            folder=base/f'fold{f}_M1_42'
            cfg=js(folder/'config.json')
            assert cfg['identity']==js(base/'protocol.json')['identity']
            comparable={k:v for k,v in cfg.items() if k not in ('identity','started','trainable','total')}
            if label=='R0':control=comparable
            else: assert comparable==control
            assert cfg['group']=='M1' and cfg['normalization']['feature']=='M1' and cfg['seams']==seams
            assert (cfg['seed'],cfg['fold'],cfg['trainable'])==(42,f,{'R2':2598374,'R3':1300417}.get(label,13091814))
            assert cfg['total']==(1300417 if label=='R3' else 13774886)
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
            if label=='R0':order=x.sample_id.to_list()
            else:assert order==x.sample_id.to_list()
            sim[label]=boot(x,f)
            selected=h.iloc[best-1]
            last=h.iloc[-1]
            fixed=h.iloc[11]
            hist.append(h.assign(fold=f,variant=label,selected=h.epoch.eq(best)))
            pooled.append(x.assign(fold=f,variant=label,threshold=q['threshold']))
            welds.append(w.assign(fold=f,variant=label))
            records.append(dict(fold=f,variant=label,**result,threshold=q['threshold'],brier=np.mean((x.y-x.p_undercut)**2),
                                val_rate=val.predicted.mean(),test_rate=x.predicted.mean(),
                                val_pos=val.y.mean(),test_pos=x.y.mean(),val_median=val.p_undercut.median(),
                                test_median=x.p_undercut.median(),val_fpr=evaluate(val)['fpr'],val_recall=evaluate(val)['recall'],
                                epochs=len(h),best=best,best_val=bestloss,best_val_ap=selected.ap,
                                train12=fixed.train_loss,val12=fixed.val_loss,log_gap12=fixed.val_loss-fixed.train_loss,
                                mean_val_1to12=h.iloc[:12].val_loss.mean(),mean_val_7to12=h.iloc[6:12].val_loss.mean(),
                                rise12=fixed.val_loss-h.iloc[:12].val_loss.min(),ap12=fixed.ap,tail_train=last.train_loss,tail_val=last.val_loss,
                                seconds=h.seconds.sum()))
            for n in ['config.json','threshold.json','predictions_val.csv','predictions_test.csv','best.pt','history.csv','complete.json','experiment_log.yaml']:
                hashes.append(dict(file=str((folder/n).relative_to(root).as_posix()),sha256=sha(folder/n)))
        draws.append([sim['R3']-sim[c] for c in ('R0','R1','R2')])
        print(f,'verified AP',*[a['ap'] for a in records[-4:]])
    return pd.DataFrame(records),pd.concat(hist),pd.concat(pooled),pd.concat(welds),np.mean(draws,axis=0),pd.DataFrame(hashes)

def paired(t,keys,labels=('R0','R1','R2','R3')):
    tables={v:t[t.variant==v].drop(columns='variant').set_index(keys).select_dtypes('number') for v in labels}
    b=tables['R3']
    fields={}; cols=[]
    for v,a in tables.items():
        assert a.index.equals(b.index) and a.index.is_unique
        fields[v]=a.mean()
        fields[v+'_sd']=a.std()
        cols.append(a.add_prefix(v+'_'))
    for v in labels[:-1]:
        d=b-tables[v]
        fields['vs_'+v]=d.mean()
        fields['higher_'+v]=(d>0).sum()
        fields['lower_'+v]=(d<0).sum()
        cols.append(d.add_prefix('vs_'+v+'_'))
    return pd.concat(cols,axis=1).reset_index(),pd.DataFrame(fields).rename_axis('metric').reset_index()

def replay_check(df):
    r=pd.concat([read(r1/'replay.csv'),read(r2/'replay.csv'),read(out/'replay.csv')],ignore_index=True)
    assert len(r)==90 and not r.duplicated(['variant','fold','part']).any()
    assert r.max_error.notna().sum()==40 and r.max_error.max()<1e-6
    bp=read(out/'vision_checks.csv')
    assert len(bp)==10 and bp.changed_vision.eq(30).all() and bp.changed_active.eq(bp.active_tensors).all()
    for c in bp.itertuples():
        folder=dest/f'fold{c.fold}_M1_42'
        assert c.sha256==sha(folder/('best.pt' if c.variant=='R3' else 'terminal.pt'))
    for stage,mask in [('best',~r.variant.str.endswith('_last')),('last',r.variant.str.endswith('_last'))]:
        sub=r[mask].copy()
        sub['variant']=sub.variant.str.replace('_last','',regex=False)
        joined=sub.merge(df,on=['fold','variant'],suffixes=('','_record'))
        assert len(joined)==(60 if stage=='best' else 30)
        equal(joined.epoch,joined.best if stage=='best' else joined.epochs)
        sel=joined[joined.part.eq('val')]
        equal(sel.weighted_bce,sel.best_val if stage=='best' else sel.tail_val)
        test=joined[joined.part.eq('test')]
        if stage=='best':equal(test.ap,test.ap_record)
        a=sub.pivot(index=['fold','variant'],columns='part',values=['ap','weighted_bce','auc','brier'])
        a.columns=[k+'_'+s for k,s in a.columns]
        for k in ('ap','weighted_bce','auc','brier'):
            for s in (['val','test'] if stage=='best' else ['val']):
                a[k+'_gap_'+s]=(a[k+'_train']-a[k+'_'+s])*(1 if k in ('ap','auc') else -1)
        a['abs_val_gap']=a.weighted_bce_gap_val.abs()
        a=a.reset_index()
        save(a,'replayed_'+stage)
        _,rs=paired(a,'fold',('R0','R1','R2','R3') if stage=='best' else ('R1','R2','R3'))
        save(rs,'replay_summary_'+stage)
        print(stage,rs.set_index('metric').filter(regex='^R[0-3]$').round(6))
    print('R3 max error, matched count:',r.loc[r.variant=='R3','max_error'].max(),r.loc[(r.variant=='R3')&r.max_error.notna(),'n'].sum())

def aggregate():
    analysis.mkdir(exist_ok=True)
    state=js(out/'status.json')
    assert state['phase']=='complete' and state['done']==5
    assert sorted(q.name for q in dest.glob('fold*'))==[f'fold{i}_M1_42' for i in range(1,6)]
    df,hist,oof,welds,sim,hashes=audit(range(1,6))
    old=read(r2/'analysis/hashes.csv')
    assert len(old)==len(hashes.merge(old,on=['file','sha256']))==120
    logs=[path.read_text(encoding='utf8') for path in out.glob('*.log')]
    assert len(logs)==1
    import re
    audits=re.findall(r'Lite audit (\d+) batches (\d+) vision updated 30 BN active 10 head updated',logs[0])
    assert [int(n) for n,_ in audits]==hist[hist.variant=='R3'].epoch.tolist()
    expected=[]
    sp=read(dest/'split.csv')
    for row in df[df.variant=='R3'].itertuples():
        expected+=[(sp['fold_'+str(row.fold)].eq('train').sum()+15)//16]*row.epochs
    assert [int(b) for _,b in audits]==expected
    assert logs[0].count('} 1300417')==5
    assert all(path.stat().st_size==0 for path in out.glob('*.err'))
    pairs,summary=paired(df,'fold')
    for k in [0,1,2]:
        summary.loc[summary.metric.eq('ap'),[f'low_vs_R{k}',f'high_vs_R{k}']]=np.quantile(sim[k],[.025,.975])
    w,_=paired(welds,['fold','seam_id','n','positive'])
    rates=df[['fold','variant','threshold','val_pos','test_pos','val_rate','test_rate','val_median','test_median','val_fpr','fpr','val_recall','recall','tp','fp','tn','fn']].copy()
    rates['rate_change']=rates.test_rate-rates.val_rate
    save(rates,'threshold_transfer')
    combined=[]
    for label,x in oof.groupby('variant'):
        assert len(x)==x.sample_id.nunique()==2100 and x.y.sum()==928
        result,_=detail(x)
        combined.append(dict(variant=label,**result))
    scores=pd.DataFrame(combined)
    curves=hist[hist.epoch<=12].groupby(['variant','epoch'])[['train_loss','val_loss','ap','auc']].mean().reset_index()
    for t,file in [(df,'runs'),(hist,'histories'),(curves,'curves'),(pairs,'paired_folds'),(summary,'summary'),
                   (w,'paired_welds'),(oof,'oof'),(scores,'pooled'),(hashes,'hashes'),(pd.DataFrame(dict(vs_R0=sim[0],vs_R1=sim[1],vs_R2=sim[2])),'bootstrap')]:
        save(t,file)
    print(summary.set_index('metric').loc[['ap','val12','train12','within_auc','macro_f1'],['R0','R1','R2','R3']].round(6))
    if (out/'vision_checks.csv').exists() and len(read(out/'vision_checks.csv'))==10:
        replay_check(df)
if __name__=='__main__':
    if sys.argv[1:]==['--partial']:
        folds=[i for i in range(1,6) if (dest/f'fold{i}_M1_42/complete.json').exists()]
        if folds:audit(folds)
    else:
        aggregate()
