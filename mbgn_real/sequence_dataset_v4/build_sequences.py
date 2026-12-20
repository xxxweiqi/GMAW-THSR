import numpy as np
import pandas as pd
from common import CFG, META, SEQ, save
from check_continuity import qualify, segments, explain
from split_dataset import write_splits


def event_table(f):
    events=f[f.label==1].groupby('event_id').agg(
        seam_id=('seam_id','first'),group=('group','first'),begin=('timestamp','first'),
        end=('timestamp','last'),first_ms=('ms','first'),last_ms=('ms','last'),
        frames=('label','size'),max_internal_gap_ms=('ms',lambda x:x.diff().max()))
    events['duration_ms']=events.last_ms-events.first_ms
    events['interval_ms']=events.first_ms-events.groupby('seam_id').last_ms.shift()
    return events


def counts(x,e):
    hits=x.event_id.value_counts().reindex(e.index,fill_value=0)
    return [len(x),int((x.label==0).sum()),int(x.label.sum()),int((hits>0).sum()),
            int((hits==e.frames).sum()),int(((hits>0)&(hits<e.frames)).sum()),int((hits==0).sum())]


def build(f,folds):
    length,gap=CFG['main_length'],CFG['max_frame_gap_ms']
    events=event_table(f)
    target=events[events.group!='']
    flow=qualify(f)
    f['segment_id'],f['run_length']=segments(f,gap)
    valid=f[f.valid]
    seg=valid.groupby('segment_id').agg(seam_id=('seam_id','first'),begin=('timestamp','first'),
        end=('timestamp','last'),frames=('label','size'),undercut=('label','sum'),
        max_gap_ms=('ms',lambda x:x.diff().max()),retries=('review',lambda x:x.eq('retry').sum()))
    seg['samples']=(seg.frames-length+1).clip(lower=0)
    save(seg.reset_index(),META/'segment_summary.csv')
    summary=[]
    common=None
    cols='samples normal undercut covered full partial missed'.split()
    loss=[]
    for L in CFG['lengths']:
        mask=f.run_length.ge(L)
        x=f.loc[mask,['frame_id','seam_id','group','segment_id','timestamp','label','event_id',
                      'phase','boundary']].copy()
        x=x.rename(columns={'frame_id':'anchor'})
        x.insert(0,'sample_id','L%02d_'%L+f.name[mask].str[:-4])
        x['first']=x.anchor-L+1
        x['length']=L
        common=set(x.anchor) if common is None else common.intersection(x.anchor)
        x['span_ms']=f.ms.to_numpy()[x.anchor]-f.ms.to_numpy()[x['first']]
        history=f.label.astype(str)
        x['history_qc']=history.loc[mask]
        for j in range(1,L):
            x['history_qc']=history.shift(j).loc[mask]+x.history_qc
        x['retry_frames']=f.review.eq('retry').rolling(L).sum()[mask].astype(int)
        save(x,SEQ/f'sequence_L{L:02}.csv')
        summary.append([L,*counts(x,target)])
        hits=x.event_id.value_counts().reindex(events.index,fill_value=0)
        events[f'hits_{L}']=hits
        events[f'coverage_{L}']=np.select([hits.eq(0),hits.eq(events.frames)],['none','full'],'partial')
        why=explain(f,L,gap)
        missed=f.label.eq(1)&~mask
        causes=why[missed].groupby(f.event_id[missed]).agg(
            lambda a:'|'.join(sorted(set('|'.join(a).split('|')))))
        events[f'causes_{L}']=causes.reindex(events.index,fill_value='')
        for k in ['time_gap','roi','image','history','record_start','excluded_label']:
            hit=events[f'causes_{L}'].str.contains(k,regex=False)&events.group.ne('')
            loss.append([L,k,int((hit&hits.eq(0)).sum()),int((hit&hits.gt(0)).sum())])
        if L==length:
            main=x
            f['window_reason']=why.where(~mask,'')
            f['window_valid']=mask
    save(pd.DataFrame(loss,columns=['L','cause','missed','partial']),META/'event_losses.csv')
    save(pd.DataFrame(summary,columns=['L']+cols),META/'length_summary.csv')
    save(f.loc[sorted(common),['frame_id','name','seam_id','group','label','event_id']],SEQ/'common_anchors.csv')
    events=events.reset_index()
    save(events,META/'event_manifest.csv')
    sensitivity=[]
    by_weld=[]
    for g in CFG['gaps']:
        _,run=segments(f,g)
        x=f[run>=length]
        for s in folds.index:
            by_weld.append([g,s,*counts(x[x.seam_id==s],target[target.seam_id==s])])
        sensitivity.append([g,*counts(x,target),len(x)/len(valid)])
    save(pd.DataFrame(by_weld,columns=['gap_ms','seam_id']+cols),META/'gap_by_weld.csv')
    save(pd.DataFrame(sensitivity,columns=['gap_ms']+cols+['per_valid_frame']),META/'gap_summary.csv')
    flow.append(['continuous_L8',len(main),len(valid)-len(main),int(main.label.sum())])
    save(pd.DataFrame(flow,columns=['step','kept','removed','undercut']),META/'flow.csv')
    save(f,META/'frame_manifest.csv')
    save(f.loc[~f.window_valid,['frame_id','name','seam_id','raw_label','label','event_id',
                               'status','review','reason','window_reason']],META/'excluded_samples.csv')
    write_splits(main,folds,events)
    return main


def weld_summary(f,signals):
    records=[]
    for s,x in f.groupby('seam_id'):
        dt=x.dt_ms.dropna()
        pair=signals[signals.seam_id==s]
        rec=dict(seam_id=s,group=x.group.iloc[0],indexed=int(x.indexed.sum()),
                 normal=int(x.label.eq(0).sum()),undercut=int(x.label.eq(1).sum()),
                 missing=int(x.label_type.eq('missing').sum()),other_mixed=int(x.label_type.isin(['other','mixed']).sum()),
                 events=x.event_id[x.label==1].nunique(),covered=x.event_id[x.window_valid&x.label.eq(1)].nunique(),
                 detected=x.status.eq('detected').sum(),fallback=x.status.eq('fallback').sum(),retry=x.review.eq('retry').sum(),
                 valid=x.valid.sum(),segments=x.segment_id[x.valid].nunique(),L8=x.window_valid.sum(),
                 L8_images=int(x.groupby('segment_id').valid.sum().loc[lambda z:z>=8].sum()),
                 L8_positive=(x.window_valid&x.label.eq(1)).sum(),
                 fps=1000/dt.mean(),min_ms=dt.min(),median_ms=dt.median(),mean_ms=dt.mean(),
                 p95_ms=dt.quantile(.95),max_ms=dt.max(),duplicates=x.duplicate.sum(),
                 span_adjustment_ms=x.span_adjustment_ms.iloc[-1],
                 exclusion='' if x.window_valid.any() else '|'.join(sorted(set('|'.join(x.reason).split('|')))))
        for k in ['current','voltage']:
            q=pair[pair.channel==k]
            rec[k+'_files']=len(q)
            rec[k+'_bytes']=q.bytes.sum()
            rec[k+'_rows']=q.rows.sum()
        for k in ['raw','crop']:
            if k+'_bytes' in x:
                rec[k+'_files']=x[k+'_bytes'].count()
                rec[k+'_bytes']=x[k+'_bytes'].sum()
                rec[k+'_errors']=x[k+'_error'].fillna('').ne('').sum()
        for gap in CFG['gaps']:
            rec[f'gt_{gap}']=int(dt.gt(gap).sum())
        records.append(rec)
    save(pd.DataFrame(records),META/'weld_summary.csv')
    save(f.loc[(f.dt_ms>150)|f.duplicate,['name','seam_id','dt_ms','duplicate']],META/'gap_audit.csv')
