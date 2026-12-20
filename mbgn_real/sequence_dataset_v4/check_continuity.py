import numpy as np
import pandas as pd
from common import CFG


def qualify(f):
    checks={
        'outside_folds':f.group.ne(''),
        'clock_or_signal':f.aligned,
        'index':f.indexed,
        'missing_label':f.label_type.ne('missing'),
        'other_or_mixed':f.label.ge(0),
        'duplicate':~f.duplicate,
        'missing_or_bad_image':f.image_ok,
        'roi':f.status.eq('detected'),
        'history':f.warm
    }
    valid=pd.Series(True,index=f.index)
    why=pd.Series('',index=f.index)
    flow=[['index_union',len(f),0,int(f.label.eq(1).sum())]]
    for key,ok in checks.items():
        loss=(valid&~ok).sum()
        valid &= ok
        why.loc[~ok]+=key+'|'
        flow.append([key,int(valid.sum()),int(loss),int((valid&f.label.eq(1)).sum())])
    f['valid']=valid
    f['reason']=why.str.rstrip('|')
    return flow


def segments(f,gap):
    link=f.valid&f.valid.shift(fill_value=False)&f.dt_ms.between(1,gap)
    start=(f.valid&~link).cumsum()
    ids=(f.seam_id+'_S'+start.astype(str)).where(f.valid,'')
    run=f.frame_id-f.frame_id.where(~link).ffill()+1
    return ids,run.where(f.valid,0).astype(int)


def explain(f,length,gap):
    # Look back on the original timeline, including invalid frames.
    conditions={
        'time_gap':f.dt_ms.gt(gap)|f.duplicate,
        'roi':f.status.ne('detected'),
        'image':~f.image_ok|~f.indexed,
        'history':~f.warm,
        'excluded_label':f.label.lt(0)
    }
    missing=f.groupby('seam_id').cumcount().lt(length-1)
    cause=pd.Series('',index=f.index)
    cause.loc[missing]+='record_start|'
    for key,mask in conditions.items():
        width=length-int(key=='time_gap')
        if width:
            hit=mask.groupby(f.seam_id).rolling(width,min_periods=1).max().droplevel(0).astype(bool)
            cause.loc[hit]+=key+'|'
    cause.loc[f.group.eq('')]='outside_folds|'
    return cause.str.rstrip('|')
