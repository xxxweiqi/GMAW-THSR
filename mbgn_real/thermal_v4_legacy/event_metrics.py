"""Time-domain analogue of V1 matching on observed support, not weld distance."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from .metrics import divide


def match_iou(iou,threshold):
    # Adapted from gmaw_phys.metrics._match_iou. Max cardinality before max summed IoU.
    if not iou.size:
        return []
    ok = (iou>=threshold)&(iou>0)
    rows,cols = linear_sum_assignment(-np.where(ok,min(iou.shape)+1.0+iou,0.))
    return [(int(i),int(j)) for i,j in zip(rows,cols) if ok[i,j]]


def detect(x,threshold,settings):
    """Output row groups and causal EMA. Reset on any missing anchor."""
    high = float(threshold)
    low = max(0.,high-settings['hysteresis'])
    alpha = settings['ema_alpha']
    gap = settings['max_gap_ms']
    minimum = settings['min_frames']
    if not (0<alpha<=1 and 0<gap<=200 and 0<=low<=high<=1 and minimum>=1
            and 0<=settings['min_iou']<=1):
        raise ValueError('Invalid event parameters')
    groups,active,smoothed = [],[],[]
    prev = None
    for j,row in enumerate(x.itertuples()):
        new = (prev is None or row.seam_id!=prev.seam_id or row.segment_id!=prev.segment_id
               or row.anchor!=prev.anchor+1 or not 0<row.ms-prev.ms<=gap)
        if new:
            if len(active)>=minimum:
                groups.append(active)
            active = []
            ema = row.probability
        else:
            ema = alpha*row.probability + (1-alpha)*ema
        smoothed.append(ema)
        if ema >= (low if active else high):
            active.append(j)
        else:
            if len(active)>=minimum:
                groups.append(active)
            active = []
        prev = row
    if len(active)>=minimum:
        groups.append(active)
    return groups,smoothed


def support(x):
    # Local half-neighbour cells. Each side capped at half a nominal period.
    left = np.full(len(x),62.5)
    right = left.copy()
    for j in range(1,len(x)):
        prev,cur = x.iloc[j-1],x.iloc[j]
        if cur.seam_id==prev.seam_id:
            half = max(0.,(cur.ms-prev.ms)/2)
            left[j] = right[j-1] = min(62.5,half)
    return left+right


def evaluate_events(frame,candidates,threshold,settings):
    x = frame.sort_values(['seam_id','ms','anchor']).reset_index(drop=True)
    if x.anchor.duplicated().any() or not x.label.eq(1).equals(x.event_id.fillna('').ne('')):
        raise ValueError('Invalid event reference')
    gt = candidates.copy().reset_index(drop=True)
    if gt.event_id.duplicated().any() or not set(x.event_id[x.label==1])<=set(gt.event_id):
        raise ValueError('Missing or duplicated candidate')
    groups,ema = detect(x,threshold,settings)
    w = support(x)
    lookup = {name:i for i,name in enumerate(gt.event_id)}
    hits = x.event_id.value_counts().reindex(gt.event_id,fill_value=0).to_numpy()
    gt['observed_frames'] = hits
    gt['coverage'] = np.select([hits==0,hits==gt.frames],['none','full'],'partial')
    gt['matched'] = False
    gt['prediction_id'] = ''
    true_time = np.zeros(len(gt))
    for i,key in enumerate(x.event_id):
        if key in lookup:
            true_time[lookup[key]] += w[i]
    inter = np.zeros((len(groups),len(gt)))
    pred_time = np.zeros(len(groups))
    predictions = []
    for i,ids in enumerate(groups):
        first,last = x.iloc[ids[0]],x.iloc[ids[-1]]
        pred_time[i] = w[ids].sum()
        for j in ids:
            key = x.event_id.iloc[j]
            if key in lookup:
                inter[i,lookup[key]] += w[j]
        predictions.append(dict(prediction_id='P%05d'%i,seam_id=first.seam_id,
            segment_id=first.segment_id,first_ms=int(first.ms),last_ms=int(last.ms),
            confirmed_ms=int(x.ms.iloc[ids[settings['min_frames']-1]]),frames=len(ids),
            peak=float(max(ema[j] for j in ids)),event_id='',tiou=None))
    iou = inter / np.maximum(pred_time[:,None]+true_time[None,:]-inter,1e-9)
    pairs = match_iou(iou,settings['min_iou'])
    gt['fragments'] = (inter>0).sum(0)
    for k in ['tiou','start_error_ms','end_error_ms','delay_ms']:
        gt[k] = np.nan
    for i,j in pairs:
        p,t = predictions[i],gt.iloc[j]
        if p['seam_id']!=t.seam_id:
            raise ValueError('Cross-weld match')
        p.update(event_id=t.event_id,tiou=float(iou[i,j]))
        gt.loc[j,['matched','prediction_id','tiou','start_error_ms','end_error_ms','delay_ms']] = [
            True,p['prediction_id'],iou[i,j],p['first_ms']-t.first_ms,p['last_ms']-t.last_ms,
            p['confirmed_ms']-t.first_ms]
    n = len(pairs)
    covered = int((hits>0).sum())
    def mean(series):
        return float(series.mean()) if series.notna().any() else None
    counts = {}
    for status in ['full','partial','none']:
        part = gt[gt.coverage==status]
        counts[status] = dict(candidates=len(part),matched=int(part.matched.sum()),
            recall=divide(part.matched.sum(),len(part)) if status!='none' else None)
    result = dict(coverage=counts,covered=covered,predicted=len(groups),matched=n,
        false_positives=len(groups)-n,precision=divide(n,len(groups)),recall=divide(n,covered),
        f1=divide(2*n,len(groups)+covered) if covered else None,mean_tiou=mean(gt.tiou),
        start_mae_ms=mean(gt.start_error_ms.abs()),end_mae_ms=mean(gt.end_error_ms.abs()),
        mean_signed_delay_ms=mean(gt.delay_ms),
        fragmented_events=int((gt.fragments>1).sum()),
        extra_fragments=int((gt.fragments-1).clip(lower=0).sum()))
    columns='prediction_id seam_id segment_id first_ms last_ms confirmed_ms frames peak event_id tiou'.split()
    return result,pd.DataFrame(predictions,columns=columns),gt
