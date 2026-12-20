"""Native-rate V3 recurrence with carry across blocks and gaps."""
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from common import CFG, META, ELEC, HEAT, dump, save, sha

Z=['z_'+str(t) for t in CFG['taus']]
RECT=['rect_W_'+str(t) for t in CFG['taus']]
SHORT=['power_W']+['quarter_W_'+str(i) for i in range(4)]
FEATURES=Z+RECT+SHORT


def channels(s):
    return [np.memmap(ELEC/f'{s}_{k}.f64',dtype='<f8',mode='r') for k in ['current','voltage']]


def compute(item):
    s,x=item
    dst=HEAT/(s+'.csv')
    marker=dst.with_suffix('.json')
    key=sha(Path(__file__))+str(CFG)+hashlib.sha256(x[['frame_id','a','b']].to_numpy().tobytes()).hexdigest()
    for channel in ('current','voltage'):
        key+=sha(ELEC/f'{s}_{channel}.json')
    if dst.exists() and marker.exists() and json.loads(marker.read_text())==[key,sha(dst)]:
        return pd.read_csv(dst)
    i,u=channels(s)
    n=len(i)
    if n!=len(u) or n!=x.n.iloc[0]:
        raise ValueError('clock mismatch')
    stops=x.a.to_numpy()
    vals=np.full((len(stops),len(FEATURES)),np.nan)
    lengths=np.rint(np.array(CFG['taus'])*CFG['sampling_rate']).astype(int)
    carry=np.empty(0)
    state=np.full(4,i[0]*u[0]/CFG['reference_w'])
    for start in range(0,n,1000000):
        end=min(n,start+1000000)
        power=i[start:end]*u[start:end]
        if not np.isfinite(power).all() or (power<0).any():
            raise ValueError('invalid power '+s)
        idx=np.flatnonzero((stops>start)&(stops<=end))
        p=power/CFG['reference_w']
        for j,tau in enumerate(CFG['taus']):
            g=-np.expm1(-1/(tau*CFG['sampling_rate']))
            z,_=lfilter([g],[1,g-1],p,zi=[(1-g)*state[j]])
            vals[idx,j]=z[stops[idx]-start-1]
            state[j]=z[-1]
        block=np.r_[carry,power]
        cs=np.r_[0.,np.cumsum(block)]
        for j,width in enumerate(lengths):
            ids=idx[stops[idx]>=width]
            hi=stops[ids]-start+len(carry)
            vals[ids,4+j]=(cs[hi]-cs[hi-width])/width
        carry=block[-max(lengths):].copy()
        if len(idx):
            loc=stops[idx,None]+np.arange(10000)
            means=(i[loc]*u[loc]).reshape(len(idx),4,2500).mean(2)
            vals[idx,8]=means.mean(1)
            vals[idx,9:]=means
    result=x[['frame_id','a','b']].copy()
    result[FEATURES]=vals
    save(result,dst)
    dump(marker,[key,sha(dst)])
    print('thermal',s,flush=True)
    return pd.read_csv(dst)


def thermal(f):
    with ThreadPoolExecutor(CFG['signal_workers']) as pool:
        df=pd.concat(pool.map(compute,f[f.aligned].groupby('seam_id')))
    return f.merge(df,on=['frame_id','a','b'],how='left',validate='1:1')


if __name__=='__main__':
    from parse_labels import timeline
    from split_dataset import assign
    from align_signals import align
    thermal(align(timeline(assign(),True),pd.read_csv(META/'signals.csv')))
