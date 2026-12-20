import numpy as np
import pandas as pd
from common import CFG,path
import sys
from common import HERE
sys.path.insert(0,str(HERE.parent))
from daq_clock import duration_clock


def align(f,signals):
    info=pd.read_csv(path('info')).set_index('Container_name')
    f['aligned']=False
    f['a']=f['b']=-1
    f['n']=0
    for s,x in f.groupby('seam_id'):
        pair=signals[signals.seam_id==s]
        if len(pair)!=2 or not pair.valid.all() or pair.rows.nunique()!=1 or s not in info.index:
            continue
        n=int(pair.rows.iloc[0])
        t=x.timestamp.drop_duplicates().tolist()
        if (t[0],t[-1])!=(info.loc[s,'Time_start'],info.loc[s,'Time_end']):
            continue
        mapped=duration_clock(t,t[0],t[-1],n,CFG['sampling_rate'])
        loc=pd.Index(t).get_indexer(x.timestamp)
        for key,col in [('samples','k'),('start','a'),('stop','b')]:
            f.loc[x.index,col]=mapped[key][loc]
        f.loc[x.index,'n']=n
        f.loc[x.index,'aligned']=True
    f['mapped_s']=f.k/CFG['sampling_rate']
    f['rounding_us']=(f.b-f.k)*1e6/CFG['sampling_rate']
    f['span_adjustment_ms']=f.mapped_s*1000-(f.ms-f.groupby('seam_id').ms.transform('min'))
    f['first_row']= (f.a+1).where(f.a>=0)
    f['last_row']= f.b.where(f.a>=0)
    f['warm']=f.a>=CFG['sampling_rate']*CFG['warmup_s']
    return f
