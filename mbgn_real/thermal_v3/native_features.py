"""Optional native-waveform controls. Run with -I -S -X utf8 -B; never interpolate missing raw data."""
import argparse,csv,hashlib,itertools,json,sys
from pathlib import Path
HERE=Path(__file__).absolute().parent
ROOT=HERE.parents[1]
sys.path.extend([str(Path(sys.prefix)/'Lib/site-packages'),str(Path(sys.prefix).parent/'d2l/Lib/site-packages')])
import numpy as np
import pandas as pd
from scipy.signal import lfilter

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for part in iter(lambda:f.read(2**20),b''):
            h.update(part)
    return h.hexdigest()

def chunks(path):
    with pd.read_csv(path,header=None,chunksize=1000000,skip_blank_lines=False,dtype=np.float64) as it:
        for chunk in it:
            if chunk.shape[1]!=1:
                raise ValueError(path)
            yield chunk.values[:,0]

def extract(current,voltage,stops,expected):
    windows=np.array([30000,70000,150000,300000])
    extended=np.empty((len(stops),3))
    rect=np.empty((len(stops),4))
    taus=np.array([.05,.10,3.])
    carry=np.empty(0)
    n=0
    seen=np.zeros(len(stops),int)
    for i,u in itertools.zip_longest(chunks(current),chunks(voltage)):
        if i is None or u is None or len(i)!=len(u):
            raise ValueError('Different clock support')
        p=i*u/12000.
        if not np.isfinite(p).all() or (p<0).any():
            raise ValueError('Invalid native power')
        if n==0:
            state=np.full(3,p[0])
            initial=p[:750000].reshape(4,-1).mean(1)
        end=n+len(p)
        ids=np.flatnonzero((stops>n)&(stops<=end))
        seen[ids]+=1
        for j,tau in enumerate(taus):
            gain=-np.expm1(-1/(100000*tau))
            z,_=lfilter([gain],[1,gain-1],p,zi=[(1-gain)*state[j]])
            extended[ids,j]=z[stops[ids]-n-1]
            state[j]=z[-1]
        block=np.r_[carry,p]
        if len(ids):
            high=stops[ids,None]-n+len(carry)
            low=high-windows
            if low.min()<0:
                raise ValueError('Insufficient power support')
            cs=np.r_[0.,np.cumsum(block)]
            rect[ids]=(cs[high]-cs[low])/windows
        carry=block[-windows.max():].copy()
        n=end
    if n!=expected or (seen!=1).any():
        raise ValueError('Bad native row count')
    return extended,rect,initial

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,default=Path('F:/Data_GMAW'))
    args=ap.parse_args()
    path=ROOT/'data/thermal_v2/training_manifest.csv'
    with path.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    hashes=json.loads((ROOT/'data/mbgn_runs/suite_20261214_135206_496844/signal_hashes.json').read_text(encoding='utf-8-sig'))
    out=ROOT/'data/thermal_v3'
    out.mkdir(exist_ok=True,parents=True)
    ext=np.empty((len(rows),3))
    box=np.empty((len(rows),4))
    initial=np.empty_like(box)
    for s in sorted({r['seam_id'] for r in rows}):
        print('Checking',s,flush=True)
        ids=[j for j,r in enumerate(rows) if r['seam_id']==s]
        a=np.array([int(rows[j]['a']) for j in ids])
        sources=[]
        for key in ('current','voltage'):
            p=args.source/'voltage'
            if key=='current':
                p=p/'current'
            p=p/(s+'.txt')
            if sha(p)!=hashes[s][key]['sha256']:
                raise ValueError('Wrong raw waveform '+str(p))
            sources.append(p)
        ext[ids],box[ids],initial[ids]=extract(*sources,a,hashes[s]['current']['rows'])
    tmp=out/'native_features.tmp.npz'
    np.savez(tmp,keys=[r['sample_id'] for r in rows],manifest=sha(path),extended=ext,box2=box,initial=initial)
    tmp.replace(out/'native_features.npz')
if __name__=='__main__':
    main()
