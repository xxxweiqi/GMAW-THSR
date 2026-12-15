"""Exploratory within-weld lag sensitivity, never a clock estimator or training input."""
import argparse, hashlib, json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.stats import rankdata
from source import ROOT, META, read_csv, save_csv, ms
from daq_clock import parse_us

RUN=ROOT/"data/mbgn_runs/suite_20261214_135206_496844"
ROI=ROOT/"data/roi_v1"
TAUS=(.15,.35,.75,1.5)
OFFSETS=np.arange(-2000,2001,25)


def channel(path, meta):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):
            h.update(b)
    if h.hexdigest()!=meta['sha256']:
        raise ValueError(f"Signal differs from archived measurement {path}")
    with pd.read_csv(path,header=None,chunksize=1000000,skip_blank_lines=False,dtype=np.float64) as reader:
        for a in reader:
            if a.shape[1]!=1 or not np.isfinite(a.values).all():
                raise ValueError(f"Invalid waveform {path}")
            yield a.values[:,0]


def power_ms(paths,meta):
    from itertools import zip_longest
    count=0
    blocks=[]
    for a,b in zip_longest(*[channel(path,meta[ch]) for ch,path in zip(("current","voltage"),paths)]):
        if a is None or b is None or len(a)!=len(b):
            raise ValueError("Channel lengths differ")
        p=a*b
        if np.min(p)<0 or not np.isfinite(p).all():
            raise ValueError("Check signal polarity")
        count+=len(p)
        blocks.append(p[:len(p)//100*100].reshape(-1,100).mean(axis=1))
    if not count==meta["voltage"]["rows"]==meta["current"]["rows"]:
        raise ValueError("Unexpected number of samples")
    return np.concatenate(blocks)


def profile(values, power):
    # Power at integer ms k uses only the completed bins 0..k-1.
    t=values.elapsed_ms.to_numpy()
    ok=(t+OFFSETS.min()>=7500)&(t+OFFSETS.max()<=len(power))
    t=t[ok]
    if len(t)<3:
        return []
    y=values.brightness.to_numpy()[ok]
    integ=np.r_[0.,power.cumsum()]
    z=t[:,None]+OFFSETS
    features={"mean_100ms":(integ[z]-integ[z-100])/100}
    for tau in TAUS:
        g=-np.expm1(-.001/tau)
        filtered,_=lfilter([g],[1.,g-1.],power,zi=[(1-g)*power[0]])
        features[f"tau_{tau}s"]=filtered[z-1]
    def correlation(a,b):
        ra,rb=rankdata(a),rankdata(b)
        if ra.std()==0 or rb.std()==0:
            return None
        return float(np.corrcoef(ra,rb)[0,1])
    near=np.diff(t)<=200
    rows=[]
    for i,d in enumerate(OFFSETS):
        for f,x in features.items():
            rows.append(dict(offset_ms=int(d),feature=f,n=len(t),rho=correlation(x[:,i],y),
                             pairs=int(near.sum()),
                             delta_rho=correlation(np.diff(x[:,i])[near],np.diff(y)[near]) if near.sum()>=3 else None,
                             first_half_rho=correlation(x[:len(t)//2,i],y[:len(t)//2]),
                             second_half_rho=correlation(x[len(t)//2:,i],y[len(t)//2:])))
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,help="Optional F-drive Data_GMAW root for development seams")
    args=p.parse_args()
    out=ROOT/"data/mbgn_analysis"/datetime.now().strftime("timing_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print(out,flush=True)
    raw=json.loads((RUN/"signal_hashes.json").read_text(encoding="utf8"))
    first={r['Container_name']:ms(r['Time_start']) for r in read_csv(META/"weld_info.csv")}
    brightness={r['sample_id']:float(r['full_mean']) for r in read_csv(ROI/"intensity_audit.csv")}
    index={Path(r['Image Name']).stem for r in read_csv(META/"image_data.csv")}
    anchors=[]
    for r in read_csv(ROI/"run_20261214_pool/training_manifest.csv"):
        key,seam=r["sample_id"],r['seam_id']
        if key not in index or not key.startswith(seam+'_'):
            raise ValueError(key)
        token=key.split('_',1)[1]
        anchors.append(dict(seam_id=seam,sample_id=key,split=r['split'],image_time=token,
                            elapsed_ms=parse_us(token)//1000-first[seam],
                            brightness=brightness[key],clock_status="NO_INDEPENDENT_DAQ_TIME"))
    if len({a['sample_id'] for a in anchors})!=len(anchors):
        raise ValueError("Repeated image")
    save_csv(out/"image_times.csv",anchors)
    results=[]
    for seam,g in pd.DataFrame(anchors).groupby("seam_id"):
        if g.split.iloc[0]=="test" or len(g)<3:
            continue
        paths=[(args.source/"voltage"/"current" if args.source else ROOT/"data/current")/(seam+".txt"),
               (args.source/"voltage" if args.source else ROOT/"data/voltage")/(seam+".txt")]
        if args.source is None and not all(p.is_file() for p in paths):
            continue
        print("Checking",seam,flush=True)
        power=power_ms(paths,raw[seam])
        rows=profile(g.sort_values("elapsed_ms"),power)
        results.extend(dict(seam_id=seam,**r) for r in rows)
        if results:
            save_csv(out/"offset_profiles.csv",results)
    if not results:
        raise ValueError("No eligible local waveforms for sensitivity analysis")
    a=pd.DataFrame(results)
    summary=a.groupby(["seam_id","feature"],as_index=False).agg(n=("n","first"),
         rho_min=("rho","min"),rho_median=("rho","median"),rho_max=("rho","max"),
         early_median=("first_half_rho","median"),late_median=("second_half_rho","median"),
         pairs=("pairs","first"),delta_min=("delta_rho","min"),delta_median=("delta_rho","median"),
         delta_max=("delta_rho","max"))
    summary.to_csv(out/"summary.csv",encoding="utf-8-sig",index=False)
    print(summary.to_string(index=False))
    print("Sensitivity only. No clock offset selected. No training or test-seam scoring.")


if __name__=="__main__":
    main()

