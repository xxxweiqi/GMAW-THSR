"""Recheck duration alignment and compute heat states on the available local I/U pair."""
from pathlib import Path
import json,sys
import numpy as np
from source import ROOT, PACK, read_csv, save_csv, META, ms, HZ
from daq_clock import duration_clock

sys.path.insert(0,str(PACK))
if sys.version_info[:2]==(3,8) and Path(sys.prefix).name=="pytorch":
    import torch
    sys.path.append(str(Path(sys.prefix).parent/"d2l/Lib/site-packages"))
from native import extract
from scipy.stats import spearmanr
import yaml

def main(out):
    out=out.absolute()
    old=ROOT/"data/mbgn_runs/suite_20261214_135206_496844"
    config=yaml.safe_load((PACK/"configs/research.yaml").read_text(encoding="utf8"))["data"]
    manifest={r["sample_id"]:r for r in read_csv(ROOT/"data/roi_v1/run_20261214_pool/training_manifest.csv")}
    info={r["seam_id"]:r for r in read_csv(out/"clock_spans.csv")}
    items=[r for r in read_csv(out/"selection.csv") if not r["excluded"]]
    assert len(items)==len(manifest) and set(manifest)=={r["sample_id"] for r in items}
    changes=[]
    for r in items:
        sid=r["sample_id"]
        meta=info[r["seam_id"]]
        assert r["time_method"]=="duration_estimate" and r["split"]==manifest[sid]["split"]
        assert r["label"]==manifest[sid]["label"] and r["cut"]=="True"
        elapsed=ms(sid.split("_",1)[1])-ms(meta["first_image"])
        span=ms(meta["last_image"])-ms(meta["first_image"])
        num=elapsed*(int(meta["rows"])-1)
        left,right=int(r["daq_first_row_1based"]),int(r["daq_last_row_1based"])
        assert (right-1)*span < num <= right*span
        assert right-left+1==10000 and left>0 and right<=int(meta["rows"])
        changes.append(dict(sample_id=sid,split=r["split"],camera_time=r["camera_time"],
                            camera_elapsed_ms=elapsed,estimated_signal_s=float(r["daq_time_s"]),
                            shift_vs_unit_scale_ms=float(r["daq_time_s"])*1000-elapsed,
                            first_row_1based=left,last_row_1based=right))
    save_csv(out/"matched_images.csv",changes)
    shift=np.abs([r["shift_vs_unit_scale_ms"] for r in changes])
    print("Frames, median change ms, >=100 ms:",len(items),np.median(shift),(shift>=100).sum(),flush=True)
    index={s:[] for s in info}
    for row in read_csv(META/"image_data.csv"):
        index.setdefault(row["Container_name"],[]).append(Path(row["Time_stamp"]).stem)
    for t in index.values():
        t.sort(key=ms)
    frames={r["sample_id"]:r for r in items}
    checks=0
    for row in read_csv(out/"timestamp_histories.csv"):
        q=frames[row["sample_id"]]
        seam=q["seam_id"]
        stamp=index[seam][int(q["k"])-int(row["lag_frames"])]
        assert stamp==row["camera_time"] and ms(stamp)<=ms(q["camera_time"])
        meta=info[seam]
        den=ms(meta["last_image"])-ms(meta["first_image"])
        num=(ms(stamp)-ms(meta["first_image"]))*(int(meta["rows"])-1)
        b=int(row["last_row_1based"])
        assert (b-1)*den < num <= b*den and b-int(row["first_row_1based"])==9999
        checks+=1
    assert checks==len(items)*16
    print("History windows verified:",checks,flush=True)
    seam="LC0190125011"
    meta=info[seam]
    tokens=index[seam]
    n=int(meta["rows"])
    c=duration_clock(tokens,meta["first_image"],meta["last_image"],n,HZ)
    selected=[r for r in items if r["seam_id"]==seam]
    kk=np.array([int(r["k"]) for r in selected])
    waves,power,state,sig=extract(ROOT/"data/current"/(seam+".txt"),ROOT/"data/voltage"/(seam+".txt"),
                                {"n":n,"daq":c},kk,config)
    frozen=json.loads((old/"signal_hashes.json").read_text(encoding="utf8"))[seam]
    for ch in ["current","voltage"]:
        assert sig[ch]["sha256"]==frozen[ch]["sha256"]
    brightness={r["sample_id"]:float(r["full_mean"]) for r in read_csv(ROOT/"data/roi_v1/intensity_audit.csv")}
    records=[]
    for i,(k,r) in enumerate(zip(kk,selected)):
        records.append(dict(sample_id=r["sample_id"],estimated_signal_s=c["samples"][k]/HZ,
            camera_time=tokens[k],first_row_1based=int(c["start"][k])+1,last_row_1based=int(c["stop"][k]),
            full_image_mean=brightness[r["sample_id"]],
            mean_power_100ms_w=float(np.mean(waves[i,0].astype(float)*waves[i,1])*400*40),
            mean_power_125ms_w=float(power[k])*config["power_reference_w"],
            **{f"heat_{tau}s":float(v) for tau,v in zip(config["thermal_taus_s"],state[k])}))
    save_csv(out/(seam+"_heat.csv"),records)
    near=(np.diff(kk)==1)&(np.diff([ms(tokens[k]) for k in kk])<=200)
    y=np.array([r["full_image_mean"] for r in records])
    summary=[]
    for name in records[0]:
        if name.startswith(("mean_power","heat_")):
            x=np.array([r[name] for r in records])
            m=len(x)//2
            summary.append(dict(feature=name,n=len(y),rho=spearmanr(x,y)[0],
                       first_half=spearmanr(x[:m],y[:m])[0],second_half=spearmanr(x[m:],y[m:])[0],
                       near_pairs=int(near.sum()),diff_rho=spearmanr(np.diff(x)[near],np.diff(y)[near])[0]))
    save_csv(out/(seam+"_brightness.csv"),summary)
    for row in summary:
        print(row)

if __name__=="__main__":
    main(Path(sys.argv[1]))



