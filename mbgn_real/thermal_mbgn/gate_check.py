"""Validation sensitivity. Hold image and waveform fixed. No change to weights/thresholds."""
import sys,csv,json
from pathlib import Path
from engine import torch,np,DEVICE,BATCH,AMP,cache_dir,read_image,ThermalMBGN,audit,valid
from inputs import read_rows

@torch.no_grad()
def evaluate(m,im,wave,ctx,dev):
    scores=[]
    for a in range(0,len(im),BATCH):
        sl=slice(a,a+BATCH)
        with torch.cuda.amp.autocast(enabled=AMP and dev.type=="cuda"):
            y=m(im[sl].to(dev),wave[sl].to(dev),ctx[sl].to(dev))
        scores.append(y.float().cpu())
    return torch.cat(scores).sigmoid().numpy()

@torch.no_grad()
def main(run):
    rows=[r for r in audit() if r["split"]=="val"]
    wave=torch.empty(len(rows),2,10000)
    history=np.empty((len(rows),4),dtype="float32")
    for seam in sorted({r["seam_id"] for r in rows}):
        idx=[i for i,r in enumerate(rows) if r["seam_id"]==seam]
        f=cache_dir()/(seam+".npz")
        assert valid(f,[rows[i] for i in idx])
        with np.load(f,allow_pickle=False) as d:
            wave[idx]=torch.from_numpy(d["signal"])
            history[idx]=d["history"]
    im=torch.stack([read_image(r) for r in rows])
    assert len(rows)==331
    out=[]
    for seed in (42,17,73):
        folder=run/f"M2_{seed}"
        state=torch.load(str(folder/"best.pt"),map_location="cpu")
        norm=state["config"]["normalization"]["history"]
        th=json.loads((folder/"threshold.json").read_text("utf8"))["threshold"]
        ctx=torch.from_numpy((history-np.array(norm["mean"],dtype="float32"))/np.array(norm["std"],dtype="float32"))
        m=ThermalMBGN("history")
        m.load_state_dict(state["model"],strict=True)
        m.to(DEVICE).eval()
        saved=read_rows(folder/"predictions_val.csv")
        assert [s["sample_id"] for s in saved]==[r["sample_id"] for r in rows]
        orig=np.array([float(z["p_undercut"]) for z in saved])
        y=evaluate(m,im,wave,ctx,DEVICE)
        ref=evaluate(m,im,wave,torch.zeros_like(ctx),DEVICE)
        replay=float(np.max(np.abs(orig-y)))
        m=m.cpu()
        cpu=torch.device("cpu")
        full=evaluate(m,im,wave,ctx,cpu)
        zero=evaluate(m,im,wave,torch.zeros_like(ctx),cpu)
        diff=np.abs(full-zero)
        r=dict(seed=seed,epoch=state["epoch"],n=len(ctx),threshold=th,
               max_abs_replay_difference=replay,
               mean_abs_change_amp=float(np.mean(np.abs(y-ref))),
               flips_amp=int(((y>=th)!=(ref>=th)).sum()),
               mean_abs_change_fp32=float(diff.mean()),max_abs_change_fp32=float(diff.max()),
               flips_fp32=int(((full>=th)!=(zero>=th)).sum()))
        print(r,flush=True)
        out.append(r)
    (run/"review").mkdir(exist_ok=True)
    with (run/"review/gate_check_val.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
if __name__=="__main__":
    main(Path(sys.argv[1]).absolute())

