"""Interface tests only. Do not fit, select or report defect performance here."""
import json
import sys
from pathlib import Path
import torch
if sys.version_info[:2]==(3,8) and Path(sys.prefix).name=="pytorch":
    sys.path.append(str(Path(sys.prefix).parent/"d2l/Lib/site-packages"))
import numpy as np
from inputs import ROOT, HeatBank, index_rows, features, read_image, standardize
from model import ThermalMBGN, TAUS


def verify():
    torch.manual_seed(13)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Check state before the short window and streaming across chunk boundaries.
    p = np.linspace(8400.,14200.,20000)
    altered = p.copy()
    altered[10000:] *= 3
    original = HeatBank().push(p,[10000,20000])
    modified = HeatBank().push(altered,[10000,20000])
    np.testing.assert_array_equal(original[0],modified[0])
    assert not np.allclose(original[1],modified[1])
    bank = HeatBank()
    bank.push(p[:6000],[])
    np.testing.assert_allclose(original,bank.push(p[6000:],[10000,20000]),rtol=1e-10)
    np.testing.assert_allclose(HeatBank().push(np.full(1000,12000.),[1000]),1.,rtol=1e-10)
    z,norm = standardize(np.array([[2.],[4.],[200.]]),[{"split":s} for s in ("train","train","test")])
    assert norm["mean"]==[3.] and z[2,0]==197.
    rows = index_rows()
    seam = "LC0190125011"
    samples = [r for r in rows if r["seam_id"]==seam]
    local = [ROOT/"data"/ch/(seam+".txt") for ch in ("current","voltage")]
    data = features(samples,*local,full=True)
    # Check the entire current window against the source text on the first sample.
    from itertools import islice
    for ch,path in enumerate(local):
        r = samples[0]
        with path.open("rb") as f:
            raw = np.array([float(v) for v in islice(f,r["a"],r["b"])])
        np.testing.assert_allclose(data["signal"][0,ch],raw/[400.,40.][ch],rtol=1e-6)
    b = 4
    image = torch.stack([read_image(r) for r in samples[:b]]).to(device)
    signal = torch.from_numpy(data["signal"][:b]).to(device)
    # No training statistics or pre-trained checkpoint are needed for a shape check.
    heat = torch.from_numpy(data["history"][:b]).to(device)
    model = ThermalMBGN().to(device).eval()
    counts = {k:sum(p.numel() for p in m.parameters()) for k,m in model.named_children()}
    total = sum(counts.values())
    base = ThermalMBGN("none").to(device).eval()
    short = ThermalMBGN("short_power").to(device).eval()
    assert total==sum(p.numel() for p in short.parameters())
    assert abs(total/13760000.-1)<.02
    sd = model.state_dict()
    base.load_state_dict({k:v for k,v in sd.items() if not k.startswith("conditioner.")})
    short.load_state_dict(sd)
    with torch.no_grad():
        y,diag = model(image,signal,heat,inspect=True)
        assert torch.allclose(base(image,signal),y,atol=1e-5)
        assert torch.allclose(short(image,signal,torch.from_numpy(data["short_power"][:b]).to(device)),y,atol=1e-5)
        assert y.shape==(b,) and diag["attention"].shape==(b,2,245)
        assert diag["gate"].shape==(b,2,256) and diag["bifpn"].shape==(b,256)
        assert torch.all((diag["gate"]>=0)&(diag["gate"]<=1))
    # Two backward passes with a diagnostic scalar. No label use or optimizer step.
    # A controlled, temporary nonzero projection verifies the hidden layer gradient.
    model.train()
    model(image,signal,heat).sum().backward()
    assert model.conditioner[-1].weight.grad.abs().max()>0
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.conditioner[-1].weight.normal_(0.,.02)
    x = heat.clone().requires_grad_()
    model(image,signal,x).sum().backward()
    assert torch.isfinite(x.grad).all() and (x.grad.abs().sum(0)>0).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    result = dict(check="architecture_only",pretrained=False,training_runs=0,device=str(device),
        device_name=torch.cuda.get_device_name(0) if device.type=="cuda" else "CPU",
        available_pairs=len(rows),real_signal_seam=seam,verified_waveform_pairs=len(samples),
        shapes={"image":list(image.shape),"signal":list(signal.shape),"history":list(heat.shape),
        **{k:list(t.shape) for k,t in diag.items()},"logits":list(y.shape)},
        counts=counts,parameters=total,without_conditioner=sum(p.numel() for p in base.parameters()),
        same_size_short_power=sum(p.numel() for p in short.parameters()),
        tests=["causal_cutoff","chunk_invariance","training_only_normalization","real_waveform_sha256",
               "raw_row_slice","equal_initial_logits","gate_shape","finite_gradients","all_scales_connected"])
    print(json.dumps(result,indent=2))
    return result


if __name__=="__main__":
    result = verify()
    if "--save" in sys.argv:
        Path(__file__).with_name("verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")

