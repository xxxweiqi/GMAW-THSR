"""Read fixed image/waveform pairs. This module never estimates a shift or a position."""
import csv
import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.signal import lfilter
import torch

if __package__:
    from .model import TAUS
else:
    from model import TAUS

ROOT = Path(__file__).absolute().parents[2]
ROI = ROOT/"data/roi_v1/run_20261214_pool"
PAIRS = ROOT/"data/mbgn_runs/archived_20261214_160632_585684/matched_images.csv"
HASHES = ROOT/"data/mbgn_runs/suite_20261214_135206_496844/signal_hashes.json"
HZ = 100000
WINDOW = 10000


def read_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def index_rows():
    pairs = read_rows(PAIRS)
    entries = read_rows(ROI/"training_manifest.csv")
    photos = {r["sample_id"]:r for r in entries}
    if len(photos)!=len(entries) or len(pairs)!=len(entries) or set(photos)!={r["sample_id"] for r in pairs}:
        raise ValueError("Inconsistent frozen image keys")
    splits = {}
    for row in pairs:
        photo = photos[row["sample_id"]]
        seam = photo["seam_id"]
        if (photo["split"]!=row["split"] or splits.setdefault(seam,row["split"])!=row["split"]
                or photo["label"] not in ("Normal","Undercut")
                or row["sample_id"]!=seam+"_"+row["camera_time"]):
            raise ValueError(row["sample_id"])
        a,b = int(row["first_row_1based"])-1,int(row["last_row_1based"])
        if b-a!=WINDOW or a<=0:
            raise ValueError("Bad sampled support")
        row.update(photo,a=a,b=b)
    return pairs


def read_image(row):
    raw = (ROI/row["image_path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=row["sha256"]:
        raise ValueError(row["sample_id"])
    with Image.open(BytesIO(raw)) as image:
        image = image.convert("RGB").resize((224,224), Image.Resampling.BILINEAR)
        v = torch.from_numpy(np.array(image)).permute(2,0,1).float().div_(255.)
    return (v-v.new_tensor([.485,.456,.406])[:,None,None])/v.new_tensor([.229,.224,.225])[:,None,None]


class HeatBank:
    """Exact per-sample exponential recurrence, reset separately for every weld."""
    def __init__(self):
        self.state = None
        self.count = 0

    def push(self, power_w, stops):
        # stops are absolute, zero-based EXCLUSIVE bounds. state at a uses samples 0..a-1.
        p = np.asarray(power_w,dtype=np.float64)/12000.
        if p.ndim!=1 or not len(p) or not np.isfinite(p).all() or (p<0).any():
            raise ValueError("Invalid power")
        offsets = np.asarray(stops,dtype=np.int64)-self.count-1
        if (offsets<0).any() or (offsets>=len(p)).any():
            raise ValueError("Out-of-block thermal stop")
        if self.state is None:
            self.state = np.full(len(TAUS),p[0])
        out = np.empty((len(offsets),len(TAUS)))
        for j,tau in enumerate(TAUS):
            g = -np.expm1(-1./(HZ*tau))
            filtered,_ = lfilter([g],[1.,g-1.],p,zi=[(1-g)*self.state[j]])
            self.state[j] = filtered[-1]
            out[:,j] = filtered[offsets]
        self.count += len(p)
        return out


def features(rows, current, voltage, full=True):
    """Stream a pair of single-column files. All rows must belong to one weld.
    full=False is for local interface checks on a prefix of the files only.
    """
    if not rows or len({r["seam_id"] for r in rows})!=1:
        raise ValueError("Pass one nonempty weld per call")
    expected = json.loads(HASHES.read_text(encoding="utf8"))[rows[0]["seam_id"]]
    starts, ends = np.array([r["a"] for r in rows]),np.array([r["b"] for r in rows])
    if not np.all((ends-starts==WINDOW)&(starts>0)):
        raise ValueError("Invalid window")
    import pandas as pd
    import itertools
    waves = np.empty((len(rows),2,WINDOW),dtype=np.float32)
    short = np.empty((len(rows),4))
    heat = np.empty_like(short)
    box = np.empty_like(short)
    windows = np.rint(np.array(TAUS)*HZ).astype(int)
    tail = np.empty(0)
    bank = HeatBank()
    count = np.zeros(len(rows),dtype=int)
    prev = np.empty((2,0))
    n = 0
    files = [current,voltage]
    if full:
        for path,key in zip(files,["current","voltage"]):
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for data in iter(lambda:stream.read(2**20),b""):
                    digest.update(data)
            if digest.hexdigest()!=expected[key]["sha256"]:
                raise ValueError(f"Wrong waveform for {key}")
    def chunks(path):
        with pd.read_csv(path,header=None,dtype=np.float64,skip_blank_lines=False,
                         chunksize=1000000,nrows=None if full else int(ends.max())) as frames:
            for f in frames:
                if f.shape[1]!=1 or not np.isfinite(f.values).all():
                    raise ValueError(path)
                yield f.values[:,0]
    for u,v in itertools.zip_longest(*(chunks(path) for path in files)):
        if u is None or v is None or len(u)!=len(v):
            raise ValueError("Channel lengths differ")
        end = n+len(u)
        idx = np.flatnonzero((starts>n)&(starts<=end))
        product = u*v
        heat[idx] = bank.push(product,starts[idx])
        # Exactly the preceding tau seconds of power for the boxcar control.
        history = np.r_[tail,product]
        if len(idx):
            prefix = np.r_[0.,np.cumsum(history,dtype=np.float64)]
            cut = starts[idx,None]-n+len(tail)
            if (cut < windows).any():
                raise ValueError("Insufficient boxcar history")
            box[idx] = (prefix[cut]-prefix[cut-windows])/windows/12000.
        tail = history[-windows.max():].copy()
        both = np.concatenate([prev,np.stack([u,v])],axis=1)
        for i in np.flatnonzero((ends>n)&(ends<=end)):
            s = starts[i]-n+prev.shape[1]
            raw = both[:,s:s+WINDOW]
            waves[i] = raw/np.array([[400.],[40.]])
            short[i] = (raw[0]*raw[1]).reshape(4,-1).mean(1)/12000.
            count[i] += 1
        prev = both[:,-WINDOW:].copy()
        n = end
    if (count!=1).any() or (full and n!=expected["current"]["rows"]):
        raise ValueError("Missing waveform samples")
    return dict(signal=waves,box=box.astype('float32'),history=heat.astype("float32"),short_power=short.astype("float32"))


def standardize(x, rows):
    """Apply global training-only moments, never per-weld or per-test moments."""
    train = np.array([r["split"]=="train" for r in rows])
    if len(x)!=len(train) or not train.any():
        raise ValueError("Need training data")
    mu = x[train].mean(0)
    sd = x[train].std(0).clip(min=1e-6)
    return (x-mu)/sd,dict(mean=mu.tolist(),std=sd.tolist())

