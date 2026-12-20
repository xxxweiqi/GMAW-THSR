"""Verify local source inventories, then derive V1 features on entire recordings."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data"
DST = DATA / "v1_cv5"
SRC = DATA / "sequence_dataset_v4"
CROP = Path("F:/Data_GMAW/weld_img/cut_img")
PACK = ROOT / "GMAW_Physics_Event_Research_Pack_v1/gmaw_phys_event_v1"
sys.path.insert(0, str(PACK))
from gmaw_phys.data import causal_resample, native_power_integral
from gmaw_phys.physics import thermal_filter_bank

PLAN = pd.read_csv(HERE / "plan.csv")
FS, SEED = 100000, 42
TAUS = [.15, .35, .75, 1.5]
Z = ["z_0.15", "z_0.35", "z_0.75", "z_1.5"]
REF = 12000.


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")


def save(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n")


def channels(seam):
    return [np.memmap(SRC / "features/electrical" / f"{seam}_{c}.f64", "<f8", "r")
            for c in ("current", "voltage")]


def verify_sources(out):
    cfg = PACK / "configs/research.yaml"
    params = yaml.safe_load(cfg.read_text(encoding="utf8"))["data"]
    for k, v in dict(history_frames=16, signal_window_s=.1, waveform_samples=10000,
                     image_size=128, power_reference_w=REF, thermal_taus_s=TAUS,
                     warmup_s=7.5, max_image_gap_s=.20).items():
        require(params[k] == v, f"V1 parameter changed: {k}")
    require(len(PLAN) == PLAN.seam_id.nunique() == 15, "plan")
    require(PLAN.groupby("group").size().to_dict() == dict.fromkeys("ABCDE", 3), "groups")
    checks = json.loads((SRC / "reports/checksums.json").read_text(encoding="utf8"))
    fingerprints = {}
    for name in ("frame_manifest.csv", "signals.csv", "input_hashes.json"):
        path = SRC / "metadata" / name
        fingerprints[str(path)] = sha(path)
        require(fingerprints[str(path)] == checks[str(path.relative_to(ROOT))], name)
    for file, digest in json.loads((SRC / "metadata/input_hashes.json").read_text(encoding="utf8")).items():
        if Path(file).name in {"image_data.csv", "merged_data.txt", "weld_info.csv", "boxes.csv"}:
            require(sha(Path(file)) == digest, file)
            fingerprints[file] = digest
    for path in (cfg, PACK / "gmaw_phys/data.py", PACK / "gmaw_phys/physics.py", HERE / "plan.csv"):
        fingerprints[str(path)] = sha(path)
    dump(out / "source_hashes.json", fingerprints)
    signals = pd.read_csv(SRC / "metadata/signals.csv")
    signals = signals[signals.seam_id.isin(PLAN.seam_id)].copy()
    require(len(signals) == 30 and signals.valid.all() and
            signals.groupby("seam_id").rows.nunique().eq(1).all(), "missing or unequal channels")
    save(signals, out / "signals.csv")
    return signals


def continuous_features(i, u, times):
    """Use left-hold U*I. Chunk only the primitive, carry its offset between chunks."""
    grid = np.unique(np.r_[0., np.arange(0., times[-1], .125), times])
    lag = np.maximum(0., times - .125)
    q = np.unique(np.r_[grid, lag])
    require(q[0] == 0 and q[-1] <= (len(i)-1)/FS, "bad query bounds")
    integral = np.zeros_like(q)
    offset = 0.
    for a in range(0, len(i)-1, 1000000):
        b = min(a+1000000, len(i)-1)
        t = np.arange(a, b+1, dtype=np.float64)/FS
        fn = native_power_integral(t, i[a:b+1], u[a:b+1])
        lo, hi = np.searchsorted(q, [t[0], t[-1]], side="right")
        integral[lo:hi] = offset + fn(q[lo:hi])
        offset += float(fn(t[-1]))
    initial = float(i[0]*u[0])
    power = np.r_[initial, np.diff(integral[np.searchsorted(q, grid)]) / np.diff(grid)]
    thermal = thermal_filter_bank(grid, power, TAUS, REF, initial)[np.searchsorted(grid, times)]
    avg = (integral[np.searchsorted(q, times)]-integral[np.searchsorted(q, lag)]) / (.125*REF)
    avg[times < .125] = 0.
    require(np.isfinite(thermal).all() and np.isfinite(avg).all(), "nonfinite features")
    return thermal, avg.astype(np.float32)


def prepare(out):
    signals = verify_sources(out)
    cols = ("frame_id seam_id name ms timestamp indexed duplicate image_ok status review "
            "crop_bytes crop_mtime crop_sha256 crop_error label event_id aligned n mapped_s verification").split()
    f = pd.read_csv(SRC / "metadata/frame_manifest.csv", usecols=cols, keep_default_na=False,
                    dtype={"crop_mtime":str}, float_precision="round_trip", low_memory=False)
    with os.scandir(CROP) as entries:
        images = {p.name:p.stat() for p in entries if p.is_file()}
    require(len(images)==93570 and set(images)==set(f.loc[f.status.ne(""),"name"]), "crop index changed")
    f = f[f.seam_id.isin(PLAN.seam_id)].copy()
    f["mapped_s"] = f.mapped_s.astype(np.float64)
    f[Z + ["power"]] = np.nan
    require(len(f)==88894 and f.verification.eq("decoded_audit").all() and f.indexed.all()
            and f.image_ok.all() and f.aligned.all() and not f.duplicate.any()
            and f.crop_error.eq("").all(), "image/index QC")
    for row in f.itertuples():
        st = images[row.name]
        require(st.st_size==int(float(row.crop_bytes)) and st.st_mtime_ns==int(row.crop_mtime), row.name)
    f["group"] = f.seam_id.map(PLAN.set_index("seam_id").group)
    f["eligible"] = False
    f["stage"] = ""
    f["heat_band"] = ""
    for seam, x in f.groupby("seam_id"):
        records = signals[signals.seam_id.eq(seam)].set_index("channel")
        print("Verifying and integrating", seam, flush=True)
        for channel in ("current","voltage"):
            rec = records.loc[channel]
            original = DATA/"data_original"/channel/(seam+".txt")
            cache = SRC/"features/electrical"/f"{seam}_{channel}.f64"
            st = original.stat()
            require(Path(rec.source)==original and st.st_size==rec.bytes and st.st_mtime_ns==rec.mtime,
                    f"changed signal source {original}")
            require(cache.stat().st_size==8*rec.rows and sha(cache)==rec.cache_sha256, str(cache))
        i, u = channels(seam)
        ms = x.ms.to_numpy()
        t = (ms-ms[0])*(len(i)-1)/(ms[-1]-ms[0])/FS
        require(len(i)==len(u) and x.n.eq(len(i)).all() and np.allclose(t,x.mapped_s,rtol=0,atol=1e-11)
                and (np.diff(ms)>0).all() and (np.diff(x.frame_id)==1).all(), "clock "+seam)
        t[-1]=(len(i)-1)/FS
        z, p = continuous_features(i,u,t)
        f.loc[x.index, Z] = z
        f.loc[x.index, "power"] = p
        f.loc[x.index, "mapped_s"] = t
        elapsed = t/t[-1]
        f.loc[x.index, "stage"] = np.select([elapsed<.2, elapsed<.8],["early","middle"],"late")
        # Fixed thresholds solely for diversity in sampling, no fitted statistics.
        f.loc[x.index, "heat_band"] = np.select(
            [np.abs(z[:,0]-z[:,-1])>=.02, z[:,-1]<.9, z[:,-1]<.95],
            ["fluctuating","low","middle"],"high")
        clock = pd.Series(t, index=x.index)
        keep = (x.status.eq("detected") & x.label.isin([0,1]) & clock.ge(7.5)
                & clock.shift(15).ge(.125) & clock.diff().rolling(15).max().le(.2))
        f.loc[x.index,"eligible"] = keep
    require(f.eligible.sum()==58489 and f.loc[f.eligible,"label"].sum()==691, "candidate totals")
    save(f[["frame_id","seam_id","group","name","timestamp","ms","mapped_s","status","review",
            "crop_sha256","label","event_id","eligible","stage","heat_band","power",*Z]],
         out/"timeline.csv")
    print("V1 temporal candidates:", f.eligible.sum(), flush=True)
