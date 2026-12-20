"""Export unique history tokens and current images, independent of source drives."""
import hashlib
import io

import numpy as np
import pandas as pd
from PIL import Image

from .prepare import CROP, Z, FS, channels, causal_resample, require, save
from .sample import samples, split


def picture(row):
    raw = (CROP/row.name).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==row.crop_sha256, row.name)
    with Image.open(io.BytesIO(raw)) as im:
        rgb = im.convert("RGB").resize((128,128), Image.Resampling.BILINEAR)
        return np.asarray(rgb,dtype=np.uint8).transpose(2,0,1)


def export(out):
    f = pd.read_csv(out/"timeline.csv",keep_default_na=False,float_precision="round_trip")
    x = samples(f)
    split(out,x)
    dest = out/"arrays"
    dest.mkdir(exist_ok=True)
    history = x.first_frame_id.to_numpy()[:,None] + np.arange(16)
    keys = np.unique(history)
    tok = f.set_index("frame_id",drop=False).loc[keys].reset_index(drop=True)
    tok.insert(0,"token",np.arange(len(tok)))
    save(tok[["token","frame_id","seam_id","timestamp","mapped_s"]],out/"tokens.csv")
    np.save(dest/"history.npy", np.searchsorted(keys,history).astype(np.int32))
    np.save(dest/"thermal.npy",tok[Z].to_numpy(np.float32))
    np.save(dest/"power.npy",tok[["power"]].to_numpy(np.float32))
    waves = np.lib.format.open_memmap(dest/"signal.npy","w+",dtype=np.float32,shape=(len(tok),2,10000))
    for seam, group in tok.groupby("seam_id"):
        i, u = channels(seam)
        for row in group.itertuples():
            # Extra guard samples are only to avoid constructing a 100-million-element
            # clock. The V1 resampler itself truncates the input at the anchor.
            a = max(0,int((row.mapped_s-.1)*FS)-3)
            b = min(len(i),int(row.mapped_s*FS)+3)
            times = np.arange(a,b,dtype=np.float64)/FS
            waves[row.token] = causal_resample(times,i[a:b],u[a:b],row.mapped_s,.1,10000,1/FS)
        print(seam,len(group),"tokens",flush=True)
    waves.flush()
    del waves
    images = np.lib.format.open_memmap(dest/"image.npy","w+",dtype=np.uint8,shape=(len(x),3,128,128))
    for row in x.itertuples():
        images[row.row_id] = picture(row)
    images.flush()
    print(len(x),"verified current images,",len(tok),"unique signal tokens",flush=True)
