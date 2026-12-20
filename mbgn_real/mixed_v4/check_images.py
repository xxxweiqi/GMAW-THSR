"""Read each referenced crop once, check original digest and decode it in memory."""
import io
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from .build import OUT, ROLES, frames, require, table
from ..thermal_v4.utils import digest, read_json, save_json


def check(row):
    raw = Path(row.frame_path).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==row.crop_sha256,'Image changed '+row.frame_path)
    with Image.open(io.BytesIO(raw)) as im:
        im.load()
        require(min(im.size)>0,'Empty image '+row.frame_path)
    return row.frame_id


def main():
    audit = read_json(OUT/'validation.json')
    f = frames()
    used = set()
    for role in ROLES:
        path = OUT/(role+'.csv')
        require(digest(path)==audit['sha256'][path.name],'Manifest changed')
        x = table(path)
        used.update((x['first'].to_numpy()[:,None]+np.arange(8)).ravel())
    require(len(used)==audit['unique_frames'],'Frame coverage mismatch')
    refs = f.iloc[sorted(used)]
    with ThreadPoolExecutor(max_workers=4) as executor:
        for i,frame_id in enumerate(executor.map(check,refs.itertuples()),1):
            if i%1000==0 or i==len(refs):
                print(i,len(refs),flush=True)
    save_json(OUT/'image_check.json',dict(sha256_verified=len(refs),decoded=len(refs),
                                         manifest_sha256=digest(OUT/'validation.json')))


if __name__=='__main__':
    main()
