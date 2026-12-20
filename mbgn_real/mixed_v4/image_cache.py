"""Immutable, shared cache of the verified grayscale inputs, before augmentation."""
import hashlib
import inspect
import io
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import PIL

from ..sequence_dataset_v4.dataset import picture
from ..thermal_v4.data_adapter import frame_ids
from ..thermal_v4.utils import DATA, OUT, digest, read_json, save_json
from .build import FRAMES, OUT as SPLIT, ROLES, require

ROOT = OUT.parent / 'cache' / 'mixed_41'


def decode(record):
    path, expected = record
    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, 'Crop changed: ' + path)
    return picture(io.BytesIO(raw))


def build(target, ids, source, key):
    cols = ['frame_id', 'frame_path', 'crop_sha256']
    table = pd.read_csv(DATA / FRAMES, usecols=cols, keep_default_na=False)
    rows = table.set_index('frame_id', verify_integrity=True).loc[ids]
    ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT, prefix='building-') as tmp:
        stage = Path(tmp)
        path = stage / 'images.npy'
        buf = np.lib.format.open_memmap(path, mode='w+', dtype=np.uint8, shape=(len(ids),224,224))
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                for begin in range(0, len(rows), 128):
                    part = rows.iloc[begin:begin+128]
                    records = zip(part.frame_path, part.crop_sha256)
                    for i, pixels in enumerate(pool.map(decode, records), begin):
                        buf[i] = pixels
                    if (i+1)%1024 == 0 or i+1 == len(ids):
                        print('Verified and cached frames:', i+1, '/', len(ids), flush=True)
            buf.flush()
        finally:
            del buf
        save_json(stage/'manifest.json', dict(key=key, source=source, sha256=digest(path),
                                              count=len(ids), shape=[len(ids),224,224], dtype='uint8'))
        try:
            stage.rename(target)
        except OSError:
            if not target.exists():
                raise


@lru_cache(maxsize=8)
def prepare(length=8, common=False):
    from .adapter import selected
    ids = np.unique(np.concatenate([frame_ids(selected(role,length,common),length)
                                    for role in ROLES])).astype('<i8')
    manifest = SPLIT / 'validation.json'
    expected = read_json(manifest)['source_sha256'][FRAMES]
    require(digest(DATA / FRAMES) == expected, 'Frame manifest changed')
    source = dict(split=digest(manifest), frames=expected, length=length, common=common,
                  frame_ids=hashlib.sha256(ids.tobytes()).hexdigest(),
                  pillow=PIL.__version__, decoder=hashlib.sha256(inspect.getsource(picture).encode()).hexdigest())
    key = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    target = ROOT / key
    if not target.exists():
        build(target, ids, source, key)
    info = read_json(target/'manifest.json')
    path = target / 'images.npy'
    require(info['key'] == key and info['source'] == source and digest(path) == info['sha256'],
            'Image cache checksum mismatch: ' + str(target))
    buf = np.load(path, mmap_mode='r', allow_pickle=False)
    require(buf.shape == (len(ids),224,224) and buf.dtype == np.uint8, 'Invalid image cache')
    return ImageCache(path, ids)


class ImageCache:
    def __init__(self, path, ids):
        self.path, self.ids, self.array = path, ids, None

    def __getstate__(self):
        # Windows spawn must never serialize the mapped image data.
        return dict(path=self.path, ids=self.ids, array=None)

    def read(self, ids):
        if self.array is None:
            self.array = np.load(self.path, mmap_mode='r', allow_pickle=False)
        start = int(np.searchsorted(self.ids, ids[0]))
        end = start + len(ids)
        require(np.array_equal(self.ids[start:end], ids), 'Missing or reordered frame in cache')
        return self.array[start:end].copy()


if __name__ == '__main__':
    store = prepare()
    print(store.path, len(store.ids))
