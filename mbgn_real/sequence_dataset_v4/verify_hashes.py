"""Compare persisted digests; never updates the reference checksums."""
import argparse
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from common import ROOT, REP, META, ELEC, sha, path


def verify(mode):
    files={}
    if mode in ('outputs','all'):
        for name,sig in json.loads((REP/'checksums.json').read_text(encoding='utf8')).items():
            files[ROOT/name]=sig
    if mode in ('inputs','all'):
        for name,sig in json.loads((META/'input_hashes.json').read_text(encoding='utf8')).items():
            files[Path(name)]=sig
        for row in pd.read_csv(META/'signals.csv').itertuples():
            files[Path(row.source)]=row.sha256
            if row.valid:
                files[ELEC/f'{row.seam_id}_{row.channel}.f64']=row.cache_sha256
        imgs=pd.read_csv(META/'images.csv',keep_default_na=False)
        for kind in ['raw','crop']:
            recorded=set(imgs[imgs.kind==kind].name)
            disk={p.name for p in path(kind).iterdir() if p.is_file()}
            if recorded!=disk:
                raise ValueError('Image list changed '+kind)
        for row in imgs.itertuples():
            if row.sha256:
                files[path(row.kind)/row.name]=row.sha256
    items=list(files)
    with ThreadPoolExecutor(6) as workers:
        for start in range(0,len(items),500):
            batch=items[start:start+500]
            for p,digest in zip(batch,workers.map(sha,batch)):
                if digest!=files[p]:
                    raise ValueError('Content changed: '+str(p))
    print('Verified SHA-256:',len(files))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['inputs','outputs','all'],default='outputs',nargs='?')
    verify(parser.parse_args().mode)
