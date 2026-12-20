"""Read every text row once, preserving exact source row offsets."""
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from common import ELEC, META, ROOT, CFG, dump, save, sha


class Reader:
    def __init__(self, f):
        self.file = f
        self.digest = hashlib.sha256()

    def read(self, n=-1):
        block = self.file.read(n)
        self.digest.update(block)
        return block


def scan(source, full):
    s, kind = source.stem, source.parent.name
    file = ELEC/f'{s}_{kind}.f64'
    info = file.with_suffix('.json')
    st = source.stat()
    key = dict(seam_id=s, channel=kind, source=str(source), bytes=st.st_size,
               mtime=st.st_mtime_ns, parser=sha(__import__('pathlib').Path(__file__)))
    if info.exists() and not full:
        old = json.loads(info.read_text(encoding='utf8'))
        if (all(old.get(k)==v for k,v in key.items()) and file.exists()
                and old['cache_sha256']==sha(file)):
            return old
    tmp = file.with_suffix('.part')
    lo,hi = np.inf,-np.inf
    count = extreme = 0
    valid = True
    # Diagnostic ranges only. No clipping or winsorisation.
    limit = dict(current=1000,voltage=100)[kind]
    try:
        with source.open('rb') as stream, tmp.open('wb') as dest:
            reader = Reader(stream)
            with pd.read_csv(reader,header=None,dtype=np.float64,chunksize=1000000,
                             quoting=3,skip_blank_lines=False,na_filter=False) as chunks:
                for part in chunks:
                    if part.shape[1]!=1:
                        raise ValueError('not single column')
                    x = part.values[:,0]
                    if not np.isfinite(x).all():
                        raise ValueError('nonfinite')
                    lo,hi = min(lo,float(x.min())),max(hi,float(x.max()))
                    extreme += int(np.count_nonzero((x<=0)|(x>limit)))
                    count += len(x)
                    x.astype('<f8',copy=False).tofile(dest)
            if stream.tell()!=st.st_size or not count:
                raise ValueError('incomplete')
    except (ValueError, pd.errors.ParserError):
        valid = False
    issues = dict(blank=0,non_numeric=0,nan=0,inf=0)
    if not valid:
        count = 0
        with source.open('rb') as f:
            for count,line in enumerate(f,1):
                if not line.strip():
                    issues['blank']+=1
                    continue
                try:
                    z = float(line)
                except ValueError:
                    issues['non_numeric']+=1
                    continue
                issues['nan']+=int(np.isnan(z))
                issues['inf']+=int(np.isinf(z))
        lo=hi=extreme=None
    if source.stat()!=st and source.stat().st_mtime_ns!=st.st_mtime_ns:
        raise RuntimeError('Source changed '+s)
    if valid:
        tmp.replace(file)
    rec = dict(**key, rows=count, minimum=lo, maximum=hi, flagged=extreme, valid=valid,
               **issues,sha256=reader.digest.hexdigest() if valid else sha(source),
               cache_sha256=sha(file) if valid else '')
    dump(info,rec)
    print(s,kind,count,lo,hi,flush=True)
    return rec


def audit_signals(full=False):
    files = sorted(p for k in ['current','voltage']
                   for p in (ROOT/'data/data_original'/k).glob('*.txt'))
    with ThreadPoolExecutor(CFG['signal_workers']) as pool:
        df = pd.DataFrame(pool.map(lambda p:scan(p,full), files))
    prior = ROOT/'data/mbgn_runs/suite_20261214_135206_496844/signal_hashes.json'
    if prior.exists():
        ref = json.loads(prior.read_text(encoding='utf-8-sig'))
        df['matches_archive'] = [ref.get(r.seam_id,{}).get(r.channel,{}).get('sha256')==r.sha256
                                 for r in df.itertuples()]
    save(df,META/'signals.csv')
    return df


if __name__=='__main__':
    audit_signals('--full' in sys.argv)
