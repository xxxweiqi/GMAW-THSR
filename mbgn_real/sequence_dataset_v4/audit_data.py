"""Content decode with restartable, bounded image audit."""
import hashlib
import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import pandas as pd
from common import META, CFG, path, save, sha


def decode(row):
    kind, name, size, mtime = row
    try:
        p = path(kind)/name
        with p.open('rb') as stream:
            data = stream.read()
            observed = os.fstat(stream.fileno()).st_mtime_ns
        digest = hashlib.sha256(data).hexdigest()
        fmt = 'PNG' if data.startswith(b'\x89PNG') else 'JPEG' if data[:2]==b'\xff\xd8' else 'other'
        im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if im is None or (fmt=='JPEG' and not data.endswith(b'\xff\xd9')):
            raise ValueError('incomplete decode')
        if len(data)!=size or observed!=mtime:
            raise ValueError('changed during read')
        return (*row, digest, hashlib.sha256(im).hexdigest(), fmt, *im.shape[1::-1], '')
    except Exception as exc:
        return (*row, '', '', '', 0, 0, str(exc))


def audit_images(full=False):
    cv2.setNumThreads(1)
    with sqlite3.connect(META/'image_cache.sqlite') as db, ThreadPoolExecutor(CFG['image_workers']) as pool:
        db.execute('create table if not exists images(kind,name,bytes,mtime,sha256,pixel_sha256,codec,w,h,error,primary key(kind,name))')
        version = 101492800  # decode schema v1, unchanged by handle-based file checks
        if db.execute('pragma user_version').fetchone()[0]!=version:
            full=True
            db.execute('delete from images')
            db.execute('pragma user_version='+str(version))
        cached = set(db.execute("select kind,name,bytes,mtime from images where error=''"))
        current = []
        for kind in ('crop','raw'):
            items = []
            with os.scandir(path(kind)) as files:
                for f in files:
                    if f.is_file():
                        st = f.stat()
                        items.append((kind,f.name,st.st_size,st.st_mtime_ns))
            current.extend(items)
            pending = sorted(x for x in items if full or x not in cached)
            print(kind,len(items),'pending',len(pending),flush=True)
            for i in range(0,len(pending),500):
                checked = list(pool.map(decode,pending[i:i+500]))
                db.executemany('insert or replace into images values(?,?,?,?,?,?,?,?,?,?)',checked)
                db.commit()
                if i%5000==0:
                    print(kind,i+500,flush=True)
        result = pd.read_sql_query('select * from images',db)
        result = result.merge(pd.DataFrame(current,columns=result.columns[:4]),how='inner')
        save(result.sort_values(['kind','name']), META/'images.csv')
        print(result.groupby(['kind','codec']).size())


if __name__=='__main__':
    audit_images('--full' in sys.argv)
