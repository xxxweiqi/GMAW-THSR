"""Validate original source hashes, resume only the missing welds, keep a durable progress log."""
from stage_v2 import *
from datetime import datetime
def resume(src):
    status=DATA/'stage.json'
    def log(phase,**more):
        stamp=datetime.now().isoformat(timespec='seconds')
        print(stamp,phase,more,flush=True)
        with (DATA/'resume.log').open('a',encoding='utf8') as f:
            print(stamp,phase,more,file=f)
        write_json(status,dict(phase=phase,updated=stamp,**more))
    try:
        rows=list(read_csv(DATA/'selected.csv'))
        for r in rows:
            for k in ('added','a','b','raw_bytes'):r[k]=int(r[k])
        manifest=DATA/'training_manifest.csv'
        photos=read(DATA/'photos.json')
        assert photos['n']==len(rows)==2100 and photos['manifest']==digest(manifest)
        m=list(read_csv(manifest))
        assert [r['sample_id'] for r in m]==[r['sample_id'] for r in rows]
        for r,t in zip(rows,m):
            for k in ('label','split','seam_id','a','b'):
                assert str(r[k])==t[k]
        log('checking_sources')
        paths=get_photos([r for r in rows if r['added']],src)
        for t in m:
            if t['added']=='1' and digest(paths[t['sample_id']])!=t['source_sha256']:
                raise IOError('New raw image mismatch '+t['sample_id'])
        seams=sorted({r['seam_id'] for r in rows})
        for i,s in enumerate(seams,1):
            log('signals',seam=s,index=i,total=len(seams))
            signals([r for r in rows if r['seam_id']==s],src)
        log('ready',n=len(rows),cache=signature(),manifest=digest(manifest))
    except BaseException as exc:
        log('incomplete',error=repr(exc))
        raise
if __name__=='__main__':
    with exclusive(DATA/'v2.lock'):resume(Path('F:/Data_GMAW'))
