"""Resume from local raw frames if the workstation stopped during image preparation."""
from stage_v2 import *
from view_v2 import create
def local_photos():
    rows=list(read_csv(DATA/'selected.csv'))
    added=[r for r in rows if int(r['added'])]
    old=list(read_csv(DATA/'native_1515.csv'))
    assert len(added)==585 and len(old)==1515
    paths={r['sample_id']:DATA/'originals'/Path(r['raw_source']).name for r in added}
    for r in added:assert paths[r['sample_id']].stat().st_size==int(r['raw_bytes'])
    new=detect(detector(),added,paths,DATA/'native_crops')
    by_id={r['sample_id']:r for r in old+new}
    merged=[dict(**r,**{a:b for a,b in by_id[r['sample_id']].items() if a!='sample_id'}) for r in rows]
    assert len({r['sha256'] for r in merged})==len(rows)==2100
    atomic(DATA/'training_manifest.csv',merged)
    atomic(DATA/'low_confidence.csv',[r for r in merged if int(r['review'])])
    create()
    write_json(DATA/'photos.json',dict(n=len(rows),manifest=digest(DATA/'training_manifest.csv')))
if __name__=='__main__':
    with exclusive(DATA/'photos.lock'):local_photos()
