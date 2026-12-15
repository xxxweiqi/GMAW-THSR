"""Prepare a separate dataset. Never launch training or overwrite prior runs."""
from plan_v2 import *
import os,shutil,argparse
sys.path.insert(0,str(BASE/'thermal_mbgn'))
from prepare import features,valid,write_json,torch,np
from train import exclusive
from crops_v2 import previous,detect,detector
from source import difference
torch.set_num_threads(4)
def signature():
    names=[DATA/'selected.csv',HASHES,BASE/'thermal_mbgn/inputs.py',BASE/'thermal_mbgn/model.py',HERE/'stage_v2.py']
    return hashlib.sha256(''.join(digest(p) for p in names).encode()).hexdigest()[:16]
def cache_dir():
    return DATA/('samples_'+signature())
def signals(group,src,local=False):
    seam=group[0]['seam_id']
    dest=cache_dir()
    dest.mkdir(exist_ok=True,parents=True)
    p=dest/(seam+'.npz')
    if valid(p,group):return
    if local:
        current=src/'current'/(seam+'.txt')
        voltage=src/'voltage'/(seam+'.txt')
    else:
        current=src/'voltage/current'/(seam+'.txt')
        voltage=src/'voltage'/(seam+'.txt')
    print('Reading',seam,len(group),'anchors',flush=True)
    values=features(group,current,voltage)
    old=V1/(seam+'.npz')
    ids=[i for i,r in enumerate(group) if not r['added']]
    if not valid(old,[group[i] for i in ids]): raise IOError(old)
    with np.load(old,allow_pickle=False) as z:
        for name,x in values.items():
            if not np.allclose(x[ids],z[name],rtol=1e-6,atol=1e-7):
                raise ValueError('V1 signal replay mismatch '+seam+' '+name)
    tmp=p.with_suffix('.tmp.npz')
    np.savez(tmp,keys=[x['sample_id'] for x in group],**values)
    tmp.replace(p)
    p.with_suffix('.sha256').write_text(digest(p))
    if not valid(p,group): raise IOError(p)
def get_photos(rows,src):
    labels,meta=difference(src)
    if meta['list_sha256']!=read(AUDIT)['list_sha256']: raise ValueError('Source lists changed')
    paths={}; missing=[]
    folder=DATA/'originals'
    folder.mkdir(exist_ok=True)
    for r in rows:
        k=r['sample_id']
        if labels[r['seam_id'],r['camera_time']]!=r['label']:raise ValueError('Source label '+k)
        p=src/r['raw_source']
        q=folder/p.name
        if not p.is_file() or p.stat().st_size!=r['raw_bytes']:
            missing.append(dict(sample_id=k,path=str(p)))
            continue
        if not q.exists():
            tmp=q.with_suffix('.tmp')
            shutil.copyfile(p,tmp)
            if tmp.stat().st_size!=r['raw_bytes']: raise IOError(p)
            tmp.replace(q)
        if digest(q)!=digest(p):raise ValueError('Changed original '+str(p))
        paths[k]=q
    if missing:
        atomic(DATA/'missing.csv',missing)
        raise IOError('Missing or changed files, see missing.csv')
    return paths
def stage(src,local):
    rows=plan()
    seams=sorted({r['seam_id'] for r in rows})
    if local:
        signals([r for r in rows if r['seam_id']=='LC0190125011'],ROOT/'data',True)
        print('Local signals checked. Remaining inputs require the external drive.')
        return
    status=DATA/'stage.json'
    write_json(status,dict(phase='checking'))
    try:
        added=[r for r in rows if r['added']]
        paths=get_photos(added,src)
        print('Source photos verified',len(paths))
        old=previous(rows)
        new=detect(detector(),added,paths,DATA/'native_crops')
        by_id={r['sample_id']:r for r in old+new}
        merged=[dict(**r,**{a:b for a,b in by_id[r['sample_id']].items() if a!='sample_id'}) for r in rows]
        if len({r['sha256'] for r in merged})!=len(rows): raise ValueError('Duplicate native images')
        atomic(DATA/'training_manifest.csv',merged)
        atomic(DATA/'low_confidence.csv',[r for r in merged if r['review']])
        for i,s in enumerate(seams,1):
            write_json(status,dict(phase='signals',seam=s,index=i,total=len(seams)))
            signals([r for r in rows if r['seam_id']==s],src)
        write_json(status,dict(phase='ready',n=len(rows),cache=signature(),manifest=digest(DATA/'training_manifest.csv')))
        print('READY. 2100 rows. No training started.',DATA)
    except BaseException as e:
        write_json(status,dict(phase='incomplete',error=str(e)[:500]))
        raise
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=Path('F:/Data_GMAW'))
    p.add_argument('--local',action='store_true')
    a=p.parse_args()
    DATA.mkdir(exist_ok=True,parents=True)
    with exclusive(DATA/'v2.lock'):stage(a.source,a.local)
