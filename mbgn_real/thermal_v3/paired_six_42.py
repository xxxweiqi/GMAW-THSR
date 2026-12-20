"""Run only the six approved V3 jobs. Use the original single-run training routine."""
import sys, shutil, json, hashlib
from pathlib import Path
if not sys.flags.isolated or not sys.flags.no_site or not __debug__:
    raise RuntimeError("Use -I -S -X utf8 -B -u")
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from launch import v, exp, torch
import runner_v3 as r

root = v.ROOT/'data/thermal_v3'
src = root/'V3_2bbc2b3d7d8d'
out = root/'paired_42_20261219'
dest = out/'runs'
jobs = [(f,m,42) for f in (3,4,5) for m in ('M2','M1')]

def train():
    p = r.read(src/'protocol.json')
    identity = hashlib.sha256(json.dumps({k:w for k,w in p.items() if k!='identity'},sort_keys=True).encode()).hexdigest()
    assert identity == p['identity'] and identity.startswith('2bbc2b3d7d8d')
    assert all(list(j) in p['jobs'] for j in jobs)
    weights = v.pretrain()
    assert v.AMP and str(v.DEVICE).startswith('cuda') and v.digest(weights)==p['weight_hash']
    runtime=dict(gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,torch=str(torch.__version__),
                 batch=v.BATCH,epochs=v.MAX_EPOCH,min_epochs=v.MIN_EPOCH,patience=v.PATIENCE,
                 taus_s=list(v.TAUS),manifest=v.digest(v.PAIRS),cache=v.cache_dir().name)
    print(runtime,flush=True)
    for k,val in runtime.items():
        assert val==p[k], (k,val,p[k])
    for name,h in p['files'].items():
        locations = [here/name,v.HERE/name,v.BASE/'thermal_mbgn'/name,r.TEMPLATE.parent/name]
        assert any(path.is_file() and v.digest(path)==h for path in locations),name
    assert {x.stem:v.digest(x) for x in v.cache_dir().glob('*.npz')}==p['cache_hashes']
    dest.mkdir(exist_ok=True)
    if (dest/'protocol.json').exists():
        assert v.digest(dest/'protocol.json')==v.digest(src/'protocol.json')
    else:
        shutil.copyfile(src/'protocol.json',dest/'protocol.json')
    state=dict(phase='loading',runs=[],started=r.stamp(),device=runtime['gpu'],total=len(jobs),done=0)
    r.publish(out,dest,state)
    rows,base,data=exp.read_data()
    r.save_csv(dest/'split.csv',[{k:row[k] for k in ['sample_id','seam_id','label','a','b']+['fold_'+str(i) for i in range(1,6)]} for row in rows])
    assert v.digest(dest/'split.csv')==v.digest(src/'split.csv')
    splits={i:exp.split(rows,i) for i in range(1,6)}
    r.write_json(dest/'execution.json',dict(jobs=jobs,protocol_identity=identity,split_sha256=v.digest(src/'split.csv'),
        verified_runtime=runtime,entry_sha256=v.digest(Path(__file__)),origin=src.name,started=state['started']))
    print('Verified original protocol, code, weights, ROI, 15 caches and split. Only:', jobs,flush=True)
    for fold,g,seed in jobs:
        rec,ids=splits[fold]
        result=r.one(out,dest,state,p,weights,rec,ids,base,data,g,seed,fold)
        if result is None:
            state.update(phase='paused')
            r.publish(out,dest,state)
            return
        state['runs'].append(result)
        state.update(done=len(state['runs']),phase='evaluated',fold=fold,group=g,seed=seed)
        r.save_csv(dest/'summary.csv',state['runs'])
        r.publish(out,dest,state)
        print(r.stamp(), 'finished', state['done'],result,flush=True)
    state.update(phase='complete',finished=r.stamp())
    r.publish(out,dest,state)

if __name__=='__main__':
    out.mkdir(exist_ok=True)
    with v.exclusive(root/'v3.lock'):
        train()

