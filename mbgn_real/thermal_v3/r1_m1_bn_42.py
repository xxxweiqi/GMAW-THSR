"""Run only the five V3 R1 M1 folds. Use the original single-run training routine."""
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
out = root/'R1_M1_bn_42_20261219'
dest = out/'runs'
jobs = [(f,'M1',42) for f in range(1,6)]
control = root/'paired_42_20261219/runs'
intervention = "R1: use fixed pretrained visual BatchNorm2d statistics during training; preserve affine trainability"
original_epoch = v.train_epoch
original_log = r.experiment_log
original_eval = r.evaluate

def bn_epoch(net,opt,scaler,x,ids,mode,seed,epoch,weights,pos):
    # Original train_epoch calls net.train() each epoch. Switch only visual BN
    # back to eval immediately before the first minibatch and check every batch.
    bn=[b for b in net.vision.modules() if isinstance(b,torch.nn.BatchNorm2d)]
    gamma_beta=[p for b in bn for p in b.parameters() if p.requires_grad]
    assert len(bn)==20 and sum(p.numel() for p in gamma_beta)==7680
    assert sum(p.numel() for p in net.parameters() if p.requires_grad)==13091814
    assert all(any(p is q for g in opt.param_groups for q in g['params']) for p in gamma_beta)
    def buffers():
        return [t.detach().clone() for b in bn for t in (b.running_mean,b.running_var,b.num_batches_tracked)]
    before=buffers()
    affine=[p.detach().clone() for p in gamma_beta]
    batches=0
    def check(model,inputs):
        nonlocal batches
        if batches==0:
            for b in bn: b.eval()
        assert model.training and model.base.head.training and model.vision.stage4.training
        assert all(not b.training for b in bn)
        batches+=1
    handle=net.register_forward_pre_hook(check)
    try:
        loss=original_epoch(net,opt,scaler,x,ids,mode,seed,epoch,weights,pos)
    finally:
        handle.remove()
    assert batches==(len(ids)+v.BATCH-1)//v.BATCH
    assert all(torch.equal(a,b) for a,b in zip(before,buffers()))
    changed=sum(not torch.equal(a,b.detach()) for a,b in zip(affine,gamma_beta))
    assert changed>0
    print('BN audit',epoch,'batches',batches,'buffers unchanged',len(before),'affine updated',changed,'of',len(affine),flush=True)
    return loss

def log_r1(folder,cfg,protocol,status):
    original_log(folder,cfg,protocol,status)
    path=folder/'experiment_log.yaml'
    log=r.yaml.safe_load(path.read_text(encoding='utf8'))
    log.update(experiment_id='V3_R1_'+folder.name,hypothesis=intervention,
               primary_comparison='R1 vs original M1, held-out fold AP and validation loss trajectories')
    log['method']['visual_bn']=intervention
    path.write_text(r.yaml.safe_dump(log,allow_unicode=True,sort_keys=False),encoding='utf8')

def record_final(net,x,mode,rows,ids,folder,*args):
    # Keep the terminal weights for diagnosis only. Test evaluation uses best.pt.
    last=torch.load(str(folder/'last.pt'),map_location='cpu')
    r.save_pt(folder/'terminal.pt',dict(epoch=len(last['history']),model=last['model']))
    del last
    return original_eval(net,x,mode,rows,ids,folder,*args)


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
    assert v.digest(src/'split.csv')==v.digest(control/'split.csv')
    assert p==r.read(control/'protocol.json')
    p.update(parent_identity=p.pop('identity'),jobs=[list(j) for j in jobs],stages=['main'],
             intervention=intervention,entry_sha256=v.digest(Path(__file__)),
             primary='paired fold AP R1 - original M1',secondary='validation losses, within-weld AUROC, macro F1')
    p['identity']=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()
    if (dest/'protocol.json').exists(): assert p==r.read(dest/'protocol.json')
    else: r.write_json(dest/'protocol.json',p)
    shutil.copyfile(__file__,dest/Path(__file__).name)
    v.train_epoch=bn_epoch
    r.experiment_log=log_r1
    r.evaluate=record_final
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
        cfg=r.read(dest/f'fold{fold}_M1_42/config.json')
        ref=r.read((src if fold<3 else control)/f'fold{fold}_M1_42/config.json')
        for key in ('normalization','trainable','total','seams','seed','group','pos_weight','mode'):
            assert cfg[key]==ref[key],key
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

