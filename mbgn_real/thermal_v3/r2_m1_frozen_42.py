"""Run only the five V3 R2 M1 folds. Use the original single-run training routine."""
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
out = root/'R2_M1_frozen_drop40_42_20261219'
dest = out/'runs'
jobs = [(f,'M1',42) for f in range(1,6)]
control = root/'paired_42_20261219/runs'
intervention = "R2: fixed pretrained vision including BN affine and statistics, classifier dropout 0.25 -> 0.40"
original_epoch = v.train_epoch
original_log = r.experiment_log
original_eval = r.evaluate
original_model = exp.model

def model_r2(group,mode,seed,weights):
    assert group=='M1' and seed==42
    net,opt,scaler=original_model(group,mode,seed,weights)
    count=lambda: sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert count()==13091814
    net.vision.requires_grad_(False).eval()
    assert count()==2598374
    drop=net.base.head[3]
    assert isinstance(drop,torch.nn.Dropout) and drop.p==0.25
    drop.p=0.40
    for g in opt.param_groups:
        g['params']=[p for p in g['params'] if p.requires_grad]
    active=[id(p) for g in opt.param_groups for p in g['params']]
    assert sorted(active)==sorted(id(p) for p in net.parameters() if p.requires_grad)
    print('trainable',count(),'classifier dropout',drop.p,flush=True)
    return net,opt,scaler

def frozen_epoch(net,opt,scaler,x,ids,mode,seed,epoch,weights,pos):
    # Original train_epoch calls net.train(). Restore backbone eval before its first forward.
    before={k:t.clone() for k,t in net.vision.state_dict().items()}
    head=net.base.head[-1].weight.detach().clone()
    assert not any(p.requires_grad for p in net.vision.parameters())
    batches=0
    def check(model,inputs):
        nonlocal batches
        if batches==0: model.vision.eval()
        assert model.training and model.base.head[3].training and model.base.head[3].p==.40
        assert all(not m.training for m in model.vision.modules())
        batches+=1
    handle=net.register_forward_pre_hook(check)
    try:
        loss=original_epoch(net,opt,scaler,x,ids,mode,seed,epoch,weights,pos)
    finally:
        handle.remove()
    assert batches==(len(ids)+v.BATCH-1)//v.BATCH
    assert all(torch.equal(t,before[k]) for k,t in net.vision.state_dict().items())
    assert not torch.equal(head,net.base.head[-1].weight.detach())
    print('Frozen audit',epoch,'batches',batches,'vision tensors unchanged',len(before),'head updated',flush=True)
    return loss

def log_r2(folder,cfg,protocol,status):
    original_log(folder,cfg,protocol,status)
    path=folder/'experiment_log.yaml'
    log=r.yaml.safe_load(path.read_text(encoding='utf8'))
    log.update(experiment_id='V3_R2_'+folder.name,hypothesis=intervention,
               primary_comparison='R2 vs R0 and R1, held-out fold AP and validation loss trajectories')
    log['method']['intervention']=intervention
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
             primary='paired fold AP R2 vs R0 and R1',secondary='validation losses, within-weld AUROC, macro F1')
    p['identity']=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()
    if (dest/'protocol.json').exists(): assert p==r.read(dest/'protocol.json')
    else: r.write_json(dest/'protocol.json',p)
    shutil.copyfile(__file__,dest/Path(__file__).name)
    assert r.ex is exp
    exp.model=model_r2
    v.train_epoch=frozen_epoch
    r.experiment_log=log_r2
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
        assert cfg['trainable']==2598374
        for key in ('normalization','total','seams','seed','group','pos_weight','mode'):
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

