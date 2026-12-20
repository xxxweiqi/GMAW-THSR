"""Run only the five V3 R3 M1 folds. Use the original single-run training routine."""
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
out = root/'R3_M1_lite130_42_20261219'
dest = out/'runs'
jobs = [(f,'M1',42) for f in range(1,6)]
control = root/'paired_42_20261219/runs'
from torch import nn
from model import Residual1D
import engine

intervention = ("R3 M1 Lite: fully trainable pretrained ResNet18 stem and stages 1-2, "
    "wave 32/48/96/160, 128-wide cross-attention and short-power gate, "
    "mean visual fusion without BiFPN, classifier dropout 0.25")
original_epoch = v.train_epoch
original_log = r.experiment_log
original_eval = r.evaluate
N_PARAMS = 1300417

class SmallVision(nn.Module):
    def __init__(self,weights):
        super().__init__()
        ref=engine.resnet18()
        ref.load_state_dict(torch.load(str(weights),map_location='cpu'))
        self.first=nn.Sequential(ref.conv1,ref.bn1,ref.relu,ref.maxpool,ref.layer1)
        self.second=ref.layer2
        self.pool=nn.AvgPool2d(4,4,ceil_mode=True,count_include_pad=False)
    def forward(self,images):
        a=self.first(images)
        b=self.second(a)
        return self.pool(a),self.pool(b)

class LiteM1(nn.Module):
    def __init__(self,weights):
        super().__init__()
        self.vision=SmallVision(weights)
        self.wave=nn.Sequential(nn.Conv1d(2,32,15,5,7,bias=False),nn.GroupNorm(8,32),
            nn.SiLU(),nn.MaxPool1d(2),Residual1D(32,32,1),Residual1D(32,48,2),Residual1D(48,96,4))
        self.last=Residual1D(96,160,8)
        def project(d):
            return nn.Sequential(nn.Linear(d,128),nn.SiLU(),nn.LayerNorm(128))
        self.s_proj=nn.ModuleList([project(96),project(160)])
        self.v_proj=nn.ModuleList([project(64),project(128)])
        self.attention=nn.MultiheadAttention(128,4,batch_first=True)
        self.conditioner=nn.Sequential(nn.Linear(4,32),nn.SiLU(),nn.Linear(32,256))
        nn.init.zeros_(self.conditioner[-1].weight)
        nn.init.zeros_(self.conditioner[-1].bias)
        self.head=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,128),nn.SiLU(),nn.Dropout(.25),nn.Linear(128,1))

    def forward(self,groups,signal,context):
        b=len(signal)
        assert signal.shape==(b,2,10000) and context.shape==(b,4)
        low=self.wave(signal)
        tokens=torch.stack([proj(z.mean(-1)) for proj,z in zip(self.s_proj,(low,self.last(low)))],1)
        parts={}
        for ids,images in groups:
            a,c=self.vision(images)
            parts.setdefault((a.shape[2:],c.shape[2:]),[]).append((ids,a,c))
        scores=[]; pooled=[]; order=[]
        for pack in parts.values():
            ids=[i for g in pack for i in g[0]]
            order.extend(ids)
            vis=[proj(torch.cat([g[j] for g in pack]).flatten(2).transpose(1,2))
                 for j,proj in enumerate(self.v_proj,1)]
            keys=torch.cat(vis,1)
            scores.append(self.attention(tokens[ids],keys,keys,need_weights=False)[0])
            pooled.append((vis[0].mean(1)+vis[1].mean(1))*.5)
        assert sorted(order)==list(range(b))
        restore=v.np.argsort(order).tolist()
        gate=(torch.cat(scores)[restore]+self.conditioner(context).reshape(b,2,128)).sigmoid()
        return self.head(torch.cat((torch.cat(pooled)[restore],(tokens*gate).mean(1)),1)).squeeze(-1)

def model_r3(group,mode,seed,weights):
    assert group=='M1' and mode=='M2' and seed==42
    engine.seed_all(seed)
    net=LiteM1(weights).to(v.DEVICE)
    counts={name:sum(t.numel() for t in mod.parameters()) for name,mod in net.named_children()}
    print('Parameter counts',counts,sum(counts.values()),flush=True)
    assert all(t.requires_grad for t in net.parameters()) and sum(counts.values())==N_PARAMS
    groups=[dict(params=[t for k,t in net.named_parameters() if k.startswith('vision.')==vision],
                 lr=lr,peak=lr) for vision,lr in [(True,3e-5),(False,2e-4)]]
    opt=torch.optim.AdamW(groups,weight_decay=1e-3)
    assert sorted(id(t) for g in opt.param_groups for t in g['params'])==sorted(id(t) for t in net.parameters())
    return net,opt,torch.cuda.amp.GradScaler(enabled=v.AMP,init_scale=1024)

def lite_epoch(net,opt,scaler,x,ids,mode,seed,epoch,weights,pos):
    params=list(net.vision.parameters())
    before=[p.detach().clone() for p in params]
    buffers=[b for b in net.vision.modules() if isinstance(b,nn.BatchNorm2d)]
    bn_start=[b.num_batches_tracked.item() for b in buffers]
    head=net.head[-1].weight.detach().clone()
    batches=0
    def check(model,inputs):
        nonlocal batches
        assert model.training and model.head[3].training and model.head[3].p==.25
        assert all(m.training for m in model.vision.modules())
        batches+=1
    handle=net.register_forward_pre_hook(check)
    try:
        # Pretrained weights loaded at construction. Passing None here only bypasses
        # the original routine's forced eval() on the frozen early ResNet stages.
        loss=original_epoch(net,opt,scaler,x,ids,mode,seed,epoch,None,pos)
    finally:
        handle.remove()
    assert batches==(len(ids)+v.BATCH-1)//v.BATCH
    assert all(p.grad is not None and not torch.equal(p.detach(),a) for p,a in zip(params,before))
    deltas=[t.num_batches_tracked.item()-n for t,n in zip(buffers,bn_start)]
    assert len(set(deltas))==1 and deltas[0]>=batches,deltas
    assert not torch.equal(head,net.head[-1].weight.detach())
    print('Lite audit',epoch,'batches',batches,'vision updated',len(params),'BN active',len(buffers),'head updated',flush=True)
    return loss

def log_r3(folder,cfg,protocol,status):
    original_log(folder,cfg,protocol,status)
    path=folder/'experiment_log.yaml'
    log=r.yaml.safe_load(path.read_text(encoding='utf8'))
    log.update(experiment_id='V3_R3_'+folder.name,hypothesis=intervention,
               primary_comparison='R3 vs R0, R1 and R2, held-out fold AP and validation loss trajectories')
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
             primary='paired fold AP R3 vs R0, R1 and R2',secondary='validation losses, within-weld AUROC, macro F1')
    p['identity']=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()
    if (dest/'protocol.json').exists(): assert p==r.read(dest/'protocol.json')
    else: r.write_json(dest/'protocol.json',p)
    shutil.copyfile(__file__,dest/Path(__file__).name)
    assert r.ex is exp
    exp.model=model_r3
    v.train_epoch=lite_epoch
    r.experiment_log=log_r3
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
        assert cfg['trainable']==cfg['total']==N_PARAMS
        for key in ('normalization','seams','seed','group','pos_weight','mode'):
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

