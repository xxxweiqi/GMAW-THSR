"""Training is unreachable from CLI without the explicit authorization flag."""
import math
import random
import sys
import time
from datetime import datetime
from itertools import islice
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from .utils import OUT, HERE, ROOT, save_json, read_json, digest, seed_all, device_for, parameters
from .models import build_model
from .data_adapter import loader, membership, fit_normalization, inputs
from .losses import loss_terms
from .metrics import scores, validation_threshold
from .predict import infer, probability
from .check_environment import environment


def save_checkpoint(path,obj):
    tmp = path.with_suffix('.tmp')
    torch.save(obj,str(tmp))
    tmp.replace(path)


def rng_state(train,val):
    return dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        train=train.generator.get_state(),val=val.generator.get_state())


def restore_rng(state,train,val):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])
    train.generator.set_state(state['train'])
    val.generator.set_state(state['val'])


def optimizer_for(model,c):
    visual,other = [],[]
    for name,p in model.named_parameters():
        if p.requires_grad:
            (visual if name.startswith('branches.images.backbone.') else other).append(p)
    groups = [dict(params=other,lr=c['other_modules_lr'])]
    if visual:
        groups.append(dict(params=visual,lr=c['visual_backbone_lr']))
    optimizer = torch.optim.AdamW(groups,weight_decay=c['weight_decay'])
    def multiplier(epoch):
        warm = c['warmup_epochs']
        if epoch<warm:
            return (epoch+1)/max(1,warm)
        pct = min(1.,(epoch-warm)/max(1,c['max_epochs']-warm))
        return (1+math.cos(math.pi*pct))/2
    return optimizer,torch.optim.lr_scheduler.LambdaLR(optimizer,multiplier)


def train_epoch(model,train,stats,c,device,opt,scaler,epoch,run):
    train.dataset.base.epoch = epoch
    model.train()
    stream = iter(train)
    ys,ps = [],[]
    numerator = denominator = 0.
    step = 0
    while True:
        group = list(islice(stream,c['gradient_accumulation_steps']))
        if not group:
            break
        # One denominator over actual examples (or event weights), including the tail.
        norm = sum(float(x['loss_weight'].sum()) if c['loss']=='event' else len(x['label']) for x in group)
        opt.zero_grad(set_to_none=True)
        for batch in group:
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                logits = model(**inputs(batch,model,stats,device))
            num,den = loss_terms(logits,batch,c)
            if not torch.isfinite(num):
                raise FloatingPointError('Nonfinite loss')
            scaler.scale(num/norm).backward()
            numerator += float(num.detach())
            denominator += float(den)
            ys.extend(batch['label'].tolist())
            ps.extend(probability(logits.detach(),c['calibration']).cpu().tolist())
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(),c['gradient_clip_norm'])
        scaler.step(opt)
        scaler.update()
        step += 1
        if step==1 or step%c['log_interval']==0:
            progress = dict(status='training',epoch=epoch+1,windows=len(ys),
                            total=len(train.dataset),loss=numerator/denominator)
            save_json(run/'status.json',progress)
            print(progress,flush=True)
    return numerator/denominator,scores(ys,ps,.5)


def check_run(run):
    run = Path(run).resolve()
    if OUT.resolve() not in run.parents or not run.name.startswith('run_'):
        raise ValueError('Expected data/thermal_v4/.../run_*')
    return run


def run_training(c, *, execute_train=False, resume=None, execute_test=False):
    if execute_train is not True:
        raise PermissionError('Use --execute-train to enable training')
    device = device_for(c)
    seed_all(c['seed'])
    identity = membership(c['fold'])
    if resume:
        run = check_run(resume)
        if (run/'threshold.json').exists():
            raise ValueError('Already frozen. Use evaluate for final test.')
        state = torch.load(str(run/'last.pt'),map_location='cpu')
        if state['config']!=c or state['membership']!=identity:
            raise ValueError('Resume config or membership differs')
    else:
        run = OUT/c['experiment']/f"fold_{c['fold']}"/f"seed_{c['seed']}"/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
        run.mkdir(exist_ok=False,parents=True)
        (run/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False),encoding='utf8')
        save_json(run/'membership.json',identity)
    print('Run',run,flush=True)
    log = dict(experiment=c['experiment'],fold=c['fold'],seed=c['seed'],started=datetime.now().isoformat(),
               command=sys.argv,environment=environment(),membership=identity,
               code={str(p.relative_to(HERE)):digest(p) for p in HERE.rglob('*.py')},
               inputs='sequence_dataset_v4 fixed train_2to1, natural val/test',status='training')
    log_path = run/'experiment_log.yaml'
    if resume:
        original = yaml.safe_load(log_path.read_text(encoding='utf8'))
        if original['code']!=log['code']:
            raise ValueError('Code changed since initial run')
        log = original
        log.setdefault('resumes',[]).append(datetime.now().isoformat())
    log_path.write_text(yaml.safe_dump(log,sort_keys=False),encoding='utf8')
    train,val = loader(c,'train'),loader(c,'val')
    stats = state['normalization'] if resume else fit_normalization(train.dataset)
    save_json(run/'normalization.json',stats)
    model = build_model(c,initialize=not resume).to(device)
    save_json(run/'model_parameters.json',parameters(model))
    (run/'model_summary.txt').write_text(str(model),encoding='utf8')
    opt,sched = optimizer_for(model,c)
    scaler = torch.cuda.amp.GradScaler(enabled=c['mixed_precision'] and device.type=='cuda')
    first,best,stale,history = 0,-1.,0,[]
    if resume:
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        sched.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        first,best,stale,history = state['epoch'],state['best'],state['stale'],state['history']
        restore_rng(state['rng'],train,val)
        if digest(run/'best.pt')!=state['best_hash']:
            # A crash after saving a new best but before committing last.pt.
            previous = run/'previous_best.pt'
            if not previous.exists() or digest(previous)!=state['best_hash']:
                raise ValueError('Inconsistent best checkpoint')
            previous.replace(run/'best.pt')
        del state
    for epoch in range(first,c['max_epochs']):
        if stale>=c['early_stopping_patience']:
            break
        start = time.monotonic()
        lr = [g['lr'] for g in opt.param_groups]
        tl,tm = train_epoch(model,train,stats,c,device,opt,scaler,epoch,run)
        pred,vl,_ = infer(model,val,stats,c,device)
        vm = scores(pred.label,pred.probability,.5)
        if vm['ap'] is None:
            raise ValueError('AP undefined on validation')
        row = dict(epoch=epoch+1,train_loss=tl,val_loss=vl,lr=lr[0],backbone_lr=lr[1] if len(lr)>1 else 0.,
                   seconds=time.monotonic()-start)
        for k in ('ap','precision','recall','undercut_f1','macro_f1'):
            row['train_'+k],row['val_'+k] = tm[k],vm[k]
            row['gap_'+k] = tm[k]-vm[k] if tm[k] is not None and vm[k] is not None else None
        history.append(row)
        pd.DataFrame(history).to_csv(run/'history.csv',index=False)
        sched.step()
        if vm['ap']>best:
            best,stale = vm['ap'],0
            if (run/'best.pt').exists():
                import shutil
                shutil.copyfile(run/'best.pt',run/'previous_best.pt')
            save_checkpoint(run/'best.pt',dict(model=model.state_dict(),epoch=epoch+1,ap=best))
        else:
            stale += 1
        save_checkpoint(run/'last.pt',dict(model=model.state_dict(),optimizer=opt.state_dict(),
            scheduler=sched.state_dict(),scaler=scaler.state_dict(),epoch=epoch+1,best=best,
            best_hash=digest(run/'best.pt'),stale=stale,history=history,config=c,normalization=stats,
            membership=identity,rng=rng_state(train,val)))
        save_json(run/'status.json',dict(status='epoch_complete',epoch=epoch+1,best_ap=best,stale=stale))
        print(row,flush=True)
    selected = torch.load(str(run/'best.pt'),map_location='cpu')
    model.load_state_dict(selected['model'])
    pred,vl,weights = infer(model,val,stats,c,device,run)
    threshold = validation_threshold(pred)
    pred.to_csv(run/'predictions_val.csv',index=False)
    weights.to_csv(run/'attention_weights.csv',index=False)
    frozen = dict(threshold=threshold,validation_ap=selected['ap'],epoch=selected['epoch'],
                  criterion='val undercut F1, highest threshold on ties',
                  hashes={n:digest(run/n) for n in ['best.pt','normalization.json','config.yaml',
                          'membership.json','predictions_val.csv']})
    save_json(run/'threshold.json',frozen)
    log.update(status='frozen',best_epoch=selected['epoch'],threshold=threshold,validation_loss=vl)
    log_path.write_text(yaml.safe_dump(log,sort_keys=False),encoding='utf8')
    save_json(run/'status.json',dict(status='frozen',epoch=selected['epoch']))
    if execute_test:
        del model,opt,sched,scaler,train,val
        from .evaluate import evaluate_run
        evaluate_run(run,execute_test=True)
    return run
