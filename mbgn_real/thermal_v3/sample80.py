"""V3 sample-level 80/20. Training and validation only. No whole-weld jobs."""
import sys,os
from pathlib import Path
if not sys.flags.isolated or not sys.flags.no_site:
    raise SystemExit('Use python -I -S -X utf8 -B -u mbgn_real/thermal_v3/sample80.py')
here=Path(__file__).absolute().parent
sys.path[:0]=[str(here),str(here.parent/'thermal_v2'),str(Path(sys.prefix)/'Lib/site-packages')]
import launch
from collections import Counter
import argparse,hashlib,json,shutil,time,traceback
import yaml
import numpy as np
import torch
import engine_v2 as v
import variants as ex
from sample_progress import stamp,publish
from runner_v2 import save_csv,save_pt,rows_at,TEMPLATE
from prepare import write_json,digest

def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def experiment_log(folder,cfg,protocol,status):
    log=yaml.safe_load(TEMPLATE.read_text('utf8'))
    log.update(record_status=status,experiment_id='V3_sample80_'+folder.name,experiment_date=cfg['started'][:10],
               hypothesis='Pre-window power history improves validation AP on sampled frames from observed welds',
               primary_comparison='M2 vs M1; M2 vs M3, validation AP',evidence_type='real_weld_experiment')
    log['data'].update(root=str(v.cache_dir()),manifest_sha256=protocol['split_hash'],
        native_file_hash_manifest=str(v.HASHES),split_freeze_date='2026-12-15',
        split_policy='80:20 by sample within weld and class',test_seams=[],**{k+'_seams':val for k,val in cfg['seams'].items()})
    log['method'].update(code_commit_or_archive_sha256=protocol['identity'],original_mbgn_or_reference='reference',
        resolved_config_path='config.json',seed=cfg['seed'],trainable_parameters=cfg['trainable'],
        use_heat=cfg['group'] not in ('M0','M1','B1','B2'),use_alignment=False,use_aux=False,
        future_input_allowed_s=None if cfg['group'] in ('H2','H3') else 0.)
    log['selection'].update(checkpoint_selection_rule='minimum validation weighted BCE',
        threshold_policy='maximum validation macro F1, tie nearest 0.5',threshold_selection_split='val',
        threshold_json_path='threshold.json',frozen_before_test=None)
    log['results'].update(run_directory=str(folder),prediction_csv='predictions_val.csv',
        metrics_json='metrics.json',evidence_limits=['weak normal labels','frame-level only',
        'offline duration mapping','shared welds','potential temporal overlap','same validation for selection and scoring','no test set'])
    log['deviations'].update(test_results_seen_before_changes=None,next_independent_validation_required=True)
    (folder/'experiment_log.yaml').write_text(yaml.safe_dump(log,allow_unicode=True,sort_keys=False),encoding='utf8')

def evaluate(net,x,mode,rows,ids,folder,group,seed,best,epoch,hist):
    val=ids['val']
    yv=x['label'][val].numpy().astype(int)
    pv=v.predict(net,x,val,mode).sigmoid().numpy()
    t=v.score_threshold(yv,pv)
    write_json(folder/'threshold.json',dict(threshold=t,epoch=epoch,split='val',
               validation=v.metrics(yv,pv,t),frozen_at=stamp()))
    pred=rows_at(rows,val,yv,pv,t)
    save_csv(folder/'predictions_val.csv',pred)
    sm=v.metrics(yv,pv,t)
    sm['macro_f1_fixed_05']=v.metrics(yv,pv,.5)['macro_f1']
    seams=np.array([p['seam_id'] for p in pred])
    by=[]
    for s in sorted(set(seams)):
        m=seams==s
        k=int(yv[m].sum())
        scores=v.metrics(yv[m],pv[m],t)
        tn,fp,fn,tp=scores['cm']
        by.append(dict(seam=str(s),n=int(m.sum()),positives=k,pairs=k*(int(m.sum())-k),
                       fpr=fp/max(1,tn+fp),**scores))
    save_csv(folder/'per_seam.csv',by)
    sm['within_auc']=sum(r['pairs']*(r['auc'] or 0) for r in by)/sum(r['pairs'] for r in by)
    tn,fp,fn,tp=sm['cm']
    result=dict(group=group,seed=seed,epochs=len(hist),best_epoch=epoch,
                threshold=t,val_loss=best,fpr=fp/max(1,tn+fp),**sm)
    write_json(folder/'metrics.json',result)
    return result

def one(root,run,state,protocol,weights,rows,ids,base,data,group,seed):
    folder=run/('%s_%d'%(group,seed))
    folder.mkdir(exist_ok=True)
    if (folder/'complete.json').is_file():
        if read(folder/'config.json')['identity']!=protocol['identity']:
            raise ValueError('Incompatible checkpoint')
        return read(folder/'complete.json')
    state.update(group=group,seed=seed,phase='training',history=[],best_epoch=0)
    print(stamp(),folder.name,'starting',flush=True)
    x,mode,norm=ex.inputs(rows,base,data,group,seed)
    net,opt,scaler=ex.model(group,mode,seed,weights)
    train,val=ids['train'],ids['val']
    ty=x['label'][train]
    pos=(1-ty).sum()/ty.sum()
    yv=x['label'][val].numpy().astype(int)
    cfg=dict(group=group,seed=seed,started=stamp(),protocol='../protocol.json',
        normalization=norm,pos_weight=float(pos),mode=mode,
        trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
        total=sum(p.numel() for p in net.parameters()),identity=protocol['identity'],
        seams={k:sorted({rows[i]['seam_id'] for i in valids.tolist()}) for k,valids in ids.items()})
    ck=folder/'last.pt'
    best,be,hist=float('inf'),0,[]
    if ck.exists():
        c=torch.load(str(ck),map_location='cpu')
        if c['identity']!=protocol['identity']:
            raise RuntimeError('Different experiment identity')
        net.load_state_dict(c['model'])
        opt.load_state_dict(c['optimizer'])
        scaler.load_state_dict(c['amp'])
        hist,best,be=c['history'],c['best'],c['be']
        cfg['started']=c['started']
        del c
        print('Resumed after epoch',len(hist))
    write_json(folder/'config.json',cfg)
    experiment_log(folder,cfg,protocol,'running')
    state.update(history=hist,best_epoch=be)
    publish(root,run,state)
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(len(hist)+1,v.MAX_EPOCH+1):
        if epoch>v.MIN_EPOCH and epoch-1-be>=v.PATIENCE:
            break
        if (root/'PAUSE').exists():
            return None
        tic=time.monotonic()
        loss=v.train_epoch(net,opt,scaler,x,train,mode,seed,epoch,weights,pos.to(v.DEVICE))
        logits=v.predict(net,x,val,mode)
        vl=float(v.F.binary_cross_entropy_with_logits(logits,x['label'][val],pos_weight=pos))
        if not np.isfinite(vl):
            raise FloatingPointError('Non-finite validation loss')
        scores=v.metrics(yv,logits.sigmoid().numpy(),.5)
        if vl<best-1e-6:
            best,be=vl,epoch
            save_pt(folder/'best.pt',dict(model=net.state_dict(),epoch=be,config=cfg))
        hist.append(dict(epoch=epoch,train_loss=loss,val_loss=vl,ap=scores['ap'],auc=scores['auc'],
                         macro_f1=scores['macro_f1'],lr=opt.param_groups[-1]['lr'],seconds=time.monotonic()-tic))
        save_pt(ck,dict(model=net.state_dict(),optimizer=opt.state_dict(),amp=scaler.state_dict(),
                        history=hist,best=best,be=be,identity=protocol['identity'],started=cfg['started']))
        save_csv(folder/'history.csv',hist)
        state.update(history=hist,best_epoch=be,peak_mib=torch.cuda.max_memory_allocated()//1048576)
        publish(root,run,state)
        print(stamp(),folder.name,'epoch',epoch,'train %.5f val %.5f AP %.5f %.1fs'%(loss,vl,scores['ap'],hist[-1]['seconds']),flush=True)
    c=torch.load(str(folder/'best.pt'),map_location='cpu')
    if c['epoch']!=be:
        raise ValueError('Best epoch mismatch')
    net.load_state_dict(c['model'])
    del c
    result=evaluate(net,x,mode,rows,ids,folder,group,seed,best,be,hist)
    experiment_log(folder,cfg,protocol,'completed_exploratory')
    write_json(folder/'complete.json',result)
    if ck.exists():
        ck.unlink()
    return result


def partition(rows,root):
    rng=np.random.RandomState(42)
    seams=sorted(set(r['seam_id'] for r in rows))
    assert len(seams)==15
    for r in rows:
        for k in list(r):
            if k.startswith('fold_'):
                del r[k]
        r['split']='train'
    # Allocate the exact number per class using largest remainders, then shuffle within seam.
    for label,nval in [('Normal',234),('Undercut',186)]:
        by={s:sorted((r for r in rows if r['seam_id']==s and r['label']==label),
                      key=lambda r:r['sample_id']) for s in seams}
        counts={s:len(a)//5 for s,a in by.items()}
        tie={s:rng.rand() for s in seams}
        for s in sorted(seams,key=lambda s:(-(len(by[s])%5),tie[s]))[:nval-sum(counts.values())]:
            counts[s]+=1
        for s in seams:
            rng.shuffle(by[s])
            for r in by[s][:counts[s]]:
                r['split']='val'
    ids={role:torch.tensor([i for i,r in enumerate(rows) if r['split']==role]) for role in ['train','val']}
    assert [len(ids[k]) for k in ('train','val')]==[1680,420]
    assert len({r['source_sha256'] for r in rows})==len(rows)
    counts=[]
    near=[]
    for s in seams:
        rr=[r for r in rows if r['seam_id']==s]
        c=Counter((r['split'],r['label']) for r in rr)
        assert c['train','Normal'] and c['val','Normal']
        counts.append(dict(seam_id=s,**{k+'_'+l:c[k,l] for k in ids for l in ['Normal','Undercut']}))
        tr=[q for q in rr if q['split']=='train']
        for r in rr:
            if r['split']=='val':
                other=min(tr,key=lambda q:abs(int(q['b'])-int(r['b'])))
                gap=abs(int(other['b'])-int(r['b']))
                near.append(dict(sample_id=r['sample_id'],seam_id=s,label=r['label'],
                                 nearest_train=other['sample_id'],gap_ms=gap/100.,shared_points=max(10000-gap,0)))
    save_csv(root/'by_seam.csv',counts)
    save_csv(root/'overlap.csv',near)
    save_csv(root/'split.csv',rows)
    return ids,dict(train=dict(Counter(r['label'] for r in rows if r['split']=='train')),
                    val=dict(Counter(r['label'] for r in rows if r['split']=='val')),
                    overlap=dict(Counter(r['label'] for r in near if r['shared_points']>0)))

def run(root,seeds):
    weights=v.pretrain()
    if not v.AMP or '4060' not in torch.cuda.get_device_name(0) or not weights:
        raise RuntimeError('Expected RTX 4060 and verified ImageNet weights')
    print(stamp(),torch.cuda.get_device_name(0),root,flush=True)
    rows,base,data=ex.read_data()
    ids,counts=partition(rows,root)
    print(stamp(),counts,flush=True)
    files=[here/n for n in ['sample80.py','sample_progress.py','variants.py','launch.py']]
    files+=[v.HERE/n for n in ['engine_v2.py','runner_v2.py','stage_v2.py','plan_v2.py']]
    files+=[v.BASE/'thermal_mbgn'/n for n in ['inputs.py','engine.py','model.py','prepare.py']]
    files+=[TEMPLATE,ex.FOLDS]
    protocol=dict(version='V3_sample80',split_seed=42,split_hash=digest(root/'split.csv'),
        source=digest(v.PAIRS),weights=digest(weights),counts=counts,
        cache={p.name:digest(p) for p in sorted(v.cache_dir().glob('*.npz'))},
        files={p.name:digest(p) for p in files},device=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),cuda=torch.version.cuda,
        classes=['Normal','Undercut'],split='within weld and label 80/20 sample split, no test',
        batch=v.BATCH,max_epochs=v.MAX_EPOCH,min_epochs=v.MIN_EPOCH,patience=v.PATIENCE,
        lr_vision=.00003,lr_other=.0002,weight_decay=.001,optimizer='AdamW',amp=v.AMP,
        schedule='3 epoch warmup, cosine',loss='train class ratio weighted BCE',
        checkpoint='minimum validation weighted BCE',threshold='validation max macro F1',
        window_ms=100,history_excludes_short=True,taus_s=v.TAUS,
        contrasts=['M2-M1','M2-M3','M2-M0'])
    protocol['identity']=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    out=root/('run_'+protocol['identity'][:12])
    out.mkdir(exist_ok=True)
    archive=out/'sources'
    archive.mkdir(exist_ok=True)
    for path in files:
        if not (archive/path.name).exists():
            shutil.copyfile(path,archive/path.name)
    for name in ('split.csv','by_seam.csv','overlap.csv'):
        shutil.copyfile(root/name,out/name)
    write_json(out/'protocol.json',protocol)
    jobs=[(g,s) for s in seeds for g in ('M0','M1','M2','M3')]
    state=dict(phase='loading',jobs=jobs,runs=[],started=stamp(),device=protocol['device'],total=len(jobs),done=0)
    publish(root,out,state)
    try:
        for group,seed in jobs:
            result=one(root,out,state,protocol,weights,rows,ids,base,data,group,seed)
            if result is None:
                state.update(phase='paused')
                publish(root,out,state)
                return
            state['runs'].append(result)
            state.update(done=len(state['runs']),phase='evaluated',group=group,seed=seed,
                         best_epoch=result['best_epoch'],history=list(__import__('csv').DictReader(
                         (out/('%s_%d'%(group,seed))/'history.csv').read_text(encoding='utf-8-sig').splitlines())))
            if state['history']:
                state['history']=[{k:(int(val) if k=='epoch' else float(val)) for k,val in a.items()} for a in state['history']]
            save_csv(out/'summary.csv',state['runs'])
            publish(root,out,state)
            print(stamp(),'finished',state['done'],result,flush=True)
        state.update(phase='complete',finished=stamp())
        publish(root,out,state)
    except BaseException as err:
        state.update(phase='error',error=str(err)[:500])
        publish(root,out,state)
        raise

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',nargs='+',type=int,default=[42],choices=v.SEEDS)
    seeds=parser.parse_args().seeds
    assert len(seeds)==len(set(seeds))
    parent=v.ROOT/'data/thermal_v3'
    root=parent/'sample80'
    root.mkdir(exist_ok=True,parents=True)
    with v.exclusive(parent/'v3.lock'):
        run(root,seeds)
