"""Predefined, paired real-weld experiments. No updates to V1 or V2 artifacts."""
import argparse,hashlib,json,shutil,sys,time,traceback
from pathlib import Path
import yaml
import numpy as np
import torch
import engine_v2 as v
import variants as ex
from progress import stamp,publish
from runner_v2 import save_csv,save_pt,rows_at,TEMPLATE
from prepare import write_json,digest

def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def experiment_log(folder,cfg,protocol,status):
    log=yaml.safe_load(TEMPLATE.read_text('utf8'))
    log.update(record_status=status,experiment_id='V3_'+folder.name,experiment_date=cfg['started'][:10],
               hypothesis='Pre-window power history improves held-out weld discrimination',
               primary_comparison='M2 vs M1; M2 vs M3, fold AP',evidence_type='real_weld_experiment')
    log['data'].update(root=str(v.cache_dir()),manifest_sha256=protocol['manifest'],
        native_file_hash_manifest=str(v.HASHES),split_freeze_date='2026-12-15',
        split_policy='whole weld 5-fold',**{k+'_seams':val for k,val in cfg['seams'].items()})
    log['method'].update(code_commit_or_archive_sha256=protocol['identity'],original_mbgn_or_reference='reference',
        resolved_config_path='config.json',seed=cfg['seed'],trainable_parameters=cfg['trainable'],
        use_heat=cfg['group'] not in ('M0','M1','B1','B2'),use_alignment=False,use_aux=False,
        future_input_allowed_s=None if cfg['group'] in ('H2','H3') else 0.)
    log['selection'].update(checkpoint_selection_rule='minimum validation weighted BCE',
        threshold_policy='maximum validation macro F1, tie nearest 0.5',threshold_selection_split='val',
        threshold_json_path='threshold.json',frozen_before_test=status=='completed_exploratory')
    log['results'].update(run_directory=str(folder),prediction_csv='predictions_test.csv',
        metrics_json='metrics.json',evidence_limits=['weak normal labels','frame-level only',
        'offline duration mapping','previously inspected data','permutations for offline diagnostics only'])
    log['deviations'].update(test_results_seen_before_changes=True,next_independent_validation_required=True)
    (folder/'experiment_log.yaml').write_text(yaml.safe_dump(log,allow_unicode=True,sort_keys=False),encoding='utf8')

def evaluate(net,x,mode,rows,ids,folder,group,seed,fold,best,epoch,hist,base,data):
    val,test=ids['val'],ids['test']
    yv=x['label'][val].numpy().astype(int)
    pv=v.predict(net,x,val,mode).sigmoid().numpy()
    t=v.score_threshold(yv,pv)
    write_json(folder/'threshold.json',dict(threshold=t,epoch=epoch,split='val',
               validation=v.metrics(yv,pv,t),frozen_at=stamp()))
    save_csv(folder/'predictions_val.csv',rows_at(rows,val,yv,pv,t))
    yt=x['label'][test].numpy().astype(int)
    pt=v.predict(net,x,test,mode).sigmoid().numpy()
    pred=rows_at(rows,test,yt,pt,t)
    save_csv(folder/'predictions_test.csv',pred)
    sm=v.metrics(yt,pt,t)
    seams=np.array([p['seam_id'] for p in pred])
    by=[]
    for s in sorted(set(seams)):
        m=seams==s
        k=int(yt[m].sum())
        scores=v.metrics(yt[m],pt[m],t)
        tn,fp,fn,tp=scores['cm']
        by.append(dict(seam=str(s),n=int(m.sum()),positives=k,pairs=k*(int(m.sum())-k),
                       fpr=fp/max(1,tn+fp),**scores))
    save_csv(folder/'per_seam.csv',by)
    sm['within_auc']=sum(r['pairs']*(r['auc'] or 0) for r in by)/sum(r['pairs'] for r in by)
    tn,fp,fn,tp=sm['cm']
    if group=='M2':
        for name in ('H2','H3'):
            other,_,_=ex.inputs(rows,base,data,name,seed)
            p=v.predict(net,other,test,mode).sigmoid().numpy()
            save_csv(folder/('diagnostic_'+name+'.csv'),rows_at(rows,test,yt,p,t))
    result=dict(fold=fold,group=group,seed=seed,epochs=len(hist),best_epoch=epoch,
                threshold=t,val_loss=best,fpr=fp/max(1,tn+fp),**sm)
    write_json(folder/'metrics.json',result)
    return result

def one(root,run,state,protocol,weights,rows,ids,base,data,group,seed,fold):
    folder=run/('fold%d_%s_%d'%(fold,group,seed))
    folder.mkdir(exist_ok=True)
    if (folder/'complete.json').is_file():
        return read(folder/'complete.json')
    state.update(fold=fold,group=group,seed=seed,phase='training',history=[],best_epoch=0)
    print(stamp(),folder.name,'starting',flush=True)
    x,mode,norm=ex.inputs(rows,base,data,group,seed)
    net,opt,scaler=ex.model(group,mode,seed,weights)
    train,val=ids['train'],ids['val']
    ty=x['label'][train]
    pos=(1-ty).sum()/ty.sum()
    yv=x['label'][val].numpy().astype(int)
    cfg=dict(fold=fold,group=group,seed=seed,started=stamp(),protocol='../protocol.json',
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
    result=evaluate(net,x,mode,rows,ids,folder,group,seed,fold,best,be,hist,base,data)
    experiment_log(folder,cfg,protocol,'completed_exploratory')
    write_json(folder/'complete.json',result)
    if ck.exists():
        ck.unlink()
    return result

def main(root,weights):
    parser=argparse.ArgumentParser()
    parser.add_argument('--stages',nargs='+',choices=list(ex.STAGES),default=ex.DEFAULT)
    parser.add_argument('--seeds',nargs='+',type=int,choices=v.SEEDS,default=list(v.SEEDS))
    parser.add_argument('--folds',nargs='+',type=int,choices=range(1,6),default=list(range(1,6)))
    args=parser.parse_args()
    native=root/'native_features.npz' if 'native' in args.stages else None
    if native and (args.stages!=['native'] or not native.exists()):
        parser.error('Run native_features.py first, then --stages native alone')
    jobs=[(fold,g,s) for stage in args.stages for s in args.seeds for fold in args.folds for g in ex.STAGES[stage]]
    if len(set(jobs))!=len(jobs):
        parser.error('Repeated job')
    files=[ex.HERE/n for n in ['variants.py','launch.py','runner_v3.py','progress.py']]
    files += [v.HERE/n for n in ['runner_v2.py','engine_v2.py','stage_v2.py','plan_v2.py']]
    files += [v.BASE/'thermal_mbgn'/n for n in ['engine.py','inputs.py','model.py','prepare.py']]
    files += [ex.FOLDS,TEMPLATE]
    if native:
        files.append(native)
    protocol=dict(version='V3',jobs=jobs,stages=args.stages,manifest=digest(v.PAIRS),
        files={p.name:digest(p) for p in files},weight_hash=digest(weights),cache=v.cache_dir().name,
        cache_hashes={p.stem:digest(p) for p in sorted(v.cache_dir().glob('*.npz'))},
        batch=v.BATCH,epochs=v.MAX_EPOCH,min_epochs=v.MIN_EPOCH,patience=v.PATIENCE,optimizer='AdamW',
        weight_decay=.001,lr_vision=.00003,lr_head=.0002,amp=True,torch=str(torch.__version__),
        schedule='3 epoch warmup then cosine',loss='fold train neg/pos weighted BCE',
        selection='minimum validation weighted BCE, threshold from validation macro F1',
        primary='paired fold AP M2-M1',secondary='M2-M3, M2-M0, within-weld AUROC, macro F1',
        split='5 folds by weld, each 9/3/3',task='Normal/Undercut',clock='offline normalized duration',
        signal_hz=100000,window_ms=100,taus_s=v.TAUS,minimum_seconds=15 if native else 7.5,
        history_stop='exclusive first index of waveform',image='native ROI, long side 224, no padding',
        gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda)
    protocol['identity']=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    run=root/('V3_'+protocol['identity'][:12])
    run.mkdir(exist_ok=True)
    if (run/'protocol.json').exists() and read(run/'protocol.json')['identity']!=protocol['identity']:
        raise RuntimeError('Incompatible protocol')
    write_json(run/'protocol.json',protocol)
    archive=run/'sources'
    archive.mkdir(exist_ok=True)
    for path in files:
        if path.suffix in ('.py','.yaml','.csv') and not (archive/path.name).exists():
            shutil.copyfile(path,archive/path.name)
    state=dict(phase='loading',runs=[],started=stamp(),device=protocol['gpu'],total=len(jobs),done=0)
    print(stamp(),run,len(jobs),'jobs',flush=True)
    publish(root,run,state)
    try:
        rows,base,data=ex.read_data(native)
        save_csv(run/'split.csv',[{k:r[k] for k in ['sample_id','seam_id','label','a','b']+
                  ['fold_'+str(i) for i in range(1,6)]} for r in rows])
        splits={fold:ex.split(rows,fold) for fold in range(1,6)}
        for fold,g,s in jobs:
            rec,ids=splits[fold]
            result=one(root,run,state,protocol,weights,rec,ids,base,data,g,s,fold)
            if result is None:
                state.update(phase='paused')
                publish(root,run,state)
                return
            state['runs'].append(result)
            state.update(done=len(state['runs']),phase='evaluated',fold=fold,group=g,seed=s)
            save_csv(run/'summary.csv',state['runs'])
            publish(root,run,state)
            print(stamp(),'finished',state['done'],'of',len(jobs),result,flush=True)
            if state['done']%15==0 or state['done']==len(jobs):
                try:
                    import analysis_v3
                    analysis_v3.report(run)
                except Exception:
                    traceback.print_exc()
        state.update(phase='complete',finished=stamp())
        publish(root,run,state)
    except BaseException as err:
        state.update(phase='error',error=str(err)[:600])
        publish(root,run,state)
        raise
