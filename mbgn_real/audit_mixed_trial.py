"""CPU-only audit of a completed one-epoch mixed-weld E6 run. Never performs inference."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import math

from .thermal_v4.evaluate import preflight
from .thermal_v4.trainer import model_digest, optimizer_for
from .thermal_v4.models import build_model
from .thermal_v4.utils import seed_all, read_json, save_json, digest
from .mixed_v4.adapter import selected
import numpy as np
import pandas as pd
import torch


def check(condition, message):
    if not condition:
        raise ValueError(message)


def module(name):
    if name.startswith('branches.images.backbone.'):
        return 'ResNet.'+name.split('.')[3]
    return '.'.join(name.split('.')[:2]) if name.startswith(('branches.','times.')) else name.split('.')[0]


def validate_predictions(run, freeze):
    df = pd.read_csv(run/'predictions_val.csv',keep_default_na=False,float_precision='round_trip')
    x = selected('val')
    for field in ('sample_id','anchor','seam_id','segment_id','label','event_id'):
        check(df[field].tolist()==x[field].tolist(), 'Val drift '+field)
    check(df.role.eq('val').all(), 'Unexpected eval role')
    att = pd.read_csv(run/'attention_weights.csv')
    check(att.sample_id.tolist()==x.sample_id.tolist() and att.role.eq('val').all(), 'Attention rows')
    weights = att[[f'time_{i}' for i in range(8)]].to_numpy()
    check((weights>=0).all() and np.allclose(weights.sum(1),1,atol=.002), 'Temporal weights')
    y,p = df.label.to_numpy(),df.probability.to_numpy()
    check(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(), 'Invalid probabilities')
    metrics = read_json(run/'validation_metrics.json')
    # Each positive contributes precision at its own score, including all ties.
    pos,neg = p[y==1],p[y==0]
    ap = np.mean([y[p>=t].mean() for t in pos])
    delta = pos[:,None]-neg
    auc = (delta>0).mean()+.5*(delta==0).mean()
    logits = df.logit.to_numpy()
    check(np.allclose(1/(1+np.exp(-logits)),p,atol=1.e-6), 'Unexpected calibration')
    bce = np.mean(np.logaddexp(0.,logits)-y*logits)
    check(np.isclose(bce,metrics['loss'],atol=1e-6), 'BCE')
    _,cut = max((2*int(((p>=t)&(y==1)).sum())/(len(pos)+int((p>=t).sum())),t) for t in np.unique(p))
    check(cut==freeze['threshold']==metrics['threshold'], 'Threshold mismatch')
    for tag,t in [('fixed',.5),('selected',cut)]:
        info = metrics['overall'][tag]
        cm = np.array([[(neg<t).sum(),(neg>=t).sum()],[(pos<t).sum(),(pos>=t).sum()]])
        tn,fp,fn,tp = cm.ravel()
        f1 = 2*tp/(2*tp+fp+fn)
        check(np.isclose(info['undercut_f1'],f1) and np.isclose(info['recall'],tp/(tp+fn)), 'F1/recall')
        check(np.array_equal(info['confusion'],cm) and np.isclose(info['ap'],ap)
              and np.isclose(info['auroc'],auc), 'Independent scores disagree')
    rows = []
    within_wins = 0.
    within_pairs = 0
    weld_auc = []
    for seam,group in df.groupby('seam_id'):
        positive = group.loc[group.label==1,'probability'].to_numpy()
        negative = group.loc[group.label==0,'probability'].to_numpy()
        comparison = positive[:,None]-negative
        if comparison.size:
            wins = (comparison>0).sum()+.5*(comparison==0).sum()
            within_wins += wins
            within_pairs += comparison.size
            weld_auc.append(float(wins/comparison.size))
            check(np.isclose(weld_auc[-1],metrics['by_seam'][seam]['fixed']['auroc']), 'Weld AUROC')
        for tag in ('fixed','selected'):
            m = metrics['by_seam'][seam][tag]
            tn,fp,fn,tp = np.asarray(m['confusion']).ravel()
            rows.append(dict(seam_id=seam,rule=tag,threshold=m['threshold'],windows=len(group),
                             positive_events=group.loc[group.label==1,'event_id'].nunique(),
                             tn=tn,fp=fp,fn=fn,tp=tp,precision=m['precision'],recall=m['recall'],
                             f1=m['undercut_f1'],ap=m['ap'],auroc=m['auroc']))
    pd.DataFrame(rows).to_csv(run/'validation_by_weld.csv',index=False,encoding='utf-8-sig')
    return dict(rows=len(x),ap=float(ap),auroc=float(auc),bce=float(bce),
                both_class_welds=len(weld_auc),within_weld_pairs=within_pairs,
                within_weld_auc=float(within_wins/within_pairs),macro_weld_auc=float(np.mean(weld_auc)),
                probability_range=[float(p.min()),float(p.max())],
                max_attention_sum_error=float(abs(weights.sum(1)-1).max()))


@torch.no_grad()
def audit(path):
    run,c,freeze,log = preflight(path)
    check('test' not in log['membership'] and c['protocol']=='mixed_41_L8','Wrong protocol')
    check(read_json(run/'status.json')=={'status':'frozen','epoch':1},'Run did not finish')
    check(c['experiment']=='E6' and c['max_epochs']==1 and not c['common']
          and c['variant'] is None and c['loss']=='bce','Expected single-epoch E6')
    check(not (run/'predictions_test.csv').exists() and not list(run.glob('*.tmp')), 'Unexpected outputs')
    torch.set_num_threads(c['cpu_threads'])
    init = read_json(run/'initialization.json')
    seed_all(c['seed'])
    net = build_model(c).eval()
    check(not init['resume'] and model_digest(net)==init['initial_state_sha256'],'Unexpected initialization')
    best,last = [torch.load(str(run/f),map_location='cpu') for f in ('best.pt','last.pt')]
    check(last['config']==c and last['membership']==log['membership']==read_json(run/'membership.json')
          and last['normalization']==read_json(run/'normalization.json'), 'Snapshot drift')
    check(all(name in last['rng'] for name in ['train','val','cpu','cuda','numpy','python']),'RNG snapshot')
    check(last['epoch']==best['epoch']==freeze['epoch']==1 and len(last['history'])==1,'Epoch drift')
    check(last['best_hash']==digest(run/'best.pt') and best['ap']==last['best']==freeze['validation_ap'],
          'Selection drift')
    check(all(torch.isfinite(v).all() and torch.equal(v,last['model'][n])
              for n,v in best['model'].items()),'Model mismatch')
    hist = pd.read_csv(run/'history.csv')
    check(len(hist)==1 and all(pd.isna(hist[k][0]) if v is None else np.isclose(hist[k][0],v)
                               for k,v in last['history'][0].items()), 'History mismatch')
    opt,sched = optimizer_for(net,c)
    opt.load_state_dict(last['optimizer'])
    sched.load_state_dict(last['scheduler'])
    check(sched.get_last_lr()==[g['lr'] for g in opt.param_groups],'Scheduler mismatch')
    by_module = defaultdict(Counter)
    steps = Counter()
    for name,param in net.named_parameters():
        row = by_module[module(name)]
        diff = (best['model'][name]-param).double()
        changed = bool(diff.ne(0).any())
        row['changed'] += int(changed)
        row['squared_norm'] += float(diff.square().sum())
        if not param.requires_grad:
            row['frozen'] += 1
            check(not changed,'Frozen weight changed '+name)
            continue
        row['trainable'] += 1
        moment = opt.state[param]
        steps[int(moment['step'])] += 1
        for key in ('exp_avg','exp_avg_sq'):
            check(moment[key].shape==param.shape and torch.isfinite(moment[key]).all(),name)
        row['nonzero_second_moment'] += int(moment['exp_avg_sq'].ne(0).any())
    for row in by_module.values():
        row['update_l2'] = math.sqrt(row.pop('squared_norm'))
    check(all(torch.equal(v,best['model'][n]) for n,v in net.named_buffers()),'BN buffers changed')
    for state in (best,last):
        net.load_state_dict(state['model'],strict=True)
    g = pd.read_csv(run/'gradients_001.csv')
    expected = math.ceil(log['membership']['train']['active']['windows']/c['batch_size']/c['gradient_accumulation_steps'])
    check(len(g)==expected and g.windows.iloc[-1]==log['membership']['train']['active']['windows'] and g.step.tolist()==list(range(1,expected+1)),
          'Incomplete gradient log')
    check(set(steps)=={expected-int(g.skipped.sum())},'Step/AMP mismatch')
    norms = g.pre_clip_norm.to_numpy()
    finite = norms[np.isfinite(norms)]
    check(np.array_equal(g.clipped.to_numpy(),np.isfinite(norms)&(norms>c['gradient_clip_norm'])), 'Clipping flags')
    totals = {key:sum(row[key] for row in by_module.values()) for key in
              ['trainable','changed','frozen','nonzero_second_moment']}
    report = dict(tensor_counts=totals,initialization_verified=True,strict_load=True,model_match=True,optimizer_loaded_cpu=True,
                  epoch=last['history'][0],scaler=last['scaler'],step_distribution=dict(steps),
                  gradient=dict(attempts=len(g),skips=int(g.skipped.sum()),clipped=int(g.clipped.sum()),
                                finite=len(finite),minimum=float(finite.min()),median=float(np.median(finite)),
                                maximum=float(finite.max())),modules=by_module,
                  independent_validation=validate_predictions(run,freeze),
                  checkpoints={p.name:dict(bytes=p.stat().st_size,sha256=digest(p)) for p in run.glob('*.pt')})
    save_json(run/'trial_audit.json',report)
    print(report['gradient'],steps,report['independent_validation'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    audit(parser.parse_args().run)
