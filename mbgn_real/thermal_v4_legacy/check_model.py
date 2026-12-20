"""Read-only tests on the source data. No fitting, no optimizer, one real train batch."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .utils import HERE, DATA, config, read_yaml, parameters, seed_all, save_json
from .models import build_model
from .check_environment import environment
from .data_adapter import loader, membership, csv, common_set, inputs, RECT, rectangle_table, thermal_ids
from .losses import loss_fn
from .metrics import scores,validation_threshold
from .event_metrics import evaluate_events,detect,match_iou


def metric_tests():
    truth = np.array([0,1,0,1])
    p = np.array([.1,.9,.7,.6])
    r = scores(truth,p,.5)
    assert r['confusion']==[[1,1],[0,2]] and abs(r['ap']-5/6)<1e-10 and r['auroc']==.75
    assert scores([1,0],[.5,.5],.5)['auroc']==.5
    empty = scores([0,0],[.1,.2],.5)
    assert empty['auroc'] is None and empty['ap'] is None and empty['recall'] is None
    f = pd.DataFrame(dict(label=truth,probability=p,role='val'))
    assert validation_threshold(f)==.6
    try:
        validation_threshold(f.assign(role='test'))
    except ValueError:
        pass
    else:
        raise AssertionError('Test leakage')
    c = config()
    b = dict(label=torch.tensor([0,1]),loss_weight=torch.tensor([1.,3.]))
    z = torch.tensor([0.,1.])
    vals = torch.nn.functional.softplus(torch.tensor([0.,-1.]))
    for kind,want in [('bce',vals.mean()),('event',(vals[0]+3*vals[1])/4),
                      ('focal',((1-(-vals).exp()).square()*vals).mean())]:
        assert torch.allclose(loss_fn(z,b,dict(c,loss=kind)),want)
    t = pd.DataFrame(dict(seam_id=['a']*5+['b'],segment_id=['x','x','y','y','y','y'],
        anchor=[0,1,2,3,4,5],ms=[0,125,250,375,900,901],probability=[.9]*6,
        event_id=['e','e','e','e','',''],label=[1,1,1,1,0,0]))
    gt = pd.DataFrame(dict(event_id=['e','lost'],seam_id=['a','b'],frames=[5,1],
                           first_ms=[0,200],last_ms=[400,200]))
    result,pred,detail = evaluate_events(t,gt,.5,c['event'])
    assert len(pred)==4 and result['matched']==1 and result['fragmented_events']==1
    assert result['coverage']['none']['candidates']==1 and result['coverage']['partial']['matched']==1
    assert len(detect(t,.5,dict(c['event'],min_frames=2))[0])==2
    assert detect(t.iloc[:2].assign(probability=[.6,.42]),.5,dict(c['event'],hysteresis=.1))[0]==[[0,1]]
    assert detect(t.iloc[:2].assign(probability=[.1,.9]),.5,dict(c['event'],ema_alpha=.2))[0]==[]
    assert len(match_iou(np.array([[.95,.3],[.25,0]]),.1))==2
    assert evaluate_events(t.assign(probability=0.),gt,.5,c['event'])[0]['recall']==0.
    negative = t.iloc[4:].copy()
    summary = evaluate_events(negative, gt.iloc[:0], .5, c['event'])[0]
    assert summary['recall'] is None and summary['false_positives']==2
    assert evaluate_events(t.iloc[:2],gt.iloc[:1],.5,dict(c['event'],min_frames=2))[0]['mean_signed_delay_ms']==125.


def anchor_tests():
    all_common = common_set()
    main = csv('sequences/sequence_L08.csv').set_index('anchor')
    keys = sorted(all_common)
    for length in (1,4,8,16):
        x = csv(f'sequences/sequence_L{length:02d}.csv').set_index('anchor')
        cols = ['seam_id','segment_id','label','event_id','timestamp']
        assert x.index.is_unique and x.loc[keys,cols].equals(main.loc[keys,cols])
        assert (x.loc[keys,'first'].to_numpy()==np.array(keys)-length+1).all()
    for fold in range(1,6):
        train = csv(f'train_2to1/fold_{fold}/train.csv')
        assert main.loc[train.anchor,'sample_id'].tolist()==train.sample_id.tolist()
        for role in ['train','val','test']:
            path = 'train_2to1' if role=='train' else 'splits'
            x = csv(f'{path}/fold_{fold}/{role}.csv')
            assert main.loc[x.anchor,'label'].tolist()==x.label.tolist()


def fake(b,l,device):
    return dict(images=torch.rand(b,l,224,224,device=device),
                signals=torch.randn(b,l,2,10000,device=device),
                thermal=torch.randn(b,l,4,device=device),power=torch.randn(b,l,1,device=device),
                delta_t=torch.rand(b,l,device=device)*.2)


@torch.no_grad()
def check(device, random_only=False):
    if not __debug__ or torch.is_grad_enabled():
        raise RuntimeError('Checks require enabled assertions and disabled gradients')
    torch.set_num_threads(2)
    seed_all(42)
    metric_tests()
    anchor_tests()
    record = dict(environment=environment(),device=device,models={},folds={},no_training=True)
    for f in range(1,6):
        record['folds'][str(f)] = membership(f)
    c = config()
    real = None
    if random_only:
        record['real_batch'] = 'Skipped by --random-only'
    elif not Path('F:/Data_GMAW/weld_img/cut_img').is_dir():
        record['real_batch'] = 'F drive unavailable'
    else:
        train = loader(c,'train')
        real = next(iter(train))
        assert real['images'].shape==(4,8,224,224)
        record['real_batch'] = {k:list(v.shape) for k,v in real.items() if k!='meta'}
        rect = rectangle_table()[[m['anchor'] for m in real['meta']]]
        assert np.isfinite(rect).all()
        donors = thermal_ids(train.dataset.samples,dict(c,heat='shuffle'))
        assert (donors[:,-1]<=train.dataset.samples.anchor.to_numpy()).all()
    if device=='cuda':
        torch.cuda.reset_peak_memory_stats()
    for exp in read_yaml('experiments.yaml'):
        cfg = config(exp)
        model = build_model(cfg).to(device).eval()
        info = parameters(model)
        assert not any(m.training for m in model.modules())
        assert 'loss_weight' not in model.branches
        for length in (1,4,8,16):
            x = fake(1,length,device)
            logits,features = model(**x,explain=True)
            assert logits.shape==(1,) and torch.isfinite(logits).all()
            a = features['attention']
            assert torch.allclose(a.sum(1),torch.ones(1,device=device))
            assert features['final'].shape==(1,512)
            if length==8:
                active = {k:v for k,v in x.items() if k in model.branches}
                assert torch.allclose(logits,model(**active))
                changed = {k:v.clone() for k,v in x.items()}
                for key in changed:
                    if key not in active:
                        changed[key].fill_(float('nan'))
                for key,mode in [('images',cfg['image']),('signals',cfg['signal'])]:
                    if mode=='current':
                        changed[key][:,:-1].fill_(float('nan'))
                assert torch.allclose(logits,model(**changed))
                if features['fused'].size(1)>1:
                    for v in x.values():
                        v[:,4:] += 3
                    _,other = model(**x,explain=True)
                    for key in list(model.times)+['fused']:
                        torch.testing.assert_close(features[key][:,:4],other[key][:,:4],rtol=1e-4,atol=1e-5)
        if exp=='E6' and real is not None:
            # Fixed dimensional scalings only for this interface probe. Never fit on one batch.
            stats = dict(signals=dict(mean=[0,0],std=[500,50]),power=dict(mean=[0],std=[12000]),
                         thermal=dict(mean=[0]*4,std=[1]*4))
            with torch.cuda.amp.autocast(enabled=device=='cuda'):
                out,aux = model(**inputs(real,model,stats,device),explain=True)
            assert out.shape==(4,) and torch.isfinite(out).all()
            assert not out.requires_grad and aux['fused'].shape==(4,8,256)
            assert torch.allclose(aux['attention'].sum(1),torch.ones(4,device=device))
            record['real_forward'] = dict(model='E6',shape=list(out.shape),amp=device=='cuda')
        assert all(p.grad is None for p in model.parameters())
        print(exp,info,flush=True)
        record['models'][exp] = info
        del model
    for name in read_yaml('ablations.yaml'):
        cfg = config('E6',variant=name)
        net = build_model(cfg).to(device).eval()
        y,aux = net(**fake(1,cfg['length'],device),explain=True)
        assert y.shape==(1,) and torch.isfinite(y).all()
        if name in ('current_signal','current_image'):
            assert aux['fused'].shape==(1,8,256)
        if name=='mix':
            assert abs(float(aux['scale_weights'].sum())-1)<1e-6
        if name=='gated':
            assert torch.allclose(aux['gates'].sum(-1),torch.ones(1,8,device=device))
        if name in ('freeze','full'):
            grads = [p.requires_grad for p in net.branches['images'].backbone.parameters()]
            assert (all(grads) if name=='full' else not any(grads))
        del net
    record['variants'] = list(read_yaml('ablations.yaml'))
    record['checks'] = 'eval/no_grad shapes, disabled branches, prefixes, attention, losses, metrics, membership'
    if device=='cuda':
        record['peak_allocated_bytes_check_only'] = torch.cuda.max_memory_allocated()
    return record


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    parser.add_argument('--random-only',action='store_true')
    args = parser.parse_args()
    with torch.no_grad():
        report = check(args.device,args.random_only)
    save_json(HERE/('checks_'+args.device+('_random' if args.random_only else '')+'.json'),report)
    print('Interface checks passed. No training.')
