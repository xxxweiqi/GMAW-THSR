"""Real mixed_41_L8 loading, identity and inference checks. Never runs backprop."""
import argparse
import gc
import hashlib
import json
from datetime import datetime
from itertools import islice
from pathlib import Path
from time import perf_counter

from .thermal_v4.utils import OUT, config, read_json, save_json, seed_all, device_for
from .thermal_v4.data_adapter import loader, membership, fit_normalization, inputs
from .thermal_v4.trainer import build_model, model_digest
import torch
import yaml
import pandas as pd
from .thermal_v4.predict import infer
from .thermal_v4.utils import digest

ROLES = ('train', 'val')
LIMIT = dict(train=16, val=8)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def fingerprint(batch):
    h = hashlib.sha256(json.dumps(batch['meta'], sort_keys=True).encode())
    for k, v in sorted(batch.items()):
        if k != 'meta':
            h.update(str((k,v.shape,v.dtype)).encode())
            h.update(v.numpy())
    return h.hexdigest()


def baseline(c):
    original = dict(c, num_workers=0, image_cache=False, pin_memory=False)
    result = {}
    for role in ROLES:
        dl = loader(original, role)
        start = perf_counter()
        batches = list(islice(dl, LIMIT[role]))
        wall = perf_counter()-start
        result[role] = dict(seconds=wall, samples=sum(len(x['meta']) for x in batches),
                            fingerprints=[fingerprint(x) for x in batches])
        print('direct',role,wall,flush=True)
    return result


def reference(dl, seed, role):
    names = dl.dataset.samples.sample_id.tolist()
    ref = torch.utils.data.DataLoader(range(len(names)), batch_size=dl.batch_size,
              shuffle=role=='train', generator=torch.Generator().manual_seed(seed))
    del dl
    for epoch in range(3):
        order = [names[i] for batch in ref for i in batch.tolist()]
        yield order, ref.generator.get_state()


def check_role(dl, role, epoch, ref, base):
    order, state = next(ref)
    seen = []
    dl.dataset.base.epoch = epoch
    t0 = perf_counter()
    iterator = iter(dl)
    t1 = perf_counter()
    batches = list(islice(iterator, LIMIT[role]))
    t2 = perf_counter()
    for batch in batches:
        seen.extend(m['sample_id'] for m in batch['meta'])
    for batch in iterator:
        seen.extend(m['sample_id'] for m in batch['meta'])
    t3 = perf_counter()
    require(seen==order, 'Changed '+role+' order')
    require(torch.equal(state,dl.generator.get_state()), 'Changed sampler RNG')
    if epoch==0:
        require([fingerprint(x) for x in batches]==base[role]['fingerprints'], 'Batch data drift')
    row = dict(samples=len(seen),batches=len(dl),wall_s=t3-t0,iter_s=t1-t0,
               first_batches_s=t2-t0, samples_per_second=len(seen)/(t3-t0),
               pinned=batch['images'].is_pinned(), image_shape=list(batches[0]['images'].shape),
               order_sha256=hashlib.sha256(json.dumps(seen).encode()).hexdigest())
    print(role,epoch+1,round(t3-t0,3),'s',round(row['samples_per_second'],1),'samples/s',flush=True)
    return row


def benchmark(c, base, roles):
    dls = {role:loader(c,role) for role in roles}
    refs = {r:reference(dls[r],c['seed'],r) for r in roles}
    rows = []
    for epoch in range(2):
        rows.append({r:check_role(dls[r], r, epoch, refs[r], base) for r in roles})
    states = {r:dls[r].generator.get_state() for r in roles}
    del dls
    gc.collect()
    # Use a fresh iterator generator, as in a restart at the second epoch boundary.
    resumed = {}
    for r in roles:
        dl = loader(c,r)
        dl.generator.set_state(states[r])
        resumed[r] = check_role(dl,r,2,refs[r],base)
        del dl
    return dict(epochs=rows, resumed=resumed, order_and_rng_equal=True, fingerprints_equal=True)


@torch.no_grad()
def probe(c, trial):
    device = device_for(c)
    seed_all(c['seed'])
    identity = membership(c)
    train, val = (loader(c,r) for r in ROLES)
    stats = fit_normalization(train.dataset)
    model = build_model(c,initialize=True).to(device).eval()
    initial = model_digest(model)
    if trial:
        require(read_json(trial/'membership.json')==identity,'Membership drift')
        require(read_json(trial/'normalization.json')==stats,'Normalization drift')
        require(read_json(trial/'initialization.json')['initial_state_sha256']==initial,'Initial model drift')
        old = yaml.safe_load((trial/'config.yaml').read_text(encoding='utf8'))
        diff = sorted(k for k in set(old)|set(c) if old.get(k)!=c.get(k))
        require(set(diff)<={'max_epochs','image_cache','num_workers','pin_memory','persistent_workers','prefetch_factor'}, 'Training config drift')
    for dl in (train,val):
        batch = next(iter(dl))
        with torch.cuda.amp.autocast(enabled=c['mixed_precision']):
            logits = model(**inputs(batch,model,stats,device))
        require(torch.isfinite(logits).all().item() and logits.numel()==c['batch_size'], 'E6 forward failed')
        print('E6 no_grad',dl.dataset.base.role,list(logits.shape),flush=True)
    replay = None
    if trial:
        frozen = read_json(trial/'threshold.json')
        for name in ('best.pt','predictions_val.csv'):
            require(digest(trial/name)==frozen['hashes'][name], 'Invalid reference '+name)
        # Only the inference probe uses the old trial weights. No optimizer or file writes to trial.
        model.load_state_dict(torch.load(str(trial/'best.pt'),map_location='cpu')['model'])
        reference_table = pd.read_csv(trial/'predictions_val.csv',float_precision='round_trip')
        start = perf_counter()
        predictions, _, _ = infer(model,val,stats,c,device)
        elapsed = perf_counter()-start
        require(predictions.sample_id.tolist()==reference_table.sample_id.tolist(), 'Validation order drift')
        delta = {k:float((predictions[k]-reference_table[k]).abs().max()) for k in ('logit','probability')}
        require(max(delta.values())==0.0, 'Validation replay changed: '+str(delta))
        replay = dict(samples=len(predictions),max_abs_delta=delta,seconds=elapsed)
        print('Validation replay',replay,flush=True)
    return dict(gpu=torch.cuda.get_device_name(),initial_state_sha256=initial,replay=replay,
                compared_trial=str(trial) if trial else None, config_diff=diff if trial else None,
                finite_batches=['train','val'])


@torch.no_grad()
def compare_inference(c, trial, workers):
    device = device_for(c)
    seed_all(c['seed'])
    frozen = read_json(trial/'threshold.json')
    for name in ('best.pt','normalization.json','predictions_val.csv','membership.json'):
        require(digest(trial/name)==frozen['hashes'][name], 'Changed reference '+name)
    require(membership(c)==read_json(trial/'membership.json'), 'Different split')
    model = build_model(c,initialize=False).to(device).eval()
    model.load_state_dict(torch.load(str(trial/'best.pt'),map_location='cpu')['model'])
    stats = read_json(trial/'normalization.json')
    ref = pd.read_csv(trial/'predictions_val.csv',float_precision='round_trip')
    times = {}
    for w in workers:
        dl = loader(dict(c,num_workers=w),'val')
        # Prime the process, CUDA kernels and input buffers before full replay.
        stream = iter(dl)
        for batch in islice(stream,4):
            with torch.cuda.amp.autocast(enabled=c['mixed_precision']):
                model(**inputs(batch,model,stats,device))
        del stream
        torch.cuda.synchronize()
        start = perf_counter()
        pred, _, _ = infer(model,dl,stats,c,device)
        torch.cuda.synchronize()
        elapsed = perf_counter()-start
        require(pred.sample_id.tolist()==ref.sample_id.tolist(), 'Validation order changed')
        for k in ('logit','probability'):
            require(pred[k].equals(ref[k]), 'Validation output changed '+k)
        times[w] = elapsed
        print('Validation workers',w,elapsed,'s, exact replay',flush=True)
        del dl
        gc.collect()
    return dict(gpu=torch.cuda.get_device_name(),trial=str(trial),val_samples=len(ref),
                exact_replay=True,settings=c,worker_seconds=times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,nargs='+')
    parser.add_argument('--train-only',action='store_true')
    parser.add_argument('--trial',type=Path)
    parser.add_argument('--baseline',type=Path)
    parser.add_argument('--probe',action='store_true')
    parser.add_argument('--compare-inference',action='store_true')
    a = parser.parse_args()
    c = config('E6',seed=42)
    torch.set_num_threads(c['cpu_threads'])
    path = OUT.parent/'diagnostics'/datetime.now().strftime('loader_%Y%m%d_%H%M%S.json')
    path.parent.mkdir(exist_ok=True,parents=True)
    print(path,flush=True)
    if a.compare_inference:
        if not a.trial:
            parser.error('--compare-inference requires --trial')
        save_json(path,compare_inference(c,a.trial,a.workers or [0,1,2]))
        return
    base = read_json(a.baseline)['direct'] if a.baseline else baseline(c)
    data = dict(direct=base, torch=torch.__version__, config=c, benchmarks={})
    save_json(path,data)
    for w in a.workers or [c['num_workers']]:
        print('workers',w,flush=True)
        settings = dict(c,num_workers=w)
        if not w:
            settings.update(pin_memory=False)
        data['benchmarks'][w] = benchmark(settings,base,('train',) if a.train_only else ROLES)
        save_json(path,data)
    if a.probe:
        data['probe'] = probe(c,a.trial)
        save_json(path,data)
    print('PASS',path)


if __name__=='__main__':
    main()
