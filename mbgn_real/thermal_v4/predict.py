"""Validation inference on fixed mixed-weld windows."""
import numpy as np
import pandas as pd
import torch
from .data_adapter import inputs
from .losses import loss_terms


def probability(logits, calibration):
    t = calibration['temperature']
    if t<=0:
        raise ValueError('temperature')
    return torch.sigmoid(logits.float()/t + calibration['bias'])


@torch.no_grad()
def infer(model,loader,stats,c,device,export=None):
    model.eval()
    role = loader.dataset.base.role
    if role!='val' or c.get('protocol')!='mixed_41_L8':
        raise ValueError('Only mixed-weld validation is enabled')
    rows,weights = [],[]
    num = den = 0.
    if export:
        export.mkdir(parents=True,exist_ok=True)
    for j,batch in enumerate(loader):
        if j%100==0 or j==len(loader)-1:
            print(role, 'batch',j+1,'/',len(loader),flush=True)
        args = inputs(batch,model,stats,device)
        with torch.cuda.amp.autocast(enabled=c['mixed_precision'] and device.type=='cuda'):
            logits,details = model(**args,explain=True)
        a,b = loss_terms(logits,batch,c)
        num += float(a)
        den += float(b)
        p = probability(logits,c['calibration']).cpu().tolist()
        raw = logits.float().cpu().tolist()
        if export and c['export_features']:
            np.savez_compressed(export/f'{role}_features_{j:06d}.npz',
                sample_id=np.array([m['sample_id'] for m in batch['meta']]),
                **{k:v.float().cpu().numpy() for k,v in details.items()})
        alpha = details['attention'].cpu().tolist()
        gates = details['gates'].cpu().tolist() if 'gates' in details else None
        mix = details['scale_weights'].cpu().tolist() if 'scale_weights' in details else None
        for i,m in enumerate(batch['meta']):
            keys = ('sample_id','seam_id','segment_id','event_id','anchor','ms','heat_anchor')
            row = {key:m[key] for key in keys if key in m}
            rows.append(dict(row,role=role,label=int(batch['label'][i]),logit=raw[i],probability=p[i]))
            if export:
                w = dict(sample_id=m['sample_id'],role=role,pooling='mlp' if c['attention'] else 'mean')
                w.update({f'time_{k}':v for k,v in enumerate(alpha[i])})
                if gates:
                    w.update({f'gate_{name}_{k}':gate[h] for k,gate in enumerate(gates[i])
                              for h,name in enumerate(model.fusion.names)})
                if mix:
                    w.update({f'tau_{c["taus_s"][k]}':v for k,v in zip(c['scales'],mix)})
                weights.append(w)
    if not den or not np.isfinite(num):
        raise ValueError('Invalid evaluation loss')
    pred = pd.DataFrame(rows)
    for key in ('sample_id','anchor','seam_id','label','event_id','segment_id'):
        if pred[key].tolist()!=loader.dataset.samples[key].tolist():
            raise ValueError('Evaluation identity drift: '+key)
    return pred,num/den,pd.DataFrame(weights)
