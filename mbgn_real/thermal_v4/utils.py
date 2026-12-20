import hashlib
import json
import random
from pathlib import Path
import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT/'data/sequence_dataset_v4'
PROTOCOL = 'mixed_41_L8'
OUT = ROOT/'data/thermal_v4'/PROTOCOL


def read_yaml(name):
    return yaml.safe_load((HERE/'configs'/name).read_text(encoding='utf8'))


def config(experiment=None, seed=None, variant=None, epochs=None):
    c = read_yaml('base.yaml')
    c.update(image=None, signal=None, attention=False, heat=None, power=False, delta=False)
    c['experiment'] = experiment or c['experiment']
    c.update(read_yaml('experiments.yaml')[c['experiment']])
    if variant:
        override = read_yaml('ablations.yaml')[variant]
        if ('heat' in override or 'scales' in override) and not c['heat']:
            raise ValueError('Choose a heat model for heat ablations')
        c.update(override)
    c['variant'] = variant
    if epochs is not None:
        c['max_epochs'] = epochs
    if c['max_epochs'] < 1 or c['cpu_threads'] < 1:
        raise ValueError('Invalid epoch/thread count')
    if seed is not None:
        c['seed'] = seed
    if c['protocol'] != PROTOCOL or c['length'] not in (1,4,8,16):
        raise ValueError('Invalid protocol or length')
    if c['length'] != 8 and not c['common']:
        raise ValueError('Non-main lengths require common anchors')
    if not c['scales'] or not set(c['scales']) <= set(range(4)) or len(set(c['scales'])) != len(c['scales']):
        raise ValueError('Invalid thermal scales')
    if c['taus_s'] != [.15,.35,.75,1.5] or c['image_size'] != 224:
        raise ValueError('V4 input contract')
    if c['fine_tune'] not in ('late','full','frozen') or c['heat'] not in (None,'independent','mix','rectangle','shuffle'):
        raise ValueError('Bad encoder configuration')
    if c['optimizer'] != 'AdamW' or c['scheduler'] != 'cosine' or c['pos_weight'] != 1:
        raise ValueError('V4 uses AdamW, cosine and unweighted positives')
    if c['loss'] not in ('bce','event','focal') or c['fusion'] not in ('concat','gated','cross'):
        raise ValueError('Unknown loss or fusion')
    if any(c[k] not in (None,'current','sequence') for k in ('image','signal')):
        raise ValueError('Bad branch mode')
    if min(c['batch_size'], c['gradient_accumulation_steps'], c['max_epochs'], c['log_interval']) < 1:
        raise ValueError('Invalid step count')
    return c


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, data):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def parameters(model):
    return dict(total=sum(p.numel() for p in model.parameters()),
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))


def device_for(c):
    if c['device'] == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable. Choose CPU explicitly.')
    return torch.device(c['device'])

def code_hashes():
    files = list(HERE.rglob('*.py')) + list((HERE.parent/'mixed_v4').glob('*.py'))
    files.extend(HERE.parent/p for p in ['sequence_dataset_v4/dataset.py','thermal_mbgn/model.py'])
    return {p.relative_to(ROOT).as_posix():digest(p) for p in files}
