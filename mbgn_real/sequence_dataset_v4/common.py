from pathlib import Path
import hashlib
import json
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'data/sequence_dataset_v4'
import sys
BASE=OUT
if '--candidate' in sys.argv:
    OUT=BASE/'candidates'
META, ELEC, HEAT, SEQ, SPLIT, REP = [OUT / p for p in
    ('metadata','features/electrical','features/thermal','sequences','splits','reports')]
ELEC, HEAT = BASE/'features/electrical', BASE/'features/thermal'
for folder in (META, ELEC, HEAT, SEQ, SPLIT, REP/'figures'):
    folder.mkdir(exist_ok=True, parents=True)
CFG = yaml.safe_load((HERE/'config.yaml').read_text(encoding='utf-8-sig'))


def path(key):
    return ROOT / CFG[key]


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(p, obj):
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(p)


def save(df, p):
    tmp = p.with_suffix('.tmp')
    df.to_csv(tmp, index=False, encoding='utf-8-sig')
    tmp.replace(p)

