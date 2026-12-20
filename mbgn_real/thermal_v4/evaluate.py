"""Check the frozen validation predictions without rerunning inference."""
import argparse
from pathlib import Path
import yaml
import pandas as pd
from .trainer import check_run
from .utils import read_json, save_json, digest, code_hashes
from .data_adapter import membership, csv
from .metrics import frame_report, validation_threshold
from .event_metrics import evaluate_events
from ..mixed_v4.adapter import selected


def preflight(run):
    run = check_run(run)
    freeze = read_json(run/'threshold.json')
    for name in ['config.yaml','best.pt','membership.json','normalization.json','predictions_val.csv']:
        if digest(run/name)!=freeze['hashes'][name]:
            raise ValueError('Frozen file changed: '+name)
    c = yaml.safe_load((run/'config.yaml').read_text(encoding='utf8'))
    if membership(c)!=read_json(run/'membership.json'):
        raise ValueError('Split changed')
    log = yaml.safe_load((run/'experiment_log.yaml').read_text(encoding='utf8'))
    if code_hashes()!=log['code']:
        raise ValueError('Training code or data adapter changed')
    return run,c,freeze,log


def evaluate_run(path,check_only=False):
    run,c,freeze,log = preflight(path)
    df = pd.read_csv(run/'predictions_val.csv',keep_default_na=False,float_precision='round_trip')
    ref = selected('val',c['length'],c['common'])
    for name in ['sample_id','label','seam_id','segment_id','event_id','anchor']:
        if df[name].tolist()!=ref[name].tolist():
            raise ValueError('Validation drift '+name)
    threshold = validation_threshold(df)
    if threshold!=freeze['threshold'] or log['status']!='frozen':
        raise ValueError('Threshold or status changed')
    summary = frame_report(df,threshold)
    stored = read_json(run/'validation_metrics.json')
    if stored['overall']!=summary['overall'] or stored['by_seam']!=summary['by_seam']:
        raise ValueError('Validation metrics changed')
    print('Verified mixed validation',len(df),'windows',df.seam_id.nunique(),'welds')
    if check_only:
        return
    # A weld can contribute to both roles. Never import training events by seam alone.
    candidates = csv('metadata/event_manifest.csv')
    ids = set(ref.loc[ref.label==1,'event_id'])
    gt = candidates[candidates.event_id.isin(ids)]
    if len(gt)!=len(ids):
        raise ValueError('Validation event mismatch')
    summary['events'] = {}
    pred,truth = [],[]
    for tag,cut in [('fixed',.5),('selected',threshold)]:
        score,p,t = evaluate_events(df,gt,cut,c['event'])
        summary['events'][tag] = score
        pred.append(p.assign(role='val',rule=tag))
        truth.append(t.assign(role='val',rule=tag))
    pd.concat(pred).to_csv(run/'event_predictions.csv',index=False)
    pd.concat(truth).to_csv(run/'event_matches.csv',index=False)
    save_json(run/'metrics.json',dict(protocol=c['protocol'],threshold=threshold,val=summary,
              support='Sampled validation windows from shared welds. No independent test.'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('run',type=Path)
    parser.add_argument('--check-only',action='store_true')
    args = parser.parse_args()
    evaluate_run(args.run,args.check_only)
