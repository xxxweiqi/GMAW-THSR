"""One explicit final test after validation-only selection."""
import argparse
from pathlib import Path
import subprocess
import yaml
import torch
import pandas as pd
from .trainer import check_run
from .utils import HERE, read_json, save_json, digest, device_for
from .models import build_model
from .data_adapter import membership,loader,csv
from .predict import infer
from .metrics import frame_report,curves
from .event_metrics import evaluate_events


def evaluate_run(run, *, execute_test=False):
    if execute_test is not True:
        raise PermissionError('Test inference requires --execute-test')
    run = check_run(run)
    if (run/'metrics.json').exists():
        raise ValueError('Already evaluated. Replot from saved outputs.')
    freeze = read_json(run/'threshold.json')
    for name in ['config.yaml','best.pt','membership.json','normalization.json','predictions_val.csv']:
        if digest(run/name)!=freeze['hashes'][name]:
            raise ValueError('Frozen file changed: '+name)
    c = yaml.safe_load((run/'config.yaml').read_text(encoding='utf8'))
    if membership(c['fold'])!=read_json(run/'membership.json'):
        raise ValueError('Split changed')
    log = yaml.safe_load((run/'experiment_log.yaml').read_text(encoding='utf8'))
    for p,h in log['code'].items():
        if digest(HERE/p)!=h:
            raise ValueError('Code changed since fit: '+p)
    device = device_for(c)
    model = build_model(c,initialize=False)
    model.load_state_dict(torch.load(str(run/'best.pt'),map_location='cpu')['model'])
    model.to(device).eval()
    stats = read_json(run/'normalization.json')
    val = pd.read_csv(run/'predictions_val.csv',keep_default_na=False,float_precision='round_trip')
    test,loss,weights = infer(model,loader(c,'test'),stats,c,device,run)
    test.to_csv(run/'predictions_test.csv',index=False)
    att = pd.read_csv(run/'attention_weights.csv')
    pd.concat([att[att.role=='val'],weights],ignore_index=True).to_csv(run/'attention_weights.csv',index=False)
    results = dict(test_loss=loss,threshold=freeze['threshold'])
    pred_events,truth = [],[]
    groups = csv('metadata/folds.csv')
    candidates = csv('metadata/event_manifest.csv')
    for role,df in [('val',val),('test',test)]:
        seams = groups.seam_id[groups['fold_'+str(c['fold'])]==role]
        gt = candidates[candidates.seam_id.isin(seams)]
        summary = frame_report(df,freeze['threshold'])
        summary['no_windows'] = sorted(set(seams)-set(df.seam_id))
        curves(df.label,df.probability).to_csv(run/f'curves_{role}.csv',index=False)
        summary['events'] = {}
        for name,cut in [('fixed',.5),('selected',freeze['threshold'])]:
            result,p,t = evaluate_events(df,gt,cut,c['event'])
            summary['events'][name] = result
            pred_events.append(p.assign(role=role,rule=name))
            truth.append(t.assign(role=role,rule=name))
        results[role] = summary
    pd.concat(pred_events).to_csv(run/'event_predictions.csv',index=False)
    pd.concat(truth).to_csv(run/'event_matches.csv',index=False)
    save_json(run/'metrics.json',results)
    log['status'] = 'evaluated'
    (run/'experiment_log.yaml').write_text(yaml.safe_dump(log,sort_keys=False),encoding='utf8')
    save_json(run/'status.json',dict(status='evaluated'))
    subprocess.run([c['plot_python'],'-s','-B',str(HERE/'plot_results.py'),str(run)],check=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('run',type=Path)
    parser.add_argument('--execute-test',action='store_true')
    args = parser.parse_args()
    if args.execute_test:
        evaluate_run(args.run,execute_test=True)
    else:
        print('PLAN ONLY. No test inference.',args.run)
