"""Build V4 without starting any model."""
import argparse
import sys
import subprocess
from common import CFG, META, REP, HERE, OUT, dump, sha
from audit_data import audit_images
from signals import audit_signals
from split_dataset import assign
from parse_labels import timeline
from align_signals import align
from compute_thermal import thermal
from build_sequences import build, weld_summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true',help='Reread source bytes even when file metadata matches.')
    parser.add_argument('--candidate',action='store_true',help='Separate local-only preview. Does not verify images.')
    args=parser.parse_args()
    if __debug__ is False:
        raise RuntimeError('Do not disable validation with -O')
    if CFG['stride']!=1 or CFG['signal_window_ms']!=100 or CFG['sampling_rate']!=100000:
        raise ValueError('Expected native V4 signal contract')
    if (CFG['main_length'],CFG['lengths'],CFG['taus'],CFG['reference_w'])!=(8,[1,4,8,16],[.15,.35,.75,1.5],12000):
        raise ValueError('This release validates the fixed V4 ablation grid')
    dump(REP/'validation_results.json',dict(status='building'))
    folds=assign()
    signals=audit_signals(args.full)
    if not args.candidate:
        audit_images(args.full)
    f=timeline(folds,args.candidate)
    f=thermal(align(f,signals))
    mainset=build(f,folds)
    weld_summary(f,signals)
    print('L8',len(mainset),flush=True)
    if args.candidate:
        dump(REP/'validation_results.json',dict(status='candidate only',images_verified=False))
        return
    from validate_dataset import validate
    checks=validate()
    subprocess.run([CFG['torch_python'],'-B',str(HERE/'dataset.py')],check=True)
    import json
    checks['batch']=json.loads((REP/'batch.json').read_text())
    dump(REP/'validation_results.json',checks)
    from generate_report import report
    report()
    dump(REP/'checksums.json',{str(p.relative_to(HERE.parents[1])):sha(p)
         for p in [*HERE.glob('*.py'),HERE/'config.yaml',HERE/'workbook.mjs',
                   *(p for p in OUT.rglob('*.csv') if 'candidates' not in p.parts),
                   *REP.glob('*.md'),*REP.glob('figures/*'),META/'input_hashes.json',HERE/'README.md',
                   HERE.parent/'daq_clock.py',REP/'dataset_summary.xlsx',REP/'validation_results.json']})
    from verify_hashes import verify
    verify('outputs')
    print('Validated',REP)


if __name__=='__main__':
    main()
