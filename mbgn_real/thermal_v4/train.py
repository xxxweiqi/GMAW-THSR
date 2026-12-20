"""Plan only unless --execute-train is explicitly provided."""
import argparse
import subprocess
from pathlib import Path
import yaml
from .utils import config
from .trainer import run_training,check_run


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--experiment')
    parser.add_argument('--variant')
    parser.add_argument('--seed',type=int)
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--execute-train',action='store_true')
    parser.add_argument('--report',action='store_true',
                        help='After training, evaluate the frozen validation predictions and draw figures')
    a = parser.parse_args()
    if a.resume:
        if any(x is not None for x in (a.experiment,a.variant,a.seed,a.epochs)):
            parser.error('Resume takes its configuration only from the run directory')
        c = yaml.safe_load((check_run(a.resume)/'config.yaml').read_text(encoding='utf8'))
    else:
        c = config(a.experiment,a.seed,a.variant,a.epochs)
    print(yaml.safe_dump(c,sort_keys=False))
    if not a.execute_train:
        print('PLAN ONLY. No training or evaluation.')
        return
    run = run_training(c,execute_train=a.execute_train,resume=a.resume)
    if a.report:
        from .evaluate import evaluate_run
        evaluate_run(run)
        plotter = Path(__file__).with_name('plot_results.py')
        subprocess.run([c['plot_python'],'-s','-B','-X','utf8',str(plotter),str(run)],check=True)
        print('Validation report and figures saved in',run,flush=True)


if __name__=='__main__':
    main()
