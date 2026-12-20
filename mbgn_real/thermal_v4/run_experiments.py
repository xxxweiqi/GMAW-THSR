"""Sequential grid; no subprocess queue or implicit training."""
import argparse
import itertools
import yaml
from .utils import config
from .trainer import run_training


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--experiments',nargs='+',default=['E6'])
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--seeds',nargs='+',type=int,default=[42])
    parser.add_argument('--variants',nargs='+',default=['base'])
    parser.add_argument('--execute-train',action='store_true')
    a = parser.parse_args()
    plans = [config(exp,s,None if v=='base' else v,a.epochs) for exp,s,v in
             itertools.product(a.experiments,a.seeds,a.variants)]
    if not a.execute_train:
        print('PLAN ONLY. No training or evaluation.')
        print(yaml.safe_dump(plans,sort_keys=False))
        return
    for c in plans:
        run_training(c,execute_train=a.execute_train)


if __name__=='__main__':
    main()
