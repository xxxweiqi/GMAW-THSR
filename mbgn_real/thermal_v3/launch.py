"""Local V3 entry point for Windows: python -I -S -X utf8 -B -u .../launch.py"""
import sys,os
from pathlib import Path
if not sys.flags.isolated or not sys.flags.no_site:
    raise SystemExit("Use python -I -S -X utf8 -B -u mbgn_real/thermal_v3/launch.py")
def local(event,args):
    if event.startswith('socket.') or event in {'subprocess.Popen','os.system','os.exec','os.spawn','os.posix_spawn'}:
        raise PermissionError('V3 training is offline: '+event)
sys.addaudithook(local)
os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONNOUSERSITE='1')
here = Path(__file__).absolute().parent
sys.path[:0]=[str(here),str(here.parent/'thermal_v2'),str(Path(sys.prefix)/'Lib/site-packages')]
import engine_v2 as v
import variants as exp
import torch
import numpy as np

def verify(rows,base,data,weights):
    for fold in range(1,6):
        records,idx = exp.split(rows,fold)
        print('Fold',fold,{k:len(x) for k,x in idx.items()})
        for stage in exp.DEFAULT+['extra']:
            for g in exp.STAGES[stage]:
                x,mode,norm = exp.inputs(records,base,data,g,42)
                if mode=='M2':
                    assert x['history'][idx['train']].mean(0).abs().max().item()<1e-5
    import engine
    ref = None
    for g in ['M2','M0','M1','M3','B1','B2','F1','F2','F4']:
        x,mode,norm = exp.inputs(records,base,data,g,42)
        net,opt,scaler = exp.model(g,mode,42,weights)
        net.eval()
        y = engine.forward(net,x,idx['train'][:8],mode)
        if ref is None:
            ref = y.detach()
        if g not in ('B1','B2'):
            assert torch.allclose(y,ref,atol=2e-3,rtol=1e-3),g
        y.mean().backward()
        if mode=='M2':
            grad = net.base.conditioner[-1].weight.grad
            assert torch.isfinite(grad).all() and grad.abs().sum()>0
        print(g,tuple(y.shape),'ok')
        del y,net,opt,scaler
    print('V3 CHECK PASSED')

if __name__=='__main__':
    out = v.ROOT/'data/thermal_v3'
    out.mkdir(exist_ok=True,parents=True)
    with v.exclusive(out/'v3.lock'):
        if not v.AMP or '4060' not in torch.cuda.get_device_name(0):
            raise RuntimeError('RTX 4060 CUDA device required')
        weights = v.pretrain()
        if not weights:
            raise FileNotFoundError('Verified local pretrained weights missing')
        print('GPU:',torch.cuda.get_device_name(0), 'Torch:',torch.__version__)
        if sys.argv[1:]==['--check']:
            verify(*exp.read_data(),weights)
        else:
            import runner_v3
            runner_v3.main(out,weights)
