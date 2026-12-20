"""Evaluate R3 best and terminal weights at fixed checkpoints, without optimization."""
import sys,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from launch import v, exp, torch, np
from runner_v3 import read,save_csv
from r3_m1_lite_42 import model_r3, N_PARAMS
root=v.ROOT/'data/thermal_v3'
out=root/'R3_M1_lite130_42_20261219'
new=out/'runs'

@torch.no_grad()
def replay():
    assert read(out/'status.json')['phase']=='complete'
    weights=v.pretrain()
    assert v.digest(weights)==read(new/'protocol.json')['weight_hash']
    rows,base,data=exp.read_data()
    results=[]; checks=[]
    for f in range(1,6):
        rr,ids=exp.split(rows,f)
        x,mode,norm=exp.inputs(rr,base,data,'M1',42)
        net,_,_=model_r3('M1',mode,42,weights)
        assert sum(t.numel() for t in net.parameters() if t.requires_grad)==N_PARAMS
        initial={k:t.detach().cpu().clone() for k,t in net.state_dict().items()}
        buffers=[k for k in initial if k.startswith('vision.') and k.endswith(('running_mean','running_var','num_batches_tracked'))]
        vision=[k for k,t in net.named_parameters() if k.startswith('vision.')]
        active=[k for k,t in net.named_parameters() if t.requires_grad]
        assert len(buffers)==30 and len(vision)==30
        for label,loc,filename in [('R3',new,'best.pt'),('R3_last',new,'terminal.pt')]:
            folder=loc/f'fold{f}_M1_42'
            config=read(folder/'config.json')
            assert config['normalization']==norm
            checkpoint=torch.load(str(folder/filename),map_location='cpu')
            selected=label!='R3_last'
            if selected:assert config==checkpoint['config']
            assert checkpoint['epoch']==read(folder/'complete.json')['best_epoch' if selected else 'epochs']
            par=checkpoint['model']
            net.load_state_dict(par,strict=True)
            net.eval()
            diff=sum(not torch.equal(par[key],initial[key]) for key in buffers)
            updated=sum(not torch.equal(par[key],initial[key]) for key in active)
            changed=sum(not torch.equal(par[k],initial[k]) for k in vision)
            assert changed==len(vision) and diff==len(buffers) and updated==len(active)
            checks.append(dict(fold=f,variant=label,epoch=checkpoint['epoch'],buffers=len(buffers),
                               changed_buffers=diff,vision_tensors=len(vision),changed_vision=changed,
                               active_tensors=len(active),changed_active=updated,sha256=v.digest(folder/filename)))
            pos=torch.tensor(config['pos_weight'])
            for part in (['train','val','test'] if selected else ['train','val']):
                ix=ids[part]
                logits=v.predict(net,x,ix,mode)
                y=x['label'][ix]
                loss=float(v.F.binary_cross_entropy_with_logits(logits,y,pos_weight=pos))
                p=logits.sigmoid().numpy()
                yy=y.numpy().astype(int)
                score=v.metrics(yy,p,.5)
                if selected and part!='train':
                    with (folder/f'predictions_{part}.csv').open(encoding='utf-8-sig') as fh:
                        orig=list(csv.DictReader(fh))
                    assert [r['sample_id'] for r in orig]==[rr[i]['sample_id'] for i in ix.tolist()]
                    ref=np.array([float(r['p_undercut']) for r in orig])
                    error=float(abs(p-ref).max())
                    assert error<1e-6,error
                else:
                    error=''
                rec=dict(fold=f,variant=label,part=part,n=len(p),epoch=checkpoint['epoch'],weighted_bce=loss,ap=score['ap'],
                         auc=score['auc'],brier=float(np.mean((p-yy)**2)),max_error=error)
                results.append(rec)
            print(f,label,checkpoint['epoch'],diff,updated,flush=True)
            save_csv(out/'replay.csv',results)
            save_csv(out/'vision_checks.csv',checks)
            del checkpoint,par
        del net,initial,x
if __name__=='__main__':
    with v.exclusive(root/'v3.lock'):
        replay()

