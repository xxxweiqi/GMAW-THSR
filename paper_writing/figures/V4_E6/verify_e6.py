"""Run from the repository root. Read one complete validation batch. No gradients."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path.cwd()))
import mbgn_real.thermal_v4
import torch, numpy as np, pandas as pd, yaml
from mbgn_real.thermal_v4.models.multimodal_model import build_model
from mbgn_real.thermal_v4.data_adapter import loader,inputs
D=Path(__file__).resolve().parent
r=Path('data/thermal_v4/mixed_41_L8/E6/seed_42/run_20261218_230734_647895')
c=yaml.safe_load((r/'config.yaml').read_text(encoding='utf8'))
assert c['variant'] is None and c['loss']=='bce' and c['fine_tune']=='late'
torch.set_num_threads(2)
c.update(device='cpu',num_workers=0,image_cache=False)
ds=loader(c,'val').dataset
i=0
batch=torch.utils.data.default_collate([{k:v for k,v in ds[j].items() if isinstance(v,torch.Tensor)} for j in range(i,i+4)])
model=build_model(c,initialize=False)
model.load_state_dict(torch.load(str(r/'best.pt'),map_location='cpu')['model'],strict=True)
model.eval()
args=inputs(batch,model,json.loads((r/'normalization.json').read_text()),'cpu')
shapes={}
def hook(key):
 def note(m,inp,out):shapes[key]=list(out.shape)
 return note
for k,m in model.named_modules():
 if k in ['branches.images.backbone.'+x for x in ['maxpool','layer1','layer2','layer3','layer4','avgpool']]+['branches.signals.encoder.'+str(j) for j in range(8)]+['fusion.project','pool.score','classifier']:
  m.register_forward_hook(hook(k))
with torch.no_grad():out,z=model(**args,explain=True)
for k,v in args.items():shapes['input.'+k]=list(v.shape)
for k,v in z.items():shapes['output.'+k]=list(v.shape)
widths=[128,128,16,32,8]
assert [list(z[k].shape) for k in model.fusion.names]==[[4,8,n] for n in widths]
assert list(z['final'].shape)==[4,512] and list(out.shape)==[4]
assert torch.allclose(z['final'][:,:256],z['fused'][:,-1])
assert torch.allclose(z['final'][:,256:],torch.sum(z['attention'].unsqueeze(-1)*z['fused'],dim=1))
row=ds.samples.iloc[i]
sid=row.sample_id
f=ds.base.frames.iloc[row.anchor-7:row.anchor+1]
assert f.frame_id.tolist()==list(range(int(row.anchor)-7,int(row.anchor)+1))
assert np.allclose(batch['power'][0,:,0].numpy(),batch['signals'][0].prod(1).mean(1).numpy())
np.savez_compressed(D/'example.npz',frames=(batch['images'][0]*255).round().byte().numpy(),wave=batch['signals'][0,-1].numpy(),power=batch['power'][0,:,0].numpy(),thermal=batch['thermal'][0].numpy(),dt=batch['delta_t'][0].numpy(),alpha=z['attention'][0].numpy(),**{k:z[k][0].numpy() for k in model.fusion.names if k!='power' and k!='thermal'})
info=dict(run=r.name,sample_id=sid,timestamps=f.timestamp.tolist(),frame_ids=f.frame_id.tolist(),shapes=shapes,example='single validation window, final waveform only, FP32 CPU, eval, no_grad')
(D/'shape_audit.json').write_text(json.dumps(info,indent=2),encoding='utf8')
print(sid,shapes)
