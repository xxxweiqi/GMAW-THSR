"""Real input interface smoke test. No optimizer steps or fitted weights."""
from engine_v2 import *
from stage_v2 import V1
import csv
def check():
    # Check the packing order at FP32, with no TensorFloat-32 rounding.
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    native=list(read_csv(DATA/'native_1515.csv'))
    sid='LC0190125011'
    with np.load(V1/(sid+'.npz')) as z:
        keys=z['keys'].tolist()
        signal=torch.from_numpy(z['signal'][:16]).to(DEVICE)
        history=torch.from_numpy(z['history'][:16]).to(DEVICE)
    rows={r['sample_id']:r for r in native}
    images=Rectangles(read_image(rows[k]) for k in keys[:16])
    for key,im in zip(keys,images):
        r=rows[key]
        w,h=int(r['width']),int(r['height'])
        assert max(im.shape[1:])==224
        assert abs(im.shape[1]*w-im.shape[2]*h)<=max(w,h)*.501
    net,_,_=new_model('M2',42,pretrain())
    net.eval()
    a=images.to(DEVICE)
    with torch.no_grad():
        batch=net(a,signal,history)
        ref=torch.cat([net(Rectangles([img]).to(DEVICE),signal[i:i+1],history[i:i+1])
                       for i,img in enumerate(images)])
        diff=(batch-ref).abs().max().item()
        assert torch.allclose(batch,ref,atol=5e-5,rtol=1e-4),diff
    net.train()
    for layer in list(net.vision.to3.children())[:6]:layer.eval()
    with torch.cuda.amp.autocast(enabled=AMP):
        loss=net(a,signal,history).float().square().mean()
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(net.base.head[-1].weight.grad).all()
    print('PASS',len(images),'real inputs, shapes:',[list(i.shape) for i in images], 'max error',diff)
    write_json(DATA/'interface_check.json',dict(n=len(images),device=str(DEVICE),input_shapes=[list(x.shape) for x in images],
         max_batch_error=diff,finite_gradient=True,optimizer_steps=0))
if __name__=='__main__':check()
