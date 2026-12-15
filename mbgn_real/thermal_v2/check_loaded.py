"""Check the actual V2 data loader without instantiating or training a network."""
from engine_v2 import DATA,load_data,read_csv,torch,np,write_json,digest,PAIRS

def verify():
    out=DATA/'audit'
    # Reproduce the archived weld-split audit, including its original z-scores.
    r,x,norm=load_data(mixed=False)
    dims=list(read_csv(out/'pixels.csv'))
    pairs=list(read_csv(out/'paired_inputs.csv'))
    assert len(r)==len(dims)==len(pairs)==2100
    for row,p,im,q in zip(r,dims,x['image'],pairs):
        assert row['sample_id']==p['sample_id']==q['sample_id']
        assert tuple(im.shape)==(3,int(p['input_height']),int(p['input_width']))
        assert im.dtype==torch.uint8 and max(im.shape)==224
    assert x['signal'].shape==(len(r),2,10000)
    assert all(torch.isfinite(x[k]).all() for k in ('signal','history','short_power','box'))
    assert torch.equal(x['label'],torch.tensor([float(p['label']=='Undercut') for p in pairs]))
    h=np.array([[float(p['model_z_'+str(t)+'ms']) for t in (150,350,750,1500)] for p in pairs])
    assert np.allclose(h,x['history'].numpy(),rtol=1e-5,atol=1e-5)
    st=dict(manifest=digest(PAIRS),n=len(r),signals=list(x['signal'].shape),heat=list(x['history'].shape),
            image_shapes=len({tuple(im.shape) for im in x['image']}),optimizer_steps=0)
    print(st)
    write_json(out/'loader.json',st)
if __name__=='__main__':verify()

