"""Independent check of actual mixed V2 loader. No model creation or optimization."""
from engine_v2 import DATA,cache_dir,load_data,torch,np,write_json
from mixed_split import OUT,validate,save,read_csv
from collections import Counter

def main():
    frames,x,norm=load_data()
    expected,cfg=validate()
    assert frames==expected
    reference=read_csv(DATA/'audit/paired_inputs.csv')
    assert len(reference)==len(frames)==2100
    train=np.array([r['split']=='train' for r in frames])
    assert train.sum()==1303
    for name in ('history','box','short_power'):
        t=x[name].numpy()
        assert np.isfinite(t).all() and t.shape==(2100,4)
        assert np.allclose(t[train].mean(axis=0),0,atol=2e-4)
        assert np.allclose(t[train].std(axis=0),1,atol=2e-5)
    assert x['signal'].shape==(2100,2,10000) and torch.isfinite(x['signal']).all()
    for seam in {r['seam_id'] for r in frames}:
        ids=[i for i,r in enumerate(frames) if r['seam_id']==seam]
        with np.load(cache_dir()/(seam+'.npz'),allow_pickle=False) as z:
            assert z['keys'].tolist()==[frames[i]['sample_id'] for i in ids]
            assert np.array_equal(x['signal'].numpy()[ids],z['signal'])
            tr=train[ids]
            for name in norm:
                data=z[name]
                restored=x[name].numpy()[ids]*np.asarray(norm[name]['std'])+np.asarray(norm[name]['mean'])
                assert np.allclose(restored,data,rtol=1e-6,atol=1e-6)
            assert tr.any()
    counts=Counter()
    for i,(r,q,im) in enumerate(zip(frames,reference,x['image'])):
        assert r['sample_id']==q['sample_id'] and r['label']==q['label']
        assert x['label'][i].item()==float(r['label']=='Undercut')
        assert max(im.shape)==224 and im.shape[0]==3
        q['split']=r['split']
        for j,tau in enumerate((150,350,750,1500)):
            q[f'model_z_{tau}ms']=format(x['history'][i,j].item(),'.8g')
        if r['split']!='train':
            train_rows=[p for p in frames if p['seam_id']==r['seam_id'] and p['split']=='train']
            if any(max(int(p['a']),int(r['a']))<min(int(p['b']),int(r['b'])) for p in train_rows):
                counts[r['split']]+=1
    for s in ('val','test'):
        assert counts[s]==cfg['summary'][s]['shared_100ms']
    save(OUT/'paired_inputs.csv',reference)
    result=dict(loaded=len(frames),signal_shape=list(x['signal'].shape),manifest=cfg['manifest_sha256'],
                optimizer_steps=0,train_only_normalization=norm,overlapping_frames=dict(counts))
    write_json(OUT/'verified.json',result)
    print('PASS',len(frames),'real inputs. Overlaps:',counts)

if __name__=='__main__':main()
