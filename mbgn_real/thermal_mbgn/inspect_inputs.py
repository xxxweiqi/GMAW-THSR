"""Rebuild the read-only input preview from the frozen December batch. No F: access."""
import sys, json, base64, shutil, subprocess
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
from review import check_index, read, csv, INDEX, MANIFEST, ROOT, HERE, sha

run=Path(sys.argv[1]).resolve()
out=run/'review'/'inputs'
out.mkdir(exist_ok=True,parents=True)
cfg,split=check_index(run)
sel=csv(INDEX.with_name('selection.csv'))
assert set(sel[sel.excluded.isna()].sample_id)==set(split.sample_id)
d=split.merge(csv(MANIFEST),validate='1:1').merge(csv(INDEX),validate='1:1').merge(
    sel[['sample_id','archived_role']],validate='1:1')
assert len(d)==1515
seams=csv(INDEX.with_name('clock_spans.csv')).set_index('seam_id')
roi=MANIFEST.parent
cache=run.parent/('samples_'+run.name.split('_')[1])
norm=read(run/'M2_42/config.json')['normalization']['history']
examples=['LC0250125018_12_53_30_040','LC0250125018_12_54_09_474']
H=[]; waves=[]; imgs=[]; samples=[]; rows=[]; feature=[]
for seam,g in d.groupby('seam_id',sort=False):
    p=cache/(seam+'.npz')
    assert sha(p)==p.with_suffix('.sha256').read_text().strip()
    with np.load(p) as z:
        assert z['keys'].tolist()==g.sample_id.tolist()
        sig=z['signal']; h=z['history']; short=z['short_power']
    assert sig.shape==(len(g),2,10000) and np.isfinite(sig).all()
    w=sig.astype('float64')*np.array([[400],[40]])
    assert np.allclose((w[:,0]*w[:,1]).reshape(-1,4,2500).mean(2)/12000,short,rtol=2e-6)
    scale=seams.loc[seam]
    for j,r in enumerate(g.itertuples()):
        key=r.sample_id
        assert r.b==((int(scale.rows)-1)*r.camera_elapsed_ms+round(scale.camera_span_s*1000)-1)//round(scale.camera_span_s*1000)
        path=roi/r.image_path
        source=roi.parent/'targets'/(key+'.jpg')
        assert sha(path)==r.sha256 and source.is_file()
        if key in examples: assert sha(source)==r.source_sha256
        with Image.open(path) as im:
            assert im.size==(640,480)
            rgb=np.asarray(im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR))
        # Store a direct visualization of the input pixels before channel normalization.
        dest=out/'pixels'/(key+'.png')
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists(): Image.fromarray(rgb).save(dest,compress_level=1)
        i,u=w[j]
        power=(i*u).mean()/1000
        heat=h[j]*12
        ctx=(h[j]-np.array(norm['mean'],np.float32))/np.array(norm['std'],np.float32)
        # 400 extrema bins per channel. Fixed-point display only.
        q=w[j].reshape(2,400,25)
        env=np.stack((q.min(-1),q.max(-1)),axis=-1)
        raw=np.rint(env*np.array([10,100])[:,None,None])
        assert raw.max()<=65535 and raw.min()>=0
        b64=base64.b64encode(raw.astype('<u2').tobytes()).decode('ascii')
        samples.append([key,r.split,int(r.label=='Undercut'),r.confidence,bool(r.touches_edge),
                        r.estimated_signal_s,r.a+1,r.b,i.mean(),u.mean(),power,heat.tolist(),ctx.tolist(),b64])
        rows.append([key,seam,r.split,r.label,r.archived_role,r.camera_time,r.estimated_signal_s,
                     r.a+1,r.b,r.confidence,r.touches_edge,i.mean(),u.mean(),power,*heat,*ctx,
                     str(source),str(path),str(p),j])
        if r.split=='train': feature.append(h[j])
        if key in examples:
            print(key,r.label,i.mean(),u.mean(),power,heat,ctx,flush=True)
            pd.DataFrame(dict(txt_row_1based=np.arange(r.a+1,r.b+1),
                        ms_from_estimated_frame=(np.arange(r.a,r.b)/1e5-r.estimated_signal_s)*1000,
                        current_A=i,voltage_V=u,power_kW=i*u/1000,
                        model_current=sig[j,0],model_voltage=sig[j,1])).to_csv(out/(key+'.csv'),index=False,encoding='utf-8-sig',float_format='%.10g')
            imgs.append(rgb); waves.append(w[j]); H.append(heat)
train=np.array(feature)
assert np.allclose(train.mean(0),norm['mean'],atol=1e-6) and np.allclose(train.std(0),norm['std'],atol=1e-6)
assert [r[0] for r in samples if r[0] in examples]==examples
cols='sample_id seam_id split label archived_role camera_time estimated_signal_s txt_first_row txt_last_row roi_confidence touches_edge mean_current_A mean_voltage_V mean_power_kW heat150ms_kW heat350ms_kW heat750ms_kW heat1500ms_kW z150ms z350ms z750ms z1500ms original_image crop_image cache_file cache_index_0based'.split()
table=pd.DataFrame(rows,columns=cols)
table.to_csv(out/'all_frames.csv',index=False,encoding='utf-8-sig',float_format='%.12g')
table[table.split=='train'].to_csv(out/'train_929.csv',index=False,encoding='utf-8-sig',float_format='%.12g')
(out/'frames.js').write_text('const data='+json.dumps(samples,ensure_ascii=False,allow_nan=False,separators=(',',':'))+';',encoding='utf8')
np.savez(out/'pair.npz',imgs=imgs,waves=waves,heat=H,keys=examples)
subprocess.run([sys.executable,'-B',str(HERE/'input_pair.py'),str(run)], check=True)
shutil.copyfile(HERE/'sample_view.html',out/'samples.html')
print('Verified',len(samples),'frames and',len(train),'training rows',flush=True)
