"""Replay read-only checks for V2 on the local crops, clock and cache. Does not train."""
from pathlib import Path
from collections import Counter
import sys,csv,hashlib,json
import numpy as np

ROOT=Path(__file__).absolute().parents[2]
DATA=ROOT/'data/thermal_v2'
ARCH=ROOT/'data/mbgn_runs/archived_20261214_160632_585684'
OUT=DATA/'audit'
OUT.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text('utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,records):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
def stamp(t):
    h,m,s,f=map(int,t.split('_'))
    return ((h*60+m)*60+s)*1000+f
manifest=DATA/'training_manifest.csv'
frames=rows(manifest)
assert sha(manifest)==read(DATA/'photos.json')['manifest']
assert len(frames)==len({r['sample_id'] for r in frames})==len({r['sha256'] for r in frames})==2100
assert [r['sample_id'] for r in frames]==[r['sample_id'] for r in rows(DATA/'selected.csv')]
def verify_pixels():
    import cv2
    cv2.setNumThreads(1)
    def image(path,digest):
        data=(ROOT/path).read_bytes()
        assert hashlib.sha256(data).hexdigest()==digest,path
        return cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    stats=[]
    old_low={r['sample_id'] for r in rows(ROOT/'data/roi_review_63/paths.csv')}
    assert old_low=={r['sample_id'] for r in frames if r['split']=='train' and r['added']=='0' and float(r['confidence'])<.25}
    for num,r in enumerate(frames,1):
        src=image(r['source_path'],r['source_sha256'])
        crop=image(r['image_path'],r['sha256'])
        h,w=src.shape[:2]
        x,y,u,v=[int(r['box_'+k]) for k in ('x1','y1','x2','y2')]
        a,b,c,d=max(x-50,0),max(y-50,0),min(u+50,w),min(v+50,h)
        assert (a,b,c,d)==tuple(int(r['crop_'+k]) for k in ('x1','y1','x2','y2'))
        assert np.array_equal(src[b:d,a:c],crop),r['sample_id']
        assert (int(r['width']),int(r['height']))==(c-a,d-b)
        scale=224/max(d-b,c-a)
        stats.append(dict(sample_id=r['sample_id'],native_width=c-a,native_height=d-b,
                          input_width=round((c-a)*scale),input_height=round((d-b)*scale),
                          left=x-a,top=y-b,right=c-u,bottom=d-v,all_50px=int((x-a,y-b,c-u,d-v)==(50,)*4)))
        if num%300==0:print('Checked original and native pixel arrays',num,flush=True)
    save('pixels.csv',stats)
    print('Full margin',sum(t['all_50px'] for t in stats))
    (OUT/'pixels.json').write_text(json.dumps(dict(n=len(stats),manifest=sha(manifest),all_50px=sum(t['all_50px'] for t in stats))),encoding='utf8')
if __name__=='__main__' and '--pixels' in sys.argv: verify_pixels()

def signals(partial=False):
    state=read(DATA/'stage.json')
    if not partial:
        assert state['phase']=='ready' and state['n']==len(frames) and state['manifest']==sha(manifest)
        assert read(OUT/'pixels.json')['manifest']==state['manifest']
        folder=DATA/('samples_'+state['cache'])
    else:
        folder,=DATA.glob('samples_*')
    prior=ROOT/'data/thermal_mbgn/samples_8d299083da1eecdf'
    spans={r['seam_id']:r for r in rows(ARCH/'clock_spans.csv')}
    frozen={r['seam_id']:r['split'] for r in rows(ROOT/'data_inventory/milestone_20261205/delivery_v1/weld_split_v1.csv')}
    keys={r['seam']+'_'+r['time_token']:r['five_class_label'] for r in rows(ROOT/'data_inventory/candidate_supervised_keys.csv')}
    assert len(keys)==2166
    seen=[]; summary=[]; power_errors=[]; sample_stats={}; delta=[]
    for seam in sorted({r['seam_id'] for r in frames}):
        records=[r for r in frames if r['seam_id']==seam]
        clock=spans[seam]
        span=stamp(clock['last_image'])-stamp(clock['first_image'])
        n=int(clock['rows'])
        assert span>0 and n>0
        for r in records:
            assert r['split']==frozen[seam]==clock['split']
            k=r['sample_id']
            assert k==seam+'_'+r['camera_time'] and keys[k]==r['label']
            assert (r['label'],r['archived_role']) in [('Normal','normal_weak'),('Undercut','undercut_only')]
            top=(stamp(r['camera_time'])-stamp(clock['first_image']))*(n-1)
            a,b=int(r['a']),int(r['b'])
            assert (b-1)*span<top<=b*span and b-a==10000 and 750000<=a<b<=n
            assert (a+1,b)==(int(r['first_row_1based']),int(r['last_row_1based']))
            assert abs(float(r['estimated_signal_s'])-top/span/100000)<1e-10
            delta.append((b*span-top)/span*10)
        cache=folder/(seam+'.npz')
        if partial and not cache.with_suffix('.sha256').is_file():continue
        assert sha(cache)==cache.with_suffix('.sha256').read_text().strip()
        old=prior/cache.name
        assert sha(old)==old.with_suffix('.sha256').read_text().strip()
        ids=[i for i,r in enumerate(records) if r['added']=='0']
        with np.load(cache,allow_pickle=False) as f,np.load(old,allow_pickle=False) as g:
            assert f['keys'].tolist()==[r['sample_id'] for r in records]
            assert g['keys'].tolist()==[records[i]['sample_id'] for i in ids]
            for name in ('signal','short_power','box','history'):
                v=f[name]
                assert np.isfinite(v).all()
                assert v.shape==(len(records),)+((2,10000) if name=='signal' else (4,))
                assert np.allclose(v[ids],g[name],rtol=1e-6,atol=1e-7)
            i,u=f['signal'].astype('float64').transpose(1,0,2)
            i*=400
            u*=40
            power=i*u/1000.
            p=power.reshape(len(records),4,2500).mean(axis=2)
            power_errors.append(float(np.abs(p-12*f['short_power'].astype(float)).max()))
            assert np.allclose(p,12*f['short_power'].astype(float),rtol=1e-6,atol=1e-6)
            heat=f['history']
            for j,r in enumerate(records):
                sample_stats[r['sample_id']]=(i[j].mean(),u[j].mean(),power[j].mean(),heat[j])
        seen.extend(records)
        summary.append(dict(seam_id=seam,split=frozen[seam],n=len(records),old=len(ids),added=len(records)-len(ids),
                   normal=sum(r['label']=='Normal' for r in records),undercut=sum(r['label']=='Undercut' for r in records),
                   low_score=sum(float(r['confidence'])<.25 for r in records),max_short_power_diff_W=round(power_errors[-1]*1000,7)))
    print('Checked',len(summary),'welds,',len(seen),'frames,',sum(int(r['added']) for r in seen),'new')
    if partial:return
    assert len(summary)==15 and len(seen)==2100
    assert [sum(r['split']==s for r in frames) for s in ['train','val','test']]==[1303,427,370]
    assert sum(r['added']=='1' for r in frames)==585
    heat=np.stack([sample_stats[r['sample_id']][3] for r in frames])
    tr=heat[[r['split']=='train' for r in frames]]
    z=(heat-tr.mean(0))/tr.std(0).clip(min=1e-6)
    out=[]
    for j,r in enumerate(frames):
        i,u,p,h=sample_stats[r['sample_id']]
        rec={k:r[k] for k in ('sample_id','seam_id','split','label','added','camera_time','estimated_signal_s','first_row_1based','last_row_1based','confidence','width','height')}
        rec.update(current_A=f'{i:.6f}',voltage_V=f'{u:.6f}',mean_power_kW=f'{p:.7f}')
        for t,x,y in zip((150,350,750,1500),h,z[j]):
            rec[f'heat_{t}ms_kW']=f'{float(x)*12:.7f}'
            rec[f'model_z_{t}ms']=f'{y:.7f}'
        rec['crop_path']=str(ROOT/r['image_path'])
        out.append(rec)
    save('by_weld.csv',summary)
    save('paired_inputs.csv',out)
    saved=dict(welds=len(summary),frames=len(out),old=1515,added=585,max_power_delta_W=max(power_errors)*1000,
               max_rounding_us=max(delta),low_score_train=sum(t['low_score'] for t in summary if t['split']=='train'),
               image_audit=read(OUT/'pixels.json'),stage=state)
    (OUT/'checks.json').write_text(json.dumps(saved,indent=2),encoding='utf8')
    print(json.dumps(saved,indent=2))
if __name__=='__main__' and '--pixels' not in sys.argv:signals('--partial' in sys.argv)

