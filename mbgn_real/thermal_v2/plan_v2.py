"""V2 sample membership depends only on frame label and preceding electrical support."""
from pathlib import Path
import sys,json,csv,hashlib
from collections import Counter
HERE=Path(__file__).absolute().parent
BASE=HERE.parent
ROOT=BASE.parent
sys.path.insert(0,str(BASE))
from source import read_csv,save_csv,digest,INV,SPLIT
DATA=ROOT/'data/thermal_v2'
ROI=ROOT/'data/roi_v1'
OLD=ROI/'run_20261214_pool'
ARCH=ROOT/'data/mbgn_runs/archived_20261214_160632_585684'
AUDIT=ROOT/'data/mbgn_runs/audit_20261214_123424_169404/audit.json'
HASHES=ROOT/'data/mbgn_runs/suite_20261214_135206_496844/signal_hashes.json'
V1=ROOT/'data/thermal_mbgn/samples_8d299083da1eecdf'
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def atomic(path,records):
    tmp=path.with_suffix('.tmp')
    save_csv(tmp,records)
    tmp.replace(path)
def ms(t):
    h,m,s,f=map(int,t.split('_'))
    return 1000*(3600*h+60*m+s)+f
def plan():
    DATA.mkdir(exist_ok=True,parents=True)
    prev={r['sample_id']:r for r in read_csv(OLD/'training_manifest.csv')}
    splits={r['seam_id']:r['split'] for r in read_csv(SPLIT)}
    spans={r['seam_id']:r for r in read_csv(ARCH/'clock_spans.csv')}
    labels={r['seam']+'_'+r['time_token']:r['five_class_label'] for r in read_csv(INV/'candidate_supervised_keys.csv')}
    audit=read(AUDIT)
    assert digest(SPLIT)==audit['split_sha256']
    sig=read(HASHES)
    inventory={}
    for f in read_csv(INV/'file_inventory.csv'):
        if f['relative_path'].startswith('weld_img/img/'):
            k=Path(f['relative_path']).stem
            if k in labels:
                if k in inventory: raise ValueError('Duplicate raw key '+k)
                inventory[k]=f
    allrows=[]
    for r in read_csv(ARCH/'selection.csv'):
        s,k=r['seam_id'],r['sample_id']
        span=spans[s]
        assert k==s+'_'+r['camera_time'] and labels[k]==r['label']
        assert splits[s]==span['split']==r['split']
        n=int(span['rows'])
        assert n==sig[s]['current']['rows']==sig[s]['voltage']['rows']
        t0=ms(span['first_image'])
        den=ms(span['last_image'])-t0
        dt=ms(r['camera_time'])-t0
        assert 0<=dt<=den and den>0
        num=dt*(n-1)
        b=(num+den-1)//den
        a=b-10000
        assert b==int(r['daq_last_row_1based']) and a+1==int(r['daq_first_row_1based'])
        role=(r['label'],r['archived_role'])
        if r['label'] not in ('Normal','Undercut'): reason='other_defect'
        elif role not in [('Normal','normal_weak'),('Undercut','undercut_only')]: reason='conflict_or_mixed'
        elif a<750000: reason='electrical_history_under_7.5s'
        elif b>n: reason='missing_signal'
        else: reason=''
        if k in prev:
            assert not reason and r['label']==prev[k]['label'] and prev[k]['split']==r['split']
        assert (k in prev)==(not r['excluded'])
        f=inventory[k]
        allrows.append(dict(sample_id=k,seam_id=s,label=r['label'],split=r['split'],archived_role=r['archived_role'],
            original_rule=r['excluded'] or 'included',v2_excluded=reason,added=int(not reason and k not in prev),
            camera_time=r['camera_time'],estimated_signal_s=num/den/100000,history_seconds=a/100000,
            a=a,b=b,first_row_1based=a+1,last_row_1based=b,raw_source=f['relative_path'],raw_bytes=int(f['bytes'])))
    assert len(allrows)==len({r['sample_id'] for r in allrows})==2166
    selected=[r for r in allrows if not r['v2_excluded']]
    gap=[r for r in allrows if r['original_rule']=='history_gap']
    short=[r for r in gap if r['v2_excluded']]
    assert len(gap)==587 and len(short)==2 and len(selected)==2100
    atomic(DATA/'selection_2166.csv',allrows)
    atomic(DATA/'recheck_587.csv',gap)
    atomic(DATA/'short_history_2.csv',short)
    atomic(DATA/'selected.csv',selected)
    atomic(DATA/'added_585.csv',[r for r in selected if r['added']])
    print('V2 plan',Counter((r['split'],r['label']) for r in selected),flush=True)
    return selected
if __name__=='__main__': plan()

