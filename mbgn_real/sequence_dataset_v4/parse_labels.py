import sys
import numpy as np
import pandas as pd
from common import ROOT, HERE, META, CFG, path, save, dump, sha

sys.path.insert(0,str(HERE.parent))
from daq_clock import parse_us


def labels(p):
    table={}
    with p.open(encoding='utf-8-sig') as f:
        for line in f:
            tokens=line.strip().split(maxsplit=2)
            if not tokens:
                continue
            s,t,*label=tokens
            name=s+'_'+t+'.jpg'
            if name in table:
                raise ValueError('duplicate label key '+name+' '+str(p))
            table[name]=label[0] if label else ''
    return pd.Series(table,dtype=str)


def timeline(folds, candidate=False):
    index=pd.read_csv(path('index'),dtype=str).set_index('Image Name')
    if not (index.index==index.Container_name+'_'+index.Time_stamp).all():
        raise ValueError('index name/time conflict')
    boxes,review=[pd.read_csv(path('logs')/p,dtype=str,keep_default_na=False).set_index('name')
                  for p in ['boxes.csv','review.csv']]
    if not boxes.loc[boxes.review!=''].sort_index().equals(review.sort_index()):
        raise ValueError('review and boxes disagree')
    main=labels(path('labels'))
    files=[path(k) for k in ('index','labels','info','folds')]+[path('logs')/p for p in ['boxes.csv','review.csv']]
    names=index.index.union(boxes.index).union(main.index)
    if not candidate:
        images=pd.read_csv(META/'images.csv',keep_default_na=False)
        names=names.union(images.name.unique())
    valid=names.str.fullmatch(r'LC\d+_\d\d_\d\d_\d\d_\d{3}\.jpg')
    save(pd.DataFrame({'unparsed_name':names[~valid]}),META/'unparsed.csv')
    f=pd.DataFrame(index=names[valid].sort_values())
    f.index.name='name'
    f['indexed']=f.index.isin(index.index)
    f['in_review']=f.index.isin(review.index)
    f=f.join(boxes,validate='1:1')
    f['seam_id']=f.index.str.split('_').str[0]
    f['group']=f.seam_id.map(folds.group).fillna('')
    f['timestamp']=f.index.str.split('_',n=1).str[1].str[:-4]
    f['ms']=f.timestamp.map(parse_us)//1000
    f['raw_label']=main.reindex(f.index).fillna('')
    f['label']=f.raw_label.map({'正常':0,'咬边':1,'咬边,咬边':1}).fillna(-1).astype(int)
    f['label_type']=np.select([f.label==0,f.label==1,f.raw_label=='',f.raw_label.str.contains('咬边')],
                              ['Normal','Undercut','missing','mixed'],'other')
    alt_report=[]
    for i,p in enumerate(CFG['alternates']+['data/data_original/molten_pool/img_label.txt']):
        src=ROOT/p
        if (candidate and src.drive.casefold()=='f:') or not src.exists():
            continue
        files.append(src)
        alt=labels(src)
        key=f'alt_{i}'
        f[key]=alt.reindex(f.index).fillna('')
        diff=(f[key]!='')&(f[key]!=f.label_type)&(f.label>=0)
        alt_report.append([key,p,len(alt),int(alt.isin(['Undercut']).sum()),int(diff.sum()),
                           int(((f[key]=='Undercut')&(f.label_type=='mixed')).sum()),
                           len(alt.index.difference(f.index))])
    save(pd.DataFrame(alt_report,columns='key file rows positive binary_conflict mixed_as_positive outside'.split()),
         META/'label_comparison.csv')
    dump(META/'input_hashes.json',{str(p):sha(p) for p in files})
    f['raw_path']=[str(path('raw')/n) for n in f.index]
    f['frame_path']=[str(path('crop')/n) for n in f.index]
    if not candidate:
        for k,x in images.groupby('kind'):
            x=x.astype({'bytes':'Int64','mtime':'Int64'})
            f=f.join(x.set_index('name').drop(columns='kind').add_prefix(k+'_'),validate='1:1')
        f['raw_mtime_match']=f.raw_mtime.eq(pd.Series(pd.array(f.input_mtime_ns,dtype='Int64'),index=f.index))
        f['image_ok']=((f.raw_error=='')&(f.crop_error=='')&
            (f.raw_bytes==pd.to_numeric(f.input_size))&(f.crop_bytes==pd.to_numeric(f.output_size))&
            (f.crop_w==pd.to_numeric(f.output_w))&(f.crop_h==pd.to_numeric(f.output_h)))
        for axis,dim in [('x','w'),('y','h')]:
            a,b=[pd.to_numeric(f['crop_'+axis+i]) for i in '12']
            f['image_ok'] &= (a>=0)&(b<=f['raw_'+dim])&((b-a)==f['crop_'+dim])
    else:
        f['image_ok']=f.status.notna()
    f['input_mtime_ns']=pd.array(f.input_mtime_ns,dtype='Int64')
    f['image_ok']=f.image_ok.fillna(False).astype(bool)
    f['verification']='candidate' if candidate else 'decoded_audit'
    f=f.reset_index().sort_values(['seam_id','ms']).reset_index(drop=True)
    f['frame_id']=np.arange(len(f))
    f['dt_ms']=f.groupby('seam_id').ms.diff()
    f['duplicate']=f.duplicated(['seam_id','ms'],keep=False)
    f['event_id']=''
    f['phase']='excluded'
    f['boundary']=False
    for s,x in f.groupby('seam_id'):
        pos=x.label.eq(1)
        starts=pos&~pos.shift(fill_value=False)
        ends=pos&~pos.shift(-1,fill_value=False)
        ids=starts.cumsum().map(lambda j:f'{s}_E{j:03}')
        f.loc[x.index,'event_id']=ids.where(pos,'')
        before=x.ms.where(starts).bfill()-x.ms
        after=x.ms-x.ms.where(ends).ffill()
        pre=before.le(CFG['phase_ms'])&(~after.le(CFG['phase_ms'])|before.lt(after))
        post=after.le(CFG['phase_ms'])&~pre
        f.loc[x.index,'phase']=np.select([x.label<0,starts,ends,pos,pre,post],
            ['excluded','onset','end','ongoing','pre','recovery'],'stable')
        f.loc[x.index,'boundary']=starts|ends|starts.shift(-1,fill_value=False)|ends.shift(fill_value=False)
    return f
