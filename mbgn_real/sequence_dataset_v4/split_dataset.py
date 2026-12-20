import pandas as pd
from common import path, META, SPLIT, save

GROUPS = ['LC0600225051 LC0600225040 LC0250125019','LC0250125020 LC0350125011 LC0350225013',
          'LC0250125018 LC0300225019 LC0350125013','LC0600125041 LC0250125017 LC1900225002',
          'LC0190125011 LC0250225021 LC0600125040']


def assign():
    df = pd.read_csv(path('folds'),usecols=['seam_id','group']+[f'fold_{i}' for i in range(1,6)])
    expected = {s:g for g,row in zip('ABCDE',GROUPS) for s in row.split()}
    if len(df)!=15 or dict(zip(df.seam_id,df.group))!=expected:
        raise ValueError('weld_folds_v2 group conflict')
    for i in range(5):
        roles = df.group.map({'ABCDE'[i]:'test','BCDEA'[i]:'val'}).fillna('train')
        if not roles.equals(df[f'fold_{i+1}']):
            raise ValueError('fold role conflict')
    save(df,META/'folds.csv')
    return df.set_index('seam_id')


def write_splits(samples,folds,events):
    records=[]
    for i in range(1,6):
        col=f'fold_{i}'
        (SPLIT/col).mkdir(exist_ok=True)
        for role in ('train','val','test'):
            seams=folds.index[folds[col]==role]
            x=samples[samples.seam_id.isin(seams)]
            save(x,SPLIT/col/(role+'.csv'))
            records.append([i,role,''.join(sorted(folds.loc[seams,'group'].unique())),
                            len(seams),x.seam_id.nunique(),len(x),int((x.label==0).sum()),
                            int(x.label.sum()),x.event_id.replace('',None).nunique(),
                            int(events.seam_id.isin(seams).sum())])
    df=pd.DataFrame(records,columns='fold role groups planned actual samples normal undercut covered events'.split())
    save(df,META/'split_summary.csv')
    return df
