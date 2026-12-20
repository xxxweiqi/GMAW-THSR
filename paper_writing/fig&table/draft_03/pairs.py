"""Optional rebuild of descriptive pair summaries from local industrial files."""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial.distance import pdist
O=Path(__file__).resolve().parent
root=O.parents[2]
d=root/'data/thermal_v2'
a=pd.read_csv(d/'mixed_42/training_manifest.csv').set_index('sample_id')
b=pd.read_csv(O/'source/predictions.csv').query("protocol=='V3' and model=='M2'").set_index('sample_id')
assert len(a)==2100 and (a.label.eq('Undercut')==b.loc[a.index,'y']).all()
rows=[]
for w,g in a.groupby('seam_id'):
    z=np.load(next(d.glob('samples_602800d60a8f64ea/'+w+'.npz')))
    g=g.loc[z['keys']]
    assert len(g)==(a.seam_id==w).sum()
    # Centre square for the descriptive image distance only. No files changed.
    images=[]
    for path in g.image_path:
        with Image.open(root/path) as im:
            x,y=im.size
            r=min(x,y)
            i,j=(x-r)//2,(y-r)//2
            images.append(np.asarray(im.crop((i,j,i+r,j+r)).convert('L').resize((16,16),Image.Resampling.BOX)).ravel())
    def dist(x):
        v=pdist(x)
        return v/np.median(v)
    current,voltage=z['signal'].astype(float).reshape(len(g),2,10,-1).mean(-1).transpose(1,0,2)
    score=np.maximum.reduce([dist(current),dist(voltage),dist(images)])
    h=dist(z['history'])
    diff=pdist(b.loc[g.index,['y']])>0
    sep=pdist(g[['b']])/1e5
    for gap in [0,1.5]:
        idx=np.flatnonzero(sep>=gap)
        idx=idx[np.argsort(score[idx],kind='stable')]
        for fraction in [5,10,20,100]:
            k=idx[:len(idx)*fraction//100]
            for group,t in [('all',k),('near',k[h[k]<=np.median(h[k])]),('far',k[h[k]>np.median(h[k])])]:
                rows.append([w,gap,fraction,group,len(t),diff[t].sum(),diff[t].mean(),score[k].max()])
pd.DataFrame(rows,columns='weld gap fraction history n discordant rate cutoff'.split()).to_csv(O/'source/pairs.csv',index=False)

