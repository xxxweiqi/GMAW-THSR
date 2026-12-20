"""Offline figures only from completed runs. Use d2l's matplotlib, no torch required."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
                     'font.size':10,'axes.grid':True,'grid.alpha':.18})
BLUE,RED = '#275E89','#BE582C'


def save(fig,folder,name):
    folder.mkdir(exist_ok=True,parents=True)
    for ext in ('png','pdf'):
        fig.savefig(folder/(name+'.'+ext),dpi=320,bbox_inches='tight')
    plt.close(fig)


def read(run,key):
    return pd.read_csv(run/(key+'.csv'),keep_default_na=False)


def draw(run):
    result = json.loads((run/'metrics.json').read_text(encoding='utf8'))
    folder = run/'figures'
    hist = pd.read_csv(run/'history.csv')
    fig,axes = plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    for ax,key,title in zip(axes.flat,['loss','ap','precision','recall','undercut_f1','macro_f1'],
                            ['BCE / objective','Average precision','Precision','Recall','Undercut F1','Macro F1']):
        for part,color in [('train',BLUE),('val',RED)]:
            ax.plot(hist.epoch,hist[part+'_'+key],color=color,label=part,marker='o' if len(hist)==1 else None)
        ax.set(title=title,xlabel='Epoch')
        ax.legend(frameon=False)
    save(fig,folder,'history')
    fig,ax = plt.subplots()
    ax.plot(hist.epoch,hist.lr,marker='.',label='Other modules')
    ax.plot(hist.epoch,hist.backbone_lr,marker='.',label='ResNet-18')
    ax.set(xlabel='Epoch',ylabel='Learning rate')
    ax.legend()
    save(fig,folder,'learning_rate')
    fig,axes = plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for role,color in [('val',BLUE)]:
        curve = pd.read_csv(run/f'curves_{role}.csv')
        axes[0].plot(np.r_[0,curve.fpr],np.r_[0,curve.recall],label=role,color=color)
        axes[1].step(np.r_[0,curve.recall],np.r_[1,curve.precision],where='pre',label=role,color=color)
    axes[0].plot([0,1],[0,1],'--',color='gray')
    axes[0].set(title='ROC',xlabel='False positive rate',ylabel='Recall')
    axes[1].set(title='Precision-recall',xlabel='Recall',ylabel='Precision')
    for ax in axes:
        ax.legend()
    save(fig,folder,'roc_pr')
    fig,axes = plt.subplots(1,2,figsize=(8,4),constrained_layout=True)
    for ax,rule in zip(axes,['fixed','selected']):
        score = result['val']['overall'][rule]
        matrix = np.array(score['confusion'])
        ax.grid(False)
        ax.imshow(matrix,cmap='Blues')
        for (i,j),value in np.ndenumerate(matrix):
            ax.text(j,i,str(value),ha='center',va='center',color='white' if value>matrix.max()/2 else 'black')
        ax.set(xticks=[0,1],yticks=[0,1],xlabel='Predicted',ylabel='Observed',
               title='Validation threshold %.4f'%score['threshold'])
    save(fig,folder,'confusion')
    preds = read(run,'predictions_val')
    true = read(run,'event_matches')
    pred = read(run,'event_predictions')
    for s,x in preds.groupby('seam_id'):
        origin = x.ms.min()
        fig,(top,bot) = plt.subplots(2,1,figsize=(13,4.6),sharex=True,
            gridspec_kw={'height_ratios':[3,1]},constrained_layout=True)
        for _,a in x.groupby(x.anchor.diff().ne(1).cumsum()):
            top.plot((a.ms-origin)/1000,a.probability,'.-',ms=1.4,lw=.75,color=BLUE)
        top.scatter((x.ms-origin)/1000,x.label,s=1,color=RED,label='Observed')
        top.axhline(result['threshold'],color='gray',ls='--',label='Validation threshold')
        top.set(title=s+' (sampled windows)',ylabel='Undercut probability',ylim=(-.05,1.05))
        top.legend(loc='upper right',ncol=2,fontsize=8)
        for j,df in enumerate([true,pred]):
            for r in df[(df.role=='val')&(df.rule=='selected')&(df.seam_id==s)].itertuples():
                color = BLUE if j else ('gray' if r.coverage=='none' else RED)
                bot.plot([(r.first_ms-origin)/1000,(r.last_ms-origin)/1000],[j,j],
                         marker='|',lw=4,color=color)
        bot.set(yticks=[0,1],yticklabels=['Candidate','Predicted'],ylim=(-.6,1.6),xlabel='Time from first evaluated anchor (s)')
        save(fig,folder,'events_'+s)
    weights = read(run,'attention_weights')
    t = weights[weights.role=='val']
    cols = [k for k in t if k.startswith('time_')]
    fig,ax = plt.subplots(figsize=(8,3.5))
    im = ax.imshow(t[cols].to_numpy(float).T,aspect='auto',interpolation='nearest',
                   vmin=0,vmax=1,cmap='viridis')
    ax.grid(False)
    ax.set(title='Temporal weights: '+str(t.pooling.iloc[0]),ylabel='Step',xlabel='Validation window index')
    fig.colorbar(im,ax=ax)
    save(fig,folder,'temporal_weights')


def compare(runs,folder):
    rows = []
    for path in runs:
        c = yaml.safe_load((path/'config.yaml').read_text(encoding='utf8'))
        res = json.loads((path/'metrics.json').read_text(encoding='utf8'))['val']
        score = res['overall']['selected']
        rows.append(dict(model=c['experiment']+'_'+str(c['variant'] or 'base'),protocol=c['protocol'],
            seed=c['seed'],common=c['common'],ap=score['ap'],macro_f1=score['macro_f1'],
            event_f1=res['events']['selected']['f1'],run=str(path)))
    table = pd.DataFrame(rows)
    if not rows:
        raise ValueError('No real runs')
    # Comparing separately regenerated snapshots requires matched split hashes.
    if table.protocol.nunique()!=1:
        raise ValueError('Different data protocols')
    for protocol, group in table.groupby('protocol'):
        identities = {json.loads((Path(p)/'membership.json').read_text(encoding='utf8'))['val']['sha256']
                      for p in group.run}
        if len(identities)!=1:
            raise ValueError('Different validation membership for '+protocol)
    if table.common.nunique()!=1 or table.duplicated(['model','protocol','seed']).any():
        raise ValueError('Compare distinct runs on the same evaluation support')
    supports = [set(zip(x.protocol,x.seed)) for _,x in table.groupby('model')]
    if any(x!=supports[0] for x in supports):
        raise ValueError('Protocol/seed coverage differs')
    folder.mkdir(parents=True,exist_ok=True)
    table.to_csv(folder/'comparison.csv',index=False)
    avg = table.groupby('model')[['ap','macro_f1','event_f1']].mean()
    ax = avg.plot.bar(figsize=(10,5),rot=30,ylim=(0,1))
    ax.set_ylabel('Mean over matched runs')
    save(ax.figure,folder,'comparison')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('runs',nargs='+',type=Path)
    parser.add_argument('--compare',type=Path)
    a = parser.parse_args()
    if a.compare:
        compare(a.runs,a.compare)
    else:
        for path in a.runs:
            draw(path)
