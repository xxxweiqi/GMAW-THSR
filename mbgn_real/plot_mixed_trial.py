"""Plot only observed validation and optimizer records from the balanced trial."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def draw(run):
    membership = json.loads((run/'membership.json').read_text(encoding='utf8'))
    if membership['protocol']!='mixed_41_L8':
        raise ValueError('Expected mixed_41_L8')
    n = membership['train']['active']['windows']
    v = membership['val']['active']
    init = json.loads((run/'initialization.json').read_text(encoding='utf8'))
    report = json.loads((run/'trial_audit.json').read_text(encoding='utf8'))
    metrics = json.loads((run/'validation_metrics.json').read_text(encoding='utf8'))
    p = pd.read_csv(run/'predictions_val.csv')
    g = pd.read_csv(run/'gradients_001.csv')
    pr = pd.read_csv(run/'curves_val.csv')
    if not p.role.eq('val').all() or len(p)!=report['independent_validation']['rows']:
        raise ValueError('Wrong support')
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'pdf.fonttype':42,
                         'axes.spines.right':False,'axes.spines.top':False,'axes.unicode_minus':False,
                         'axes.edgecolor':'#acbac4','text.color':'#16364a','axes.labelcolor':'#27465d',
                         'xtick.color':'#476071','ytick.color':'#476071','font.size':10})
    blue,red,teal = '#236998','#c54e28','#168476'
    fig,axes = plt.subplots(2,2,figsize=(12.8,8.4))
    fig.subplots_adjust(left=.08,bottom=.115,right=.965,top=.847,hspace=.55,wspace=.24)
    fig.text(.05,.94,'E6 完整模型    /    混合焊缝单轮训练与验证',weight='bold',size=20)
    fig.text(.05,.894,f"混合焊缝  4 ∶ 1     |     训练 {n:,} 窗口     |     验证 {v['windows']} 窗口     |     灰度 8 帧     |     seed {init['seed']}",color='#476071')
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e2e9ed',lw=.8)
    ax=axes[0,0]
    ax.set_title('A    梯度裁剪前的全局 L2 范数',loc='left',weight='bold',pad=10)
    ax.plot(g.step,g.pre_clip_norm,color=blue,lw=1.5)
    ax.axhline(1,color=red,ls='--',label='裁剪阈值 1.0')
    ax.set(xlabel='梯度累积组',ylabel='范数',xlim=(1,len(g)),ylim=(0,None))
    ax.legend(frameon=False,fontsize=9)
    ax=axes[0,1]
    ax.set_title('B    验证集咬边预测概率',loc='left',weight='bold',pad=10)
    lo,hi=min(p.probability.min(),.5),max(p.probability.max(),.5)
    edges=np.linspace(max(0,lo-.03),min(1,hi+.03),26)
    for label,color,name in [(0,blue,'正常'),(1,red,'咬边')]:
        values=p.loc[p.label==label,'probability']
        ax.hist(values,bins=edges,alpha=.63,color=color,label=f'{name}  n={len(values)}')
    ax.axvline(.5,color='#233548',ls='--',lw=1.4,label='固定 0.5')
    ax.axvline(metrics['threshold'],color=teal,ls=':',lw=2,label=f"验证选择 {metrics['threshold']:.4f}")
    ax.set(xlabel='预测概率',ylabel='窗口数')
    ax.legend(frameon=False,fontsize=8.5)
    ax=axes[1,0]
    ax.set_title('C    验证集精确率与召回率',loc='left',weight='bold',pad=10)
    ax.step(np.r_[0,pr.recall],np.r_[1,pr.precision],where='pre',color=blue,
            label=f"AP  {metrics['overall']['fixed']['ap']:.4f}")
    ax.axhline(p.label.mean(),ls='--',color=red,label=f'咬边占比  {p.label.mean():.4f}')
    ax.set(xlabel='召回率',ylabel='精确率',xlim=(0,1),ylim=(0,1.04))
    ax.legend(frameon=False,fontsize=9)
    ax=axes[1,1]
    ax.set_title('D    验证集混淆矩阵计数',loc='left',weight='bold',pad=10)
    for key,name,color,offset in [('fixed','固定 0.5',blue,-.19),('selected','验证选择',teal,.19)]:
        values=np.asarray(metrics['overall'][key]['confusion']).ravel()
        bars=ax.bar(np.arange(4)+offset,values,width=.36,label=name,color=color)
        for bar,n in zip(bars,values):
            ax.text(bar.get_x()+.18,n+3,str(n),ha='center',size=9)
    ax.set(xticks=np.arange(4),xticklabels=['正常判对 TN','误报 FP','漏检 FN','咬边判对 TP'],
           ylim=(0,1.25*max(v["normal"],v["undercut"])),ylabel='窗口数')
    ax.legend(frameon=False,ncol=2,fontsize=9,loc='upper right')
    fig.text(.05,.025,f"两集共享 {v['seams']} 条焊缝，验证集含 {v['events']} 个咬边事件。阈值在同一验证集上选取，结果仅反映同焊缝不同片段的表现。",size=9,color='#476071')
    for ext in ['png','pdf']:
        fig.savefig(run/('trial_diagnostics.'+ext),dpi=240)
    plt.close(fig)
    # Show every validation score. Vertical jitter is deterministic and purely visual.
    table = pd.read_csv(run/'validation_by_weld.csv')
    q = table[table.rule=='selected'].sort_values('seam_id')
    fig,(ax,tab) = plt.subplots(1,2,figsize=(13,8.3),gridspec_kw={'width_ratios':[2.7,1]})
    fig.subplots_adjust(left=.16,right=.965,bottom=.14,top=.81,wspace=.04)
    fig.text(.045,.937,'验证集    /    同一焊缝内的预测概率',weight='bold',size=19)
    detail = report['independent_validation']
    fig.text(.045,.888,f"合并 AUROC  {detail['auroc']:.3f}       同缝正负窗口配对 AUROC  {detail['within_weld_auc']:.3f}       同时含两类的焊缝  {detail['both_class_welds']} 条",color='#476071')
    for a in (ax,tab):
        a.set_ylim(len(q)-.5,-.5)
        for i in range(0,len(q),2):
            a.axhspan(i-.5,i+.5,color='#f3f6f8',lw=0)
    tab.set_xlim(0,4)
    tab.axis('off')
    for j,col in enumerate(['正常数','咬边数','误报','漏检']):
        tab.text(j+.5,-.9,col,weight='bold',ha='center',va='center')
    rng = np.random.default_rng(42)
    for i,row in enumerate(q.itertuples()):
        data = p[p.seam_id==row.seam_id]
        for y,color,txt in [(0,blue,'真实正常'),(1,red,'真实咬边')]:
            values = data.loc[data.label==y,'probability']
            ax.scatter(values,i+.22-.44*y+rng.uniform(-.105,.105,len(values)),s=18,alpha=.73,
                       color=color,lw=0,label=txt if i==0 else None)
        for j,value in enumerate([row.tn+row.fp,row.fn+row.tp,row.fp,row.fn]):
            tab.text(j+.5,i,str(value),ha='center',va='center',color=red if j>=2 and value else '#23485c')
    ax.axvline(metrics['threshold'],ls='--',color=teal,lw=1.6,label=f"验证选阈 {metrics['threshold']:.4f}")
    ax.axvline(.5,ls=':',color='#425362',lw=1.3,label='固定 0.5')
    ax.set_xlim(edges[0],edges[-1])
    ax.set_yticks(range(len(q)))
    ax.set_yticklabels(q.seam_id)
    ax.set_xlabel('咬边预测概率')
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.005),ncol=4,fontsize=9,frameon=False)
    fig.text(.045,.04,'每点代表一个窗口。右表误报和漏检按验证集选定的统一阈值计算。同缝配对指标只统计同一焊缝内的正负窗口对，相同分数计半分。',size=9,color='#476071')
    for ext in ('png','pdf'):
        fig.savefig(run/('weld_diagnostics.'+ext),dpi=240)
    plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    draw(parser.parse_args().run)
