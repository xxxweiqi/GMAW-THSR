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
    fig.text(.05,.94,'E6 完整模型    /    单轮训练与验证',weight='bold',size=20)
    fig.text(.05,.894,'固定划分  4 ∶ 1 ∶ 1      |      训练 1,404 窗口      |      验证 351 窗口      |      灰度 8 帧      |      seed 42',color='#476071')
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
           ylim=(0,280),ylabel='窗口数')
    ax.legend(frameon=False,ncol=2,fontsize=9,loc='upper right')
    fig.text(.05,.025,'验证集共有 5 个咬边事件。阈值在同一验证集上选取，相关指标仅用于本轮诊断。未执行测试集推理。',size=9,color='#476071')
    for ext in ['png','pdf']:
        fig.savefig(run/('trial_diagnostics.'+ext),dpi=240)
    plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    draw(parser.parse_args().run)
