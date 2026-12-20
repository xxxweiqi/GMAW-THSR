"""Figure for the five-fold paired report. Requires report_paired_42.py outputs."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

out=Path(__file__).resolve().parents[2]/'data/thermal_v3/paired_42_20261219/analysis'
def render(d,folder=out):
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'svg.fonttype':'path'})
    navy='#142D42'; sub='#415B70'; blue='#226799'; orange='#BA4F1C'; rule='#D7E2EA'
    fig=plt.figure(figsize=(14,7.3),facecolor='white')
    def label(x,y,s,size=13,color=navy,bold=False,ha='left'):
        fig.text(x,y,s,fontsize=size,color=color,weight='bold' if bold else 'normal',ha=ha,va='center')
    label(.045,.927,'更早功率历史对咬边排序的影响',24,bold=True)
    label(.045,.845,'V3  /  整缝留出五折    ·    15 条焊缝    ·    2,100 帧    ·    种子 42',14,sub)
    label(.65,.92,'●  M1   短窗功率',15,blue,True)
    label(.816,.92,'◆  M2   历史功率',15,orange,True)
    label(.65,.845,'Δ 为 M2 减 M1，正值表示历史功率得分更高',12,sub)
    for j,(metric,title) in enumerate([('ap','平均精确率 AP'),('within_auc','同缝配对 AUROC')]):
        left=.111+.477*j
        ax=fig.add_axes([left,.22,.293,.473])
        label(left-.065,.756,title,16,navy,True)
        label(left+.343,.756,'Δ',14,sub,True,'center')
        aa=d['M1_'+metric].to_numpy();bb=d['M2_'+metric].to_numpy()
        a,b=[np.r_[x,x.mean()] for x in (aa,bb)]
        lo=float(min(a.min(),b.min(),.49))
        hi=float(max(a.max(),b.max(),.51))
        step=.05 if hi-lo<.235 else .10
        mi=step*np.floor((lo-.007)/step);ma=step*np.ceil((hi+.007)/step)
        ax.set_xticks(np.arange(mi,ma+.001,step))
        ax.set_xlim(mi-.008,ma+.008)
        ax.set_ylim(-.52,5.48)
        ax.set_yticks([])
        ax.grid(axis='x',color='#E4EDF2',lw=.9)
        ax.tick_params(axis='x',labelsize=11,colors=sub,length=0,pad=6)
        if j: ax.axvline(.5,color='#849BA8',lw=1.3,ls=(0,(3,3)))
        for spine in ax.spines.values():spine.set_visible(False)
        ax.axhspan(-.49,.49,color='#F1F6F8',zorder=-5)
        for i,(v,w) in enumerate(zip(a,b)):
            y=5-i; fy=.22+.473*((y+.52)/6)
            label(left-.013,fy,('第 %d 折'%(i+1)) if i<5 else '折均值',12,navy,i==5,'right')
            ax.plot([v,w],[y+.09,y-.09],lw=2.6,color='#9EADBA',zorder=2)
            for xx,yy,col,m in [(v,y+.09,blue,'o'),(w,y-.09,orange,'D')]:
                ax.scatter(xx,yy,s=93 if i<5 else 127,marker=m,color=col,lw=.8,edgecolors='white',zorder=3)
            delta=w-v
            s=f'{delta:+.4f}' if abs(delta)>=.00005 else '≈ 0'
            label(left+.343,fy,s,12.5,navy,i==5,'center')
    fig.add_artist(Line2D([.045,.954],[.138,.138],color=rule,transform=fig.transFigure))
    label(.045,.092,'同缝 AUROC 仅比较同一条焊缝内的咬边帧和正常帧，按每缝正负样本对数加权。虚线为随机排序参考值。',12,sub)
    label(.045,.046,'每折 9 缝训练、3 缝验证、3 缝测试。折均值对五折等权。每帧只在留出时计入一次，正常为弱标签。',12,sub)
    for fmt in ('png','svg'):
        fig.savefig(folder/('paired_V3.'+fmt),dpi=145)
    plt.close(fig)
if __name__=='__main__':
    render(pd.read_csv(out/'fold_pairs.csv'))

