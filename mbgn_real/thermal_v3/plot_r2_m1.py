"""Plot matched training curves and held-out test scores."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
out=Path(__file__).resolve().parents[2]/'data/thermal_v3/R2_M1_frozen_drop40_42_20261219/analysis'
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'svg.fonttype':'path','font.size':11})
navy='#152F43'; gray='#445F72'; rule='#DAE6EA'; palette={'R0':'#2669A4','R1':'#C65619','R2':'#008070'}
def text(x,y,s,fs=13,c=navy,b=False,ha='left'):
    fig.text(x,y,s,fontsize=fs,color=c,weight='bold' if b else 'normal',va='center',ha=ha)
def axis(box):
    ax=fig.add_axes(box)
    ax.grid(axis='y',color=rule,linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both',length=0,pad=6,colors=gray,labelsize=11)
    for k,sp in ax.spines.items():sp.set_visible(False)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    return ax
def header(title,sub):
    text(.047,.935,title,22,b=True)
    text(.047,.868,sub,12,gray)
    text(.53,.932,'●  R0 原始',12,palette['R0'],True)
    text(.643,.932,'◆  R1 固定 BN 统计',12,palette['R1'],True)
    text(.81,.932,'▲  R2 冻结 + Dropout',12,palette['R2'],True)
def save(name):
    for ext in ['png','svg']:
        fig.savefig(out/f'{name}.{ext}',dpi=135)
    plt.close(fig)
h=pd.read_csv(out/'curves.csv')
r=pd.read_csv(out/'runs.csv')
fig=plt.figure(figsize=(14,8.8))
header('冻结视觉主干后的过拟合与泛化表现','V3   /   M1    ·    种子 42    ·    上排为共同的前 12 轮五折均值，下排为各折按验证损失选择权重后在留出焊缝上的结果')
for j,(k,title) in enumerate([('train_loss','训练损失'),('val_loss','验证损失'),('ap','验证 AP'),('within_auc','同缝 AUROC')]):
    left=.07+(j%2)*.487
    top=j<2
    box=[left,.526 if top else .135,.390,.239]
    ax=axis(box)
    title=title if top else ('测试 AP' if j==2 else '同缝 AUROC')
    text(left-.026,.806 if top else .416,title,15,navy,True)
    numbers=[]
    for label,marker,offset in [('R0','o',-.115),('R1','D',0),('R2','^',.115)]:
        z=(h if top else r)
        z=z[z.variant.eq(label)]
        if top:
            ax.plot(z.epoch,z[k],color=palette[label],marker=marker,markersize=5,lw=2.2,markeredgecolor='white',markeredgewidth=.6)
            ax.set_xticks([1,2,3,4,5,6,7,8,9,10,11,12])
            numbers.append(z[k].iloc[-1])
        else:
            x=np.arange(1,7)
            vals=np.r_[z[k],z[k].mean()]
            ax.scatter(x+offset,vals,c=palette[label],marker=marker,s=60,edgecolors='white',lw=.65,zorder=3)
            ax.set_xticks(x,['折 1','折 2','折 3','折 4','折 5','均值'])
            ax.set_xlim(.52,6.48)
            numbers.append(vals[-1])
    if top:
        ax.set_xlim(.7,12.35)
        ax.set_ylim(0,ax.get_ylim()[1]*1.03)
        ax.set_xlabel('训练轮次',color=gray)
    else:
        ax.axvspan(5.52,6.48,color='#ECF3F6',zorder=-2)
        if j==3:ax.axhline(.5,color=gray,lw=1,ls='--')
        ax.margins(y=.14)
    text(left+.39,.806 if top else .416,('第 12 轮   ' if top else '五折均值   ')+'  /  '.join(f'{val:.4f}' for val in numbers),11,gray,False,'right')
fig.add_artist(Line2D([.045,.953],[.073,.073],color=rule,transform=fig.transFigure))
text(.045,.038,'上排为加权 BCE，训练损失按批累计，验证损失使用该轮结束时的权重。下排只使用验证集选出的最佳权重，虚线为随机排序参考值。',11,gray)
save('R2_overfit')

