"""Plot matched training curves and held-out test scores."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
out=Path(__file__).resolve().parents[2]/'data/thermal_v3/R3_M1_lite130_42_20261219/analysis'
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'svg.fonttype':'path','font.size':11})
navy='#152F43'; gray='#445F72'; rule='#DAE6EA'; palette={'R0':'#2669A4','R1':'#C65619','R2':'#008070','R3':'#9D3285'}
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
    for x,k,name in [(.474,'R0','●  R0 原始'),(.578,'R1','◆  R1 固定 BN 统计'),(.733,'R2','▲  R2 冻结主干'),(.864,'R3','■  R3 轻量版')]:
        text(x,.932,name,11,palette[k],True)
def save(name):
    for ext in ['png','svg']:
        fig.savefig(out/f'{name}.{ext}',dpi=135)
    plt.close(fig)
h=pd.read_csv(out/'curves.csv')
r=pd.read_csv(out/'runs.csv')
fig=plt.figure(figsize=(15,9))
header('轻量 M1 的过拟合与泛化表现','V3  /  M1    ·    种子 42    ·    上排为共同的前 12 轮五折均值，下排为各折按验证损失选择权重后在留出焊缝上的结果')
for j,(k,title) in enumerate([('train_loss','训练损失'),('val_loss','验证损失'),('ap','验证 AP'),('within_auc','同缝 AUROC')]):
    left=.07+(j%2)*.487
    top=j<2
    box=[left,.526 if top else .135,.390,.239]
    ax=axis(box)
    title=title if top else ('测试 AP' if j==2 else '同缝 AUROC')
    text(left-.026,.806 if top else .416,title,15,navy,True)
    numbers=[]
    for label,marker,offset in [('R0','o',-.18),('R1','D',-.06),('R2','^',.06),('R3','s',.18)]:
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
save('R3_overfit')

# Plot the actual scores using empirical quantiles. No new thresholds fitted.
fig=plt.figure(figsize=(15,6.9))
text(.045,.922,'同一阈值在验证集和留出焊缝上会判出多少咬边？',21,b=True)
text(.045,.836,'R3   /   五折最佳权重     ·     横线表示第 5 至第 95 百分位，圆点为中位数，虚线为该折验证集选出的阈值。',12,gray)
text(.829,.92,'●  验证',12,palette['R0'],True)
text(.91,.92,'●  测试',12,palette['R3'],True)
text(.045,.735,'折次',12,navy,True)
text(.15,.735,'模型预测的咬边概率',12,navy,True)
text(.733,.735,'判为咬边的比例',12,navy,True,'center')
text(.886,.735,'实际咬边比例',12,navy,True,'center')
ax=axis([.105,.187,.532,.493])
ax.grid(False)
ax.grid(axis='x',color=rule)
ax.set_xlim(0,1)
ax.set_ylim(.5,5.5)
ax.set_yticks([])
ax.set_xticks(np.arange(0,1.01,.1))
for f in range(1,6):
    y=6-f
    yy=.187+.493*(y-.5)/5
    th=r[(r.fold==f)&(r.variant=='R3')].threshold.iloc[0]
    ax.vlines(th,y-.38,y+.38,colors=gray,ls='--',lw=1.6)
    text(.046,yy,f'折 {f}',13,navy,True)
    if f>1:fig.add_artist(Line2D([.045,.95],[yy+.0493]*2,color=rule,transform=fig.transFigure))
    for idx,(part,c) in enumerate([('val',palette['R0']),('test',palette['R3'])]):
        z=pd.read_csv(out.parent/'runs'/f'fold{f}_M1_42'/f'predictions_{part}.csv')
        a,m,b=np.quantile(z.p_undercut,[.05,.5,.95])
        y0=y+.17-idx*.34
        ax.plot([a,b],[y0,y0],color=c,lw=3.5,solid_capstyle='round')
        ax.scatter([m],[y0],c=c,edgecolors='white',s=96,zorder=3)
        for x,rate in [(.733,z.predicted.mean()),(.886,z.y.mean())]:
            text(x,yy+.01676-idx*.03352,f'{rate:.1%}',12,c,idx==1,'center')
text(.045,.061,'第 3 折判出 401 / 406 帧咬边，第 5 折判出 0 / 429 帧。两折测试集实际咬边比例分别为 42.9% 和 45.2%。',12,gray)
save('R3_thresholds')

