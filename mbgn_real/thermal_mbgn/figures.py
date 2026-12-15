"""Static companion figures made only from independently replayed runs."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FormatStrFormatter
from matplotlib.lines import Line2D
from review import review,csv

plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,
                     "font.size":11,"svg.fonttype":"none","pdf.fonttype":42})
ink="#17334A"
muted="#526A7E"
teal="#00776B"
blue="#235FA0"
orange="#C4631D"
hues={42:blue,17:orange,73:teal}
names={"M0":"无额外输入","M1":"短窗功率","M2":"热历史"}
def label(fig,x,y,text,size=12,c=ink,weight="normal",ha="left"):
    fig.text(x,y,text,fontsize=size,ha=ha,va="top",weight=weight,color=c)
def setup(ax,axis):
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0,pad=6,colors=muted,labelsize=10)
    ax.grid(axis=axis,color="#dbe4ea",linewidth=.9,zorder=0)
    ax.set_axisbelow(True)
def save(fig,out,name):
    fig.savefig(out/(name+".png"),dpi=160)
    fig.savefig(out/(name+".svg"))
    plt.close(fig)
def main(run):
    a,s,delta=review(run)
    out=run/"review"
    a=a[a.group.isin(names)]
    s=s[s.group.isin(names)]
    assert len(a)==9
    fig=plt.figure(figsize=(13.6,7.6),facecolor="#f6f9fb")
    label(fig,.046,.96,"加入热历史后，咬边识别有何变化？",21,weight="bold")
    label(fig,.047,.887,"相同的 3 条留出焊缝，共 255 帧，其中 100 帧咬边。各点表示一次训练，黑色竖线为三个种子的均值。",12,muted)
    label(fig,.047,.81,"随机种子",11,muted)
    for j,(seed,c) in enumerate(hues.items()):
        label(fig,.133+.07*j,.81,"● "+str(seed),11,c)
    for j,(k,heading,ref) in enumerate([("ap","咬边平均精确率 AP",100/255),("within_auc","同缝 AUROC",.5)]):
        pos=.047+.475*j
        label(fig,pos,.742,heading,14,weight="bold")
        ax=fig.add_axes([pos+.119,.359,.304,.302])
        setup(ax,"x")
        xmin=max(0,min(a[k].min(),ref)-.05)
        xmax=min(1,max(a[k].max(),ref)+.05)
        ax.set_xlim(xmin,xmax)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.axvline(ref,ls="--",color="#8199a9",lw=1.2)
        ax.set(yticks=range(3),yticklabels=[g+"  "+v for g,v in names.items()],ylim=(2.46,-.54))
        for i,g in enumerate(names):
            ser=a.query("group==@g").set_index("seed")[k]
            ax.plot([ser.min(),ser.max()],[i,i],lw=2.3,color="#bdd2dd")
            for q,(seed,c) in enumerate(hues.items()):
                ax.scatter(ser.loc[seed],i+.09*(q-1),s=48,c=c,edgecolors="white",lw=.6,zorder=3)
            ax.plot(ser.mean(),i,marker="|",ms=15,markeredgewidth=2,color=ink,zorder=4)
            ax.text(1.02,i,f"{ser.mean():.3f}",transform=ax.get_yaxis_transform(),
                    va="center",fontsize=11,weight="bold",color=ink)
        label(fig,pos,.282,("虚线为测试集咬边帧占比 0.392。" if not j else "虚线为随机排序水平 0.50，按同缝正负帧对数加权。"),10,muted)
    fig.add_artist(Line2D([.046,.951],[.226,.226],transform=fig.transFigure,color="#ccdbe2"))
    dd=delta[delta.contrast=="M2 - M1"]
    label(fig,.047,.195,"等参数量对照",12,teal,"bold")
    label(fig,.179,.195,f"M2 相对 M1 的平均差值    AP  {dd.ap.mean():+.4f}       同缝 AUROC  {dd.within_auc.mean():+.4f}       宏 F1  {dd.macro_f1.mean():+.4f}",12,ink)
    label(fig,.047,.117,"M1 与 M2 的参数量均为 13,774,886。M1 使用当前短窗的四段平均功率，M2 只在短窗之前提取四尺度热状态。",10,muted)
    label(fig,.047,.063,"只有两条测试焊缝含咬边。不同随机种子共享相同测试帧，不能视为独立焊接试验。",10,muted)
    save(fig,out,"comparison")
    fig=plt.figure(figsize=(13.4,8.6),facecolor="#f6f9fb")
    label(fig,.046,.967,"训练收敛与验证集选模",20,weight="bold")
    label(fig,.047,.901,"每列使用相同的初始化种子。圆点表示按验证集加权二元交叉熵保留的最佳轮次。每行共享纵轴范围。",11,muted)
    label(fig,.743,.957,"● 训练损失",11,blue)
    label(fig,.85,.957,"● 验证损失",11,orange)
    for i,g in enumerate(names):
        all_h=[csv(run/f"{g}_{seed}"/"history.csv") for seed in hues]
        ymax=max(float(h[["val_loss","train_loss"]].max().max()) for h in all_h)
        for j,(seed,h) in enumerate(zip(hues,all_h)):
            pos=.118+.292*j
            y=.634-.246*i
            if not j:
                label(fig,.032,y+.135,g,14,teal if g=="M2" else ink,"bold")
                label(fig,.032,y+.097,names[g],10,muted)
            if not i:
                label(fig,pos+.121,.836,f"种子 {seed}",12,ink,"bold","center")
            ax=fig.add_axes([pos,y,.248,.155])
            setup(ax,"y")
            ax.set_ylim(0,ymax*1.08)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.xaxis.set_major_locator(MaxNLocator(5,integer=True))
            ax.set_xlim(.5,max(len(v) for v in all_h)+.6)
            ax.plot(h.epoch,h.train_loss,color=blue,lw=1.9)
            ax.plot(h.epoch,h.val_loss,color=orange,lw=1.9)
            r=a[(a.group==g)&(a.seed==seed)].iloc[0]
            ax.scatter(r.best_epoch,r.val_best,c=orange,s=48,edgecolors="white",zorder=4)
            ax.text(.97,.08,"最佳 "+str(int(r.best_epoch)),transform=ax.transAxes,ha="right",color=ink,
                    fontsize=9,bbox=dict(fc="white",alpha=.8,edgecolor="none",pad=1.4))
    label(fig,.047,.066,"横轴为训练轮次，纵轴为损失。每次最少训练 12 轮，最多 40 轮，连续 8 轮验证损失无改善后早停。",10,muted)
    save(fig,out,"learning")

if __name__=="__main__":
    main(Path(sys.argv[1]).absolute())

