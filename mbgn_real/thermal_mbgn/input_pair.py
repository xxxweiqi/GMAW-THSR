from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as p
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
p.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10})
out=Path(sys.argv[1])/'review'/'inputs'
d=np.load(out/'pair.npz')
keys=d['keys']
fig=p.figure(figsize=(12,8.4),facecolor='#f6f9fb')
ink='#132f46';muted='#4e677a';blue='#18629d';teal='#00776b';rust='#af501b'
def txt(x,y,v,c=ink,s=11,w='normal',ha='left'):
    fig.text(x,y,v,va='center',color=c,fontsize=s,weight=w,ha=ha)
txt(.042,.951,'同一条训练焊缝上的两组输入',s=21,w='bold')
txt(.956,.949,'LC0250125018   /   TRAIN',muted,12,'bold','right')
txt(.043,.897,'每类按拍摄时间取中间一帧。图像展示归一化前的像素，波形来自训练缓存，每通道 10,000 个采样点。',muted)
for k in range(2):
    x=.044+.483*k
    c=[teal,rust][k]
    txt(x,.827,['正常标注  ·  0','咬边标注  ·  1'][k],c,15,'bold')
    txt(x+.444,.827,['12:53:30.040','12:54:09.474'][k],muted,12,'normal','right')
    ax=fig.add_axes([x,.517,.193,.275])
    ax.imshow(d['imgs'][k],interpolation='nearest');ax.axis('off')
    i,v=d['waves'][k]
    txt(x+.217,.759,'100 ms 短窗均值',muted,11,'bold')
    for j,(name,a) in enumerate(zip(['电流','电压','瞬时功率'],[f'{i.mean():.1f} A',f'{v.mean():.2f} V',f'{(i*v).mean()/1000:.2f} kW'])):
        txt(x+.217,.702-.05*j,name,muted,11)
        txt(x+.444,.702-.05*j,a,ink,12,'bold','right')
    txt(x+.217,.546,'图像输入    3 × 224 × 224',muted,10)
    for j,(a,t,col) in enumerate([(i,'电流 (A)',blue),(v,'电压 (V)',teal)]):
        ax=fig.add_axes([x+.049,.366-j*.15,.395,.119])
        ax.plot(np.arange(10000)/100-100,a,lw=.43,color=col)
        ax.spines[:].set_visible(False)
        ax.set_xlim(-100,0);ax.set_xticks([-100,-75,-50,-25,0])
        A=d['waves'][:,j];pad=(A.max()-A.min())*.09
        ax.set_ylim(A.min()-pad,A.max()+pad)
        ax.set_ylabel(t,color=col,labelpad=3,fontsize=9)
        ax.tick_params(colors=muted,length=0,pad=4,labelbottom=bool(j),labelsize=9)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.grid(color='#d8e1e8',lw=.6);ax.set_axisbelow(True)
        if j: ax.set_xlabel('相对图像估计时刻 (ms)',fontsize=9,color=muted,labelpad=2)
    txt(x,.119,'热历史 (kW)',ink,10,'bold')
    for j,name in enumerate(['0.15 s','0.35 s','0.75 s','1.50 s']):
        txt(x+.153+.084*j,.123,name,muted,10,ha='center')
        txt(x+.153+.084*j,.088,f"{d['heat'][k,j]:.3f}",ink,11,'bold','center')
fig.add_artist(Line2D([.51,.51],[.075,.854],transform=fig.transFigure,color='#d0dce4'))
txt(.044,.034,'热历史为短窗开始前的指数加权电功率，按时间常数列出。标签取自数据清单。图像与电信号按整段记录时长换算，未验证硬件同步。',muted,9.5)
fig.savefig(out/'pair.png',dpi=140)
