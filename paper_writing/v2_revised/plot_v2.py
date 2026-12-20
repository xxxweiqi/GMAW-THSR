"""Redraw the revised quantitative figures from the supplied V2 source tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,ScalarFormatter
from matplotlib.patches import Rectangle,FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
here=Path(__file__).resolve().parent
read=lambda key:pd.read_csv(here/'source_data'/(key+'.csv'))
ink='#152d41';gray='#526779';line='#d9e2e6';blue='#30659d';orange='#b84c18';teal='#00776d'
mc=[gray,orange,teal];sc=[blue,'#80569e','#237e78'];marks=['o','s','^']
models=['M0','M1','M2'];seeds=[42,17,73]
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':8.2,
'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'v2rev','axes.spines.top':False,'axes.spines.right':False,
'axes.linewidth':.6,'axes.edgecolor':gray,'axes.labelcolor':ink,'xtick.color':gray,'ytick.color':gray,
'text.color':ink,'xtick.labelsize':7.8,'ytick.labelsize':7.8,'axes.axisbelow':True,'legend.frameon':False,
'xtick.major.size':2.5,'ytick.major.size':2.5,'legend.fontsize':8})
def start(h):
    global f
    f=plt.figure(figsize=(166/25.4,h/25.4),facecolor='white')
def txt(x,y,s,size=8,c=ink,b=False,a='left'):
    f.text(x,y,s,ha=a,va='center',fontsize=size,color=c,weight='bold' if b else 'normal')
def head(x,y,k,title):
    txt(x,y,k,10,ink,True);txt(x+.036,y,title,8.9,ink,True)
def save(key):
    for ext in ['pdf','svg']: f.savefig(here/(key+'.'+ext),dpi=600)
    plt.close(f)
def axis(x,y,w,h,grid='x'):
    a=f.add_axes([x,y,w,h])
    if grid:a.grid(axis=grid,lw=.52,color=line)
    return a
def note(ax,x,y,s,ha='center',color=ink,size=7.8,**kw):
    ax.text(x,y,s,va='center',ha=ha,color=color,fontsize=size,clip_on=False,**kw)
def key(x,y,c,s,marker='s'):
    f.add_artist(Line2D([x],[y],ls='',marker=marker,color=c,markersize=5,transform=f.transFigure))
    txt(x+.018,y,s)
def rule(x,y,u,v,col=line,lw=.6):
    f.add_artist(Line2D([x,u],[y,v],lw=lw,color=col,transform=f.transFigure))
start(92)
head(.01,.95,'a','Frames by weld')
key(.275,.95,blue,'Normal');key(.39,.95,orange,'Undercut')
w=read('composition').sort_values(['Undercut','Normal'],ascending=False)
a=axis(.15,.15,.347,.725)
for i,(_,r) in enumerate(w.iterrows()):
    a.barh(i,r.Normal,height=.65,color=blue)
    a.barh(i,r.Undercut,left=r.Normal,height=.65,color=orange)
    note(a,r.Normal+r.Undercut+5,i,str(r.Normal+r.Undercut),'left',size=7)
a.set(ylim=(14.6,-.6),xlim=(0,305),xlabel='Frames',xticks=[0,100,200,300])
a.set_yticks(range(len(w)),w.seam_id,fontsize=7.3);a.tick_params(axis='y',length=0)
a.spines['left'].set_visible(False)
head(.555,.95,'b','Eligibility')
for i,(s,n) in enumerate([('Candidate frames','2,166'),('Other defect','−50'),('Conflicting or mixed labels','−8'),('Insufficient history (<7.5 s)','−8'),('Eligible frames','2,100')]):
    y=.857-.073*i;txt(.59,y,s,8.1,ink,i==4);txt(.976,y,n,8.1,ink,i==4,'right')
rule(.59,.607,.976,.607)
head(.555,.464,'c','Label-stratified split')
a=axis(.69,.129,.286,.255,None)
for i,(_,r) in enumerate(read('split').iterrows()):
    p=r.Normal/(r.Normal+r.Undercut)
    for start_,width,count,c in [(0,p,r.Normal,blue),(p,1-p,r.Undercut,orange)]:
        a.barh(i,width,left=start_,height=.69,color=c)
        note(a,start_+width/2,i,str(count),color='white',weight='bold')
a.set(xlim=(0,1),ylim=(2.5,-.5),xticks=[0,.5,1]);a.xaxis.set_major_formatter(PercentFormatter(1,0))
a.set_yticks([0,1,2],['Training','Validation','Test']);a.tick_params(axis='y',length=0)
a.spines['left'].set_visible(False);txt(.59,.029,'All 15 welds contributed to each subset.',7.6,gray)
save('01_dataset')

start(98)
head(.01,.955,'a','Electrical samples available to each branch')
def box(x,y,w,h,c,top,bot=''):
    f.add_artist(Rectangle((x,y),w,h,transform=f.transFigure,fc=mpl.colors.to_rgba(c,.065),ec=c,lw=.75))
    txt(x+w/2,y+h*(.66 if bot else .5),top,8,c,True,'center')
    if bot:txt(x+w/2,y+h*.302,bot,7.45,ink,False,'center')
def arrow(path,c=gray):
    for (x,y),(u,v) in zip(path[:-2],path[1:-1]):rule(x,y,u,v,c,.8)
    f.add_artist(FancyArrowPatch(path[-2],path[-1],arrowstyle='-|>',mutation_scale=8,color=c,lw=.85,shrinkA=0,shrinkB=1,transform=f.transFigure))
box(.035,.758,.527,.105,teal,'M2   Exponentially weighted power','Decay times of 0.15, 0.35, 0.75 and 1.50 s')
for j in range(4):box(.562+.102*j,.758,.102,.105,orange,'25 ms')
txt(.565,.897,'−100 ms',7.8,ink,False,'center');txt(.97,.897,'Frame time (0 ms)',7.8,ink,False,'right')
txt(.035,.897,'Start of electrical record',7.8)
txt(.035,.712,'History ends before the waveform begins',7.7,teal)
txt(.766,.712,'M1   Four means from the waveform',7.7,orange,True,'center')
rule(.01,.66,.99,.66)
head(.01,.607,'b','Shared encoders and fusion')
box(.026,.423,.23,.122,blue,'Pool image','ResNet-18  •  stages 3, 4')
box(.026,.244,.23,.122,blue,'Current and voltage','100 ms  •  residual CNN')
box(.026,.065,.23,.122,teal,'Power input','M1 or M2  •  four values')
box(.372,.423,.255,.122,blue,'Feature pyramid','Two scales  •  vector F')
box(.372,.244,.255,.122,blue,'Cross-attention','Signal queries image  •  A')
box(.372,.065,.255,.122,teal,'Gate correction','4 → 32 → 512  •  H')
box(.72,.423,.25,.122,ink,'Undercut score','[F, Z] → classifier → sigmoid')
box(.72,.154,.25,.151,teal,'Gated signal','Z = mean[S × sigmoid(A + H)]')
for y in [.484,.305,.126]:arrow([(.256,y),(.372,y)],teal if y==.126 else blue)
arrow([(.289,.484),(.289,.344),(.372,.344)],blue)
arrow([(.326,.305),(.326,.448),(.372,.448)],blue)
arrow([(.627,.484),(.72,.484)],blue)
arrow([(.627,.305),(.68,.305),(.68,.27),(.72,.27)],blue)
arrow([(.627,.126),(.68,.126),(.68,.19),(.72,.19)],teal)
arrow([(.845,.305),(.845,.423)],teal)
arrow([(.256,.262),(.273,.262),(.273,.218),(.72,.218)],blue)
txt(.482,.218,'  Signal tokens S  ',7.2,blue,False,'center')
f.texts[-1].set_bbox(dict(fc='white',ec='none',pad=.3))
txt(.72,.096,'M0 fixes H at zero.',7.8,gray)
save('03_architecture')

runs=read('runs');full=runs[runs.subset=='all'].set_index(['model','seed'])
full=full.select_dtypes('number');D=full.loc['M2']-full.loc['M1']
start(86)
head(.009,.949,'a','Paired test scores')
for i,seed in enumerate(seeds):key(.535+.148*i,.949,sc[i],'Seed '+str(seed),marks[i])
cols=['ap','within_auc','macro_f1'];names=['Average precision','Within-weld AUROC','Macro-F1']
for j,(k,name) in enumerate(zip(cols,names)):
    x=.077+.323*j
    txt(x+.12,.841,name,8.4,ink,True,'center')
    a=axis(x,.536,.235,.25,'y')
    for i,s in enumerate(seeds):
        a.plot([0,1],[full.loc[(m,s),k] for m in ['M1','M2']],c=sc[i],marker=marks[i],ms=4.7,lw=1.3)
    a.set(xlim=(-.25,1.25),ylim=(.565,.716),yticks=[.58,.62,.66,.70])
    a.set_xticks([0,1],['M1','M2'])
    for l,c in zip(a.get_xticklabels(),mc[1:]):l.set_color(c);l.set_weight('bold')
    txt(x+.12,.415,'Mean change   '+f'{D[k].mean():+.4f}',8,ink,False,'center')
rule(.01,.37,.99,.37)
head(.009,.307,'b','Change in flagged frames (M2 − M1)')
for j,(k,name) in enumerate([('tp','Undercut frames'),('fp','Normal frames')]):
    a=axis(.127+.49*j,.105,.352,.132)
    a.axvline(0,color=ink,lw=.8)
    for i,s in enumerate(seeds):
        val=D.loc[s,k]
        a.plot([0,val],[i,i],lw=1.6,c=sc[i]);a.plot(val,i,marker=marks[i],color=sc[i],ms=4.5)
        note(a,val+np.sign(val)*2.2,i,f'{val:+.0f}',ha='left' if val>0 else 'right',color=sc[i])
    a.set(ylim=(2.5,-.5),xlim=(-36,41),xticks=[-30,-15,0,15,30])
    a.set_yticks(range(3),['Seed '+str(s) for s in seeds]);a.tick_params(axis='y',length=0)
    a.spines['left'].set_visible(False)
    txt(.30+j*.49,.022,name,7.9,ink,False,'center')
save('04_paired')


z=read('influence')
start(102)
head(.01,.95,'a','Test pairs');head(.385,.95,'b','AUROC by weld');head(.718,.95,'c','Omission analysis')
txt(.016,.858,'Weld',8,ink,True)
for x,s in [(.18,'N'),(.23,'U'),(.337,'Pairs')]:txt(x,.858,s,8,ink,True,'right')
key(.453,.86,orange,'M1','s');key(.554,.86,teal,'M2','o')
txt(.855,.862,'All welds   +0.0198',7.8,gray,False,'center')
rule(.01,.823,.99,.823)
a=axis(.39,.145,.268,.666);b=axis(.733,.145,.238,.666)
for ax in [a,b]:
    ax.set(ylim=(11.5,-.5),yticks=[])
    ax.spines['left'].set_visible(False)
    ax.axhspan(-.5,.5,color='#eaf4f3',zorder=-2)
a.set(xlim=(.27,.97),xticks=[.3,.5,.7,.9],xlabel='Mean AUROC')
b.set(xlim=(-.002,.033),xticks=[0,.01,.02,.03],xlabel='Remaining difference')
a.axvline(.5,lw=.9,ls='--',color=gray);b.axvline(D.within_auc.mean(),lw=1,ls='--',color=gray)
for i,r in z.iterrows():
    y=.811-(i+.5)*.666/12
    txt(.016,y,r.weld,7.35,ink,i==0)
    for x,v in [(.18,r.normal),(.23,r.undercut),(.337,r.pairs)]:txt(x,y,str(v),7.7,ink,i==0,'right')
    a.plot([r.M1,r.M2],[i,i],color=gray,lw=1.25)
    a.plot(r.M1,i,'s',ms=4.7,c=orange)
    a.plot(r.M2,i,'o',ms=4.3,c=teal,mec='white',mew=.55)
    b.plot([D.within_auc.mean(),r.omit],[i,i],c='#8aa3b4',lw=1.05)
    b.plot(r.omit,i,'D',ms=4,c=ink)
    if i==0:note(b,r.omit+.0018,i,'0.0047','left',size=7.2,bbox=dict(fc='#eaf4f3',ec='none',pad=.5))
save('05_weld')
start(80)
head(.01,.94,'a','Distance to the nearest training frame')
head(.583,.94,'b','M2 − M1')
g=read('gaps')
a=axis(.09,.203,.433,.56,'y')
a.set_xscale('log');a.axvspan(45,100,color='#fbede6')
for i,(s,c) in enumerate([('Normal',blue),('Undercut',orange)]):
    h=g[g.label==s].sort_values('gap')
    key(.087+.215*i,.825,c,f'{s} ({h["count"].sum()})',['o','s'][i])
    a.step([45,*h.gap,56000],[0,*(h['count'].cumsum()/h['count'].sum()),1],color=c,lw=1.35,where='post',ls=['--','-'][i])
for t in [100,1500]:a.axvline(t,c=gray,lw=.75,ls=':')
a.set(xlim=(45,56000),ylim=(0,1.04),xticks=[100,500,1500,5000,20000],yticks=[0,.25,.5,.75,1],xlabel='Gap on the same weld (ms, log scale)')
a.xaxis.set_major_formatter(ScalarFormatter());a.yaxis.set_major_formatter(PercentFormatter(1,0));a.minorticks_off()
txt(.078,.049,'Cumulative fraction of test frames within each class',7.6,gray)
key(.609,.824,ink,'All (370)','o');key(.775,.824,teal,'Gap ≥100 ms (342)','s')
b=axis(.622,.203,.338,.56)
b.set(xlim=(-.005,.042),ylim=(2.42,-.82),xticks=[0,.01,.02,.03,.04],yticks=[],xlabel='Mean difference')
b.spines['left'].set_visible(False);b.axvline(0,c=gray,lw=.75)
for i,(k,nm) in enumerate(zip(cols,names)):
    note(b,-.0043,i-.48,nm,'left',size=8.1,weight='bold',bbox=dict(fc='white',ec='none',pad=.45))
    for j,sub in enumerate(['all','no_short_overlap']):
        m=runs[runs.subset==sub].groupby('model')[k].mean()
        v=m.M2-m.M1;y=i+j*.235;c=[ink,teal][j]
        b.plot([0,v],[y,y],c=c,lw=1.3);b.plot(v,y,marker=['o','s'][j],c=c,ms=4.1)
        note(b,v+.002,y,f'{v:+.4f}'.replace('-','−'),'left',c,7.4)
save('06_overlap')
start(72)
head(.01,.933,'a','Between-weld variation')
head(.455,.933,'b','Correlation between power histories')
frac=read('variance').share.values;taus=['0.15','0.35','0.75','1.50']
a=axis(.082,.24,.305,.543)
for i,v in enumerate(frac):
    a.barh(i,1,color='#e2ebef',height=.53)
    a.barh(i,v,color=teal,height=.53)
    note(a,v-.035,i,f'{v:.1%}','right','white',8.2,weight='bold')
a.set(xlim=(0,1),ylim=(3.52,-.52),xticks=[0,.5,1],xlabel='Share of total variation')
a.set_yticks(range(4),taus);a.xaxis.set_major_formatter(PercentFormatter(1,0))
a.spines['left'].set_visible(False);a.tick_params(axis='y',length=0)
txt(.082,.846,'Decay time (s)',7.8,gray)
for j,name in enumerate(['raw','centred']):
    rr=read('correlation_'+name).iloc[:,1:].values
    x=.489+j*.271
    txt(x+.106,.812,['All frames','Within-weld residuals'][j],8.1,ink,True,'center')
    a=axis(x,.24,.224,.52,None)
    a.imshow(rr,vmin=.8,vmax=1,aspect='auto',cmap=LinearSegmentedColormap.from_list('power',['#f2f7f9','#93ceca','#00534f']))
    for u,v in np.ndindex(rr.shape):
        value=rr[u,v]
        if u==v:
            a.add_patch(Rectangle((v-.5,u-.5),1,1,color='#eff3f5'))
            note(a,v,u,'—',color=gray)
        else: note(a,v,u,f'{value:.3f}',color='white' if value>.945 else ink,size=7.4)
    for sp in a.spines.values():sp.set_visible(False)
    a.set_xticks(range(4),taus);a.set_yticks(range(4),taus if j==0 else ['']*4)
    a.tick_params(length=0,labelsize=7.3)
txt(.738,.07,'Decay time on each axis (s)',8,ink,False,'center')
save('07_power')


