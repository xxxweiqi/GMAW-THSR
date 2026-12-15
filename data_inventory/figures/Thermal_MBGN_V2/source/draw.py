"""Render in two languages with common geometry. Run from source with python -B draw.py."""
from records import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle,FancyBboxPatch,FancyArrowPatch,Polygon
from matplotlib.ticker import MaxNLocator,PercentFormatter,FixedLocator
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager
from PIL import Image
import os, warnings
warnings.filterwarnings('error',message='Glyph .*missing.*')
warnings.filterwarnings('ignore',message='.*missing from font.*LastResort.*')
ink='#172F44'; muted='#445E71'; steel='#60768A'; line='#CCD9E0'; grid='#DFE7EC'
blue='#2364A0'; orange='#BC521F'; teal='#00776C'; purple='#735393'; red='#AC3B42'
lite='#F1F6F8'; white='#FFFFFF'
mc=[steel,orange,teal]; sc=[blue,orange,teal]; markers=['o','s','^'];styles=['-',(0,(4,2)),(0,(1.4,1.3))]
files=['01_dataset','02_inputs','03_architecture','04_learning','05_comparison','06_diagnostics','07_by_weld','08_overlap','09_thermal']
titles=['数据集构成与混合划分','熔池图像、短窗波形与历史功率','Thermal-MBGN 的多模态融合框架','训练收敛与检查点选择','三种模型的测试表现与配对差值','判别曲线与分类误差','不同焊缝上的咬边识别表现','测试帧与训练帧的时间间隔','四个热历史通道的相关性']
def L(zh,en):return zh if zh_mode else en
def setup(lang):
    global zh_mode,dest
    zh_mode=lang=='zh'
    dest=BASE/('CN' if zh_mode else 'EN')
    dest.mkdir(exist_ok=True)
    mpl.rcParams.update({'font.family':['Microsoft YaHei','Arial'] if zh_mode else ['Arial','DejaVu Sans'],
        'axes.unicode_minus':False,'font.size':8,'font.weight':'normal','text.color':ink,'axes.labelcolor':ink,
        'axes.labelsize':8,'axes.linewidth':.6,'xtick.labelsize':7.4,'ytick.labelsize':7.4,
        'xtick.color':muted,'ytick.color':muted,'axes.edgecolor':line,'axes.axisbelow':True,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'GMAW-V2',
        'savefig.facecolor':white,'figure.facecolor':white,'lines.linewidth':1.3,
        'mathtext.fontset':'stixsans','legend.fontsize':7.6,'legend.frameon':False,'path.simplify':False})
def start(i,h=4.4):
    global idx,fig,scale,W,H
    idx=i;W=7.48;H=h+(.47 if zh_mode else 0)
    fig=plt.figure(figsize=(W,H),dpi=130)
    scale=h/H
    if zh_mode:
        fig.text(.027,1-.20/H,titles[i-1],va='center',fontsize=13.8,weight='bold',color=ink)
        fig.text(.975,1-.20/H,'GMAW    /    V2      '+str(i).zfill(2),color=teal,ha='right',va='center',fontsize=8,weight='bold')
        fig.add_artist(Line2D([.028,.974],[1-.408/H]*2,transform=fig.transFigure,lw=.85,color=line))
def tx(x,y,s,size=8.1,c=ink,weight='normal',ha='left',**kw):
    return fig.text(x,y*scale,s,fontsize=size,va='center',ha=ha,color=c,weight=weight,**kw)
def head(x,y,k,title):
    tx(x,y,'('+k+')',9.4,teal,'bold')
    tx(x+.039,y,title,9.2,ink,'bold')
def rule(x1,x2,y,color=line,lw=.65):
    fig.add_artist(Line2D([x1,x2],[y*scale]*2,transform=fig.transFigure,lw=lw,color=color))
def ax(x,y,w,h,g=None):
    a=fig.add_axes([x,y*scale,w,h*scale])
    a.spines[['right','top']].set_visible(False)
    a.tick_params(length=2.4,pad=2.7,width=.55)
    if g:a.grid(axis=g,color=grid,lw=.55)
    return a
def rect(x,y,w,h,c):
    fig.add_artist(Rectangle((x,y*scale),w,h*scale,transform=fig.transFigure,fc=c,ec='none',zorder=-1))
def key(x,y,label,c,marker='s',sz=7.7):
    fig.add_artist(Line2D([x],[y*scale],transform=fig.transFigure,marker=marker,color=c,markersize=5,lw=0))
    tx(x+.015,y,label,sz)
def foot(s,y=.041):
    tx(.028,y,s,7.15,muted)
def zig(values):
    return [v for v in values]
def save():
    path=dest/files[idx-1]
    fig.canvas.draw()
    render=fig.canvas.get_renderer()
    for t in fig.findobj(mpl.text.Text):
        if not t.get_visible() or not t.get_text():continue
        b=t.get_window_extent(render)
        if b.xmin<-1 or b.ymin<-1 or b.xmax>fig.bbox.xmax+1 or b.ymax>fig.bbox.ymax+1:
            if t in fig.texts:print('OVERFLOW',path.name,t.get_text(),flush=True)
    prev=BASE/'preview'
    prev.mkdir(exist_ok=True)
    fig.savefig(prev/(dest.name+'_'+files[idx-1]+'.png'),dpi=145)
    if '--draft' not in sys.argv:
        for fmt in ['pdf','svg','png']:
            fig.savefig(str(path)+'.'+fmt,dpi=600,**({'pil_kwargs':{'compress_level':5}} if fmt=='png' else {}))
    print(dest.name,path.name,flush=True)
    plt.close(fig)
def f1():
    start(1,4.7)
    head(.026,.946,'a',L('各焊缝的帧数与类别','Frame counts by weld and class'))
    key(.176,.88,L('正常','Normal'),blue)
    key(.318,.88,L('咬边','Undercut'),orange)
    a=ax(.169,.149,.345,.684,'x')
    a.set_xlim(0,301);a.set_ylim(14.6,-.6)
    a.set_xticks([0,75,150,225,300]);a.set_xlabel(L('图像帧数','Number of frames'))
    a.set_yticks(range(15),weld.index,fontsize=7.4)
    a.tick_params(axis='y',length=0,pad=4)
    for j,(_,r) in enumerate(weld.iterrows()):
        for x,num,c in [(0,r.Normal,blue),(r.Normal,r.Undercut,orange)]:
            if num:a.barh(j,num,left=x,color=c,height=.62)
        a.text(r.n+5,j,str(r.n),va='center',fontsize=7.1,weight='bold')
    head(.559,.946,'b',L('样本筛选','Frame selection'))
    labels=[L('差集候选帧','Candidate frames'),L('其他缺陷','Other defect types'),L('冲突或混合标签','Conflicting or mixed labels'),L('热历史不足 7.5 s','History shorter than 7.5 s'),L('最终样本','Included frames')]
    for j,(lab,num) in enumerate(zip(labels,['2,166','–50','–8','–8','2,100'])):
        y=.862-j*.061
        if j==4:rect(.56,y-.028,.407,.057,'#E0F1EF')
        tx(.575,y,lab,8,ink if j in (0,4) else muted,'bold' if j==4 else 'normal')
        tx(.951,y,num,8.5,teal if j==4 else ink,'bold','right')
    head(.559,.518,'c',L('分层随机划分','Stratified random split'))
    for j,(name,t) in enumerate(zip(order,L(['训练','验证','测试'],['Train','Validation','Test']))):
        r=dist.loc[name];y=.420-j*.118
        tx(.565,y,t,8.2,ink,'bold')
        tx(.957,y,f"n = {int(r.n):,}",8.1,muted,'normal','right')
        for x,v,c in [(0,r.Normal,blue),(r.Normal,r.Undercut,orange)]:
            x=.565+x/r.n*.393;w=v/r.n*.393
            rect(x,y-.078,w,.056,c);tx(x+w/2,y-.050,str(int(v)),7.7,white,'bold','center')
    foot(L('15 条焊缝均进入三个集合。按帧标签分层，划分种子为 42。','All 15 welds occur in each split. Stratification used the frame label and a fixed split seed of 42.'),.035)
    save()
def f2():
    start(2,5.76)
    head(.024,.963,'a',L('同一训练焊缝的两帧','Two training frames from one weld'))
    tx(.973,.962,'LC0250125018',8.7,muted,'bold','right')
    for j,(k,r) in enumerate(ex.iterrows()):
        x=.029+j*.488
        t=r.camera_time.replace('_',':',2).replace('_','.')
        tx(x,.906,L(['正常标注','咬边标注'][j],['Normal label','Undercut label'][j]),8.8,[blue,orange][j],'bold')
        tx(x+.44,.906,t,8.4,ink,'normal','right')
        for off,col,kind in [(0,'source_path',0),(.255,'image_path',1)]:
            im=np.asarray(Image.open(ROOT/r[col]).convert('RGB'))
            a=ax(x+off,.641,.236 if not kind else .186,.239)
            a.imshow(im,interpolation='antialiased');a.axis('off')
            if not kind:
                for prefix,c,lw in [('box','#40EDDE',.85),('crop','#FFB02B',1.1)]:
                    u,v,z,b=[r[prefix+'_'+p] for p in ['x1','y1','x2','y2']]
                    a.add_patch(Rectangle((u,v),z-u,b-v,fill=False,ec=c,lw=lw))
        tx(x+.117,.613,L('相机原图','Camera frame')+'   1280 × 1024',7.35,muted,'normal','center')
        tx(x+.347,.613,L('裁剪','ROI')+f'   {r.width} × {r.height}',7.35,muted,'normal','center')
    head(.024,.553,'b',L('图像时刻前 100 ms 的电信号','Electrical signals in the preceding 100 ms'))
    tx(.97,.553,'100 kHz',8.2,muted,'bold','right')
    for j,(k,r) in enumerate(ex.iterrows()):
        x=.096+j*.483
        for h,(c,lab) in enumerate([(blue,L('电流 (A)','Current (A)')),(teal,L('电压 (V)','Voltage (V)'))]):
            a=ax(x,.406-.126*h,.389,.099,'y')
            a.plot((np.arange(r.a,r.b)-r.estimated_signal_s*1e5)/100,wave[j,h],color=c,lw=.46)
            a.set_xticks([-100,-75,-50,-25,0]);a.set_xlim(-100,0)
            lo=wave[:,h].min();hi=wave[:,h].max();pad=.075*(hi-lo)
            a.set_ylim(lo-pad,hi+pad);a.yaxis.set_major_locator(MaxNLocator(3))
            a.set_ylabel(lab,size=7.3,labelpad=2)
            if h==0:a.tick_params(labelbottom=False)
            else:a.set_xlabel(L('相对图像估计时刻 (ms)','Time relative to estimated frame time (ms)'),size=7.25,labelpad=1)
    head(.024,.168,'c',L('短窗前的指数加权功率','Exponentially weighted power before the 100 ms window'))
    for j in range(2):
        x=.032+.485*j
        rect(x,.048,.45,.083,lite)
        for q,label in enumerate(['0.15 s','0.35 s','0.75 s','1.50 s']):
            mid=x+.056+.112*q
            tx(mid,.109,label,7.5,muted,'normal','center')
            tx(mid,.073,f'{exheat[j,q]:.3f}',8.4,ink,'bold','center')
    foot(L('青框为检测框，橙框为原图外扩 50 px 后的裁剪范围。表中功率单位为 kW。','Cyan and amber outlines show detection and 50 px expansion. Power is reported in kW.'),.021)
    save()

def f3():
    start(3,4.85)
    canvas=fig.add_axes([0,0,1,scale],zorder=0)
    canvas.set(xlim=(0,1),ylim=(0,1));canvas.axis('off')
    def arrow(points,c=muted,bridge=False):
        x,y=zip(*points)
        if bridge:canvas.plot(x[:-1],y[:-1],c=white,lw=3.8,zorder=2)
        canvas.plot(x[:-1],y[:-1],lw=1,c=c,solid_capstyle='round',zorder=2)
        canvas.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=8,
                        color=c,shrinkA=0,shrinkB=.5,lw=1,zorder=2))
    def box(x,w,y,c,bg,top,a='',b='',h=.15):
        canvas.add_patch(FancyBboxPatch((x,y-h/2),w,h,boxstyle='round,pad=0.001,rounding_size=0.008',fc=bg,ec=c,lw=.85))
        xc=x+w*.5
        tx(xc,y+(.042 if b else .023),top,8.05,c,'bold','center')
        tx(xc,y+(-.004 if b else -.024),a,7.35,ink,'normal','center')
        if b:tx(xc,y-.045,b,7.25,ink,'normal','center')
    def dot(x,y,c):canvas.plot(x,y,'o',ms=3.2,c=c,zorder=3)
    for x,t in zip([.026,.256,.563,.817],L(['多模态输入','特征编码','融合与门控','二分类'],['Input streams','Encoders','Fusion and gating','Classifier'])):
        tx(x,.954,t,9,ink,'bold')
    rule(.024,.978,.912)
    A,B,C=.801,.566,.331
    bc='#E8F1F9';uc='#F2EFF8';oc='#FFF1E8';gc='#E4F3F0'
    box(.025,.19,A,blue,bc,L('熔池图像','Pool image'),L('单帧，等比例缩放','Aspect ratio kept'),L('长边 224 px','Long side 224 px'))
    box(.025,.19,B,purple,uc,L('电流与电压','Current & voltage'),'2 × 10,000',L('过去 100 ms','Past 100 ms'))
    box(.025,.19,C,orange,oc,L('历史功率','Power history'),L('短窗之前的 I × U','I × U before window'),L('4 个指数时间常数','4 decay constants'))
    box(.257,.204,A,blue,bc,'ResNet-18',L('第 3、4 阶段特征','Stage 3 & 4 maps'),L('视觉特征 X，256 维','Visual tokens X · 256-D'))
    box(.257,.204,B,purple,uc,L('残差扩张 1D-CNN','Dilated residual CNN'),L('双尺度时间池化','Two temporal scales'),L('电信号特征 S，2 × 256','Signal S · 2 × 256'))
    box(.257,.204,C,orange,oc,L('热历史条件分支','Thermal conditioning'),L('训练集标准化','Train-set z-scores'),'4 → 32 → 512')
    box(.563,.202,A,teal,gc,L('双尺度 BiFPN','Two-scale BiFPN'),L('S 与分层池化的 X','S and pooled X'),L('融合特征 F，256 维','Fused F · 256-D'))
    box(.563,.202,B,teal,gc,L('四头交叉注意力','4-head cross-attention'),'Q = S     K = V = X',L('输出 A，2 × 256','Output A · 2 × 256'))
    box(.563,.202,C,teal,gc,L('热历史门控','Thermal gate'),'G = sigmoid(A + H)',L('Z = 均值(S × G)','Z = mean(S × G)'))
    box(.818,.158,A,ink,lite,L('特征拼接','Concatenate'),'[F, Z]',L('512 维','512-D'))
    box(.818,.158,B,ink,lite,L('分类头','MLP head'),'512 → 256 → 1','Dropout 0.25')
    box(.818,.158,C,ink,lite,L('咬边概率','P(undercut)'),'Sigmoid',L('验证集阈值','Val. threshold'))
    for y,c in zip([A,B,C],[blue,purple,orange]):arrow([(.216,y),(.256,y)],c)
    arrow([(.462,A),(.562,A)],blue)
    arrow([(.462,B),(.562,B)],purple)
    arrow([(.462,C),(.562,C)],orange)
    arrow([(.494,A),(.494,.611),(.562,.611)],blue)
    arrow([(.53,B),(.53,.757),(.562,.757)],purple,True)
    arrow([(.53,B),(.53,.374),(.562,.374)],purple)
    dot(.494,A,blue);dot(.53,B,purple)
    tx(.498,.306,'H',7.4,orange,'bold','center')
    arrow([(.664,.489),(.664,.408)],teal)
    arrow([(.766,A),(.817,A)],teal)
    arrow([(.766,C),(.789,C),(.789,.757),(.817,.757)],teal)
    arrow([(.897,.724),(.897,.643)],ink);arrow([(.897,.489),(.897,.408)],ink)
    rule(.025,.976,.206)
    tx(.026,.160,L('门控条件 H 的对照设置','Condition H in the three comparisons'),8.4,ink,'bold')
    tx(.975,.160,L('M1 与 M2 均为 13,774,886 个参数','M1 and M2 each have 13,774,886 parameters'),7.4,muted,'normal','right')
    for j,(x,t) in enumerate(zip([.028,.272,.601],L(['无额外条件','当前短窗的 4 段平均功率','短窗前的 4 个指数热状态'],['No condition','Four 25 ms power means','Four historical power states']))):
        tx(x,.098,models[j],8.2,mc[j],'bold');tx(x+.045,.098,t,7.6)
    foot(L('M2 的时间常数为 0.15、0.35、0.75 和 1.50 s。热状态只调节注意力门控。','M2 time constants are 0.15, 0.35, 0.75 and 1.50 s. H is reshaped to 2 × 256 before addition.'),.037)
    save()
def f4():
    start(4,4.22)
    for j in range(3):
        key(.052+.129*j,.946,L('种子 ','Seed ')+str(seeds[j]),sc[j],markers[j],7.8)
    tx(.965,.946,L('选中轮次按左侧种子顺序列出','Epochs are listed in seed order'),7.6,muted,'normal','right')
    names=L(['无额外条件','短窗功率','热历史'],['No condition','Short-window power','Thermal history'])
    for j,g in enumerate(models):
        x=.102+j*.298
        tx(x+.125,.867,g+'   '+names[j],8.7,mc[j],'bold','center')
        ep = ' / '.join(map(str,scores.loc[scores.model.eq(g),'selected']))
        tx(x+.125,.811,L('选中轮次  ','Selected epochs  ')+ep,7.15,muted,'normal','center')
        for k,(y,v) in enumerate(zip([.607,.375,.143],['train_loss','val_loss','ap'])):
            a=ax(x,y,.248,.172 if k==0 else .19,'y')
            a.set_xlim(.65,13.35);a.set_xticks([1,3,5,7,9,11,13])
            a.set_ylim([(0,.87),(0,2.42),(.52,.84)][k])
            a.set_yticks([[0,.4,.8],[0,1,2],[.55,.65,.75]][k])
            if k==2:a.set_xlabel(L('训练轮次','Epoch'),labelpad=2)
            else:a.tick_params(labelbottom=False)
            if j==0:a.set_ylabel(L(['训练损失','验证损失','验证 AP'][k],['Training loss','Validation loss','Validation AP'][k]),labelpad=4,fontsize=7.8)
            else:a.tick_params(labelleft=False)
            for z,s in enumerate(seeds):
                t=hist[(hist.model==g)&(hist.seed==s)]
                a.plot(t.epoch,t[v],color=sc[z],ls=styles[z],lw=1.2)
                if k==1:
                    p=t[t.selected].iloc[0]
                    a.scatter(p.epoch,p[v],s=[44,17,19][z],c=sc[z],edgecolor=white,marker=markers[z],lw=.45,zorder=3)
    foot(L('损失采用加权二元交叉熵。9 次训练在第 12 或 13 轮早停，最低验证损失出现在第 3 至 5 轮。','Weighted binary cross-entropy. Training stopped at epoch 12 or 13. Checkpoints came from epochs 3–5.'),.027)
    save()


def f5():
    start(5,4.43)
    fields=['ap','within_auc','auc','macro_f1','accuracy']
    labels=['AP',L('焊缝内 AUROC','Within-weld AUC'),'AUROC','Macro-F1',L('准确率','Accuracy')]
    head(.026,.948,'a',L('测试集均值与样本标准差','Test scores, mean ± sample SD'))
    for j,g in enumerate(models):
        key(.56+j*.146,.948,g+' '+L(['无条件','短窗功率','热历史'][j],['Base','Short','History'][j]),mc[j],markers[j],7.5)
    xs=.207+np.arange(5)*.169
    a=ax(.1225,.57,.845,.303,'y')
    a.set_xlim(-.5,4.5);a.set_ylim(.54,.805)
    a.set_ylabel(L('指标值','Score'))
    a.set_yticks([.55,.60,.65,.70,.75,.80]);a.set_xticks(range(5),labels)
    for j,g in enumerate(models):
        v=mean.loc[g,fields].values
        a.errorbar(np.arange(5)+.205*(j-1),v,yerr=sd.loc[g,fields],color=mc[j],lw=1.3,fmt=markers[j],ms=5.5,capsize=3,capthick=1.2)
        y=.467-j*.054
        if j==2:rect(.028,y-.025,.938,.05,'#E0F2EF')
        tx(.045,y,g,8,mc[j],'bold')
        for x,k in zip(xs,fields):
            tx(x,y,f'{mean.loc[g,k]:.3f} ± {sd.loc[g,k]:.3f}',7.35,mc[j],'bold' if j==2 else 'normal','center')
    head(.026,.287,'b',L('同一种子下的差值  M2 − M1','Paired differences, M2 − M1'))
    tx(.965,.287,L('列顺序同上，正值表示 M2 较高','Columns as above. Positive values favor M2.'),7.45,muted,'normal','right')
    for j,g in enumerate([*seeds,'mean']):
        y=.219-j*.054
        tx(.035,y,L('种子 ','Seed ')+str(g) if j<3 else L('均值','Mean'),7.6,muted if j<3 else ink,'normal' if j<3 else 'bold')
        row=delta.loc[g] if j<3 else delta.mean()
        for x,k in zip(xs,fields):
            v=row[k]
            rect(x-.084,y-.025,.167,.05,mpl.colors.to_rgba(teal if v>0 else orange,.048+abs(v)*5.3))
            tx(x,y,f'{v:+.4f}',7.8,ink,'normal' if j<3 else 'bold','center')
    save()
def f6():
    start(6,5.93)
    for j in range(3):
        key(.05+.13*j,.96,L('种子 ','Seed ')+str(seeds[j]),sc[j],markers[j])
    tx(.966,.96,L('虚线参考值为随机排序或测试集咬边率','Grey references show chance or test prevalence'),7.45,muted,'normal','right')
    cats=L(['正常','咬边'],['Normal','Undercut'])
    for j,g in enumerate(models):
        x=.112+j*.302
        tx(x+.121,.898,g+'   '+L(['无额外条件','短窗功率','热历史'][j],['No condition','Short-window power','Thermal history'][j]),8.7,mc[j],'bold','center')
        for k,y in enumerate([.662,.372]):
            a=ax(x,y,.24,.21,'y')
            if k==0:a.plot([0,1],[0,1],color=steel,lw=.9,ls='--')
            else:a.axhline((test.label=='Undercut').mean(),color=steel,lw=.9,ls='--')
            for z,s in enumerate(seeds):
                X,Y=curves[g,s][k]
                a.plot(X,Y,c=sc[z],lw=1,ls=styles[z],drawstyle='steps-post')
                tn,fp,fn,tp=cm[g,s].ravel()
                u=fp/(fp+tn) if k==0 else tp/(tp+fn)
                v=tp/(tp+fn) if k==0 else tp/(tp+fp)
                a.scatter(u,v,c=sc[z],edgecolor=white,marker=markers[z],s=22,lw=.45,zorder=4)
            a.set(xlim=(-.012,1.012),ylim=(-.015,1.02),xticks=[0,.25,.5,.75,1],yticks=[0,.25,.5,.75,1])
            a.set_xlabel([L('假阳性率','False positive rate'),L('召回率','Recall')][k],labelpad=1)
            if j==0:a.set_ylabel([L('真阳性率','True positive rate'),L('精确率','Precision')][k])
            else:a.tick_params(labelleft=False)
        a=ax(x,.117,.24,.163)
        v=np.mean([cm[g,s] for s in seeds],axis=0)
        v=v/v.sum(1,keepdims=True)
        a.imshow(v,aspect='auto',cmap=LinearSegmentedColormap.from_list('blue',[lite,'#6299C3','#103961']),vmin=0,vmax=1,interpolation='none')
        a.spines[:].set_visible(False);a.tick_params(length=0)
        for r0 in range(2):
            for c0 in range(2):
                a.text(c0,r0,f'{v[r0,c0]:.1%}',ha='center',va='center',weight='bold',color=white if v[r0,c0]>=.54 else ink,fontsize=9)
        a.set_xticks([0,1],cats)
        a.set_yticks([0,1],cats if j==0 else ['',''])
        if j==0:a.set_ylabel(L('真实类别','True class'))
        a.set_xlabel(L('预测类别','Predicted class'),labelpad=2)
    foot(L('符号对应各次训练在验证集选定的阈值。混淆矩阵按真实类别归一化后取三次均值。正常 207 帧，咬边 163 帧。','Markers use validation thresholds. Matrices show row percentages averaged over seeds (207 normal, 163 undercut).'),.024)
    save()



def f7():
    start(7,5.26)
    tx(.027,.946,L('M2 在各焊缝测试帧上的表现','M2 performance by weld on the mixed test set'),9.6,ink,'bold')
    tx(.973,.946,L('点为三次均值，横线为最小值至最大值','Dots show means. Lines span the three seeds.'),7.45,muted,'normal','right')
    d=detail[detail.model=='M2'].groupby('seam')
    v=d.mean(numeric_only=True).reindex(weld.index)
    lo=d.auc.min().reindex(v.index);hi=d.auc.max().reindex(v.index)
    yy=.88
    for xx,s in zip([.095,.221,.302,.527,.746,.843,.935],L(
        ['焊缝编号','正常','咬边','焊缝内 AUROC','均值','召回率','假阳性率'],
        ['Weld ID','Normal','Undercut','Within-weld AUROC','Mean','Recall','FPR'])):
        tx(xx,yy,s,7.7,ink,'bold','center')
    bot=.151;top=.845;step=(top-bot)/15
    rule(.025,.977,top);rule(.025,.977,bot)
    a=ax(.368,bot,.313,top-bot,'x')
    a.set(xlim=(0,1),ylim=(14.5,-.5),yticks=[],xticks=[0,.25,.5,.75,1])
    a.patch.set_alpha(0)
    a.spines[:].set_visible(False);a.axvline(.5,c=steel,lw=.8,ls='--')
    for i,(w,r) in enumerate(v.iterrows()):
        y=top-step*(i+.5)
        if i%2==0:rect(.025,y-step/2,.952,step,lite)
        tx(.033,y,w,7.55,ink)
        for x,k in zip([.221,.302],['negative','positive']):
            tx(x,y,str(int(r[k])),7.75,blue if k=='negative' else orange,'normal','center')
        if pd.notna(r.auc):
            a.hlines(i,lo[w],hi[w],lw=1.6,color=teal)
            a.scatter(r.auc,i,s=26,color=teal,edgecolor=white,lw=.5,zorder=3)
        else:a.text(.5,i,L('无咬边帧','No undercut'),ha='center',va='center',color=muted,fontsize=7.25,bbox=dict(fc=lite if i%2==0 else white,ec='none',pad=.3))
        for x,k in zip([.746,.843,.935],['auc','recall','fpr']):
            tx(x,y,'—' if np.isnan(r[k]) else (f'{r[k]:.3f}' if k=='auc' else f'{r[k]:.1%}'),7.75,teal if k=='auc' else ink,'normal','center')
    foot(L('三条焊缝的测试帧全为正常，无法计算 AUROC 和咬边召回率。虚线为随机排序水平。','AUROC and recall are undefined for three welds without test positives. The dashed line marks chance.'),.068)
    foot(L('所有焊缝均参与了训练。仅含 1 至 4 张咬边帧的焊缝，其召回率易受个别样本影响。','All welds also appear in training. Recall estimates from only 1–4 positive frames are unstable.'),.027)
    save()
def f8():
    start(8,4.93)
    head(.026,.949,'a',L('同一焊缝内距最近训练帧的时间差','Gap to the closest training frame in the same weld'))
    u=target[target.split=='test']
    a=ax(.104,.573,.526,.309,'y')
    a.set_xscale('log');a.set_xlim(50,50000);a.set_ylim(-.016,1.028)
    a.set_xticks([100,500,1500,5000,20000],['100','500','1,500','5,000','20,000'])
    a.set_yticks([0,.25,.5,.75,1]);a.yaxis.set_major_formatter(PercentFormatter(1))
    a.set_xlabel(L('时间差 (ms，对数坐标)','Time gap (ms, log scale)'),labelpad=2)
    a.set_ylabel(L('类内累计占比','Cumulative fraction'))
    a.axvspan(50,100,color='#FCEAE1')
    for x in [100,1500]:a.axvline(x,ls='--',color=steel,lw=.8)
    for j,lab in enumerate(['Normal','Undercut']):
        p=np.sort(u[u.label==lab].delta_ms.to_numpy())
        a.step(np.r_[50,p,50000],np.r_[0,np.arange(1,len(p)+1)/len(p),1],where='post',color=[blue,orange][j],lw=1.6)
        key(.668,.796-j*.06,L(['正常','咬边'][j],lab)+'   n = '+str(len(p)),[blue,orange][j])
        tx(.969,.796-j*.06,f'{np.median(p):,.1f} ms',8.25,[blue,orange][j],'bold','right')
    tx(.66,.87,L('类别','Class'),8,ink,'bold')
    tx(.97,.87,L('中位数','Median gap'),8,ink,'bold','right')
    rule(.66,.97,.692)
    tx(.66,.646,L('小于 100 ms 的 28 帧均为咬边。','All 28 frames below 100 ms'),7.6)
    tx(.66,.591,L('大于 1.5 s 的 162 帧中，','were undercut. Of 162 frames'),7.6)
    tx(.66,.536,L('仅有 1 帧咬边。','above 1.5 s, only one was positive.'),7.6)
    head(.026,.442,'b',L('去除短窗重叠帧后的测试表现','Sensitivity to excluding overlapping windows'))
    tx(.969,.442,L('沿用权重和验证集阈值','Original weights and thresholds'),7.6,muted,'normal','right')
    key(.05,.374,L('全部 370 帧，咬边占 44.1%','All 370 frames, 44.1% undercut'),blue,'o')
    key(.51,.374,L('时间差 ≥ 100 ms 的 342 帧，咬边占 39.5%','342 frames with gaps ≥ 100 ms, 39.5% undercut'),orange,'s')
    v=subs.groupby(['subset','model']).mean(numeric_only=True)
    for j,k in enumerate(['ap','within_auc','macro_f1']):
        x=.082+j*.312
        tx(x+.128,.303,['AP',L('焊缝内 AUROC','Within-weld AUROC'),'Macro-F1'][j],8.2,ink,'bold','center')
        a=ax(x,.129,.253,.143,'x')
        a.set(xlim=(.561,.704),ylim=(2.48,-.48),xticks=[.58,.62,.66,.70],yticks=[0,1,2],yticklabels=models)
        for z,g in enumerate(models):
            b,c=[v.loc[(q,g),k] for q in ['all','no_short_overlap']]
            a.plot([b,c],[z-.09,z+.09],color=muted,lw=1)
            a.scatter(b,z-.09,c=blue,s=21,lw=.4,edgecolor=white,zorder=3)
            a.scatter(c,z+.09,c=orange,s=21,marker='s',lw=.4,edgecolor=white,zorder=3)
    foot(L('各指标取三次均值。剔除重叠帧后类别比例也发生变化，分数变化不能单独归因于窗口重叠。','Three-seed means. Exclusion also changes class balance, so the score change cannot isolate the effect of overlap.'),.029)
    save()


def f9():
    start(9,4.43)
    labs=['0.15','0.35','0.75','1.50']
    cm0=LinearSegmentedColormap.from_list('sea',['#EDF5F6','#9BD3C8','#237E7F','#0A465E'])
    for i,t in enumerate([thermal,within]):
        x=.028+.481*i
        head(x,.941,'ab'[i],L(['全部训练帧','逐焊缝去均值后'][i],['All training frames','After centering within welds'][i]))
        a=ax(x+.079,.473,.333,.395)
        v=t.corr().values
        im=a.imshow(v,vmin=.80,vmax=1,cmap=cm0,aspect='auto',interpolation='none')
        a.set_xticks(range(4),labs);a.set_yticks(range(4),labs)
        a.spines[:].set_visible(False);a.tick_params(length=0)
        for r in range(4):
            for c in range(4):
                a.text(c,r,f'{v[r,c]:.3f}',ha='center',va='center',weight='bold' if c!=r else 'normal',color=white if v[r,c]>=.925 else ink,fontsize=8.5)
    tx(.027,.368,L('坐标为时间常数 (s)','Time constants (s) on both axes'),7.8,muted)
    tx(.424,.368,'Pearson r',8.1,ink,'bold')
    cb=fig.colorbar(im,cax=fig.add_axes([.531,.366*scale,.383,.026*scale]),orientation='horizontal',ticks=[.8,.85,.90,.95,1])
    cb.outline.set_visible(False);cb.ax.tick_params(length=2,pad=1)
    head(.027,.264,'c',L('各通道总变异中焊缝间差异所占的比例','Between-weld share of the total variance'))
    for j,(label,p) in enumerate(zip(labs,shares)):
        x=.031+j*.239
        tx(x,.189,label+' s',8,muted);tx(x+.213,.189,f'{p:.1%}',8.6,teal,'bold','right')
        rect(x,.122,.213,.033,grid);rect(x,.122,.213*p,.033,teal)
    foot(L('按 1,303 张训练帧计算。四个通道都是指数加权的电功率，不能直接解释为实测温度。','Each channel represents exponentially weighted electrical power across 1,303 training frames.'),.045)
    save()
if __name__=='__main__':
    export()
    for lang in ['zh','en']:
        setup(lang)
        for i in range(1,10):globals()['f'+str(i)]()


