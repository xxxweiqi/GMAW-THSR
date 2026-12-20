"""Run via figures.py after the original panels."""
from matplotlib.patches import Rectangle,FancyArrowPatch
from sklearn.metrics import confusion_matrix
def canvas(h):
    global fig,spec
    fig,spec=new_figure('double',height_mm=h,constrained=False)
def letter(x,y,l):
    fig.text(x,y,l,weight='bold',fontsize=8.5)
def label(x,y,t,**kw):
    fig.text(x,y,t,ha='center',va='center',fontsize=6.5,**kw)
def box(x,y,w,h,t,c=blue):
    fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,facecolor=c+'10',edgecolor=c,lw=.7))
    label(x+w/2,y+h/2,t,color=ink)
def arrow(x,y,X,Y,c=ink):
    fig.add_artist(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',mutation_scale=7,shrinkA=0,shrinkB=0,transform=fig.transFigure,lw=.7,color=c))
# Physical supports and analytical kernels
canvas(75)
letter(.015,.91,'a');letter(.52,.91,'b')
label(.252,.92,'Temporal support at one image',weight='bold')
box(.028,.66,.244,.14,'M2   Earlier power\nFour exponential states',red)
for i in range(4): box(.272+i*.053,.66,.053,.14,f'{i+1}')
label(.378,.86,'M1   Four 25 ms means',color=blue)
arrow(.025,.6,.49,.6)
for x1,t1 in [(.272,'−100 ms'),(.484,'0 ms')]:
    arrow(x1,.56,x1,.648)
    label(x1,.51,t1)
box(.03,.24,.18,.14,'Four power features\nTraining-set scaling',red)
box(.28,.24,.20,.14,'Gate correction\n2 × 256',teal)
arrow(.21,.31,.28,.31)
label(.25,.105,'Image time estimated from record endpoints')
a=fig.add_axes([.615,.195,.36,.655]);clean_axes(a)
for tau,c,ls in zip([.15,.35,.75,1.5],[red,blue,teal,ink],['-','--','-.',':']):
    z=np.linspace(0,4.5,500)
    a.plot(z,np.exp(-z/tau),color=c,ls=ls,label=f'{tau:.2f} s')
a.set(xlabel='Age before short window (s)',ylabel='Relative kernel weight',ylim=(0,1.02),xlim=(0,4.5))
a.legend(frameon=False)
finish(6)
# Parallel fusion paths; explicit inputs at each branch
canvas(84)
letter(.012,.926,'a');letter(.012,.514,'b')
for y,txt,ftr,out,c in [(.78,'Pool crop','ResNet-18   Stages 3 and 4','Image tokens X   N × 256',blue),(.605,'Current and voltage','1D residual CNN   Four blocks','Signal tokens S   2 × 256',teal)]:
    for xx,ww,tt in [(.05,.211,txt),(.315,.305,ftr),(.67,.29,out)]:box(xx,y,ww,.136,tt,c)
    arrow(.261,y+.068,.315,y+.068);arrow(.62,y+.068,.67,y+.068)
for y,tt,uu,c in [(.388,'S and pooled X','Two-scale BiFPN   F (256)',blue),(.215,'S queries, X keys and values','Four-head attention   A',teal),(.042,'M1 or M2 power context','MLP   4 → 32 → 512',red)]:
    box(.05,y,.218,.13,tt,c);box(.302,y,.229,.13,uu,c);arrow(.268,y+.065,.302,y+.065)
box(.58,.145,.18,.15,'G = sigmoid(A + h)\nZ = mean(S × G)',teal)
arrow(.531,.28,.58,.255);arrow(.531,.107,.58,.18,red)
box(.81,.18,.16,.315,'Concatenate F, Z\n512 → 256 → 1\nSigmoid\nUndercut score',ink)
arrow(.531,.453,.81,.453);arrow(.76,.22,.81,.22)
finish(7)
# Actual weld assignments
s=read('splits')
w=tab('weld_key')
cols=[f'fold_{i}' for i in range(1,6)]
assert s.groupby('seam_id')[cols].nunique().eq(1).all().all()
m=s.groupby('seam_id')[cols].first().loc[w.weld]
assert (m.eq('test').sum(axis=1)==1).all()
canvas(96)
letter(.01,.94,'a');letter(.555,.94,'b')
a=fig.add_axes([.19,.08,.32,.81])
for i,row in enumerate(m.values):
    for j,k in enumerate(row):
        c,t={'train':('#E2EAF0','Tr'),'val':('#F5D893','Va'),'test':(blue,'Te')}[k]
        a.add_patch(Rectangle((j,i),1,1,fc=c,ec='white',lw=.8))
        a.text(j+.5,i+.5,t,ha='center',va='center',color='white' if k=='test' else ink,fontsize=6.5)
a.set(xlim=(0,5),ylim=(15,0),xticks=np.arange(5)+.5,xticklabels=[f'Fold {i}' for i in range(1,6)],yticks=np.arange(15)+.5,yticklabels=[f'{k}   {n}' for k,n in zip(w.code,w.weld)])
a.tick_params(length=0);a.xaxis.tick_top()
for side in a.spines.values():side.set_visible(False)
b=fig.add_axes([.65,.17,.325,.7]);clean_axes(b,None)
counts=pd.DataFrame([s[k].value_counts() for k in ['v2']+cols])
counts.to_csv('tables/split_counts.csv')
left=np.zeros(6)
for col,c in zip(['train','val','test'],['#E2EAF0','#F5D893',blue]):
    vals=counts[col].values
    b.barh(range(6),vals,left=left,color=c,height=.72)
    for i,n in enumerate(vals):b.text(left[i]+n/2,i,str(n),ha='center',va='center',color='white' if col=='test' else ink,fontsize=6.5)
    left+=vals
b.set(yticks=range(6),yticklabels=['V2']+[f'V3 fold {i}' for i in range(1,6)],xlabel='Frames',xlim=(0,2100),xticks=[0,700,1400,2100])
b.invert_yaxis()
label(.803,.936,'Training (Tr)     Validation (Va)     Test (Te)')
finish(8)
# Training traces
tr=read('training')
canvas(72)
for i,k in enumerate(['train_loss','val_loss','ap']):
    letter(.012+i*.33,.897,'abc'[i])
    a=fig.add_axes([.085+i*.33,.2,.232,.61]);clean_axes(a)
    for mod,c,ls in [('M1',blue,'-'),('M2',red,'--')]:
        z=tr[tr.model==mod].pivot(index='epoch',columns='fold',values=k)
        a.fill_between(z.index,z.min(axis=1),z.max(axis=1),color=c,alpha=.11)
        a.plot(z.index,z.mean(axis=1),color=c,ls=ls,label=mod)
    a.set(xlabel='Epoch',ylabel=['Training BCE','Validation BCE','Validation AP'][i],xticks=[1,4,8,12],xlim=(1,12),ylim=(0,[1,5,1][i]))
legend(a)
finish(9)
def matrices(data,idx):
    canvas(64)
    for i,(name,arr) in enumerate(data):
        letter(.009+i*.25,.917,'abcd'[i]);label(.144+i*.25,.862,name)
        a=fig.add_axes([.056+i*.25,.238,.18,.51])
        ratios=arr/arr.sum(1,keepdims=True)
        for y,x in np.ndindex(2,2):
            r=ratios[y,x]
            a.add_patch(Rectangle((x,y),1,1,facecolor=plt.cm.Blues(r),edgecolor='white',lw=.6))
            a.text(x+.5,y+.5,f'{arr[y,x]:,}\n{r:.1%}',color='white' if r>.58 else ink,ha='center',va='center',fontsize=6.5)
        a.set(xlim=(0,2),ylim=(2,0),xticks=[.5,1.5],yticks=[.5,1.5],xticklabels=['N','U'],yticklabels=['N','U'],xlabel='Predicted',ylabel='Observed')
        a.tick_params(length=0)
        for side in a.spines.values():side.set_visible(False)
    finish(idx)
cm=[];out=[]
for split,t in [('Validation',read('validation')),('Test',read('predictions').query("protocol=='V3'"))]:
    for mod in ['M1','M2']:
        g=t[t.model==mod]
        assert g.sample_id.nunique()==len(g)==2100
        for fold,v in g.groupby('run'):
            assert set(v.sample_id)==set(s.loc[s[f'fold_{fold}']==('val' if split=='Validation' else 'test'),'sample_id'])
            out.append([split,mod,fold,*confusion_matrix(v.y,v.predicted).ravel()])
        cm.append((mod+'   '+split,confusion_matrix(g.y,g.predicted)))
matrices(cm,10)
r=read('replay');cm=[]
for key,ep in [('best_p',1),('last_p',11)]:
    for name,sub in r.groupby('split'):
        a=confusion_matrix(sub.label,sub[key]>=.5)
        cm.append((f'Epoch {ep}   '+dict(train='Train',val='Validation')[name],a))
        out.append([name,'E6',ep,*a.ravel()])
pd.DataFrame(out,columns=['set','model','fold_or_epoch','TN','FP','FN','TP']).to_csv('tables/confusion.csv',index=False)
matrices(cm,11)


