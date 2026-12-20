"""Draw the E6 schematic in English and Chinese. No training data lookup needed."""
from pathlib import Path
import sys,os,json,warnings
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon, Circle
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
D=Path(__file__).resolve().parent
data=np.load(D/'example.npz')
mpl.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'E6','image.composite_image':False,'savefig.facecolor':'white','path.simplify':False,'font.family':'Arial'})
W,H=2140,1210
S=183/25.4/W*72
ink='#182c41';gray='#415467';line='#3d5162';hair='#b7c8d3'
orange=('#ab501e','#fae1ca','#fff8f1')
blue=('#205d98','#d8e9fa','#f4f9fe')
teal=('#116f64','#cfece4','#f2fbf8')
violet=('#65528c','#e6dff6','#f9f7ff')
gold=('#865512','#ffe39c','#fffaec')
red=('#9e353f','#f8d3d7','#fff3f4')
green=('#176a48','#d4eddf','#f2fbf5')
slate=('#324e6b','#e3edf4','#f7fafc')
def draw(zh):
 global fig,ax
 fig=plt.figure(figsize=(W*S/72,H*S/72))
 ax=fig.add_axes([0,0,1,1]);ax.axis('off');ax.set_xlim(0,W);ax.set_ylim(H,0)
 def tr(a,b): return b if zh else a
 records=[]
 def t(x,y,s,sz=23,b=False,col=ink,align='center',maxw=None,rot=0):
  font='Microsoft YaHei' if any('\u4e00'<=v<='\u9fff' for v in s) else 'Arial'
  if '₈' in s or '₁' in s or 'ₜ' in s or 'ᵢ' in s or 'ₖ' in s or '∑' in s or 'ℓ' in s:font='DejaVu Sans'
  a=ax.text(x,y,s,fontsize=sz*S,fontfamily=font,fontweight='bold' if b else 'normal',color=col,rotation=rot,ha=align,va='center',zorder=10)
  records.append((a,maxw,sz))
 def box(x,y,w,h,fill='white',edge='none',lw=1.7,r=0,z=2,dash=False):
  kw=dict(fc=fill,ec=edge,lw=lw*S,linestyle=(0,(4.3,3.0)) if dash else '-',zorder=z)
  p=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',**kw) if r else Rectangle((x,y),w,h,**kw)
  ax.add_patch(p)
 def seg(points,co=line,lw=2.45,z=4,dash=False):
  a,b=zip(*points)
  ax.plot(a,b,color=co,lw=lw*S,zorder=z,solid_capstyle='round',solid_joinstyle='round',linestyle=(0,(3,3)) if dash else '-')
 def arrow(*points,co=line,lw=2.7,size=11,dash=False):
  p=np.array(points[-1],float);v=p-np.array(points[-2],float);v=v/np.linalg.norm(v);n=np.array([-v[1],v[0]])
  seg([*points[:-1],p-v*(size*.74)],co,lw,dash=dash)
  ax.add_patch(Polygon(np.stack([p,p-v*size+n*size*.54,p-v*size-n*size*.54]),fc=co,ec=co,lw=.35*S,zorder=5))
 def node(x,y,w,h,theme,items,strong=False):
  co,bg,pale=theme
  box(x,y,w,h,bg if strong else pale,co,1.9,6)
  yy=y+h/2
  for val,dy,sz,b in items:t(x+w/2,yy+dy,val,sz,b,co if b else ink,maxw=w-13)
 def two(x,y,w,h,p,s,q,solid=False,sz=23):
  node(x,y,w,h,p,[(s,-h*.17,sz,True),(q,h*.18,sz-1,False)],solid)
 def one(x,y,w,h,p,s,solid=False,sz=23):
  node(x,y,w,h,p,[(s,0,sz,True)],solid)
 def group(x,w,letter,name):
  box(x,91,w,1026,'white','#829a94',2.15,12,1,True)
  box(x+4,95,w-8,57,'#f0f5f4',r=8)
  t(x+30,123,letter,32,True,'#326957')
  t(x+60,123,name,29,True,align='left',maxw=w-76)
  seg([(x+7,152),(x+w-7,152)],'#bccfc9',1.6)
 def chart(x,y,w,h,arr,colors,marks=True,bars=False):
  yy=np.atleast_2d(arr)
  bot,top=yy.min(),yy.max()
  if bars:bot=0
  for q in ([1] if bars else [0,.5,1]):seg([(x,y+h*q),(x+w,y+h*q)],'#d3dfe5',1)
  for k,v in enumerate(yy):
   xs=np.linspace(x,x+w,len(v));ys=y+h-(v-bot)/(top-bot)*h
   if bars:
    for xx,h1 in zip(xs,ys):box(xx-8,h1,16,y+h-h1,colors[k])
   else:
    ax.plot(xs,ys,color=colors[k],lw=S*(2.8 if marks else 1.35),marker='o' if marks else None,markersize=S*5.6,markeredgewidth=0,zorder=6)
 def table(x,y,w,h,p,top,rows):
  co,bg,pale=p
  box(x,y,w,h,pale,co,1.8,5)
  box(x+1,y+1,w-2,39,bg,r=4)
  t(x+w/2,y+21,top,23,True,co,maxw=w-14)
  hh=(h-40)/len(rows)
  for j,(a,b) in enumerate(rows):
   ty=y+40+hh*j
   if j:seg([(x+8,ty),(x+w-8,ty)],hair,1)
   t(x+13,ty+hh/2,a,21.8,False,ink,'left',w*.55)
   t(x+w-13,ty+hh/2,b,21.8,True,co,'right',w*.43-10)
 def join(y,dim,p):
  one(959,y-28,118,56,p,dim,True,24)
  arrow((1078,y),(1140,y),co=p[0])
 def strip(x,y,w,h,colors):
  for j,co in enumerate(colors):box(x,y+h*j/len(colors),w,h/len(colors)+.1,co)
  box(x,y,w,h,'none',ink,1.4)
 t(20,41,'V4   /   E6',41,True,'#164565','left')
 seg([(225,17),(225,65)],'#91a5b0',2.2)
 t(252,41,tr('Multimodal temporal network for GMAW undercut detection','GMAW 咬边识别多模态时序网络'),38,True,ink,'left',1250)
 t(2118,43,tr('Batch size  B = 4     |     Sequence length  T = 8','批量大小  B = 4     |     序列长度  T = 8'),25,True,gray,'right',590)
 group(14,1085,'a',tr('Aligned inputs and branch encoders','对齐输入与分支编码器'))
 group(1120,525,'b',tr('Fusion and temporal pooling','逐帧融合与时间池化'))
 group(1666,460,'c',tr('Classifier and training','分类头与训练目标'))
 for y in [408,663,804,966]:seg([(34,y),(1081,y)],'#c9d5dd',1.7)
 # Grayscale input, read exactly as the network receives it.
 t(166,181,tr('Weld pool frames','熔池灰度图像'),25,True,orange[0])
 for j,img in enumerate(data['frames']):
  xx=40+64*(j%4);yy=206+65*(j//4)
  ax.imshow(img,cmap='gray',vmin=0,vmax=255,interpolation='none',extent=(xx,xx+62,yy+62,yy),aspect='auto',zorder=3)
 t(166,352,'8 × 224 × 224',24,True)
 t(166,383,tr('Grayscale  ·  frames 1–8','连续第 1–8 帧'),21,False,gray)
 arrow((300,270),(331,270),co=orange[0])
 table(333,168,340,223,orange,tr('ResNet-18  ·  per frame','逐帧 ResNet-18'),[
 ('Conv + MaxPool','64 × 56 × 56'),('Layer 1','64 × 56 × 56'),('Layer 2','128 × 28 × 28'),('Layer 3','256 × 14 × 14'),('Layer 4','512 × 7 × 7')])
 arrow((674,220),(709,220),co=orange[0])
 node(711,169,213,104,orange,[('GAP → FC',-31,23,True),('512 → 128',0,23,False),('LN · GELU · Drop',31,21,False)])
 arrow((817,274),(817,303),co=orange[0])
 two(711,305,213,86,orange,tr('Causal TCN','因果 TCN'),'d = 1, 2, 4',True)
 arrow((925,348),(957,348),co=orange[0]);join(348,'8 × 128',orange)
 # Waveforms, only the 8th short window is shown.
 t(166,438,tr('Current and voltage','电流与电压'),25,True,blue[0])
 for j,ch in enumerate(['I','U']):
  ty=468+j*59
  t(49,ty+20,ch,22,True,[blue[0],'#44899a'][j])
  chart(67,ty,226,42,data['wave'][j],[[blue[0],'#44899a'][j]],False)
 t(166,606,'8 × 2 × 10,000',24,True)
 t(166,638,tr('100 kHz  ·  100 ms / frame','100 kHz  ·  每帧 100 ms'),21,False,gray,maxw=270)
 arrow((300,524),(331,524),co=blue[0])
 table(333,423,340,224,blue,tr('1D residual CNN','一维残差卷积网络'),[('Conv  k15 / s5','32 × 2,000'),('GN · SiLU · Pool','32 × 1,000'),('Res 1   d = 1','32 × 500'),('Res 2   d = 2','64 × 250'),('Res 3   d = 4','128 × 125')])
 arrow((674,475),(709,475),co=blue[0])
 two(711,431,213,88,blue,'GAP','128 × 125 → 128')
 arrow((817,520),(817,558),co=blue[0])
 two(711,560,213,87,blue,tr('Causal TCN','因果 TCN'),'d = 1, 2, 4',True)
 arrow((925,603),(957,603),co=blue[0]);join(603,'8 × 128',blue)
 # Scalar and 4-scale history branches.
 for y,title,dim,p in [(734,tr('Mean arc power','电弧平均功率'),'8 × 1',teal),(885,tr('Thermal history','热历史代理量'),'8 × 4',teal),(1041,tr('Frame interval','帧间时间差'),'8',violet)]:
  t(166,y-45,title,24,True,p[0])
  t(166,y+46,dim,22,True)
  arrow((300,y),(331,y),co=p[0]);arrow((674,y),(709,y),co=p[0]);arrow((925,y),(957,y),co=p[0])
 chart(48,712,235,45,data['power'],[teal[0]])
 chart(48,859,235,53,data['thermal'].T,['#14675e','#2d9585','#4b6eac','#8563a7'])
 chart(56,1018,216,48,data['dt'],[violet[0]],bars=True)
 two(333,685,340,98,teal,tr('Short-window mean','短窗平均功率'),'P = mean(I × U)')
 two(711,685,213,98,teal,'FC · GELU · FC','1 → 16 → 16')
 join(734,'8 × 16',teal)
 node(333,820,340,130,teal,[(tr('EWMA of (I × U) / 12 kW','(I × U) / 12 kW 指数滑动平均'),-42,23,True),(tr('Before each short window','取每个短窗起点之前的状态'),0,21,False),('τ = 0.15, 0.35, 0.75, 1.50 s',38,21,False)])
 for xx,cc in zip([409,460,512,562],['#14675e','#2d9585','#4b6eac','#8563a7']):seg([(xx,940),(xx+36,940)],cc,3.5)
 node(711,820,213,130,teal,[('FC   4 → 32',-40,23,True),('LN · GELU',0,22,False),('FC   32 → 32',40,23,True)])
 join(885,'8 × 32',teal)
 two(333,991,340,100,violet,tr('Time difference (s)','相邻帧时间差（秒）'),'Δt₁ = 0    ·    8 → 8 × 1')
 two(711,991,213,100,violet,'FC · GELU · FC','1 → 8 → 8')
 join(1041,'8 × 8',violet)
 # Concat bus and time pooling.
 for y1,y2,p in [(307,475,orange),(475,668,blue),(668,808,teal),(808,964,teal),(964,1080,violet)]:
  box(1142,y1,30,y2-y1,p[1],p[0],1.65)
  for yy in np.arange(y1+6,y2-2,8):seg([(1146,yy),(1168,yy)],p[0],1.3)
 arrow((1157,306),(1157,224),(1201,224))
 two(1203,174,413,100,slate,tr('Concatenate per frame','按帧拼接五路特征'),'8 × 312',True,25)
 arrow((1409,275),(1409,310))
 two(1203,312,413,96,slate,'FC   312 → 256','LN · GELU · Drop')
 arrow((1409,409),(1409,445))
 two(1203,447,413,93,slate,tr('Fused sequence  H','融合序列  H'),'8 × 256',True,25)
 # left and right paths, explicit split and merge
 arrow((1284,541),(1284,838))
 arrow((1360,541),(1360,823),(1430,823),(1430,838),size=9)
 t(1340,690,'H',22,True,slate[0])
 arrow((1504,541),(1504,578))
 two(1384,580,241,86,slate,tr('Score MLP · GELU','注意力打分 · GELU'),'256 → 128 → 1')
 arrow((1504,667),(1504,697))
 node(1384,699,241,111,slate,[(tr('Time softmax → α','时间维 Softmax → α'),-31,23,True)])
 chart(1412,722+27,184,40,data['alpha'],[slate[0]],bars=True)
 arrow((1542,811),(1542,838))
 two(1196,840,175,91,slate,tr('Last frame','末帧特征'),'h₈  (256)',True)
 two(1384,840,241,91,slate,tr('Weighted sum','加权求和'),'∑ αᵢ hᵢ  (256)',True)
 arrow((1284,932),(1284,976));arrow((1504,932),(1504,976))
 two(1196,978,429,102,slate,tr('Concatenate','拼接末帧与上下文特征'),'256 + 256 = 512',True,25)
 arrow((1626,1029),(1701,1029))
 # Head reads from the bottom up. The logit directly feeds the training loss.
 two(1703,978,386,102,gold,'FC   512 → 128','LN · GELU · Drop',True,25)
 arrow((1896,977),(1896,932),co=gold[0])
 one(1703,854,386,76,gold,'FC   128 → 1',False,25)
 arrow((1896,853),(1896,805),co=gold[0])
 one(1703,725,386,78,gold,tr('Undercut logit  z','咬边分类分数  z'),True,25)
 arrow((1797,724),(1797,653),co=red[0])
 arrow((2010,724),(2010,653),co=gold[0])
 two(1702,548,190,103,red,'BCEWithLogits','(z, y₈)',True,24)
 two(1911,548,198,103,gold,'Sigmoid','p = σ(z)',True,24)
 t(1852,688,tr('Train','训练'),21,True,red[0],align='center',maxw=180)
 t(2073,688,tr('Predict','推断'),21,True,gold[0],align='center',maxw=180)
 # Text labels beside the arrows.
 arrow((2010,547),(2010,476),co=gold[0])
 one(1911,371,198,103,gold,tr('Threshold θ','判定阈值 θ'),False,23)
 seg([(1940,370),(1940,358),(1922,358),(1922,210)],line)
 arrow((1922,210),(1945,210),co=green[0])
 arrow((1922,304),(1945,304),co=red[0])
 two(1947,169,162,82,green,tr('Normal','正常'),'p < θ',True)
 two(1947,263,162,82,red,tr('Undercut','咬边'),'p ≥ θ',True)
 node(1702,370,190,105,red,[(tr('Frame 8 label','末帧标签'),-18,23,True),('y₈ ∈ {0, 1}',19,22,False)])
 arrow((1797,476),(1797,546),co=red[0])
 node(1702,174,190,135,slate,[('AdamW',-41,24,True),(tr('Backprop.','反向传播'),0,22,False),(tr('Accumulate ×4','梯度累积 4 步'),41,21,False)])
 arrow((1701,598),(1684,598),(1684,241),(1700,241),co=red[0],lw=2.6,size=10,dash=True)
 seg([(18,1137),(2122,1137)],hair,1.7)
 t(22,1172,tr('ResNet-18   ·   Fine-tune layers 3–4 only   ·   Fixed BN statistics','ResNet-18   ·   仅微调 Layer 3 和 Layer 4   ·   固定 BN 统计量'),22,False,gray,'left',756)
 t(2118,1172,tr('TCN   ·   3 residual blocks   ·   k = 3   ·   Left padding      |      Dropout = 0.2      |      Batch axis omitted','TCN   ·   3 个残差块   ·   卷积核 3   ·   左侧填充      |      Dropout = 0.2      |      图中省略批量维'),22,False,gray,'right',1320)
 # Keep text labels inside their assigned widths in both language versions.
 fig.set_dpi(220)
 fig.canvas.draw()
 scale=W/fig.bbox.width
 for a,maxw,sz in records:
  width=a.get_window_extent().width*scale
  if maxw and width>maxw:
   a.set_fontsize(a.get_fontsize()*maxw/width*.985)
   if a.get_fontsize()/S<18.5:print('small',a.get_text(),round(a.get_fontsize()/S,1))
 name='V4_E6_'+('ZH' if zh else 'EN')
 fig.savefig(D/(name+'_preview.png'),dpi=247)
 if '--draft' not in sys.argv:
  for ext in ['pdf','svg','png']:
   fig.savefig(D/(name+'.'+ext),dpi=600)
 plt.close(fig)
for zh in (False,True):draw(zh)

