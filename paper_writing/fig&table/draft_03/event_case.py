# Executed by figures.py with the same journal preset and audit.
import json
z=json.loads(Path('source/industrial_validation_check.json').read_text(encoding='utf-8-sig'))
g=read('industrial_validation_case')
lo,hi=z['rt_bounds_mm']
p=z['case_geometry']['predictions']
assert len(p)==4 and sum(t['matched'] for t in p)==1
canvas(68)
a=fig.add_axes([.17,.52,.79,.40]);b=fig.add_axes([.17,.18,.79,.27])
for l,ax,h in [('a',a,.91),('b',b,.45)]:
    letter(.018,h,l)
    ax.set_xlim(-.05,5.05);clean_axes(ax,None)
a.set(ylim=(0,1),ylabel='Image score',yticks=[0,.5,1]);a.set_xticks([])
ref(a,.5)
b.set(ylim=(-.48,2.5),yticks=[0,1,2],yticklabels=['Alarms','Sampled cells','RT candidate'],xlabel='Nominal distance from candidate start (mm)')
b.barh(2,hi-lo,left=0,height=.47,color='#BBC6CD')
for row in g.itertuples():
    x=row.cell_start_mm-lo;u=row.cell_end_mm-lo
    b.barh(1,u-x,left=x,color=blue,height=.47,edgecolor='white',lw=.4)
    a.axvspan(x,u,color=blue,alpha=.07)
    a.hlines(row.p_defect,x,u,color=blue,lw=.8)
    dots(a,row.s_mm-lo,row.p_defect,blue,'o')
for t in p:
    x=t['start_mm']-lo;u=t['end_mm']-lo
    b.barh(0,u-x,left=x,color=teal if t['matched'] else red,height=.6)
    b.text((x+u)/2,0,'Match' if t['matched'] else 'FP',va='center',ha='center',color='white',fontsize=6.5)
finish(12)
counts.index=['V2']+[f'V3 fold {k}' for k in range(1,6)]
counts.to_csv('tables/split_counts.csv')
rows=[]
for k,col in zip(counts.index,['v2']+cols):
    v=[k]
    for group in ['train','val','test']:
        a=s.loc[s[col]==group,'label']
        v.extend([a.eq('Normal').sum(),a.eq('Undercut').sum()])
    rows.append(v)
pd.DataFrame(rows,columns=['split','train_N','train_U','val_N','val_U','test_N','test_U']).to_csv('tables/class_counts.csv',index=False)


# class table
import runpy
runpy.run_path('tables.py')['table'](0,'lrrrrrr','Partition & Train N & Train U & Val. N & Val. U & Test N & Test U',rows)
