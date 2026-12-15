"""Assemble and preflight both figure books. Run after draw.py."""
from draw import files,titles
from records import *
import fitz,xml.etree.ElementTree as ET
from PIL import Image
from importlib.metadata import version
en=['Dataset composition and split','Paired inputs','Thermal-MBGN architecture',
    'Training and validation','Test scores and paired differences','ROC, precision–recall and classification errors',
    'M2 scores by weld','Temporal proximity and overlap','Correlations between power histories']
def books():
    audit=[]
    for lang,labels in [('CN',titles),('EN',en)]:
        out=fitz.open()
        for i,(name,title) in enumerate(zip(files,labels),1):
            p=BASE/lang/name
            with Image.open(p.with_suffix('.png')) as im:
                check(im.width>=4487 and min(im.info['dpi'])>599,'Resolution')
                dims=im.size
                im.verify()
            tree=ET.parse(p.with_suffix('.svg'))
            texts=tree.findall('.//{http://www.w3.org/2000/svg}text')
            check(len(texts)>10,'Editable SVG')
            with fitz.open(p.with_suffix('.pdf')) as src:
                page=src[0]
                check(len(src)==1 and len(page.get_text())>100,'PDF')
                check(all(src.extract_font(f[0])[3] for f in page.get_fonts()),'Non-embedded font')
                for block in page.get_text('blocks'):
                    if block[0]<-1 or block[1]<-1 or block[2]>page.rect.width+1 or block[3]>page.rect.height+1:
                        print('Check text bounds',lang,name,block[:5])
                check(len(page.get_pixmap(matrix=fitz.Matrix(1,1)).samples)>0,'Rendering')
                out.insert_pdf(src)
                audit.append(dict(language=lang,figure=name,png_width=dims[0],png_height=dims[1],dpi=600,
                                   svg_texts=len(texts),embedded_fonts=len(page.get_fonts())))
        out.set_toc([[1,f'{i:02d}   {t}',i] for i,t in enumerate(labels,1)])
        out.set_metadata(dict(title='Thermal-MBGN V2  |  '+('焊缝混合划分实验图集' if lang=='CN' else 'Mixed-weld frame classification')))
        fn=BASE/f'Figures_{lang}.pdf'
        out.save(fn,garbage=4,deflate=True)
        out.close()
        with fitz.open(fn) as doc:
            check(len(doc)==9==len(doc.get_toc()),'Book')
            check(all(len(pg.get_text())>100 for pg in doc),'Book text')
            print(fn.name,fn.stat().st_size,len(doc))
    write(pd.DataFrame(audit),'figure_check')
def extras():
    write(target[['sample_id','seam_id','split','label','nearest_train_id','delta_ms','shared_short_window_points']],'08_temporal_distance')
    write(train[['sample_id','seam_id','label',*thermal.columns]],'09_training_power')
    v=detail.groupby(['model','seam'])[['n','negative','positive','auc','recall','fpr']].mean()
    write(v.join(detail.groupby(['model','seam']).auc.agg(['min','max']).add_prefix('auc_')).reset_index(),'07_by_weld_means')
    c=[]
    for g in models:
        u=np.mean([cm[g,s] for s in seeds],axis=0)
        for j,lab in enumerate(['Normal','Undercut']):
            c.append(dict(model=g,true_class=lab,n=int(u[j].sum()),pred_normal=u[j,0]/u[j].sum(),pred_undercut=u[j,1]/u[j].sum()))
    write(pd.DataFrame(c),'06_confusion_rates')
    write(subs.groupby(['subset','model'])[['n','positive',*metrics]].mean().reset_index(),'08_subset_means')
    check(np.allclose(px[thermal.columns].to_numpy(),exheat,atol=.0005),'Heat values')
    check(cuts.to_dict()==dict(included=2100,other_defect=50,conflict_or_mixed=8,**{'electrical_history_under_7.5s':8}),'Selection')
    check((target.query("split=='test' and delta_ms<100").label=='Undercut').sum()==28,'Overlap')
    b=target.query("split=='test' and delta_ms>1500")
    check(len(b)==162 and b.label.eq('Undercut').sum()==1,'Long gap')
    tex=[r'% Insert in a LaTeX document. No extra packages are required.',
        r'\begin{table*}[t]',r'\centering\small',r'\caption{Frame classification on the mixed-weld test set. The scores are means $\pm$ sample standard deviations across three training seeds on one fixed split. Within-weld AUROC uses positive--negative pair counts as weights.}',r'\label{tab:thermal_mixed_v2}',
        r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{lrrrrrr}',r'\hline',
        r'Model & Params (M) & AP & Within-weld AUROC & AUROC & Macro-F1 & Accuracy \\',r'\hline']
    for g in models:
        num=scores[scores.model==g].iloc[0].parameters
        tex.append(g+f' & {num/1e6:.3f} & '+' & '.join(['$'+f'{mean.loc[g,k]:.3f}'+r'\pm'+f'{sd.loc[g,k]:.3f}$' for k in metrics[:5]])+r' \\')
    tex += [r'\hline',r'\end{tabular}',r'\par\smallskip\footnotesize M0 has no additional gate condition. M1 uses four short-window power means. M2 uses four exponentially weighted power histories.',r'\end{table*}']
    (TAB/'05_test_results.tex').write_text('\n'.join(tex)+'\n',encoding='utf8')
    pkgs=['numpy','pandas','scikit-learn','matplotlib','Pillow','PyMuPDF']
    (BASE/'source/requirements.txt').write_text('\n'.join(n+'=='+version(n) for n in pkgs)+'\n',encoding='utf8')
    (BASE/'source/run_info.json').write_text(json.dumps(dict(run=R.relative_to(ROOT).as_posix(),python=sys.version,protocol=cfg),ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':
    extras()
    books()


