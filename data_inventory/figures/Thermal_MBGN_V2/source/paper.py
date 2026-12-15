"""Create the manuscript figure gallery and editable LaTeX snippets."""
from pathlib import Path
BASE=Path(__file__).absolute().parents[1]
spec=[
('01_dataset','Frame selection and class composition.',
'The candidate list contained 2,166 frames. Filtering retained 1,172 normal and 928 undercut frames from 15 welds. A label-stratified random split assigned 1,303 frames to training, 427 to validation and 370 to testing. Every weld is represented in all three sets. The stacked bars in panel (c) show proportions, with counts printed inside.'),
('02_inputs','Paired inputs from one weld.',
r'For each class, we selected the middle frame in chronological order among training examples from weld LC0250125018. Boxes show the detected region and its 50-pixel expansion in the source image. Each electrical channel contains 10,000 samples at 100 kHz. Zero denotes the estimated frame time obtained by linear scaling of the camera time span to the signal duration. The power estimates use data preceding the short window.'),
('03_architecture','Thermal-MBGN for frame classification.',
r'Two projected signal tokens query the visual features from stages 3 and 4 of ResNet-18. The model combines a two-scale fusion vector with the average gated signal representation. M0 omits the conditioning branch. M1 supplies four consecutive 25 ms power averages from the short window. M2 uses four exponential power histories evaluated at the start of that window. M1 and M2 have identical parameter counts.'),
('04_learning','Learning curves and checkpoint selection.',
'Each line represents a training seed on the same split. Symbols mark the lowest weighted validation loss. The selected checkpoints span epochs 3--5. Training stopped at epoch 12 or 13 under a minimum of 12 epochs and a patience of eight. Validation average precision (AP) is shown for comparison.'),
('05_comparison','Test performance and paired differences.',
'Error bars denote sample standard deviations over three training seeds. AP treats undercut as positive. Within-weld AUROC weights each eligible weld by its number of positive--negative pairs. The lower panel compares runs with the same seed. M2 improved AP over M1 for all three seeds. The direction of the Macro-F1 difference varied by seed.'),
('06_diagnostics','Threshold-dependent and ranking performance.',
r'The first two rows show receiver operating characteristic and precision--recall curves. Each marker uses the threshold maximizing validation Macro-F1 for that run. The horizontal reference is the test prevalence (163/370). Confusion matrices report class-conditional percentages averaged across the three runs per model.'),
('07_by_weld','Test performance of M2 by weld.',
'Counts refer to test frames. Points and horizontal ranges show the mean and full range of AUROC over three seeds. Recall and false positive rate (FPR) use the threshold selected for each run. Three welds have no positive test frames. Their AUROC and recall are undefined. This split evaluates frames from welds observed during training.'),
('08_overlap','Sensitivity to temporal proximity.',
'The time gap is the absolute difference between the end of each test window and the nearest training window end on the same weld. Removing the 28 overlapping windows removes only positive frames. Panel (b) reuses all trained models and thresholds. Class prevalence also changes, limiting attribution of the score changes to overlap alone.'),
('09_thermal','Correlation of the four historical power channels.',
r'Pearson correlations use training frames before and after subtracting the corresponding weld mean from each channel. Panel (c) reports one minus the ratio of within-weld to total sums of squares. Between-weld differences account for 87.3--91.9\% of the variation. The power channels are proxies for thermal history. No temperatures were measured for this analysis.')]
header=r"""% Compile from the Thermal_MBGN_V2 directory with pdflatex Paper_figures.tex
\documentclass[10pt,a4paper]{article}
\usepackage[paperwidth=210mm,paperheight=209mm,margin=13mm]{geometry}
\usepackage{graphicx}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{hyperref}
\hypersetup{hidelinks,pdftitle={Thermal-MBGN V2 | Figures and table}}
\setlength{\parindent}{0pt}
\setlength{\footskip}{8mm}
\begin{document}
"""
items=[]
for name,title,caption in spec:
    items.append(r"""\begin{figure*}[p]
\centering
\includegraphics[width=\textwidth]{EN/"""+name+r""".pdf}
\caption{\textbf{"""+title+'} '+caption+r"""}
\label{fig:thermal_"""+name+r"""}
\end{figure*}""")
(BASE/'figure_snippets.tex').write_text('\n\n'.join(items)+'\n',encoding='utf-8')
(BASE/'Paper_figures.tex').write_text(header+'\n\\clearpage\n'.join(items)+'\n'+r"""\clearpage
\input{tables/05_test_results.tex}
\input{tables/05_runs.tex}
\end{document}
""",encoding='utf8')



import csv
with (BASE/'tables/05_runs.csv').open(encoding='utf-8-sig') as f:
    rows=list(csv.DictReader(f))
parts=[r"""\begin{table*}[t]
\centering\small
\caption{Training runs and test metrics. The selected epoch minimizes validation loss. The threshold maximizes validation Macro-F1 at that checkpoint.}
\label{tab:thermal_run_details}
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lrrrrrrrrr}
\hline
Model & Seed & Epochs & Selected & Threshold & AP & AUROC & Macro-F1 & Precision & Recall \\
\hline"""]
for i,row in enumerate(rows):
    if i in (3,6):parts.append(r'\hline')
    parts.append(' & '.join([row[k] for k in ['model','seed','epochs','selected']]+
        [f'{float(row[k]):.4f}' for k in ['threshold','ap','auc','macro_f1','precision','recall']])+r' \\')
parts.append(r"""\hline
\end{tabular}
\end{table*}
\begin{table*}[t]
\centering\small
\caption{Training protocol shared by the three models.}
\label{tab:thermal_settings}
\begin{tabular}{lp{115mm}}
\hline
Setting & Value \\
\hline
Target & Frame-level classification with undercut as the positive class \\
Split & Pooled frames stratified by class, split seed 42 \\
Visual input & Native crop resized proportionally to a 224-pixel long side \\
Electrical input & Two channels at 100 kHz over the preceding 100 ms \\
Initialization & ImageNet weights for ResNet-18, frozen stem and first two stages \\
Loss & Binary cross-entropy with positive weight $727/576$ \\
Optimizer & AdamW, weight decay $10^{-3}$, batch size 16, mixed precision \\
Peak learning rates & $3\times10^{-5}$ for trainable visual layers and $2\times10^{-4}$ elsewhere \\
Schedule & Three warm-up epochs followed by cosine decay over the planned schedule \\
Early stopping & Minimum 12 epochs, maximum 40 epochs, patience 8 epochs \\
\hline
\end{tabular}
\end{table*}""")
(BASE/'tables/05_runs.tex').write_text('\n'.join(parts)+'\n',encoding='utf-8')

