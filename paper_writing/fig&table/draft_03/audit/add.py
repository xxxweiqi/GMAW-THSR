from pathlib import Path
p=Path('paper_writing')
d=Path(__file__).resolve().parents[1]
a=d/'event_case.py'
x=a.read_text(encoding='utf-8-sig')
if '# class table' not in x:
    a.write_text(x+"""
# class table
import runpy
runpy.run_path('tables.py')['table'](0,'lrrrrrr','Partition & Train N & Train U & Val. N & Val. U & Test N & Test U',rows)
""",encoding='utf8')
t=p/'draft_03.tex'
x=t.read_text(encoding='utf8')
x=x.replace('We used mixed-precision',r'''\dataTable{0}{\textbf{Class counts by partition.} N denotes weak normal and U undercut. Each row covers the same 1,172 normal and 928 undercut frames. V3 validation and test welds differ within every fold.}
We used mixed-precision''').replace('The extra positive calls therefore came with more false-positive frames.','The operating-point trade-off is visible in Fig.~\\ref{f6}.')
x=x.replace(r'\subsection{What the thermal hypothesis predicts}',r'''\subsection{How one candidate can generate several alarms}
A separate image-only validation example illustrates the matching problem (Fig.~\ref{f12}). On weld LC0190125011, the nominal radiographic interval C029 extended from 1,265.920 to 1,270.863\,mm. Six sampled cells covered 3.102\,mm of its 4.943\,mm extent. Five scores exceeded 0.5. Gaps in support and one subthreshold score split them into four alarms. The longest alarm covered 1.027\,mm, giving a visible-support IoU of 0.331. It matched the candidate, leaving three unmatched alarms. This example demonstrates the counting rule under incomplete sampling. It cannot establish the number of separate physical grooves.
\art{12}{\textbf{Partial sampling fragments an alarm on a single candidate.} \textbf{a}, Image scores on six cells, with the decision threshold dashed. \textbf{b}, Nominal radiographic (RT) interval, evaluated cells and one-to-one matches. FP denotes unmatched alarms under the stated rule. White gaps contain no scored support. Distances use the archived nominal position mapping.}

\subsection{What the thermal hypothesis predicts}''')
x=x.replace(r'\bibliographystyle',r'\clearpage'+'\n'+r'\bibliographystyle')
x=x.replace('Earlier power distinguished some similar observations, but its benefit did not transfer consistently to new welds.','Pairs with more distant power histories differed in label more often, but the ranking gain did not transfer to new welds.')
x=x.replace('The initial event study selected','The initial event study selected').replace('The loss trajectories diverged early.',r'The loss trajectories diverged early (Fig.~\ref{f5}).').replace('At epoch 11, E6 detected',r'At epoch 11, E6 detected').replace('The E6 replay and V3 test matrices',r'The E6 replay (Fig.~\ref{f11}) and V3 test matrices')
x=x.replace('The exponential contribution declines',r'As shown in Fig.~\ref{f1}, the exponential contribution declines').replace('V3 used five rotations',r'V3 used five rotations (Fig.~\ref{f3}, Table~\ref{t0})')
x=x.replace(r'In the parallel pyramid branch',r'In the parallel pyramid branch')
t.write_text(x,encoding='utf8')

