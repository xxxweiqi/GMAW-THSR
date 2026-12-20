from pathlib import Path
import re
p=Path('paper_writing')
d=Path(__file__).resolve().parent
a=(d/'before.tex').read_text(encoding='utf-8-sig').splitlines()
def take(i,j=None):return '\n'.join(a[i-1:j or i])
t=(p/'paper_template.tex').read_text(encoding='utf-8-sig')
def chunk(i,j):return t[t.index(i):t.index(j,t.index(i)+1)]
s=t[:t.index('% The first')]+r'''\usepackage{graphicx,booktabs,amsmath,amssymb,caption,tabularx}
\usepackage[hidelinks]{hyperref}
\captionsetup{hypcap=false,font=small,labelfont=bf,justification=raggedright,singlelinecheck=false}
\setlength\emergencystretch{2em}
\setlength{\parskip}{2pt}
\raggedbottom
\newcommand{\art}[2]{\par\medskip\noindent\begin{minipage}{\linewidth}
\makebox[\linewidth][c]{\includegraphics[width=180mm]{fig&table/draft_03/pdf/Fig#1.pdf}}
\captionof{figure}{#2}\label{f#1}\end{minipage}\par\medskip}
\newcommand{\dataTable}[2]{\par\medskip\noindent\begin{minipage}{\linewidth}
\captionof{table}{#2}\label{t#1}\small\setlength{\tabcolsep}{3pt}\centering\input{fig&table/draft_03/T#1.tex}\end{minipage}\par\medskip}
'''+chunk(r'\title{','[State')+r'''A molten pool is observed before the weld edge solidifies. We asked whether earlier electrical power helps distinguish undercut from normal segments when the present image and waveform are similar. We paired 2,100 images from 15 gas metal arc welds with current and voltage using the endpoints of each recording. Replacing four short-window power means with four exponential histories raised mean average precision from 0.6340 to 0.6596 on additional frames from known welds. On held-out welds it fell from 0.5346 to 0.5238. The history model detected 22 more positive frames at the cost of 57 additional false positives. In a separate event experiment on three held-out welds, the full model recovered 66.7\% of 16 observable label runs and produced 55 unmatched alarms per run on average. Sparse coverage and unverified spatial registration preclude a continuous-weld false-alarm estimate. Earlier power distinguished some similar observations, but its benefit did not transfer consistently to new welds.
'''+chunk(r'\end{abstract}',r'\section{Introduction}')
def add(*args):
    global s
    s+='\n\n'+'\n\n'.join(args)+'\n'
add(take(29,30),r'''Shielding-gas experiments link undercut to changes in droplet impact and arc force even at fixed nominal current, voltage and travel speed~\cite{zong2016}. Optical temperature sensing provides an independent way to probe thermal conditions~\cite{yu2025}. A production monitor based on existing current and voltage channels would avoid an additional sensor, provided their history retains information about local solidification.''',take(32,34),r'''Multi-scale video features can also represent changes in pool appearance~\cite{shi2024}. Here we separate the single-image power comparison from a sequence experiment in which both modalities have temporal context. We ask three questions. How often do similar observations carry different labels? Does earlier power improve ranking within unseen welds? Which failures can be traced to the model, the temporal pairing or the definition of an event?''',take(36))
add(r'''\section{Data and Event Annotation}
\subsection{Welding Conditions and Data Acquisition}
The source study describes industrial fillet welding of Q345R steel with 1.6\,mm ER70S-6 wire and an 80\% Ar--20\% CO$_2$ shielding mixture~\cite{zhao2026}. A pool camera recorded $1280\times1024$ images at nominally 8\,Hz. Current and voltage were acquired at 100\,kHz per channel. These are source-study specifications. We used recorded image times because frame spacing varied, and we could not verify every process setting weld by weld.''',take(143,145),r'''\subsection{Undercut Intervals and Evaluated Weld Length}
Three annotation units enter the analysis. A radiographic observation refers to a position interval, an image label to one acquisition time and a candidate event to a contiguous run of positive labels. Their counts depend on different inclusion rules.''',take(77),take(192,194),r'''Only a pure undercut entry, including duplicate mentions of undercut alone, qualified as positive. Normal entries served as weak negatives. Missing, other and mixed labels interrupted eligible sequences. No unobserved gap was added to the evaluated support. In the sparse event study, we summed the union of nominal sampled intervals on each test weld, obtaining 0.12551\,m across three welds. This covered only part of the recorded bead.''')
add(r'''\section{Methods}
\subsection{Multiscale Thermal History}
We asked whether a filtered record of earlier energy input changes the decision made from the current pool image. Let $b_i$ be the exclusive electrical endpoint for image $i$ and $a_i=b_i-10{,}000$. At $f_s=100{,}000$\,Hz the interval $[a_i,b_i)$ spans 100\,ms.''',take(155,160),r'''Expanding the recurrence shows how the model retains earlier samples. With $m=a_i-1$, the effective input and the short-window control are
\begin{align}
q^{(2)}_{i,\tau}&=\alpha_\tau^m P_0+(1-\alpha_\tau)\sum_{r=0}^{m-1}\alpha_\tau^r P_{m-r},\\
q^{(1)}_{i,j}&=\frac1{2500}\sum_{k=a_i+2500j}^{a_i+2500(j+1)-1} I_k U_k,\qquad j=0,1,2,3.
\end{align}
The exponential contribution declines to $1/e$ of its starting value after one time constant. At 7.5\,s the longest filter retains at most about 0.67\% of its initial value. The four-vector sent to the gate is
\[
 \widetilde q_{i,j}=(q_{i,j}/P_{\rm ref}-\mu_{j,\rm train})/\sigma_{j,\rm train},
 \qquad P_{\rm ref}=12{,}000\ {\rm W}.
\]
Here the mean and standard deviation refer to scaled training inputs. This power average has no temperature calibration. A distinct control (M3) averages earlier power over a rectangular interval of length $\tau$ immediately before $a_i$.
\art{6}{\textbf{Earlier power and the short waveform have disjoint support.} \textbf{a}, M1 subdivides the last 100\,ms. M2 uses all preceding samples. The schematic compresses the earlier interval. \textbf{b}, Analytical relative weights $\exp(-u/\tau)$ versus sample age $u$, normalized to one at the window boundary. These curves describe filters, not measured temperatures.}''')
add(r'\subsection{Causal Spatiotemporal Registration}',take(148,153),take(199),r'''The causal restriction applies to the input relative to the estimated frame time. For a camera-to-torch offset $d$ and a formation delay $\delta$, the candidate location would be $x(\widehat t_i+\delta)+d$. Even at constant speed, a timing error $\Delta t$ gives a position error $v\Delta t$. The earlier model used a nominal positional uncertainty of 0.5\,mm. At 4\,mm\,s$^{-1}$, this equals 125\,ms of travel, comparable to one nominal frame interval. This conversion illustrates sensitivity and supplies no measured delay. The earlier study used soft boundary targets. The paired V3 analysis retained the archived binary labels.''',r'\subsection{Multimodal Fusion and Event Detection}',take(163).replace('A bidirectional feature pyramid combines the last two stages.',r'A bidirectional feature pyramid~\cite{tan2020} combines pooled visual and electrical features at two scales.'),take(166,171).replace('network $h$',r'network $h$').replace('power vector $q$','standardized power vector $q=\\widetilde q_i$'),r'''In the parallel pyramid branch, $p_3$ and $p_4$ fuse same-scale signal and spatially averaged visual tokens. Let $\mathcal W$ denote a learned sum with non-negative weights divided by their sum plus $10^{-4}$. The implemented path uses
\[
 t_3=\mathcal W_1(p_3,L_u p_4),\quad b_4=\mathcal W_2(p_4,L_d t_3,p_4),\quad F=t_3+b_4 .
\]
Here $L_u,L_d$ are learned projections. The two $p_4$ terms have separate weights. Power history enters the gate alone (Fig.~\ref{fig:overview}).
\art{7}{\label{fig:overview}\textbf{Thermal-MBGN architecture for M1 and M2.} \textbf{a}, Encoders produce visual tokens at $N$ spatial positions and two signal tokens. \textbf{b}, The feature pyramid and attention gate operate in parallel. The projected power vector $h$ shifts the attention output before the sigmoid. Multiplication is elementwise and the mean runs over the two signal tokens.}''',take(196))
add(r'''\section{Experimental Design}
\subsection{Weld-Level Splits and Evaluation Metrics}''',take(174),r'''\art{8}{\textbf{Weld membership and partition sizes.} \textbf{a}, Each row identifies one industrial weld. V3 assigns nine welds to training, three to validation and three to testing in every fold. \textbf{b}, Frame counts in partition order. V2 shares weld identities across partitions. V3 rotates whole welds, with each weld tested once.}''',take(176,183),r'''Range-based evaluation distinguishes detection of a labelled interval from classification of its individual samples~\cite{tatbul2018}. On visible support $S$, predicted interval $A$ and reference interval $B$ have overlap
\[
 J_S(A,B)=\frac{|A\cap B\cap S|}{|(A\cup B)\cap S|}.
\]
One-to-one matching prevents multiple alarms on a single event from increasing the number of true positives.''',take(201,206),r'''\subsection{Baseline and Ablation Studies}
The primary paired contrast replaces M1 with M2 at equal model capacity. The initial event models form a separate set of comparisons. B0 uses short-window fusion, B1 extends the electrical context, B2 adds power features and B3 uses a thermal filter. A1, A2 and A3 remove heat, alignment and auxiliary supervision from the full configuration, respectively. We also evaluated a linear reference. These controls test implementation choices under nominal registration.''',take(92,94),take(185,188).replace(r'\subsection{Pair similarity and sensitivity analyses}',r'\paragraph{Pair similarity and sensitivity analyses.}'))
add(r'\section{Results and Discussion}',take(40,47),r'''\subsection{Early validation minima and the cost of extra positive calls}
The loss trajectories diverged early. Across five folds the mean M2 training loss fell from 0.783 to 0.026, while validation loss rose from 0.779 to 3.744. For both models, validation loss selected epochs 2, 1, 1, 2 and 4 in folds 1 to 5, respectively. We used those checkpoints for inference.
\art{9}{\textbf{Training continued after the best validation epoch.} Curves show five-fold means of \textbf{a}, training weighted binary cross-entropy (BCE), \textbf{b}, validation BCE and \textbf{c}, validation average precision. Shading spans the minimum and maximum across the five folds at each epoch. The loss axes differ.}
\art{10}{\textbf{Validation and held-out frame decisions in V3.} \textbf{a,b}, Validation predictions for M1 and M2. \textbf{c,d}, Test predictions at the corresponding validation-selected thresholds. Rows are observed classes and columns predicted classes. Each cell gives the count and row percentage. N denotes weak normal and U undercut. Each panel covers 2,100 frames once in its respective role.}
At the test operating points, recall increased from 64.8\% to 67.1\% and the false-positive fraction among weak negatives rose from 45.7\% to 50.6\%. Precision fell from 52.9\% to 51.2\%. Validation panels share the data used to choose thresholds. Only the test panels assess decisions on welds excluded from both fitting and threshold selection.''',take(50,59),take(62,73),take(76),take(79,87),take(91),r'''Of 16 observable events, the full model matched 12, 14 and 6 at seeds 17, 42 and 73. It missed 4, 2 and 10 respectively, with 45, 72 and 48 unmatched alarms. Under identical nominal support, B2 achieved higher mean recall with fewer unmatched alarms than the full model. The comparison has only two positive test welds.''',take(96,104).replace('Revised F1 uses the adjacency rule. The last column counts unmatched original segments per run.', 'AP is frame average precision. Adj. F1 uses the adjacency rule. FP counts unmatched segments and FP/m uses the nominal sampled length.'),take(108,117),r'''\art{11}{\textbf{Training and validation decisions diverge in E6.} \textbf{a,b}, Epoch 1 on 1,688 training and 422 validation windows. \textbf{c,d}, The same samples at epoch 11. Each panel uses a fixed 0.5 threshold and frozen checkpoint replay. Rows are observed classes, columns predicted classes, with counts and row percentages.}
At epoch 11, E6 detected 503 of 562 training positives without a false positive and missed all 141 validation positives. This complete loss of validation sensitivity at 0.5 coexisted with high training AP. The E6 replay and V3 test matrices describe separate networks, sampling rules and thresholds.''',take(121,135))
add(r'\section{Conclusions}',take(138),r'''The paired observations indicate where thermal information might help, while the perturbations show how little the present gate depends on exact temporal pairing. A decisive comparison would retain the short-window features, add electrical or visual history independently and calibrate the mapping to the finished bead before evaluating a new weld.''',r'\paragraph{Data and code availability.} '+take(209),t[t.index(r'\bibliographystyle'):])
order=[6,7,8,1,9,10,2,3,4,5,11]
s=re.sub(r'(\\art\{|\\ref\{f)(\d+)\}',lambda m:m[1]+str(order.index(int(m[2]))+1)+'}',s)
s=s.replace(r'\label{f#1}',r'\label{f#1}').replace('a projection','a projection')
(p/'draft_03.tex').write_text(s,encoding='utf8')

