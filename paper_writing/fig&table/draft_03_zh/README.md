# draft_03_zh 中文图件与复现说明

在 paper_writing 或源码包解压根目录运行以下命令。使用 Windows 的 Arial 和等线（DengXian），以及支持中文的 XeLaTeX 和 BibTeX。请保留含 & 的路径两侧的引号。

```powershell
python -m pip install -r "fig&table/draft_03_zh/requirements.txt"
python "fig&table/draft_03_zh/figures.py"
xelatex draft_03_zh.tex
bibtex draft_03_zh
xelatex draft_03_zh.tex
xelatex draft_03_zh.tex
```

- source 保存英文稿相同的绘图数据快照。重绘无需原始工业档案、模型训练或英文图件。extract.py、collect_extra.py、pairs.py 仅供追溯项目数据提取流程，依赖原项目文件，无需在重绘时单独运行。
- figures.py 为总入口，调用 analyse.py 生成 tables 中的统计表，联同 extra.py 和 event_case.py 绘制 12 张图。nature_style.py 管理字体、尺寸和导出检查。
- pdf 用于正文，svg 保留可编辑文字，png 用于预览。重绘将更新本目录同名图件。若手动修改 SVG，请先另存副本，并将修改结果导出为正文引用的 PDF。
- T0.tex 至 T3.tex 为独立维护的中文表格。check.png、pages.png、references.png 及 audit.txt 为交付时的预览和检查记录，不随重绘更新。
- 图号、模型代号、数学符号、标准缩写和单位沿用英文稿。中文标签按原画布尺寸调整位置。
