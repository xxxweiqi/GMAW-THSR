from pathlib import Path
import re,zipfile,fitz,subprocess,tempfile,sys
p=Path('paper_writing')
d=p/'fig&table/draft_03'
t=(p/'draft_03.tex').read_text(encoding='utf8')
a=(p/'paper_template.tex').read_text(encoding='utf8')
for match in re.findall(r'\\(?:sub)?section\{.*?\}',a):assert match in t
assert re.findall(r'\\art\{(\d+)',t)==[str(i) for i in range(1,13)]
r=(d/'README.md').read_text(encoding='utf-8-sig')
if '## 选图决策与核查' in r:
    r=r[:r.index('## 选图决策与核查')]+'''## 模板重排版 · 图表索引

正文按 paper_template.tex 的六个一级标题和七个方法、数据与实验设计子标题组织。图件本身宽 180 mm，置于 A4 宽度中央。正文页边距 25 mm。采用英文，署名和单位取自模板。全部图文均从本目录快照复现。使用原仓库重新收集训练日志及 E6 回放时，先运行 collect_extra.py。figures.py 自动运行 extra.py、event_case.py、tables.py 和 analyse.py。部分源表为现有实验结果快照，不依赖在线数据库。文件名 Fig1 至 Fig12 对应正文顺序。T0 至 T3 分别对应表 1 至表 4。

|图|证据、单位与绘制方式|
|---|---|
|1|M1 四个 25 ms 窗口与 M2 历史状态的时间支持示意、指数核解析曲线。核曲线不是温度测量。|
|2|根据 mbgn_real/thermal_mbgn/model.py 的 forward 及 BiFPN 实现绘制，单独展示历史条件与特征金字塔。|
|3|splits.csv 和 weld_key.csv 的焊缝角色矩阵及分区总数，明细见 tables/class_counts.csv。|
|4|主结果。V2 三种子、V3 五折全部配对，按各自协议计算平均差。|
|5|V3 十份 history.csv，五折均值和最小至最大范围。不同 BCE 坐标轴已在图注说明。|
|6|V3 M1/M2 分别汇总验证与折外测试，均按每折验证阈值。表内记录 2,100 帧每阶段各一次。没有伪造训练集逐帧预测。|
|7|相似帧对的逐缝分组差异及时间间隔敏感性。|
|8|V3 折内总体与同缝、异缝 AUROC，三条单类缝保留 NA。|
|9|单缝亮度和功率的偏移扫描，与冻结模型历史置换分开展示。|
|10|序列长度、间隔门限与事件覆盖，另列混合验证报警。|
|11|E6 R0 训练/验证第 1、11 轮固定权重回放。0.5 阈值。两套矩阵均以真实类为行、预测类为列。tables/confusion.csv 保留原始计数。|
|12|data_inventory/milestone_20261205/delivery_v1/industrial_validation_case.csv 和 industrial_validation_check.json 中的实际影像侧案例，位置是名义值。|

色盲友好蓝圆和朱红菱形编码 M1/M2。混淆矩阵统一按行比例使用蓝色单向色阶及文字双重编码。纸面 Arial 6.5–7 pt，面板字母 8.5 pt，PDF 嵌入字体和 SVG 文字由脚本断言。12 张图单独 PNG 供查验。审计结果见 audit.txt。图表来自既有记录，未训练新模型。导出应遵守工业数据授权。

'''+r[r.index('## 对应原件'):]
    r=r.replace('表 2 和图 4a','表 3 和图 9a').replace('图 1、3、4b 和表 1','图 4、8、9b 和表 2').replace('图 2 新增','图 7 新增').replace('图 5 与表 3','图 10 与表 4')
    (d/'README.md').write_text(r,encoding='utf8')
from PIL import Image
a=Image.new('RGB',(1500,6*415),'#eeeeee')
for i in range(12):
    z=Image.open(d/f'png/Fig{i+1}.png')
    a.paste(z.resize((742,int(742*z.height/z.width))),(i%2*750,i//2*415))
a.save(d/'check.png')
dest=p/'draft_03_source.zip'
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
    for f in [p/f'draft_03.{k}' for k in ('tex','bib','bbl','pdf')]+list(d.rglob('*')):
        if f.is_file() and '__pycache__' not in f.parts and not (f.parent.name=='audit' and f.suffix in ['.py','.tex']):
            z.write(f,f.relative_to(p))
with tempfile.TemporaryDirectory() as td:
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        z.extractall(td)
    for cmd in [[sys.executable,'fig&table/draft_03/figures.py'],['xelatex','-halt-on-error','-interaction=nonstopmode','draft_03.tex'],['bibtex','draft_03'],['xelatex','-halt-on-error','-interaction=nonstopmode','draft_03.tex'],['xelatex','-halt-on-error','-interaction=nonstopmode','draft_03.tex']]:
        q=subprocess.run(cmd,cwd=td,capture_output=True)
        assert q.returncode==0,q.stdout[-650:]+q.stderr[-450:]
    doc=fitz.open(Path(td)/'draft_03.pdf')
    text=''.join(page.get_text() for page in doc)
    assert '??' not in text and len(doc)==19
    assert all((Path(td)/'fig&table/draft_03'/('T%d.tex'%i)).read_bytes()==(d/('T%d.tex'%i)).read_bytes() for i in range(4))
    print(len(doc),text.count('Figure '),dest.stat().st_size, 'verified')
    doc.close()

