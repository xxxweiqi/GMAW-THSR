import json
from pathlib import Path
import subprocess
import pandas as pd
from common import META, REP, HERE, dump

STEPS=['全部帧键','限定 15 缝','时钟与信号','原始索引','主标签','二分类','时间戳唯一','图像核验','有效 ROI','热预热','连续 8 帧']
SPLIT={'train':'训练','val':'验证','test':'测试'}


def read(key):
    return pd.read_csv(META/(key+'.csv'))


def workbook():
    base=Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/node'
    tables=[]

    def add(name,title,df,headers,widths):
        assert len(headers.split())==len(widths)==len(df.columns)
        tables.append(dict(name=name,title=title,headers=headers.split(),widths=widths,
                           values=json.loads(df.to_json(orient='values',force_ascii=False))))
    labels='样本数 正常 咬边 事件覆盖 完整 部分 未覆盖'
    add('窗口长度','15 条焊缝  ·  主间隔上限下的末帧样本与候选事件',read('length_summary'),
        '帧数 '+labels,[12]*8)
    gap=read('gap_summary')
    gap.per_valid_frame=(100*gap.per_valid_frame).round(3)
    add('连续性','8 帧窗口  ·  保留率分母为合格单帧数',gap,'上限(ms) '+labels+' 保留率(%)',[13]*9)
    split=read('split_summary')
    split.role=split.role.map(SPLIT)
    add('五折','8 帧主实验  ·  自然分布，按焊缝分组',split,
        '折次 集合 分组 计划焊缝 实际焊缝 样本数 正常 咬边 覆盖事件 全部事件',[11]*3+[14]*7)
    weld=read('weld_summary')
    cols='seam_id group indexed normal undercut missing other_mixed fallback retry valid L8 L8_positive events covered'.split()
    add('焊缝','完整索引与样本  ·  分组空白表示未入组',weld[cols],
        '焊缝 组别 索引帧 弱正常 纯咬边 缺标签 其他及混合 回退 重检 有效帧 L8 咬边L8 事件 覆盖',[21,9]+[14]*12)
    cols='seam_id fps median_ms p95_ms max_ms gt_150 gt_200 gt_250 gt_300 span_adjustment_ms'.split()
    add('时间','图像间隔  ·  跨度差为电记录减相机时间，单位 ms',weld[cols].round(3),
        '焊缝 FPS 中位数 P95 最大值 >150次数 >200次数 >250次数 >300次数 跨度差',[21]+[15]*9)
    e=read('event_manifest')
    cols='event_id group begin end frames duration_ms interval_ms hits_1 hits_4 hits_8 hits_16 causes_8'.split()
    add('候选事件','连续纯咬边标签  ·  起止为相机时间，命中按末帧计数',e[cols],
        '事件 组别 开始 结束 帧数 跨度(ms) 间隔(ms) L1 L4 L8 L16 L8未命中原因',[28,9,19,19,10,15,15,9,9,9,9,42])
    flow=read('flow')
    flow.step=STEPS
    add('筛选','逐步筛选  ·  损失按首次排除统计',flow,'步骤 保留 本步减少 剩余咬边',[24,18,18,18])
    dump(REP/'tables.json',tables)
    subprocess.run([str(base/'bin/node.exe'),str(HERE/'workbook.mjs'),str(base)],cwd=REP,check=True)
    from openpyxl import load_workbook
    book=load_workbook(REP/'dataset_summary.xlsx',read_only=True)
    for table in tables:
        actual=list(book[table['name']].iter_rows(min_row=4,min_col=2,values_only=True))
        assert list(actual[0])==table['headers']
        for row,ref in zip(actual[1:],table['values'],strict=True):
            assert list(row)==ref,(row,ref)
    book.close()


if __name__=='__main__':
    workbook()
