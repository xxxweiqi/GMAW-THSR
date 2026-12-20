"""Per-seam audit on actual sampled image pairs, before resizing."""
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import numpy as np
import pandas as pd
from common import META, SEQ, REP, CFG, save


def check(row):
    record=dict(seam_id=row.seam_id,name=row.name,frame_id=row.frame_id)
    for key,p in [('raw',row.raw_path),('crop',row.frame_path)]:
        with Image.open(p) as im:
            record[key+'_mode']=im.mode
            record[key+'_encoding']=im.format
            diff=np.ptp(np.asarray(im.convert('RGB')),axis=2)
            record[key+'_max_channel_diff']=int(diff.max())
            record[key+'_non_gray_pixels']=int(np.count_nonzero(diff))
    return record


def audit_gray():
    f=pd.read_csv(META/'frame_manifest.csv',low_memory=False)
    samples=pd.read_csv(SEQ/'sequence_L08.csv')
    # One deterministic random window per participating weld.
    selected=samples.groupby('seam_id').sample(n=1,random_state=CFG['seed'])
    ids=selected.anchor.to_numpy()[:,None]+np.arange(-7,1)
    with ThreadPoolExecutor(4) as pool:
        result=pd.DataFrame(pool.map(check,f.iloc[ids.ravel()].itertuples()))
    save(result,REP/'grayscale_check.csv')
    return result


if __name__=='__main__':
    print(audit_gray().filter(like='non_gray_pixels').sum())
