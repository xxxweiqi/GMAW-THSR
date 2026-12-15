"""Contact sheets for adverse lighting and boundary checks, without resampling training files."""
import numpy as np
import cv2
from pathlib import Path
from source import read_csv,save_csv
from roi_pairs import decode,write_image


def sheets(run):
    entries=sorted(read_csv(run/"boxes.csv"),key=lambda r:float(r["confidence"]))
    locations=[]
    cols=10
    per_page=100
    out=run/"contact_sheets"
    for start in range(0,len(entries),per_page):
        tiles=[]
        for i,row in enumerate(entries[start:start+per_page]):
            tile=cv2.resize(decode(run/row["file"]),(144,108),interpolation=cv2.INTER_AREA)
            loc=start+i+1
            cv2.putText(tile,str(loc),(2,104),cv2.FONT_HERSHEY_SIMPLEX,.34,(0,210,255),1,cv2.LINE_AA)
            tiles.append(tile)
            locations.append(dict(index=loc,sample_id=row["sample_id"],confidence=row["confidence"],
                                page=start//per_page+1,row=i//cols+1,col=i%cols+1))
        while len(tiles)%cols:tiles.append(np.zeros_like(tiles[0]))
        sheet=np.vstack([np.hstack(tiles[i:i+cols]) for i in range(0,len(tiles),cols)])
        write_image(out/f"page_{start//per_page+1:02d}.jpg",sheet)
    save_csv(out/"index.csv",locations)


if __name__=="__main__":
    import sys
    sheets(Path(sys.argv[1]))

