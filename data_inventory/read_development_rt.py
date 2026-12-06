"""Read four RT pieces in place and export small contact sheets and XML coordinates."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


OUT = Path(__file__).resolve().parent / "milestone_20261205" / "delivery_v1"
PIECES = {"LC0250125017": ("A1-04","A1-05"), "LC0190125011": ("A1-05","A1-06")}


def read_pieces(root):
    boxes = []
    for seam, pieces in PIECES.items():
        fig, axes = plt.subplots(1,2,figsize=(12,5.4),layout="constrained")
        fig.suptitle(f"{seam} | RT pieces and archived undercut boxes")
        for ax, piece in zip(axes,pieces):
            stem = root/"image"/seam/piece
            xml = stem.with_suffix(".xml")
            path = stem.with_suffix(".tif")
            if not path.is_file():
                path = stem.with_suffix(".png")
            tree = ET.fromstring(xml.read_bytes())
            with Image.open(path) as im:
                w,h = im.size
                if (w,h) != tuple(int(tree.findtext("size/"+v)) for v in ("width","height")):
                    raise ValueError(f"Image dimensions differ from XML for {seam}/{piece}")
                # Preserve the pixel-coordinate system after display downsampling.
                if path.suffix == ".tif":
                    sample=np.asarray(im)[::4,::4]
                    ax.imshow(sample,cmap="gray",vmin=np.percentile(sample,1),vmax=np.percentile(sample,99),
                              extent=(0,w,h,0))
                else:
                    ax.imshow(np.asarray(im.convert("RGB").resize((w//4,h//4))),extent=(0,w,h,0))
            digest=sha256(path.read_bytes()).hexdigest()
            xml_digest=sha256(xml.read_bytes()).hexdigest()
            for i,obj in enumerate(tree.findall("object"),1):
                if obj.findtext("name") != "咬边":
                    continue
                x,y,X,Y=(int(obj.findtext("bndbox/"+key)) for key in ("xmin","ymin","xmax","ymax"))
                if not (0<=x<X<=w and 0<=y<Y<=h):
                    raise ValueError(f"Invalid box #{i} in {xml}")
                ax.add_patch(plt.Rectangle((x,y),X-x,Y-y,fill=False,color="#ff623d",lw=1.5))
                ax.text(x,y-24,f"#{i}",color="#ff623d",fontsize=9)
                boxes.append(dict(seam_id=seam,piece=piece,image_file=path.name,xml_object=i,
                                  xmin=x,ymin=y,xmax=X,ymax=Y,width=w,height=h,
                                  source_image_sha256=digest,xml_sha256=xml_digest))
            ax.set(title=path.name,xlabel="x (px)",ylabel="y (px)")
        fig.savefig(OUT/f"rt_pair_{seam}.png",dpi=135)
        plt.close(fig)
    if not boxes:
        raise ValueError("No archived undercut box in selected pieces")
    with (OUT/"rt_box_pixels.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=boxes[0]);writer.writeheader();writer.writerows(boxes)
    print(f"Done. Read four RT pieces and {len(boxes)} undercut boxes. Results: {OUT}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    read_pieces(parser.parse_args().source)
