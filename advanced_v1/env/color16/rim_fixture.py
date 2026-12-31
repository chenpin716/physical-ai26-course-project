"""V2 independent stack-top checks. Boxes manually marked before detector evaluation.
Run from the course repo root; masks returned by predict are never given annotations.
"""
from pathlib import Path
import json
import cv2
import numpy as np

SOURCE=Path("outputs/setup/v2_scene_smoke")
# Crop coordinates from holdout.png, row-major by round,env.
BOXES=[(219,81,284,112),None,(345,72,407,100),None,None,(237,47,302,75),
       None,(264,78,328,106),(278,76,340,105),None,(176,56,238,83),(288,47,352,75)]


def evaluate(predict):
    report=json.loads((SOURCE/'report.json').read_text())
    ref={(r["round"],r["env"]):r for r in report}
    rows=[]
    for j,box in enumerate(BOXES):
        r,e=divmod(j,4)
        info=ref[r,e]
        assert len(info["stacks"])==int(box is not None) and all(info["stacks_ok"])
        rgb=cv2.cvtColor(cv2.imread(str(SOURCE/f'r{r}_e{e}_front.png')),cv2.COLOR_BGR2RGB)
        assert rgb.shape==(480,640,3)
        roi=np.zeros((480,640),bool)
        roi[210:342,105:540]=True
        masks=list(predict(rgb,roi))
        hits=0
        for mask in masks:
            assert mask.dtype==bool and mask.shape==roi.shape and mask.any()
            if box:
                x0,y0,x1,y1=box
                inside=mask[185+y0:185+y1,80+x0:80+x1].sum()
                if inside>=.9*mask.sum() and inside>=.15*(x1-x0)*(y1-y0):
                    hits=1
        rows.append(dict(round=r,env=e,stack=int(bool(box)),hit=hits,extra=len(masks)-hits))
    return dict(frames=rows,stacks=sum(x['stack'] for x in rows),hits=sum(x['hit'] for x in rows),
                extra=sum(x['extra'] for x in rows))

