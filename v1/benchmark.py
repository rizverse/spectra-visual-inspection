import csv
import base64
import json
from pathlib import Path
import cv2 as cv
import numpy as np
if __package__:
    from .panel import inspect, segment, overlay, align
else:
    from panel import inspect, segment, overlay, align


def scene(seed):
    rng = np.random.default_rng(seed)
    h, w = 320, 480
    ref = rng.normal(156, 7, (h,w)).astype('uint8')
    for i in range(25):
        x,y = rng.integers([15,15], [445,285])
        cv.rectangle(ref, (x,y), (x+22,y+15), int(rng.integers(60,120)), -1)
        cv.line(ref, (x+4,y+5), (x+17,y+5), 196, 2)
    for i in range(65):
        center = rng.integers([10,10], [470,310])
        cv.circle(ref, center, 6, 58, -1)
        cv.circle(ref, center, 3, 201, -1)
    truth = np.zeros_like(ref)
    kind = ['clean','scratch','spot'][seed%3]
    x,y = rng.integers([90,75],[380,240])
    if kind == 'scratch':
        cv.polylines(truth, [np.int32([[x-55,y+25],[x,y],[x+65,y-18]])], False, 1, 3)
    elif kind == 'spot':
        cv.ellipse(truth,(x,y),(17,9),35,0,360,1,-1)
    image = ref.copy()
    image[truth>0] = 29
    t = cv.getRotationMatrix2D((240,160), rng.uniform(-5,5), rng.uniform(.98,1.02))
    t[:,2] += rng.uniform(-10,10,2)
    photo = cv.warpAffine(image,t,(w,h),borderMode=cv.BORDER_REFLECT)
    photo = photo*rng.uniform(.8,1.2)+rng.uniform(-20,20)+rng.normal(0,4,ref.shape)
    return ref, np.clip(photo,0,255).astype('uint8'), truth.astype(bool), kind


def encode(im):
    return base64.b64encode(cv.imencode('.png',im)[1]).decode()


def run():
    cv.setNumThreads(1)
    rows, examples = [], []
    for seed in range(100,160):
        ref, photo, truth, kind = scene(seed)
        raw = segment(ref, photo)
        try:
            pred, corrected, valid, n = inspect(ref, photo)
        except ValueError as e:
            raise RuntimeError(f'Alignment rejected seed {seed}') from e
        warped, support, _ = align(ref, photo)
        warped[~support] = ref[~support]
        geometry = segment(ref, warped) & support
        row = dict(seed=seed, kind=kind, inliers=n, overlap=round(valid.mean(),4))
        for key, mask in [('raw',raw), ('geometry',geometry), ('aligned',pred)]:
            for label, pixels in [('tp',mask & truth),('fp',mask & ~truth),('fn',~mask & truth)]:
                row[key+'_'+label] = int(pixels.sum())
        rows.append(row)
        if seed < 103:
            if seed == 100:
                cv.imwrite('reference.png',ref)
                cv.imwrite('photo.png',photo)
            examples.append(dict(**row, images=list(map(encode,[ref,photo,overlay(ref,raw),
                                     overlay(ref,pred),overlay(ref,truth),corrected]))))
    with open('results.csv','w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    metrics = {}
    for key in ('raw','geometry','aligned'):
        tp,fp,fn = [sum(r[key+'_'+k] for r in rows) for k in ('tp','fp','fn')]
        metrics[key] = dict(f1=round(2*tp/(2*tp+fp+fn),4), tp=tp, fp=fp, fn=fn,
            clean_alerts=sum(r[key+'_fp']>0 for r in rows if r['kind']=='clean'))
    print(metrics)
    template = Path('template.html')
    if template.exists():
        Path('report.html').write_text(template.read_text(encoding='utf8').replace(
            'DATA_HERE',json.dumps([metrics,examples])), encoding='utf8')


if __name__ == '__main__':
    run()

