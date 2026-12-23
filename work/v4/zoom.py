"""Run the ball detectors on each player's enlarged crop. Cached; then compared with the classifier on the 315 carried frames."""
# the .pkl files read here are this pipeline's own intermediate outputs
import sys, os, glob, pickle, numpy as np, cv2
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); sys.path.insert(0, "work/v4")
import events, holder
from carrier_eval import truth
from mine import crop, iou
from ultralytics import YOLO

NETS = {"ours": (YOLO("work/v3/runs/m2/weights/best.pt"), None), "stock": (YOLO("models/yolo26x.pt"), [32])}
T = truth(); R = {}
for shot in events.SHOTS:
    n, (a, b) = shot["dir"], shot["play"]; D = pickle.load(open(f"work/v3/{n}_ppl.pkl", "rb"))
    S = holder.scores(n, D["ppl"], a - 1, b - a + 1); fs = sorted(glob.glob(f"work/v2/{n}/*.jpg"))
    for t in sorted(T[n]):
        im = cv2.imread(fs[a - 1 + t])
        crops = [cv2.resize(crop(im, r[2]), (320, 320), interpolation=cv2.INTER_CUBIC) for r in S[t]]
        row = {"truth": [iou(r[2], T[n][t]) for r in S[t]], "cls": [r[3] for r in S[t]]}
        for key, (net, cls) in NETS.items():
            for size in (320, 640, 960):
                res = net.predict(crops, imgsz=size, conf=0.01, classes=cls, verbose=False)
                row[f"{key}{size}"] = [float(r.boxes.conf.max()) if len(r.boxes) else 0.0 for r in res]
        R[n, t] = row
pickle.dump(R, open("work/v4/zoom.pkl", "wb"))

keys = [k for k in next(iter(R.values())) if k != "truth"]


def rank1(score):
    """share of carried frames where the top-scored player is the carrier"""
    out = {}
    for (n, t), row in R.items():
        s = score(row); j = int(np.argmax(s))
        out.setdefault(n, []).append(row["truth"][j] > 0.4)
    return 100 * np.mean([v for l in out.values() for v in l]), {n: int(sum(v)) for n, v in out.items()}


for k in keys: print(f"{k:10s} carrier ranked first on %.0f%%" % rank1(lambda r: r[k])[0], rank1(lambda r: r[k])[1])
for k in keys[1:]:
    print(f"cls + {k:10s} %.0f%%" % rank1(lambda r: np.array(r["cls"]) + np.array(r[k]))[0])
