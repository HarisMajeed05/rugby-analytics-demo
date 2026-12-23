"""Do the stock model and ours miss different balls?  usage: ball_union.py <tag>"""
# the .pkl files read here are this pipeline's own intermediate outputs
import sys, glob, pickle, numpy as np, cv2
sys.path.insert(0, "work/v2"); import events
from ultralytics import YOLO
D = pickle.load(open(f"work/v3/ball_{sys.argv[1]}.pkl", "rb"))["passages"]
model = YOLO("models/yolo26x.pt"); XS, YS = (0, 640, 1280), (0, 440); off = [(x, y) for y in YS for x in XS]
T = ours = stock = both = 0; store = {}
for shot in events.SHOTS:
    n = shot["dir"]; S = pickle.load(open(f"work/v2/{n}_prep.pkl", "rb")); first = shot["play"][0] - 1
    fs = sorted(glob.glob(f"work/v2/{n}/*.jpg"))
    for i, q in S["ball"].items():
        if q.get("px") is None: continue
        im = cv2.imread(fs[i]); T += 1
        near = lambda x, y: np.hypot(x - q["px"][0], y - q["px"][1]) < 25
        a = any(near(c[0], c[1]) for c in D[n]["cands"][i - first]); b = False
        for (x, y), r in zip(off, model.predict([im[y:y + 640, x:x + 640] for x, y in off], imgsz=1280, classes=[32], conf=0.05, verbose=False)):
            for bx in r.boxes.xyxy.cpu().numpy():
                b |= near(x + (bx[0] + bx[2]) / 2, y + (bx[1] + bx[3]) / 2)
        ours += a; stock += bool(b); both += bool(a or b)
print(f"marked {T}: ours {100 * ours / T:.0f}%  stock {100 * stock / T:.0f}%  either {100 * both / T:.0f}%")
