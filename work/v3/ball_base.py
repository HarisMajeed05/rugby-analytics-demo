"""Baseline: stock YOLO26x 'sports ball' class on overlapping tiles, scored against the hand-marked ball positions."""
# the .pkl files read here are this pipeline's own intermediate outputs
import pickle, sys, numpy as np, cv2
from ultralytics import YOLO
sys.path.insert(0, "work/v2"); import events

model = YOLO("models/yolo26x.pt")
XS, YS = (0, 640, 1280), (0, 440)          # 640x640 tiles covering 1920x1080

def detect(im, conf=0.05):
    tiles = [im[y:y + 640, x:x + 640] for y in YS for x in XS]
    out = []
    for (x, y), r in zip([(x, y) for y in YS for x in XS], model.predict(tiles, imgsz=1280, classes=[32], conf=conf, verbose=False)):
        for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            out.append((float(x + (b[0] + b[2]) / 2), float(y + (b[1] + b[3]) / 2), float(c)))
    return out

if __name__ == "__main__":
    found, false_top, total = [], 0, 0
    for shot in events.SHOTS:
        S = pickle.load(open(f"work/v2/{shot['dir']}_prep.pkl", "rb"))
        for i, q in sorted(S["ball"].items()):
            if q.get("px") is None: continue
            d = detect(cv2.imread(S["fs"][i])); total += 1
            hit = [c for x, y, c in d if np.hypot(x - q["px"][0], y - q["px"][1]) < 20]
            found.append(max(hit, default=0))
            if d and np.hypot(*(np.array(max(d, key=lambda t: t[2])[:2]) - q["px"])) >= 20: false_top += 1
    found = np.array(found)
    print("frames with a hand-marked ball:", total)
    for t in (0.05, 0.15, 0.3):
        print(f"  found at confidence >= {t}: {100 * (found >= t).mean():.0f}%")
    print(f"  frames where the most confident 'ball' is something else: {100 * false_top / total:.0f}%")
