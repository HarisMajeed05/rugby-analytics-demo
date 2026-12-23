import sys, glob, pickle, numpy as np, cv2
from ultralytics import YOLO
shot = sys.argv[1]
m = YOLO("models/yolo26x-seg.pt")
out = []
for f in sorted(glob.glob(f"work/v2/{shot}/*.jpg")):
    im = cv2.imread(f)
    r = m.predict(im, imgsz=1920, classes=[0], conf=0.2, iou=0.65, retina_masks=True, verbose=False)[0]
    d = []
    if r.masks is not None:
        for b, c, poly in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.masks.xy):
            d.append((b, float(c), poly.astype(np.float32)))
    out.append(d)
pickle.dump(out, open(f"work/v2/{shot}_det.pkl", "wb"))
print(len(out), "frames, mean detections", np.mean([len(d) for d in out]).round(1))
