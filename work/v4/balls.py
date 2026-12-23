"""Cut the labelled balls out of the detector's training tiles, to paste onto players in the classifier's training."""
# the .pkl files written here are this pipeline's own intermediate outputs
import glob, os, pickle, random, numpy as np, cv2
random.seed(0); out = []
files = sorted(glob.glob("work/v3/data/labels/train/*.txt")); random.shuffle(files)
for f in files:
    line = open(f).readline().split()
    if not line: continue
    stem = os.path.basename(f)[:-4]; found = glob.glob(f"work/v3/data/images/train/{glob.escape(stem)}.*")
    if not found: continue
    im = cv2.imread(found[0]); h, w = im.shape[:2]
    cx, cy, bw, bh = (float(v) for v in line[1:5]); cx, bw = cx * w, bw * w; cy, bh = cy * h, bh * h
    if not 18 <= max(bw, bh) <= 90 or cx - bw < 0 or cy - bh < 0 or cx + bw > w or cy + bh > h: continue
    x0, y0, x1, y1 = int(cx - bw / 2 - 2), int(cy - bh / 2 - 2), int(cx + bw / 2 + 3), int(cy + bh / 2 + 3)
    patch = im[y0:y1, x0:x1].copy()
    if (cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[..., 2] > 140).mean() < 0.2: continue          # a ball is mostly light; skip the dark or hidden ones
    a = np.zeros(patch.shape[:2], np.uint8)
    cv2.ellipse(a, (patch.shape[1] // 2, patch.shape[0] // 2), (max(int(bw / 2), 2), max(int(bh / 2), 2)), 0, 0, 360, 255, -1)
    out.append((patch, cv2.GaussianBlur(a, (3, 3), 0)))
    if len(out) == 600: break
pickle.dump(out, open("work/v4/balls.pkl", "wb"))
sheet = np.zeros((5 * 80, 16 * 80, 3), np.uint8); sheet[:] = (60, 110, 60)
for i, (p, a) in enumerate(out[:80]):
    s = 70 / max(p.shape[:2]); p = cv2.resize(p, None, fx=s, fy=s); a = cv2.resize(a, (p.shape[1], p.shape[0]))[..., None] / 255
    y, x = (i // 16) * 80, (i % 16) * 80
    sheet[y:y + p.shape[0], x:x + p.shape[1]] = (p * a + sheet[y:y + p.shape[0], x:x + p.shape[1]] * (1 - a)).astype(np.uint8)
cv2.imwrite("work/v4/balls.jpg", sheet); print(len(out), "ball cut-outs")
