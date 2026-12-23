"""Build a ball training set from footage outside the six demo passages (they stay unseen, for testing).
Positives: stock detections that stay consistent over time AND move against the pitch. Negatives: things it fires on that never move."""
import json, glob, shutil, os, numpy as np, cv2
from ultralytics import YOLO
model = YOLO("models/yolo26x.pt"); rng = np.random.default_rng(0)
XS, YS = (0, 640, 1280), (0, 440)
DEMO = [(312.4, 326), (429.9, 444.3), (521.3, 528.3), (604, 616), (677.5, 686.1), (865.7, 872.8)]
OUT = "work/v3/data"

def detect(im):
    off = [(x, y) for y in YS for x in XS]
    out = []
    for (x, y), r in zip(off, model.predict([im[y:y + 640, x:x + 640] for x, y in off], imgsz=1280, classes=[32], conf=0.08, verbose=False)):
        for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            w, h = b[2] - b[0], b[3] - b[1]
            if max(w, h) < 45: out.append((float(x + b[0] + w / 2), float(y + b[1] + h / 2), float(w), float(h), float(c)))
    return out

def camera(a, b):
    a, b = cv2.resize(a, (960, 540)), cv2.resize(b, (960, 540))
    p = cv2.goodFeaturesToTrack(a, 300, 0.01, 12)
    if p is None: return None
    q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(21, 21), maxLevel=3)
    ok = st[:, 0] == 1
    if ok.sum() < 20: return None
    H, _ = cv2.findHomography(p[ok] * 2, q[ok] * 2, cv2.RANSAC, 3.0)
    return H

move = lambda H, p: cv2.perspectiveTransform(np.float64([[p]]), H)[0, 0]

if __name__ == "__main__":
    shutil.rmtree(OUT, ignore_errors=True)
    for s in ("train", "val"):
        os.makedirs(f"{OUT}/images/{s}"); os.makedirs(f"{OUT}/labels/{s}")
    shots = json.load(open("work/v2/shots.json"))
    balls, backs, n_img, n_shot = [], [], 0, 0

    def save(tile, boxes, split, tag):
        global n_img
        n_img += 1; name = f"{tag}_{n_img:05d}"
        cv2.imwrite(f"{OUT}/images/{split}/{name}.jpg", tile)
        open(f"{OUT}/labels/{split}/{name}.txt", "w").write("".join(f"0 {x / 640:.5f} {y / 640:.5f} {w / 640:.5f} {h / 640:.5f}\n" for x, y, w, h in boxes))

    def tile_at(im, cx, cy):
        x0 = int(np.clip(cx - rng.integers(80, 560), 0, im.shape[1] - 640)); y0 = int(np.clip(cy - rng.integers(80, 560), 0, im.shape[0] - 640))
        return im[y0:y0 + 640, x0:x0 + 640].copy(), x0, y0

    for video, lst in shots.items():
        cap = cv2.VideoCapture(video)
        if not cap.isOpened(): continue
        fps = cap.get(cv2.CAP_PROP_FPS)
        for sh in lst:
            if not (sh["green"] > 0.35 and sh["h"] < 0.22): continue
            if video.endswith("rugby.mp4") and any(sh["t0"] < b and sh["t1"] > a for a, b in DEMO): continue
            step = max(1, round(fps / 25)); start = int(sh["t0"] * fps) + 5; count = int(min(sh["t1"] - sh["t0"] - 0.5, 10) * fps / step)
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            frames, gray, dets, cams = [], [], [], []
            for k in range(count):
                ok, fr = cap.read()
                for _ in range(step - 1): cap.grab()
                if not ok: break
                if fr.shape[1] != 1920: fr = cv2.resize(fr, (1920, 1080))
                g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                cams.append(None if not gray else camera(gray[-1], g))
                frames.append(cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]); gray.append(g); dets.append(detect(fr))
            tracks, live = [], []
            for k in range(len(frames)):
                if cams[k] is None: live = []
                used = set()
                for t in live:
                    prev = np.array(t["p"][-1][1:3]); pred = move(cams[k], prev) + t["v"]
                    cand = [(np.hypot(d[0] - pred[0], d[1] - pred[1]), j) for j, d in enumerate(dets[k]) if j not in used]
                    if cand and min(cand)[0] < 45:
                        _, j = min(cand); d = dets[k][j]; used.add(j)
                        rel = np.array(d[:2]) - move(cams[k], prev)
                        t["v"] = 0.6 * t["v"] + 0.4 * rel; t["rel"] += rel; t["far"] = max(t["far"], np.linalg.norm(t["rel"]))
                        t["p"].append((k, *d)); t["miss"] = 0
                    else: t["miss"] += 1
                live = [t for t in live if t["miss"] == 0]
                for j, d in enumerate(dets[k]):
                    if j not in used:
                        t = dict(p=[(k, *d)], v=np.zeros(2), rel=np.zeros(2), far=0.0, miss=0); live.append(t); tracks.append(t)
            split = "val" if n_shot % 8 == 7 else "train"; n_shot += 1
            good = [t for t in tracks if len(t["p"]) >= 6 and t["far"] > 60 and np.mean([p[5] for p in t["p"]]) > 0.25]
            still = [t for t in tracks if len(t["p"]) >= 8 and t["far"] < 10]
            truth = {}
            for t in good:
                for p in t["p"]: truth.setdefault(p[0], []).append(p[1:5])
            for k, bx in truth.items():
                if k % 2: continue
                im = cv2.imdecode(frames[k], 1)
                x, y, w, h = bx[0]
                tile, x0, y0 = tile_at(im, x, y)
                save(tile, [(a - x0, b - y0, c, d) for a, b, c, d in bx if 4 < a - x0 < 636 and 4 < b - y0 < 636], split, "pos")
                crop = im[int(y - h):int(y + h), int(x - w):int(x + w)]
                if split == "train" and crop.size and len(balls) < 600: balls.append((crop.copy(), w, h))
            for t in still[:12]:
                k = t["p"][len(t["p"]) // 2][0]
                if k in truth: continue
                tile, _, _ = tile_at(cv2.imdecode(frames[k], 1), t["p"][0][1], t["p"][0][2]); save(tile, [], split, "neg")
            for k in range(0, len(frames), 25):
                im = cv2.imdecode(frames[k], 1); x0, y0 = int(rng.integers(0, 1280)), int(rng.integers(0, 440))
                if split == "train": backs.append(im[y0:y0 + 640, x0:x0 + 640].copy())
            print(f"shot {n_shot} t={sh['t0']:.0f}: moving ball tracks {len(good)}, still distractors {len(still)}, images so far {n_img}", flush=True)
    # paste real ball crops onto real backgrounds, with blur, to cover speeds and places the clean tracks miss
    for n in range(1500):
        tile = backs[rng.integers(len(backs))].copy(); crop, w, h = balls[rng.integers(len(balls))]
        s = float(rng.uniform(0.7, 1.3)); c = cv2.resize(crop, None, fx=s, fy=s); ch, cw = c.shape[:2]
        x, y = int(rng.integers(20, 620 - cw)), int(rng.integers(20, 620 - ch))
        yy, xx = np.mgrid[0:ch, 0:cw]
        m = (((xx - cw / 2) / (w * s * 0.6)) ** 2 + ((yy - ch / 2) / (h * s * 0.6)) ** 2 < 1).astype(np.float32)
        m = cv2.GaussianBlur(m, (3, 3), 0)[..., None]
        roi = tile[y:y + ch, x:x + cw]; roi[:] = (roi * (1 - m) + c * m).astype(np.uint8)
        L = int(rng.integers(1, 12)); bw, bh = w * s, h * s
        if L > 3:
            ang = rng.uniform(0, np.pi); K = np.zeros((L, L), np.float32); d = np.array((np.cos(ang), np.sin(ang))) * (L - 1) / 2; o = (L - 1) / 2
            cv2.line(K, (int(o - d[0]), int(o - d[1])), (int(o + d[0]), int(o + d[1])), 1.0, 1); K /= K.sum()
            x1, y1 = max(x - L, 0), max(y - L, 0); tile[y1:y + ch + L, x1:x + cw + L] = cv2.filter2D(tile[y1:y + ch + L, x1:x + cw + L], -1, K)
            bw += L * abs(np.cos(ang)) * 0.7; bh += L * abs(np.sin(ang)) * 0.7
        save(tile, [(x + cw / 2, y + ch / 2, bw, bh)], "train", "syn")
    open(f"{OUT}/ball.yaml", "w").write(f"path: {os.path.abspath(OUT).replace(os.sep, '/')}\ntrain: images/train\nval: images/val\nnames:\n  0: ball\n")
    for s in ("train", "val"):
        L = glob.glob(f"{OUT}/labels/{s}/*.txt")
        print(s, "images", len(L), {k: sum(os.path.basename(f).startswith(k) for f in L) for k in ("pos", "neg", "syn")}, "real ball crops", len(balls))
