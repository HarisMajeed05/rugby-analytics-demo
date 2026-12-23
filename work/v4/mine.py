"""Player crops from every wide shot that is not used for testing, with player tracks and where the ball detector fired.
Saved shot by shot; run again after a crash and it continues."""
# the .pkl files written here are this pipeline's own intermediate outputs
import sys, os, json, pickle, numpy as np, cv2
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3")
import ball_track as bt
from reg_cache import ground
from ultralytics import YOLO

OUT = "work/v4/mine"
# every passage any result is measured on stays out: the six demo passages and the later check passages
HELD_OUT = {0: [(312.4, 326), (429.9, 444.3), (521.3, 528.3), (604, 616), (677.5, 686.1), (865.7, 872.8), (926.3, 937.8), (760.7, 768.0)],
            1: [(64.3, 79.7), (181.7, 200.2)]}


def crop(im, box, size=224):
    """square crop around one player, padded at the picture edge"""
    x1, y1, x2, y2 = box
    s = max(x2 - x1, y2 - y1) * 1.3 / size
    A = np.float32([[s, 0, (x1 + x2) / 2 - s * size / 2], [0, s, (y1 + y2) / 2 - s * size / 2]])
    return cv2.warpAffine(im, A, (size, size), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def camera(a, b):
    a, b = cv2.resize(a, (960, 540)), cv2.resize(b, (960, 540))
    p = cv2.goodFeaturesToTrack(a, 300, 0.01, 12)
    if p is None: return np.eye(3)
    q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(31, 31), maxLevel=4)
    ok = st[:, 0] == 1
    if ok.sum() < 20: return np.eye(3)
    H, _ = cv2.findHomography(p[ok] * 2, q[ok] * 2, cv2.RANSAC, 3.0)
    return np.eye(3) if H is None else H


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / u if u > 0 else 0.0


def players(model, im):
    r = model.predict(im, imgsz=1920, classes=[0], conf=0.3, verbose=False)[0]
    g = ground(im); gh, gw = g.shape
    out = []
    for b in r.boxes.xyxy.cpu().numpy():
        x, y = (b[0] + b[2]) / 2, b[3]
        if b[3] - b[1] >= 30 and g[min(int(y * gh / 1080), gh - 1), min(int(x * gw / 1920), gw - 1)]: out.append(b.astype(float))
    return out


def shots():
    S = json.load(open("work/v2/shots.json", encoding="utf-8"))
    for v, (video, lst) in enumerate(S.items()):
        for k, sh in enumerate(lst):
            if not (sh["green"] > 0.3 and sh["h"] < 0.3): continue
            pieces = [(sh["t0"] + 0.2, sh["t1"] - 0.2)]
            for a, b in HELD_OUT[v]:
                pieces = [q for s, e in pieces for q in ((s, min(e, a - 0.5)), (max(s, b + 0.5), e)) if q[1] - q[0] > 0.8]
            for n, (s, e) in enumerate(pieces):
                yield f"v{v}s{k:03d}_{n}", video, s, e


if __name__ == "__main__":
    ours, stock = YOLO("work/v3/runs/m2/weights/best.pt"), YOLO("models/yolo26x.pt")
    os.makedirs(f"{OUT}/crops", exist_ok=True)
    for tag, video, s, e in shots():
        if os.path.exists(f"{OUT}/{tag}.pkl"): continue
        cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS); step = max(1, round(fps / 25)) * 2      # 12.5 per second
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(s * fps))
        rows, live, prev, ntrack = [], [], None, 0
        for t in range(int((e - s) * fps / step)):
            ok, fr = cap.read()
            for _ in range(step - 1): cap.grab()
            if not ok: break
            if fr.shape[1] != 1920: fr = cv2.resize(fr, (1920, 1080))
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            H = np.eye(3) if prev is None else camera(prev, g); prev = g
            boxes = players(stock, fr)
            balls = bt.merge(bt.candidates(ours, fr), bt.candidates_stock(stock, fr))
            moved = [np.concatenate(cv2.perspectiveTransform(np.float64([[l["box"][:2], l["box"][2:]]]), H)[0]) for l in live]
            pairs = sorted(((iou(m, b), i, j) for i, m in enumerate(moved) for j, b in enumerate(boxes)), reverse=True)
            ids, used = {}, set()
            for v, i, j in pairs:
                if v < 0.2: break
                if i in used or j in ids: continue
                used.add(i); ids[j] = live[i]["track"]
            nxt = [dict(l, box=moved[i], miss=l["miss"] + 1) for i, l in enumerate(live) if i not in used and l["miss"] < 2]
            for j, b in enumerate(boxes):
                if j not in ids: ids[j] = ntrack; ntrack += 1
                nxt.append(dict(track=ids[j], box=b, miss=0))
                x1, y1, x2, y2 = b; m = 0.12 * (y2 - y1)
                near = max((c[3] for c in balls if x1 - m <= c[0] <= x2 + m and y1 - m <= c[1] <= y2 + 0.5 * m), default=0.0)
                name = f"{tag}_{t:04d}_{ids[j]:04d}"
                cv2.imwrite(f"{OUT}/crops/{name}.jpg", crop(fr, b), [cv2.IMWRITE_JPEG_QUALITY, 92])
                rows.append(dict(name=name, t=t, track=ids[j], box=b, ball=float(near)))
            live = nxt
        pickle.dump(rows, open(f"{OUT}/{tag}.pkl", "wb"))
        print(f"{tag} at {s:.0f}s: frames {t + 1}, crops {len(rows)}, with ball on them {sum(r['ball'] >= 0.3 for r in rows)}", flush=True)
    print("MINING FINISHED")
