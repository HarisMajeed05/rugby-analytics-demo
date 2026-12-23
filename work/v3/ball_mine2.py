"""Second round of ball labels: run both detectors and the path tracker over all footage outside the demo passages.
Positives: path points that both models support. Negatives: things that fire well away from a ball we are sure of.
Saved shot by shot; run again after a crash and it continues."""
import sys, os, json, pickle, glob, numpy as np, cv2
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); import reg, ball_track as bt
from ultralytics import YOLO
OUT = "work/v3/data2"
DEMO = [(312.4, 326), (429.9, 444.3), (521.3, 528.3), (604, 616), (677.5, 686.1), (865.7, 872.8)]

def camera(a, b):
    """frame-to-frame homography on undistorted pixels, from corner flow"""
    a, b = cv2.resize(a, (960, 540)), cv2.resize(b, (960, 540))
    p = cv2.goodFeaturesToTrack(a, 300, 0.01, 12)
    if p is None: return np.eye(3)
    q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(21, 21), maxLevel=3)
    ok = st[:, 0] == 1
    if ok.sum() < 20: return np.eye(3)
    H, _ = cv2.findHomography(reg.und(np.float64(p[ok][:, 0] * 2)), reg.und(np.float64(q[ok][:, 0] * 2)), cv2.RANSAC, 3.0)
    return np.eye(3) if H is None else H

def support(lst, p):
    near = [c for c in lst if np.hypot(c[0] - p[0], c[1] - p[1]) <= 12]
    return max((c[3] for c in near), default=0.0)

if __name__ == "__main__":
    ours, stock = YOLO("work/v3/runs/m1/weights/best.pt"), YOLO("models/yolo26x.pt")
    os.makedirs(f"{OUT}/images", exist_ok=True); os.makedirs(f"{OUT}/labels", exist_ok=True); os.makedirs(f"{OUT}/done", exist_ok=True)
    shots = json.load(open("work/v2/shots.json", encoding="utf-8"))
    for v, (video, lst) in enumerate(shots.items()):
        cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS)
        for k, sh in enumerate(lst):
            tag = f"v{v}s{k:03d}"
            if not (sh["green"] > 0.25 and sh["h"] < 0.35) or os.path.exists(f"{OUT}/done/{tag}"): continue
            if video.endswith("rugby.mp4") and any(sh["t0"] < b and sh["t1"] > a for a, b in DEMO): continue
            rng = np.random.default_rng(v * 1000 + k)
            step = max(1, round(fps / 25)); count = int((sh["t1"] - sh["t0"] - 0.4) * fps / step)
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(sh["t0"] * fps) + 5)
            jpg, A, B, M, prev = [], [], [], [], None
            for _ in range(min(count, 400)):
                ok, fr = cap.read()
                for _ in range(step - 1): cap.grab()
                if not ok: break
                if fr.shape[1] != 1920: fr = cv2.resize(fr, (1920, 1080))
                g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                M.append(np.eye(3) if prev is None else camera(prev, g)); prev = g
                jpg.append(cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 95])[1])
                A.append(bt.candidates(ours, fr)); B.append(bt.candidates_stock(stock, fr))
            if not jpg: continue
            path = bt.best_path(dict(cands=[bt.merge(a, b) for a, b in zip(A, B)], M=M))
            sure = {t: p for t, p in path.items() if (support(A[t], p) >= 0.3 and support(B[t], p) >= 0.15) or support(A[t], p) >= 0.65}
            sure = {t: p for t, p in sure.items() if sum(u in sure for u in range(t - 4, t + 5)) >= 4}

            def tile_at(im, cx, cy):
                x0 = int(np.clip(cx - rng.integers(80, 560), 0, 1280)); y0 = int(np.clip(cy - rng.integers(80, 560), 0, 440))
                return im[y0:y0 + 640, x0:x0 + 640], x0, y0

            n_pos = n_neg = 0
            keep = [t for t in sorted(sure) if t % 3 == 0]
            if len(keep) > 50: keep = keep[::len(keep) // 50 + 1]
            for t in keep:
                im = cv2.imdecode(jpg[t], 1); x, y, s = sure[t][:3]
                tile, x0, y0 = tile_at(im, x, y)
                cv2.imwrite(f"{OUT}/images/pos_{tag}_{t:03d}.jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, 93])
                open(f"{OUT}/labels/pos_{tag}_{t:03d}.txt", "w").write(f"0 {(x - x0) / 640:.5f} {(y - y0) / 640:.5f} {s / 640:.5f} {s / 640:.5f}\n"); n_pos += 1
                far = [c for c in A[t] if c[3] >= 0.12 and np.hypot(c[0] - x, c[1] - y) > 80]
                if far and n_neg < 25:
                    tile, x0, y0 = tile_at(im, far[0][0], far[0][1])
                    if not (-20 < x - x0 < 660 and -20 < y - y0 < 660):
                        cv2.imwrite(f"{OUT}/images/neg_{tag}_{t:03d}.jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, 93])
                        open(f"{OUT}/labels/neg_{tag}_{t:03d}.txt", "w").write(""); n_neg += 1
            open(f"{OUT}/done/{tag}", "w").close()
            print(f"{tag} t={sh['t0']:.0f}: frames {len(jpg)}, on path {len(path)}, sure {len(sure)}, saved {n_pos} + {n_neg} negatives", flush=True)
    print("MINING FINISHED", len(glob.glob(f"{OUT}/images/pos_*")), "positives", len(glob.glob(f"{OUT}/images/neg_*")), "negatives")
