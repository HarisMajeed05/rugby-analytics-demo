"""Ball path from a trained detector: candidates on overlapping tiles, camera motion, then the best path through time.
usage: ball_track.py <weights> [tag]   ->  work/v3/ball_<tag>.pkl, with a score against the hand-marked ball"""
# the .pkl files read here are this pipeline's own intermediate outputs
import sys, os, glob, pickle, numpy as np, cv2
sys.path.insert(0, "work/v2"); import reg, events

XS, YS = (0, 640, 1280), (0, 440)

def candidates(model, im):
    off = [(x, y) for y in YS for x in XS]
    res = model.predict([im[y:y + 640, x:x + 640] for x, y in off], imgsz=960, conf=0.03, iou=0.4, verbose=False)
    out = []
    for (x, y), r in zip(off, res):
        for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            out.append((float(x + (b[0] + b[2]) / 2), float(y + (b[1] + b[3]) / 2), float(max(b[2] - b[0], b[3] - b[1])), float(c)))
    out.sort(key=lambda d: -d[3]); keep = []
    for d in out:
        if all(np.hypot(d[0] - k[0], d[1] - k[1]) > 18 for k in keep): keep.append(d)
    return keep[:10]

def candidates_stock(model, im):
    """the unmodified COCO model (class 32, sports ball): weaker ranking, but it finds some balls ours misses"""
    off = [(x, y) for y in YS for x in XS]
    out = []
    for (x, y), r in zip(off, model.predict([im[y:y + 640, x:x + 640] for x, y in off], imgsz=1280, classes=[32], conf=0.05, verbose=False)):
        for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            if max(b[2] - b[0], b[3] - b[1]) < 45:
                out.append((float(x + (b[0] + b[2]) / 2), float(y + (b[1] + b[3]) / 2), float(max(b[2] - b[0], b[3] - b[1])), float(c)))
    out.sort(key=lambda d: -d[3]); keep = []
    for d in out:
        if all(np.hypot(d[0] - k[0], d[1] - k[1]) > 18 for k in keep): keep.append(d)
    return keep[:10]

def merge(ours, stock, w=0.8, keep=12):
    """one list from both models; where they agree the confidence adds up (noisy-or, stock weighted by w)"""
    out = [list(c) for c in ours]
    for s in stock:
        near = [c for c in out if np.hypot(c[0] - s[0], c[1] - s[1]) <= 18]
        if near: near[0][3] = 1 - (1 - near[0][3]) * (1 - w * s[3])
        else: out.append([s[0], s[1], s[2], w * s[3]])
    out.sort(key=lambda d: -d[3])
    return [tuple(c) for c in out[:keep]]

def passage(model, stock, shot):
    """candidates and frame-to-frame camera motion for every frame of one passage"""
    n = shot["dir"]; a, b = shot["play"]; fs = sorted(glob.glob(f"work/v2/{n}/*.jpg"))
    det = pickle.load(open(f"work/v2/{n}_det.pkl", "rb"))
    cands, ours, other, M, prev = [], [], [], [], None
    for i in range(a - 1, b):
        im = cv2.imread(fs[i]); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        ours.append(candidates(model, im)); other.append(candidates_stock(stock, im))
        cands.append(merge(ours[-1], other[-1]))
        M.append(np.eye(3) if prev is None else reg.motion(prev, g, det[i - 1]))
        prev = g
    return dict(cands=cands, ours=ours, stock=other, M=M, first=a - 1)

def move(H, p):
    """carry an image point through a camera-motion homography (which works on undistorted pixels)"""
    q = reg.proj(H, reg.und(np.float64(p))[None])[0]
    return reg.dist(q)[0]

def best_path(P, max_gap=12, speed=70.0, enter=10.0, bias=1.2, gap_cost=0.25, static_cost=1.5):
    """Dynamic programme over candidates. A link may skip up to max_gap frames; a new segment pays `enter`."""
    cands, M, T = P["cands"], P["M"], len(P["cands"])
    C = [np.eye(3)]                                                  # frame 0 -> frame t
    for t in range(1, T):
        H = M[t] @ C[-1]; C.append(H / H[2, 2])
    fixed = [[move(np.linalg.inv(C[t]), c[:2]) for c in cands[t]] for t in range(T)]     # positions with the camera removed
    unary = []
    for t in range(T):
        u = []
        for k, c in enumerate(cands[t]):
            p = float(np.clip(c[3], 1e-3, 1 - 1e-3))
            # something that sits on the same spot of the ground for seconds is a marking or a logo
            seen = sum(any(np.linalg.norm(fixed[t][k] - q) < 8 for q in fixed[s]) for s in range(max(0, t - 40), min(T, t + 41), 4) if s != t)
            u.append(np.log(p / (1 - p)) + bias - static_cost * max(0, seen - 8) / 4)
        unary.append(u)
    best = [np.zeros(len(c)) for c in cands]; back = [[None] * len(c) for c in cands]
    xy = [np.float64([c[:2] for c in cands[t]]).reshape(-1, 2) for t in range(T)]
    top = (0.0, None)                                                # best finished path so far
    for t in range(T):
        n = len(cands[t])
        if n:
            score = np.full(n, max(top[0] - enter, -enter) if t else 0.0)
            link = [top[1] if t and top[0] > 0 else None] * n
            H = np.eye(3)
            for g in range(1, min(max_gap, t) + 1):
                H = H @ M[t - g + 1]                                  # frame t-g -> frame t
                if not len(cands[t - g]): continue
                q = reg.dist(reg.proj(H, reg.und(xy[t - g]))[0])      # where those would be now
                d = np.linalg.norm(xy[t][:, None] - q[None], axis=2)
                sc = best[t - g][None] - d / (speed * g) * 1.5 - gap_cost * (g - 1)
                sc[d > speed * g] = -np.inf
                j = sc.argmax(1)
                for k in range(n):
                    if sc[k, j[k]] > score[k]: score[k], link[k] = sc[k, j[k]], (t - g, int(j[k]))
            best[t] = score + np.float64(unary[t]); back[t] = link
            k = int(best[t].argmax())
            if best[t][k] > top[0]: top = (best[t][k], (t, k))
    path, node = {}, top[1]
    while node:
        t, k = node; path[t] = cands[t][k]; node = back[t][k]
    return path

def evaluate(paths, verbose=True):
    """marked frames: distance to the hand-marked ball; hold frames: is the ball on the reviewed carrier"""
    hit = miss = wrong = 0; held = on = shown = 0
    for shot in events.SHOTS:
        n = shot["dir"]; S = pickle.load(open(f"work/v2/{n}_prep.pkl", "rb")); first = shot["play"][0] - 1; path = paths[n]
        for i, q in S["ball"].items():
            c = path.get(i - first)
            if q.get("px") is not None:
                if c is None: miss += 1
                elif np.hypot(c[0] - q["px"][0], c[1] - q["px"][1]) < 25: hit += 1
                else: wrong += 1
            elif q.get("kind") == "hold" and q.get("carrier") is not None:
                box = next((p["box"] for p in S["ppl"][i] if p["track"] == q["carrier"] and p["box"] is not None), None)
                if box is None: continue
                held += 1
                if c is not None:
                    shown += 1; x1, y1, x2, y2 = box
                    on += x1 - 20 <= c[0] <= x2 + 20 and y1 - 20 <= c[1] <= y2 + 20
    total = hit + miss + wrong
    r = dict(marked=total, found=hit / total, wrong=wrong / total, missing=miss / total, held=held, held_shown=shown / held, held_right=on / max(shown, 1))
    if verbose:
        print(f"marked frames {total}: ball found {100 * r['found']:.0f}%, wrong place {100 * r['wrong']:.0f}%, not shown {100 * r['missing']:.0f}%")
        print(f"carried-ball frames {held}: shown in {100 * r['held_shown']:.0f}%, on the right player in {100 * r['held_right']:.0f}% of those")
    return r

if __name__ == "__main__":
    from ultralytics import YOLO
    tag = sys.argv[2] if len(sys.argv) > 2 else "m1"
    cache = f"work/v3/ball_{tag}.pkl"
    if os.path.exists(cache) and sys.argv[1] == "-":
        D = pickle.load(open(cache, "rb"))["passages"]
    else:
        model, stock = YOLO(sys.argv[1]), YOLO("models/yolo26x.pt")
        D = {}
        for shot in events.SHOTS:
            D[shot["dir"]] = passage(model, stock, shot); print(shot["dir"], "done", flush=True)
    paths = {n: best_path(P) for n, P in D.items()}
    pickle.dump(dict(passages=D, paths=paths), open(cache, "wb"))
    evaluate(paths)
