"""Camera pose with no hand-marked points: find straight lines in each class of the network output, try every
assignment of them to real pitch lines, keep the camera that explains the most labelled pixels.
usage: reg_solve.py <model name> <passage>   -> error against the verified registration of that passage"""
# the .pkl files read here are this pipeline's own intermediate outputs
import sys, glob, pickle, itertools, numpy as np, cv2, torch
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); import reg
from reg_net import load_net, tensor, registrations, SIZE, XTYPE, YTYPE, NCLS, HALF, W, DEAD

def predict(net, im):
    with torch.no_grad():
        p = net(tensor(cv2.resize(im, SIZE, interpolation=cv2.INTER_AREA))[None].cuda()).softmax(1)[0]
    conf, lab = p.max(0)
    lab[conf < 0.5] = 0
    return lab.cpu().numpy().astype(np.uint8)

def points_of(lab, limit=4000, rng=None):
    """labelled pixels of each line class, in undistorted full-resolution pixels"""
    out = {}
    for cls in list(XTYPE) + list(YTYPE):
        ys, xs = np.nonzero(lab == cls)
        pts = reg.und(np.c_[xs, ys].astype(float) * (1920 / SIZE[0])) if len(xs) else np.zeros((0, 2))
        if len(pts) > limit: pts = pts[(rng or np.random.default_rng(cls)).choice(len(pts), limit, replace=False)]
        out[cls] = pts
    return out

def lines_of(pts, cls, rng):
    """RANSAC straight lines through the points of one class"""
    out = []
    while len(pts) > 120 and len(out) < 2:
        best = None
        for _ in range(200):
            a, b = pts[rng.choice(len(pts), 2, replace=False)]
            d = b - a; L = np.hypot(*d)
            if L < 120: continue
            n = np.array([-d[1], d[0]]) / L
            inl = np.abs((pts - a) @ n) < 14
            if best is None or inl.sum() > best.sum(): best = inl
        if best is None or best.sum() < 120: break
        sel = pts[best]; c = sel.mean(0); v = np.linalg.svd(sel - c, full_matrices=False)[2][0]
        t = (sel - c) @ v
        if np.ptp(t) < 150: break
        out.append(dict(cls=cls, h=np.cross(np.r_[c + v * t.min(), 1], np.r_[c + v * t.max(), 1]), n=int(best.sum()),
                        pts=sel[rng.choice(len(sel), min(150, len(sel)), replace=False)]))
        pts = pts[~best]
    return out

def cross(a, b):
    p = np.cross(a["h"], b["h"])
    return None if abs(p[2]) < 1e-9 else p[:2] / p[2]

def solve(lab, seed=0, top=1):
    """returns (score, H world->undistorted image) or None; score = share of labelled pixels explained.
    lab: a label image, or the per-class points that points_of() returns (possibly gathered over several frames)"""
    rng = np.random.default_rng(seed)
    P = lab if isinstance(lab, dict) else points_of(lab)
    X = [l for c in XTYPE for l in lines_of(P[c], c, rng)]; Y = [l for c in YTYPE for l in lines_of(P[c], c, rng)]
    if len(X) < 2 or len(Y) < 2: return None
    X = sorted(X, key=lambda l: -l["n"])[:5]; Y = sorted(Y, key=lambda l: -l["n"])[:4]
    pts = np.vstack([l["pts"] for l in X + Y]); cls = np.concatenate([np.full(len(l["pts"]), l["cls"]) for l in X + Y])
    best = None
    for x1, x2 in itertools.combinations(X, 2):
        for y1, y2 in itertools.combinations(Y, 2):
            img = [cross(x1, y1), cross(x1, y2), cross(x2, y1), cross(x2, y2)]
            if any(p is None or np.abs(p).max() > 20000 for p in img): continue
            img = np.float64(img)
            for a, b, c, d in itertools.product(XTYPE[x1["cls"]], XTYPE[x2["cls"]], YTYPE[y1["cls"]], YTYPE[y2["cls"]]):
                if a == b or c == d: continue
                wld = np.float64([(a, c), (a, d), (b, c), (b, d)])
                H = cv2.getPerspectiveTransform(wld.astype(np.float32), img.astype(np.float32))
                try: Hi = np.linalg.inv(H)
                except np.linalg.LinAlgError: continue
                w, z = reg.proj(Hi, pts)
                zc = reg.proj(Hi, np.float64([[960, 700]]))[1][0]
                if (np.sign(z) != np.sign(zc)).mean() > 0.02: continue
                # a camera above the pitch never shows it mirrored
                c0 = reg.proj(Hi, np.float64([[960, 700], [1060, 700], [960, 800]]))[0]
                u, v = c0[1] - c0[0], c0[2] - c0[0]
                if u[0] * v[1] - u[1] * v[0] <= 0: continue
                if not (0.01 < np.linalg.norm(u) / 100 < 0.2): continue
                ok = np.zeros(len(pts), bool)
                for table, axis in ((XTYPE, 0), (YTYPE, 1)):
                    for k, vals in table.items():
                        m = cls == k
                        if m.any(): ok[m] = np.min([np.abs(w[m, axis] - val) for val in vals], axis=0) < 0.8
                score = ok.mean()
                if best is None or score > best[0]: best = (float(score), H / H[2, 2])
    return best

def mirrors(w):
    for fx in (False, True):
        for fy in (False, True):
            yield np.c_[2 * HALF - w[:, 0] if fx else w[:, 0], W - w[:, 1] if fy else w[:, 1]]

def error(H, ref):
    """median ground error in metres over a grid of image points, allowing for the pitch's own symmetry"""
    g = reg.und(np.float64([[x, y] for x in range(200, 1800, 200) for y in range(300, 1000, 150)]))
    a = reg.proj(np.linalg.inv(H), g)[0]; b = reg.proj(np.linalg.inv(ref), g)[0]
    return min(float(np.median(np.linalg.norm(m - b, axis=1))) for m in mirrors(a))

if __name__ == "__main__":
    name, shot = sys.argv[1], sys.argv[2]
    net = load_net(name)
    fs = sorted(glob.glob(f"work/v2/{shot}/*.jpg")); ref = registrations(shot)
    det = pickle.load(open(f"work/v2/{shot}_det.pkl", "rb"))
    res = []
    for i in sorted(ref)[::8]:
        im = cv2.imread(fs[i]); s = solve(predict(net, im))
        if s is None: res.append((i, 0.0, None, None)); continue
        H, st = reg.refine(s[1], reg.response(im, det[i]), (20, 12, 8, 5, 4))
        e_raw = error(s[1], ref[i]); e = error(H / H[2, 2], ref[i]) if st["n"] >= 40 else e_raw
        res.append((i, s[0], e_raw, e))
    solved = [r for r in res if r[2] is not None]
    print(f"{shot}: solved {len(solved)}/{len(res)} frames, median error {np.median([r[3] for r in solved]) if solved else 99:.1f} m")
    good = sorted(solved, key=lambda r: -r[1])[:5]
    print("  five most confident frames (frame, score, error before/after line fit):", [(r[0] + 1, round(r[1], 2), round(r[2], 1), round(r[3], 1)) for r in good])
