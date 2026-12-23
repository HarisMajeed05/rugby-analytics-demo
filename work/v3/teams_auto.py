"""Kit identification with no hand-checked crops: cluster torso colours over the whole match, one vote per track.
Scored against the reviewed teams of the current demo."""
# the .pkl files read here are this pipeline's own intermediate outputs
import pickle, glob, sys, numpy as np, cv2
sys.path.insert(0, "work/v2"); import events

def feature(im, box, poly):
    x1, y1, x2, y2 = box.astype(int); x1, y1 = max(x1, 0), max(y1, 0)
    c = im[y1:y2, x1:x2]
    if c.shape[0] < 16 or c.shape[1] < 8 or len(poly) < 3: return None
    m = np.zeros(c.shape[:2], np.uint8); cv2.fillPoly(m, [(poly - (x1, y1)).astype(np.int32)], 1)
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    h = c.shape[0]; out = []
    for lo, hi in ((0.18, 0.48), (0.48, 0.68), (0.72, 1.0)):            # shirt, shorts, socks
        sel = np.zeros_like(m); sel[int(lo * h):int(hi * h)] = 1; sel &= m
        px = hsv[sel > 0].astype(int)
        if len(px) < 8: out.append(np.zeros(11)); continue
        H, S, V = px[:, 0], px[:, 1], px[:, 2]
        white = (S < 70) & (V > 120); dark = (V < 60) & ~white; col = ~white & ~dark
        bins = [(col & (H >= a) & (H < b)).mean() for a, b in ((0, 10), (10, 35), (35, 60), (60, 95), (95, 115), (115, 135), (135, 160), (160, 181))]
        out.append(np.array([white.mean(), dark.mean(), np.median(V) / 255] + bins))
    return np.sqrt(np.concatenate(out))

def kmeans(X, k, seeds=20):
    best = None
    for s in range(seeds):
        rng = np.random.default_rng(s); C = X[[rng.integers(len(X))]]
        for _ in range(k - 1):
            d = ((X[:, None] - C[None]) ** 2).sum(-1).min(1); C = np.vstack([C, X[rng.choice(len(X), p=d / d.sum())]])
        for _ in range(40):
            lab = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
            C = np.stack([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        cost = ((X - C[lab]) ** 2).sum()
        if best is None or cost < best[0]: best = (cost, lab, C)
    return best[1], best[2]

if __name__ == "__main__":
    feats, truth, weight, key = [], [], [], []
    for shot in events.SHOTS:
        n = shot["dir"]; fs = sorted(glob.glob(f"work/v2/{n}/*.jpg"))
        d = pickle.load(open(f"work/v2/{n}_tr.pkl", "rb"))
        need = {}
        for j, t in enumerate(d["tracks"]):
            if j in events.DROP.get(n, ()): continue
            ks = sorted(t["rows"])
            for i in ks[::max(1, len(ks) // 15)]: need.setdefault(i, []).append(j)
        for i, js in sorted(need.items()):
            im = cv2.imread(fs[i])
            for j in js:
                r = d["tracks"][j]["rows"][i]; f = feature(im, r["box"], r["poly"])
                if f is None: continue
                force = events.TEAM.get(n, {}).get(j)
                feats.append(f); truth.append(force if force is not None else d["tracks"][j]["team_f"][i]); key.append((n, j))
        print(n, "features so far", len(feats), flush=True)
    X, truth = np.array(feats), np.array(truth)
    for k in (3, 4, 5, 6):
        lab, C = kmeans(X, k)
        # one vote per track
        votes = {}
        for q, l in zip(key, lab): votes.setdefault(q, np.zeros(k))[l] += 1
        pred = np.array([votes[q].argmax() for q in key])
        # for scoring, name each cluster by its majority reviewed team (in production: from the two kit colours)
        name = {c: np.bincount(truth[pred == c], minlength=3).argmax() if (pred == c).any() else 2 for c in range(k)}
        p = np.array([name[c] for c in pred])
        rec = [100 * (p[truth == t] == t).mean() for t in range(3)]
        print(f"k={k}: agreement {100 * (p == truth).mean():.1f}%  FRA {rec[0]:.1f}  RSA {rec[1]:.1f}  officials {rec[2]:.1f}  cluster names {[int(name[c]) for c in range(k)]}")
    pickle.dump(dict(X=X, truth=truth, key=key), open("work/v3/team_feats.pkl", "wb"))
