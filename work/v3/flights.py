"""Stretches where the ball moves through the air, and who it left and reached."""
# the .pkl files read here are this pipeline's own intermediate outputs
import sys, pickle, numpy as np
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); import reg, events
from ball_track import move
FPS = 25.0

def box_gap(box, p):
    """pixels from a point to a player, in units of that player's height"""
    x1, y1, x2, y2 = box
    dx = max(x1 - p[0], 0, p[0] - x2); dy = max(y1 - p[1], 0, p[1] - y2)
    return np.hypot(dx, dy) / max(y2 - y1, x2 - x1, 1)

def heights(ppl, first, n):
    h = np.array([np.median([p["box"][3] - p["box"][1] for p in ppl[first + t] if p["box"] is not None] or [np.nan]) for t in range(n)])
    return np.where(np.isnan(h), np.nanmedian(h), h)

def flights(ppl, path, M, first, n, fast=0.16, least=1.6):
    """(first frame, last frame, start point, end point, start velocity, end velocity); speeds in player heights per frame"""
    h = heights(ppl, first, n); ts = sorted(t for t in path if t < n); steps = []
    for a, b in zip(ts, ts[1:]):
        if b - a > 8: continue
        p = np.float64(path[a][:2])
        for t in range(a + 1, b + 1): p = move(M[t], p)          # where that spot of the scene is now
        v = (np.float64(path[b][:2]) - p) / (b - a)
        steps.append((a, b, v, np.linalg.norm(v) / h[b]))
    runs = []
    for a, b, v, s in steps:
        if s < fast: continue
        if runs and a - runs[-1]["b"] <= 10: runs[-1]["b"] = b; runs[-1]["v"].append(v)
        else: runs.append(dict(a=a, b=b, v=[v]))
    out = []
    for r in runs:
        a, b = r["a"], r["b"]; p = np.float64(path[a][:2])
        for t in range(a + 1, b + 1): p = move(M[t], p)
        travel = np.linalg.norm(np.float64(path[b][:2]) - p) / h[b]
        total = sum(np.linalg.norm(v) for v in r["v"])
        if b - a >= 3 and max(travel, total / h[b]) >= least:
            out.append(dict(a=a, b=b, va=np.median(r["v"][:4], 0), vb=np.median(r["v"][-4:], 0), travel=float(travel)))
    return out, h

def nearest(ppl, path, M, first, n, t, v, direction, reach=8, limit=0.9):
    """the player the ball left (direction -1) or is heading to (+1) at frame t"""
    best = None; p = np.float64(path[t][:2])
    for k in range(0, reach + 1):
        u = t + direction * k
        if not 0 <= u < n: break
        if k:
            p = move(M[u], p) if direction > 0 else move(np.linalg.inv(M[u + 1]), p)
        q = p + direction * v * k
        for pl in ppl[first + u]:
            if pl["box"] is None or pl["team"] > 1: continue
            x1, y1, x2, y2 = pl["box"]
            g = box_gap(pl["box"], q) + 0.3 * np.hypot(q[0] - (x1 + x2) / 2, q[1] - (y1 + 0.4 * (y2 - y1))) / max(y2 - y1, 1) + 0.03 * k
            if g < limit and (best is None or g < best[0]): best = (g, pl["track"], u)
    return best

if __name__ == "__main__":
    D = pickle.load(open(f"work/v3/ball_{sys.argv[1]}.pkl", "rb"))
    for shot in events.SHOTS:
        nm, (a, b) = shot["dir"], shot["play"]; first, n = a - 1, b - a + 1
        A = pickle.load(open(f"work/v3/{nm}_ppl.pkl", "rb")); path = D["paths"][nm]; M = D["passages"][nm]["M"]
        F, h = flights(A["ppl"], path, M, first, n)
        team = lambda j, u: next((p["team"] for p in A["ppl"][first + u] if p["track"] == j), None)
        print(nm, "reviewed", [(f - a, k, t) for f, k, t, _ in shot["events"]], "| reviewed ball:", [(s[0], s[1] - a, s[2] - a) for s in shot["ball"]])
        for f in F:
            s = nearest(A["ppl"], path, M, first, n, f["a"], f["va"], -1); e = nearest(A["ppl"], path, M, first, n, f["b"], f["vb"], 1)
            print(f"    flight {f['a']:3d}-{f['b']:3d} travel {f['travel']:5.1f}  from {None if not s else (s[1], team(s[1], s[2]))}  to {None if not e else (e[1], team(e[1], e[2]))}")
        print("    path frames", len(path), "of", n)
