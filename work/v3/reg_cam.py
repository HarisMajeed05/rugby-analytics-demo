"""Solve a view as a real camera (position, aim, zoom; held level) instead of a free homography.
That takes three lines instead of four (two across and one along the pitch), and goal-post bases count as known points."""
# the .pkl files read here are this pipeline's own intermediate outputs
import sys, itertools, numpy as np, cv2
from scipy.optimize import least_squares
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); import reg, camera
from reg_net import XTYPE, YTYPE, HALF, W
from reg_solve import lines_of, cross

POSTS = np.float64([(x, y) for x in (0, 2 * HALF) for y in (W / 2 - 2.8, W / 2 + 2.8)])

def split(H):
    """homography -> (position, point aimed at, roll, focal length), or None if no camera could produce it"""
    h = np.float64([[1, 0, -960], [0, 1, -540], [0, 0, 1]]) @ H
    h1, h2 = h[:, 0], h[:, 1]
    A = np.array([h1[2] * h2[2], h1[2] ** 2 - h2[2] ** 2]); b = -np.array([h1[:2] @ h2[:2], h1[:2] @ h1[:2] - h2[:2] @ h2[:2]])
    f2 = float(A @ b / (A @ A + 1e-30))
    f = np.sqrt(f2) if f2 > 0 else 2500.0
    f = float(np.clip(f, 700, 12000))
    M = np.diag([1 / f, 1 / f, 1]) @ h
    s = 2 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]) + 1e-12)
    r1, r2, t = M[:, 0] * s, M[:, 1] * s, M[:, 2] * s
    if t[2] < 0: r1, r2, t = -r1, -r2, -t
    U, _, Vt = np.linalg.svd(np.c_[r1, r2, np.cross(r1, r2)]); R = U @ Vt
    C = -R.T @ t
    z = R[2]                                                         # viewing direction
    if abs(z[2]) < 0.05: return None
    T = C - z * (C[2] / z[2])
    return C, T[:2], f

def params(C, T, f): return np.r_[C, T, 0.0, f / 1000]

def cam(x):
    C, T, roll, f = x[:3], x[3:5], x[5], x[6] * 1000
    return C, camera.lookat(C, T, roll), f

def fit(x0, pts, axis, val, posts=None, iters=25, keep=None):
    """pts: undistorted pixels; each lies on the world line (axis 0: X=val, axis 1: Y=val); posts: (pixel, world) pairs"""
    a = np.where((axis == 0)[:, None], np.c_[val, np.full(len(val), 30.0)], np.c_[np.full(len(val), 40.0), val])
    b = a + np.where((axis == 0)[:, None], [0, 10.0], [10.0, 0])
    sign = 1.0 if x0[2] > 0 else -1.0
    def res(x):
        C, r, f = cam(x)
        R = cv2.Rodrigues(r)[0]
        def hom(xy):                                                # homogeneous image points: lines stay valid behind the camera
            p = (np.c_[xy, np.zeros(len(xy))] - C) @ R.T
            return np.c_[f * p[:, 0] + 960 * p[:, 2], f * p[:, 1] + 540 * p[:, 2], p[:, 2]]
        line = np.cross(hom(a), hom(b)); line /= np.linalg.norm(line[:, :2], axis=1, keepdims=True) + 1e-12
        out = [(line[:, :2] * pts).sum(1) + line[:, 2]]
        if posts is not None and len(posts[0]):
            q = camera.project(C, r, f, posts[1])[0]
            out.append(4 * (q - posts[0]).ravel())
        prior = [x[5] / 0.02 * 3, max(0, 6 - sign * x[2]) * 3, max(0, sign * x[2] - 55) * 3, max(0, 0.9 - x[6]) * 40, max(0, x[6] - 12) * 10]
        if keep is not None: prior += list((x - keep[0]) / keep[1])   # stay near the previous camera
        return np.concatenate(out + [np.float64(prior)])
    s = least_squares(res, x0, loss="soft_l1", f_scale=4.0, max_nfev=iters, x_scale=[5, 5, 3, 3, 3, 0.02, 0.3])
    return s.x

def explained(H, P, posts=None, tol=0.8):
    """(share of line pixels within tol metres of a line of their own class, post pixels matched)"""
    try: Hi = np.linalg.inv(H)
    except np.linalg.LinAlgError: return 0.0, 0
    good = total = 0
    zc = reg.proj(Hi, np.float64([[960, 700]]))[1][0]
    for table, axis in ((XTYPE, 0), (YTYPE, 1)):
        for k, vals in table.items():
            if not len(P.get(k, ())): continue
            w, z = reg.proj(Hi, P[k])
            d = np.min([np.abs(w[:, axis] - v) for v in vals], axis=0)
            good += ((d < tol) & (np.sign(z) == np.sign(zc))).sum(); total += len(d)
    n = 0
    if posts is not None and len(posts):
        w = reg.proj(Hi, posts)[0]
        n = int((np.linalg.norm(w[:, None] - POSTS[None], axis=2).min(1) < 2.0).sum())
    return good / max(total, 1), n

def solve_cam(P, posts=None, seed=0, keep=30):
    """(score, H) from two cross-pitch lines and at least one along-pitch line, or None"""
    rng = np.random.default_rng(seed)
    X = [l for c in XTYPE for l in lines_of(P[c], c, rng)]; Y = [l for c in YTYPE for l in lines_of(P[c], c, rng)]
    if len(X) < 2 or len(Y) < 1: return None
    X = sorted(X, key=lambda l: -l["n"])[:4]; Y = sorted(Y, key=lambda l: -l["n"])[:3]
    starts = []
    for x1, x2 in itertools.combinations(X, 2):
        for y1 in Y:
            p1, p2 = cross(x1, y1), cross(x2, y1)
            if p1 is None or p2 is None or max(np.abs(p1).max(), np.abs(p2).max()) > 8000: continue
            d1 = x1["h"][:2]; u = np.array([-d1[1], d1[0]]) / np.linalg.norm(d1)          # direction of the first cross line
            gap = abs((x1["h"] @ np.r_[p2, 1]) / np.linalg.norm(d1))                        # its distance to the second, pixels
            for a, b, c in itertools.product(XTYPE[x1["cls"]], XTYPE[x2["cls"]], YTYPE[y1["cls"]]):
                if a == b: continue
                for sign in (-1, 1):
                    step = sign * u * gap * 10 / abs(a - b)                                 # guess: same scale both ways
                    img = np.float32([p1, p2, p1 + step, p2 + step])
                    wld = np.float32([(a, c), (b, c), (a, c + 10), (b, c + 10)])
                    H = cv2.getPerspectiveTransform(wld, img)
                    try: Hi = np.linalg.inv(H)
                    except np.linalg.LinAlgError: continue
                    c0 = reg.proj(Hi, np.float64([[960, 700], [1060, 700], [960, 800]]))[0]
                    v, w = c0[1] - c0[0], c0[2] - c0[0]
                    if not np.isfinite(c0).all() or v[0] * w[1] - v[1] * w[0] <= 0: continue
                    starts.append((explained(H, P, posts)[0], H, (x1, a), (x2, b), (y1, c)))
    if not starts: return None
    starts.sort(key=lambda s: -s[0])
    best = None
    for _, H, *used in starts[:keep]:
        s = split(H)
        if s is None: continue
        pts = np.vstack([l["pts"][::3] for l, _ in used])
        axis = np.concatenate([np.full(len(l["pts"][::3]), 0 if l["cls"] in XTYPE else 1) for l, _ in used])
        val = np.concatenate([np.full(len(l["pts"][::3]), v) for l, v in used])
        for C0 in (s[0], np.float64([s[1][0], s[1][1], abs(s[0][2]) + 10])):
            x = fit(params(C0, s[1], s[2]), pts, axis, val)
            G = camera.homography(*cam(x))
            share, n = explained(G, P, posts)
            score = share + 0.08 * n
            if best is None or score > best[0]: best = (score, G, share, n, x)
    if best is None: return None
    # second pass: every labelled pixel on its nearest line of the right class, and the posts
    score, G, share, n, x = best
    for _ in range(2):
        Gi = np.linalg.inv(camera.homography(*cam(x)))
        pts, axis, val = [], [], []
        for table, ax in ((XTYPE, 0), (YTYPE, 1)):
            for k, vals in table.items():
                if not len(P.get(k, ())): continue
                p = P[k][:: max(1, len(P[k]) // 200)]; w = reg.proj(Gi, p)[0]
                d = np.stack([np.abs(w[:, ax] - v) for v in vals]); i = d.argmin(0); ok = d.min(0) < 2.5
                pts.append(p[ok]); axis.append(np.full(ok.sum(), ax)); val.append(np.float64(vals)[i[ok]])
        pairs = None
        if posts is not None and len(posts):
            w = reg.proj(Gi, posts)[0]; d = np.linalg.norm(w[:, None] - POSTS[None], axis=2); ok = d.min(1) < 5
            pairs = (posts[ok], POSTS[d.argmin(1)[ok]])
        if not pts or sum(len(p) for p in pts) < 40: break
        x = fit(x, np.vstack(pts), np.concatenate(axis), np.concatenate(val), pairs, 40)
    G2 = camera.homography(*cam(x)); share2, n2 = explained(G2, P, posts)
    if share2 + 0.08 * n2 >= score: G, share, n = G2, share2, n2
    return float(share + 0.08 * n), G
