"""Per-frame pitch registration: KLT motion prior + robust point-to-line fit of the pitch model to the painted lines.
World: X metres along the pitch from the try line, Y metres across from the left touchline (of the first keyframe)."""
import os, sys, glob, pickle, numpy as np, cv2

# dimensions fitted from the painted lines of this stadium (see hand.py)
HALF, W, DEAD, K1 = 47.4, 69.6, 8.0, -0.025
if "PITCH" in os.environ: HALF, W = (float(v) for v in os.environ["PITCH"].split(","))   # another ground: halfway-to-try-line, width
SOLID_X, DASH_X = [-DEAD, 0, 22, HALF, 2 * HALF - 22, 2 * HALF, 2 * HALF + DEAD], [5, HALF - 10, HALF + 10, 2 * HALF - 5]
SOLID_Y, DASH_Y = [0, W], [5, 15, W - 15, W - 5]

def model():
    pts, dirs = [], []
    for X in SOLID_X + DASH_X:
        for y in np.arange(0, W + .01, 0.5):
            pts.append((X, y)); dirs.append((0, 1))
    for Y in SOLID_Y + DASH_Y:
        for x in np.arange(-DEAD if Y in SOLID_Y else 0, 2 * HALF + .01, 0.5):
            pts.append((x, Y)); dirs.append((1, 0))
    return np.float64(pts), np.float64(dirs)
MP, MD = model()
C = np.array([960., 540.])

def und(p):
    """image pixel -> undistorted pixel"""
    d = (p - C) / 960.0
    return C + d * (1 + K1 * (d ** 2).sum(-1, keepdims=True)) * 960

def dist(u):
    """undistorted pixel -> image pixel (clamped far outside the frame, where the model is not valid)"""
    d = (u - C) / 960.0
    far = (d ** 2).sum(-1) > 4.0
    x = d.copy()
    for _ in range(6):
        x = d / (1 + K1 * np.minimum((x ** 2).sum(-1, keepdims=True), 4.0))
    out = C + x * 960
    out[far] = u[far]
    return out

def response(im, det):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))).astype(np.float32)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    grass = ((hsv[..., 0] > 28) & (hsv[..., 0] < 90) & (hsv[..., 1] > 70)).astype(np.uint8)
    grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    grass = cv2.erode(grass, np.ones((5, 5), np.uint8))
    th *= grass
    for b, _, _ in det:
        x1, y1, x2, y2 = b.astype(int)
        th[max(0, y1 - 4):y2 + 6, max(0, x1 - 4):x2 + 4] = 0
    th[850:1060, 1660:1860] = 0            # broadcaster logo
    return cv2.GaussianBlur(th, (0, 0), 1.0)

def proj(H, p):
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:3], q[:, 2]

def img_proj(H, p):
    q, z = proj(H, p)
    return dist(q), z

def front(H):
    """sign of the third coordinate for grass that is in front of the camera (the pitch origin itself may be behind it)"""
    return np.sign(np.linalg.solve(H, [960.0, 700.0, 1.0])[2])

def matches(H, R, win, thr):
    h, w = R.shape
    p, z = img_proj(H, MP); p2, z2 = img_proj(H, MP + 0.25 * MD)
    t = p2 - p; n = np.c_[-t[:, 1], t[:, 0]]; n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    ok = (z * front(H) > 0) & (p[:, 0] > 3) & (p[:, 0] < w - 4) & (p[:, 1] > 3) & (p[:, 1] < h - 4)
    idx = np.where(ok)[0]
    if len(idx) == 0:
        return idx, np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
    offs = np.arange(-win, win + 1, 1.0)
    s = p[idx, None, :] + offs[None, :, None] * n[idx, None, :]
    v = cv2.remap(R, s[..., 0].astype(np.float32), s[..., 1].astype(np.float32), cv2.INTER_LINEAR)
    k = v.argmax(1); peak = v[np.arange(len(idx)), k]
    good = (peak > thr) & (k > 0) & (k < len(offs) - 1)
    k_, v_ = k[good], v[good]
    a, b, c = v_[np.arange(len(k_)), k_ - 1], v_[np.arange(len(k_)), k_], v_[np.arange(len(k_)), k_ + 1]
    sub = 0.5 * (a - c) / (a - 2 * b + c - 1e-6)
    off = offs[k_] + np.clip(sub, -1, 1)
    gi = idx[good]
    return gi, p[gi] + off[:, None] * n[gi], n[gi], off

ANCH = np.float64([[x, y] for x in (160, 960, 1760) for y in (120, 540, 960)])

def fit(H, gi, q, n, delta, prior=None, lam=0.012):
    """Gauss-Newton on the 8 homography parameters, point-to-line residuals with Huber weights."""
    X = MP[gi]
    a = und(q); b = und(q + 4 * n); d = b - a              # normal direction in undistorted space
    q, n = a, d / np.linalg.norm(d, axis=1, keepdims=True)
    base = np.ones(len(X))
    if prior is not None:
        Xa = proj(np.linalg.inv(prior), ANCH)[0]           # where the camera motion says these pixels are on the pitch
        w_a = max(2.0, lam * len(X))
        X = np.r_[X, Xa, Xa]; q = np.r_[q, ANCH, ANCH]
        n = np.r_[n, np.tile([1.0, 0], (9, 1)), np.tile([0, 1.0], (9, 1))]
        base = np.r_[base, np.full(18, w_a)]
    T = np.array([[1 / 960, 0, -1], [0, 1 / 960, -0.5625], [0, 0, 1]])
    S = np.array([[1 / 50, 0, -1], [0, 1 / 50, -0.7], [0, 0, 1]])
    G = T @ H @ np.linalg.inv(S); G /= G[2, 2]
    Xn = np.c_[X, np.ones(len(X))] @ S.T
    qn = (np.c_[q, np.ones(len(q))] @ T.T)[:, :2]
    p = G.ravel()[:8].copy()
    for _ in range(8):
        M = np.append(p, 1).reshape(3, 3)
        h = Xn @ M.T
        uv = h[:, :2] / h[:, 2:]
        r = ((uv - qn) * n).sum(1) * 960
        J = np.zeros((len(X), 8))
        J[:, 0:3] = n[:, :1] * Xn / h[:, 2:]
        J[:, 3:6] = n[:, 1:] * Xn / h[:, 2:]
        J[:, 6:8] = -((n * uv).sum(1, keepdims=True)) * Xn[:, :2] / h[:, 2:]
        J *= 960
        w = np.where(np.abs(r) < delta, 1.0, delta / np.abs(r))
        w[np.abs(r) > 4 * delta] = 0
        if prior is not None:
            w[-18:] = 1.0
        w = w * base
        A = (J * w[:, None]).T @ J + 1e-3 * np.eye(8)
        p -= np.linalg.solve(A, (J * w[:, None]).T @ r)
    G = np.append(p, 1).reshape(3, 3)
    H2 = np.linalg.inv(T) @ G @ S
    return H2 / H2[2, 2]

def refine(H, R, wins=(24, 14, 8, 5, 4), prior=None):
    for win in wins:
        gi, q, n, off = matches(H, R, win, 14)
        if len(gi) < 40: break
        H = fit(H, gi, q, n, max(1.5, win / 6), prior)
    gi, q, n, off = matches(H, R, 6, 14)
    inl = np.abs(off) < 2.0
    vis, z = img_proj(H, MP)
    visible = ((vis[:, 0] > 3) & (vis[:, 0] < R.shape[1] - 4) & (vis[:, 1] > 3) & (vis[:, 1] < R.shape[0] - 4)).sum()
    return H, dict(n=int(inl.sum()), frac=float(inl.sum() / max(visible, 1)), rms=float(np.sqrt(np.mean(off[inl] ** 2))) if inl.any() else 99,
                   lines=len(set(map(tuple, np.c_[MD[gi[inl]], np.where(MD[gi[inl]][:, 1] > 0.5, MP[gi[inl]][:, 0], MP[gi[inl]][:, 1])]))))

def draw(a, H):
    for vals, axis, col in ((SOLID_X, 0, (0, 255, 255)), (DASH_X, 0, (0, 165, 255)), (SOLID_Y, 1, (255, 0, 255)), (DASH_Y, 1, (255, 255, 0))):
        for val in vals:
            t = np.linspace(0, W, 300) if axis == 0 else np.linspace(-DEAD, 2 * HALF + DEAD, 500)
            p = np.c_[np.full_like(t, val), t] if axis == 0 else np.c_[t, np.full_like(t, val)]
            q, z = img_proj(H, p); z = z * front(H)
            for j in range(len(q) - 1):
                if z[j] > 0 and z[j + 1] > 0 and np.abs(q[j:j + 2]).max() < 4000:
                    cv2.line(a, tuple(q[j].astype(int)), tuple(q[j + 1].astype(int)), col, 1, cv2.LINE_AA)
    return a

def motion(g0, g1, det):
    mask = np.full(g0.shape, 255, np.uint8)
    for b, _, _ in det:
        x1, y1, x2, y2 = b.astype(int); mask[max(0, y1 - 8):y2 + 8, max(0, x1 - 8):x2 + 8] = 0
    mask[850:1060, 1660:1860] = 0; mask[:150, :520] = 0
    p0 = cv2.goodFeaturesToTrack(g0, 1500, 0.005, 9, mask=mask)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(31, 31), maxLevel=4)
    p0b, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, winSize=(31, 31), maxLevel=4)
    ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(p0 - p0b, axis=2)[:, 0] < 0.8)
    M, _ = cv2.findHomography(und(p0[ok][:, 0]), und(p1[ok][:, 0]), cv2.RANSAC, 2.0)
    return M

def run(shot, key, corr, first, last, H_init=None):
    fs = sorted(glob.glob(f"work/v2/{shot}/*.jpg"))
    det = pickle.load(open(f"work/v2/{shot}_det.pkl", "rb"))
    if H_init is None:
        img = np.float64([c[0] for c in corr]); wld = np.float64([c[1] for c in corr])
        H0, _ = cv2.findHomography(wld, und(img), 0)
    else:
        H0 = H_init
    im = cv2.imread(fs[key])
    R = response(im, det[key])
    Hk, st = refine(H0, R, (30, 20, 12, 8, 5, 4))
    if st["n"] < 30: Hk = H0
    print(shot, "keyframe", st)
    Hs, stats = {key: Hk}, {key: st}
    for order in (range(key + 1, last + 1), range(key - 1, first - 1, -1)):
        prev, gprev, Hp = key, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), Hk
        for i in order:
            cur = cv2.imread(fs[i]); g = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
            M = motion(gprev, g, det[prev])
            prior = M @ Hp; prior /= prior[2, 2]
            H, s = refine(prior, response(cur, det[i]), (10, 7, 5, 4), prior=prior)
            # weak fit (few lines) or a jump away from the camera motion: keep the motion estimate
            u = np.array([[200., 200], [1700, 200], [1700, 900], [200, 900]])
            back = proj(np.linalg.inv(prior / prior[2, 2]), u)[0]
            H = H / H[2, 2]
            if s["n"] < 30 or np.linalg.norm(proj(H, back)[0] - u, axis=1).max() > 30:
                H = prior; s = dict(s, weak=True)
            Hs[i], stats[i] = H / H[2, 2], s
            prev, gprev, Hp = i, g, Hs[i]
    pickle.dump((Hs, stats), open(f"work/v2/{shot}_H.pkl", "wb"))
    ks = sorted(Hs)
    print("weak frames", sum(stats[i].get("weak", False) for i in ks), "of", len(ks))
    for k in ("n", "rms", "lines"):
        v = np.array([stats[i][k] for i in ks]); print(k, "min/median/max", v.min().round(2), np.median(v).round(2), v.max().round(2))
    tiles = []
    for i in np.linspace(first, last, 12).astype(int):
        a = draw(cv2.imread(fs[i]), Hs[i])
        a = cv2.resize(a, (960, 540)); cv2.putText(a, f"{i+1} n{stats[i]['n']} r{stats[i]['rms']:.1f}", (10, 530), 0, 0.8, (0, 255, 255), 2)
        tiles.append(a)
    cv2.imwrite(f"work/v2/{shot}_overlay.jpg", np.vstack([np.hstack(tiles[j:j + 2]) for j in range(0, 12, 2)]))
