"""Registration of a whole passage with no hand-marked points.
The network labels line pixels and post bases on every 4th frame. Those are carried into common views by the camera motion
and solved (as a free homography and as a real camera). The solution that explains the most frames starts a frame-by-frame
line fit, and confident later solutions take over when they fit clearly better.
usage: reg_auto.py <model> <passage> [modes...]   -> work/v3/<passage>_H.pkl, error against the verified registration"""
# the .pkl files read here are this pipeline's own intermediate outputs
import sys, os, glob, pickle, numpy as np, cv2
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); import reg, camera
from reg_net import load_net, registrations, XTYPE, YTYPE, HALF, W
from reg_solve import solve, error
from reg_cam import solve_cam, split, fit, params, cam, explained, POSTS
from reg_cache import RANGES, observe

MIRRORS = [np.eye(3), np.float64([[-1, 0, 2 * HALF], [0, 1, 0], [0, 0, 1]]), np.float64([[1, 0, 0], [0, -1, W], [0, 0, 1]]),
           np.float64([[-1, 0, 2 * HALF], [0, -1, W], [0, 0, 1]])]
GRID = reg.und(np.float64([[x, y] for x in range(200, 1800, 200) for y in range(300, 1000, 150)]))

def gap(H, ref):
    return float(np.median(np.linalg.norm(reg.proj(np.linalg.inv(H), GRID)[0] - reg.proj(np.linalg.inv(ref), GRID)[0], axis=1)))

def align(H, ref):
    """the same camera written in ref's choice of pitch ends and sides"""
    return min((H @ m for m in MIRRORS), key=lambda G: gap(G, ref))

def distortion(H):
    """(skew, scale mismatch, camera height) of the view; a real camera has the first two near zero"""
    s = split(H)
    if s is None: return 1.0, 1.0, 0.0
    C, T, f = s
    h = np.float64([[1 / f, 0, -960 / f], [0, 1 / f, -540 / f], [0, 0, 1]]) @ H
    n1, n2 = np.linalg.norm(h[:, 0]), np.linalg.norm(h[:, 1])
    return abs(h[:, 0] @ h[:, 1]) / (n1 * n2), abs(np.log(n1 / n2)), abs(C[2])

def plausible(H):
    """near 1 for a view a camera at a sensible height could give (verified good ones: skew < 0.07, mismatch < 0.03)"""
    skew, ratio, height = distortion(H)
    return float(np.exp(-(skew / 0.1) ** 2 - (ratio / 0.06) ** 2)) * (1.0 if 6 < height < 60 else 0.2)

def camera_refine(H, R, wins, prior=None, posts=None):
    """line fit that keeps to what a level camera can produce"""
    s = split(H if prior is None else prior)
    if s is None: return reg.refine(H, R, wins, prior=prior)
    x = params(*s); pairs = None
    if posts is not None and len(posts):                             # post bases seen near this frame: known points
        w = reg.proj(np.linalg.inv(H), posts)[0]; d = np.linalg.norm(w[:, None] - POSTS[None], axis=2); ok = d.min(1) < 6
        if ok.any(): pairs = (posts[ok], POSTS[d.argmin(1)[ok]])
    for win in wins:
        gi, q, n, off = reg.matches(camera.homography(*cam(x)), R, win, 14)
        if len(gi) < 40: break
        if len(gi) > 500: i = np.linspace(0, len(gi) - 1, 500).astype(int); gi, q = gi[i], q[i]
        axis = (reg.MD[gi][:, 0] > 0.5).astype(int)
        val = np.where(axis == 0, reg.MP[gi][:, 0], reg.MP[gi][:, 1])
        x = fit(x, reg.und(q), axis, val, pairs, iters=12)
    G = camera.homography(*cam(x))
    _, st = reg.refine(G, R, ())                                     # statistics only
    return G, st

GROUPS = [(0, [-reg.DEAD, 2 * HALF + reg.DEAD]), (0, [0, 2 * HALF]), (0, [5, 2 * HALF - 5]), (0, [22, 2 * HALF - 22]),
          (0, [HALF - 10, HALF + 10]), (0, [HALF]), (1, [0, W]), (1, [5, 15, W - 15, W - 5])]     # the two tick lines look alike
CLASSES = [(1,), (2,), (3,), (4,), (5,), (6,), (7,), (8, 9)]
MX = reg.MD[:, 1] > 0.5                                              # model points that lie on lines of constant X

def labelled(H, pts, reach):
    """network line pixels matched to the nearest model point on a line of their kind -> (model index, image point, normal)"""
    Hi = np.linalg.inv(H); gi, q = [], []
    for (axis, vals), classes in zip(GROUPS, CLASSES):
        p = np.vstack([pts[c] for c in classes])
        if not len(p): continue
        p = p[:: max(1, len(p) // 120)]
        w = reg.proj(Hi, p)[0]
        d = np.abs(w[:, axis][:, None] - np.float64(vals)); k = d.argmin(1); ok = d[np.arange(len(p)), k] < reach
        if not ok.any(): continue
        val = np.float64(vals)[k[ok]]
        on = np.flatnonzero((MX if axis == 0 else ~MX) & (np.abs(reg.MP[:, axis][:, None] - np.float64(vals)).min(1) < 0.01))
        cost = 1e4 * np.abs(reg.MP[on, axis][None] - val[:, None]) + np.abs(reg.MP[on, 1 - axis][None] - w[ok][:, 1 - axis][:, None])
        gi.append(on[cost.argmin(1)]); q.append(p[ok])
    if not gi: return np.int64([]), np.zeros((0, 2)), np.zeros((0, 2))
    gi = np.concatenate(gi); q = reg.dist(np.vstack(q))
    t = reg.img_proj(H, reg.MP[gi] + 0.25 * reg.MD[gi])[0] - reg.img_proj(H, reg.MP[gi])[0]
    n = np.c_[-t[:, 1], t[:, 0]] / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
    return gi, q, n
KEEP = np.float64([0.3, 0.3, 0.2, 4.0, 4.0, 0.05, 0.02])          # how far position, aim, roll, zoom drift in one frame

def camera_step(start, R, pts, posts=None):
    """one level camera that agrees with this frame's painted lines and labels and barely moved since the last frame"""
    s = split(start)
    if s is None: return None
    x = params(*s); keep = (x.copy(), KEEP)
    for reach, win in ((9.0, None), (5.0, None), (2.5, 12), (2.0, 7), (2.0, 5), (2.0, 4)):
        H = camera.homography(*cam(x))
        gi, q, n = labelled(H, pts, reach)
        if win:
            mi, mq, mn, off = reg.matches(H, R, win, 14)
            gi, q = np.r_[gi, mi], np.vstack([q, mq])
        if len(gi) < 40: return None
        axis = (reg.MD[gi][:, 0] > 0.5).astype(int); val = np.where(axis == 0, reg.MP[gi][:, 0], reg.MP[gi][:, 1])
        pairs = None
        if posts is not None and len(posts):
            w = reg.proj(np.linalg.inv(H), posts)[0]; d = np.linalg.norm(w[:, None] - POSTS[None], axis=2); ok = d.min(1) < 6
            if ok.any(): pairs = (posts[ok], POSTS[d.argmin(1)[ok]])
        x = fit(x, reg.und(q), axis, val, pairs, 10, keep)
    return camera.homography(*cam(x))

def lone_line(H, pts):
    """True when at most one along-pitch line is labelled: a free homography then has nothing to hold its width"""
    P = np.vstack([pts[7], pts[8], pts[9]])
    if not len(P): return True
    y = reg.proj(np.linalg.inv(H), P)[0][:, 1]
    hist = np.histogram(y, bins=np.arange(-12, W + 12, 3.0))[0]
    peaks = [k for k in np.flatnonzero(hist > 0.15 * len(y))]
    return len(peaks) == 0 or peaks[-1] - peaks[0] <= 1

def anchored_refine(H, R, wins, pts, prior=None):
    """line fit that also has to agree with what the network labels in this frame, so it cannot slide along a lone dash"""
    for reach, delta in ((9.0, 60.0), (5.0, 25.0), (2.5, 10.0)):     # pull in from afar first
        gi, q, n = labelled(H, pts, reach)
        if len(gi) < 40: break
        H = reg.fit(H, gi, q, n, delta, prior)
    for win in wins:
        gi, q, n, off = reg.matches(H, R, win, 14)
        lgi, lq, ln = labelled(H, pts, 2.0)
        if len(gi) + len(lgi) < 40: break
        H = reg.fit(H, np.r_[gi, lgi], np.vstack([q, lq]), np.vstack([n, ln]), max(2.5, win / 3), prior)
    return reg.refine(H, R, (5, 4), prior=prior)

DEV = ("s313", "s_b", "s_c", "s_d", "s_e", "s_f")

def run(model, shot, mode="auto"):
    a, b = RANGES[shot]; first, last = a - 1, b - 1
    fs = sorted(glob.glob(f"work/v2/{shot}/*.jpg")); det = pickle.load(open(f"work/v2/{shot}_det.pkl", "rb"))
    motion_file = f"work/v3/{shot}_M.pkl"
    if os.path.exists(motion_file): M = pickle.load(open(motion_file, "rb"))
    else:
        M = {}; prev = cv2.imread(fs[first], 0)
        for i in range(first + 1, last + 1):
            cur = cv2.imread(fs[i], 0); M[i] = reg.motion(prev, cur, det[i - 1]); prev = cur
        pickle.dump(M, open(motion_file, "wb"))
    def chain(j, k):
        H = np.eye(3)
        for i in range(min(j, k) + 1, max(j, k) + 1): H = M[i] @ H
        return H if k >= j else np.linalg.inv(H)
    sampled = list(range(first, last + 1, 4))
    cache = f"work/v3/obs_{model}.pkl"
    stored = pickle.load(open(cache, "rb")) if os.path.exists(cache) else {}
    if shot in stored: obs = stored[shot]
    else:
        net = load_net(model); obs = {i: observe(net, cv2.imread(fs[i])) for i in sampled}
    near = lambda P: P[np.abs(P - reg.C).max(1) < 6000] if len(P) else P
    def mosaic(r, reach):
        """line pixels and post bases of all frames within reach of r, carried into r by the camera motion"""
        use = [j for j in sampled if abs(j - r) <= reach]
        out = {}
        for c in obs[r][0]:
            parts = [reg.proj(chain(j, r), obs[j][0][c])[0] for j in use if len(obs[j][0][c])]
            P = near(np.vstack(parts)) if parts else np.zeros((0, 2))
            out[c] = P[:: max(1, len(P) // 4000)]
        parts = [reg.proj(chain(j, r), obs[j][1])[0] for j in use if len(obs[j][1])]
        posts = []                                                   # sightings of one post, merged
        for p in (near(np.vstack(parts)) if parts else []):
            k = next((k for k, q in enumerate(posts) if np.linalg.norm(p - q[0]) < 60), None)
            if k is None: posts.append([p, 1])
            else: posts[k] = [(posts[k][0] * posts[k][1] + p) / (posts[k][1] + 1), posts[k][1] + 1]
        posts = np.float64([q[0] for q in posts if q[1] >= (2 if reach else 1)]).reshape(-1, 2)
        return out, posts
    def support(h):
        r, H = h
        good = total = found = seen = 0
        for j in sampled:
            if abs(j - r) > 80: continue
            G = chain(r, j) @ H
            try: Gi = np.linalg.inv(G)
            except np.linalg.LinAlgError: continue
            for table, axis in ((XTYPE, 0), (YTYPE, 1)):
                for k, vals in table.items():
                    if not len(obs[j][0][k]): continue
                    w = reg.proj(Gi, obs[j][0][k])[0]
                    d = np.min([np.abs(w[:, axis] - v) for v in vals], axis=0)
                    good += np.clip(1.6 - d, 0, 1).sum(); total += len(d)
            if len(obs[j][1]):
                w = reg.proj(Gi, obs[j][1])[0]
                found += (np.linalg.norm(w[:, None] - POSTS[None], axis=2).min(1) < 2.0).sum(); seen += len(w)
        post = (found + 1) / (seen + 1)
        return good * (good / max(total, 1)) ** 3 * post * plausible(H), good / max(total, 1), found, seen
    hyps = []
    for r in sampled[::4]:
        for reach in (0, 40, 100):
            P, posts = mosaic(r, reach)
            for s in (solve(P), solve_cam(P, posts)):
                if s is not None and s[0] >= 0.55: hyps.append((r, s[1]))
    if not hyps: raise SystemExit(f"{shot}: no view of the passage could be solved")
    scored = [(support(h), h) for h in hyps]
    def posts_at(i):
        """post bases from the nearest network frames, carried into frame i"""
        out = [reg.proj(chain(j, i), obs[j][1])[0] for j in sampled if abs(j - i) <= 6 and len(obs[j][1])]
        return near(np.vstack(out)) if out else np.zeros((0, 2))
    def labels_at(i):
        """line pixels from the nearest network frame, carried into frame i"""
        j = min(sampled, key=lambda j: abs(j - i)); T = chain(j, i)
        return {c: (reg.proj(T, P)[0] if len(P) else P) for c, P in obs[j][0].items()}
    def refine(H, R, wins, prior=None, i=None):
        if mode == "cam": return camera_refine(H, R, wins, prior, posts_at(i))
        L = labels_at(i)
        if mode == "anchor": return anchored_refine(H, R, wins, L, prior)
        if prior is not None and lone_line(prior, L):
            G = camera_step(prior, R, L, posts_at(i))
            if G is not None: return G, dict(reg.refine(G, R, ())[1], camera=True)
        G, st = reg.refine(H, R, wins, prior=prior)
        if mode == "auto" and plausible(G / G[2, 2]) < 0.6:          # the free fit slid into an impossible view
            return camera_refine(H, R, wins, prior, posts_at(i))
        return G, st
    def on_paint(r, H):
        """refine a hypothesis on its own frame; how many along-pitch lines and line points of the picture it really hits"""
        R = reg.response(cv2.imread(fs[r]), det[r]); G, st = refine(H, R, (20, 12, 8, 5, 4), i=r); G = G / G[2, 2]
        gi, q, n, off = reg.matches(G, R, 6, 14); gi = gi[np.abs(off) < 2.0]
        y = gi[~MX[gi]]; lines = sum((np.abs(reg.MP[y, 1] - v) < 0.1).sum() >= 8 for v in (0, 5, 15, W - 15, W - 5, W))
        return G, dict(st, n=len(gi)), lines
    best = None
    for (sup, share, found, seen), (r, H) in sorted(scored, key=lambda s: -s[0][0])[:24]:
        G, st, lines = on_paint(r, H)
        sup, share, found, seen = support((r, G))
        raw = support((r, H))
        if raw[0] > 1.1 * sup: G, (sup, share, found, seen) = H, raw          # the free fit slid: keep the solved view
        score = sup * (1.0 if lines >= 2 else 0.6) * min(1.0, st["n"] / 80) ** 0.5
        if best is None or score > best[0]: best = (score, r, G, st, share, found, seen, lines)
    _, key, H1, st, share, found, seen, lines = best
    print(f"{shot}: {len(hyps)} hypotheses; start view hits {st['n']} painted points, {lines} along-pitch lines, explains {100 * share:.0f}% nearby, posts {found}/{seen}", flush=True)
    cands = {key: (H1, share)}
    for i in sampled:                                                 # single frames that solve well can re-anchor the chain
        s = solve(obs[i][0])
        if s is not None and s[0] > 0.85 and i != key and plausible(s[1]) > 0.6: cands[i] = (s[1], s[0])
    Hs, stats = {key: H1}, {key: st}
    for order in (range(key + 1, last + 1), range(key - 1, first - 1, -1)):
        p, Hp = key, H1
        for i in order:
            prior = chain(p, i) @ Hp; prior /= prior[2, 2]
            R = reg.response(cv2.imread(fs[i]), det[i])
            H, s = refine(prior, R, (10, 7, 5, 4), prior=prior, i=i); H = H / H[2, 2]
            back = reg.proj(np.linalg.inv(prior), np.float64([[200, 200], [1700, 200], [1700, 900], [200, 900]]))[0]
            jump = np.linalg.norm(reg.proj(H, back)[0] - np.float64([[200, 200], [1700, 200], [1700, 900], [200, 900]]), axis=1).max()
            L = labels_at(i)                                          # a jump is allowed when it puts clearly more labelled pixels right
            if s.get("camera"):                                       # tied to the camera already: no jump test needed
                pass
            elif s["n"] < 30 or (jump > 30 and explained(H, L)[0] < explained(prior, L)[0] + 0.05):
                H, s = prior, dict(s, weak=True)
            if i in cands:                                            # a confident fresh solve that explains more lines wins
                G = align(cands[i][0], H); G /= G[2, 2]
                G2, s2 = refine(G, R, (10, 7, 5, 4), i=i)
                if s2["n"] > 1.15 * s["n"] and s2["lines"] >= 3: H, s = G2 / G2[2, 2], s2
            Hs[i], stats[i] = H, s
            p, Hp = i, H
    # how good is this, judged without any reference: labelled pixels explained in every network frame, and a steady camera
    fits = [explained(Hs[i], obs[i][0])[0] for i in sampled]
    step = []
    for i in range(first + 1, last + 1):
        G = M[i] @ Hs[i - 1]; step.append(gap(Hs[i], G / G[2, 2]))           # metres the fit moved beyond the camera's own motion
    step = np.array(step)
    quality = float(np.mean(fits)) - 0.5 * float((step > 0.6).mean()) - 0.1 * min(float(np.percentile(step, 99)), 2.0)
    quality += 0.1 if lines >= 2 else 0.0        # a start view with two along-pitch lines cannot confuse one for another
    print(f"{shot}: quality {quality:.3f} (explained {np.mean(fits):.3f}, jumps {100 * (step > 0.6).mean():.0f}%) with {mode}")
    pickle.dump((Hs, stats), open(f"work/v3/{shot}_H_{mode}.pkl", "wb"))
    pickle.dump((Hs, stats), open(f"work/v3/{shot}_H.pkl", "wb"))
    D = np.array([distortion(Hs[i]) for i in sorted(Hs)])
    print(f"{shot}: scale mismatch median {np.median(D[:, 1]):.3f}, skew {np.median(D[:, 0]):.3f}, camera height {np.median(D[:, 2]):.0f} m")
    if shot not in DEV: return quality, Hs, stats                   # no hand-verified registration for this one
    ref = registrations(shot)
    e = np.array([error(Hs[i], ref[i]) for i in sorted(ref) if i in Hs])
    print(f"{shot} {mode}: {len(cands)} anchor frames, start {key + 1}; against the hand-verified registration: median {np.median(e):.2f} m, "
          f"90th pct {np.percentile(e, 90):.2f} m, within 1 m {100 * (e < 1).mean():.0f}% of {len(e)} frames", flush=True)
    return quality, Hs, stats

if __name__ == "__main__":
    modes = sys.argv[3:] or ["anchor", "auto"]
    res = {m: run(sys.argv[1], sys.argv[2], m) for m in modes}
    best = max(res, key=lambda m: res[m][0])
    pickle.dump(res[best][1:], open(f"work/v3/{sys.argv[2]}_H.pkl", "wb"))
    print(f"{sys.argv[2]}: kept {best}")
