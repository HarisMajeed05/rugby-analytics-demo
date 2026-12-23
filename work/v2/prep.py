"""Turn tracks + registration + event log into smoothed pitch trajectories, the ball path and running statistics."""
import sys, pickle, glob, numpy as np, cv2
sys.path.insert(0, "work/v2"); import reg, events
from scipy.signal import savgol_filter
L, W = reg.HALF, reg.W
FPS = 25.0

def build(shot):
    name = shot["dir"]; a, b = shot["play"]; fs = sorted(glob.glob(f"work/v2/{name}/*.jpg"))
    d = pickle.load(open(f"work/v2/{name}_tr.pkl", "rb")); det = pickle.load(open(f"work/v2/{name}_det.pkl", "rb"))
    Hs = dict(pickle.load(open(f"work/v2/{name}_H2.pkl", "rb"))[0])
    for i in range(a - 1, b):                                  # outside the line-fitted range, carry on with camera motion
        if i not in Hs:
            H = reg.motion(cv2.imread(fs[i - 1], 0), cv2.imread(fs[i], 0), det[i - 1]) @ Hs[i - 1]; Hs[i] = H / H[2, 2]
    Hi = {i: np.linalg.inv(Hs[i]) for i in range(a - 1, b)}
    world = lambda i, p: reg.proj(Hi[i], reg.und(np.float64(p))[None])[0][0]
    ppl = {i: [] for i in range(a - 1, b)}; segs = []; ident = {}
    for j, t in enumerate(d["tracks"]):
        if j in events.DROP.get(name, ()): continue
        force = events.TEAM.get(name, {}).get(j)
        keys = [k for k in sorted(t["rows"]) if a - 1 <= k < b]
        if not keys: continue
        tm = {k: (force if force is not None else t["team_f"][k]) for k in keys}
        chunks = [[keys[0]]]
        for p, k in zip(keys, keys[1:]):                      # cut at identity switches and impossible jumps
            jump = np.linalg.norm(t["rows"][k]["w"] - t["rows"][p]["w"])
            if k - p > 20 or tm[k] != tm[p] or jump > 1.0 + 0.4 * (k - p): chunks.append([k])
            else: chunks[-1].append(k)
        for c in chunks:
            if len(c) < 6: continue
            full = np.arange(c[0], c[-1] + 1)
            # extend with camera motion frames so positions exist on every frame
            P = np.stack([np.interp(full, c, [t["rows"][k]["w"][q] for k in c]) for q in (0, 1)], 1)
            med = np.median(P, 0)
            if tm[c[0]] < 2 and not (-reg.DEAD < med[0] < 2 * L + reg.DEAD and -0.8 < med[1] < W + 0.8): continue
            win = min(21, (len(full) - 1) // 2 * 2 + 1)
            S = savgol_filter(P, win, 2, axis=0, mode="interp") if win >= 5 else P
            V = np.gradient(S, axis=0) * FPS if len(S) > 2 else np.zeros_like(S)
            spd = np.linalg.norm(V, axis=1)
            seg = dict(track=j, team=tm[c[0]], first=int(full[0]), S=S, spd=spd)
            segs.append(seg)
            for n, i in enumerate(full):
                r = t["rows"].get(int(i))
                ppl[int(i)].append(dict(track=j, seg=len(segs) - 1, team=seg["team"], w=S[n], spd=float(spd[n]), box=None if r is None else r["box"], poly=None if r is None else r["poly"]))

    def who(i, j):
        for p in ppl[i]:
            if p["track"] == j: return p
        return None

    # ball: image position (when marked) and pitch position for every frame
    ball = {i: dict(kind=None) for i in range(a - 1, b)}; missing = []
    last_w = None
    for kind, f1, f2, arg in shot["ball"]:
        r = range(max(f1, a) - 1, min(f2, b))
        if kind == "hold":
            for i in r:
                p = who(i, arg)
                if p is None:
                    near = [k for k in r if who(k, arg) is not None]
                    if not near: missing.append((arg, i + 1)); continue
                    p = who(min(near, key=lambda k: abs(k - i)), arg)
                    ball[i] = dict(kind="hold", w=p["w"], team=p["team"], carrier=None)
                    continue
                ball[i] = dict(kind="hold", w=p["w"], team=p["team"], carrier=arg)
                last_w = p["w"]
        elif kind == "ruck":
            team = next((e[2] for e in reversed(shot["events"]) if e[0] <= f1 + 30 and e[1] in ("RUCK", "MAUL")), shot["attack"])
            for i in r:
                P = [who(i, j)["w"] for j in arg if who(i, j) is not None]
                if P: last_w = np.median(P, 0)
                ball[i] = dict(kind="ruck", w=last_w, team=team)
        elif kind in ("air", "loose"):
            ks = [(f - 1, world(f - 1, (x, y))) for f, x, y in arg if a <= f <= b]
            start = ball.get(max(f1, a) - 2, {}).get("w"); end = None
            nxt = [s for s in shot["ball"] if s[1] == f2 + 1 and s[0] == "hold"]
            if nxt:
                p = who(min(nxt[0][1], b) - 1, nxt[0][3]); end = None if p is None else p["w"]
            pts = ks[:]
            if start is not None and (not ks or ks[0][0] > r[0] + 2): pts = [(r[0], start)] + pts
            flight = None
            if kind == "air" and start is not None:               # on the map a flight runs from the thrower to where it comes down
                nx = next((s for s in shot["ball"] if s[1] == f2 + 1), None); land = None
                if nx and nx[0] == "hold" and end is not None: land = (min(nx[1], b) - 1, end)
                elif nx and nx[0] == "loose": land = (nx[3][0][0] - 1, world(nx[3][0][0] - 1, nx[3][0][1:]))
                if land: flight = [(r[0] - 1, start), land]
            if end is not None: pts = [p for p in pts if p[0] < r[-1]] + [(r[-1] + 1, end)]
            pts.sort(key=lambda p: p[0])
            for i in r:
                path = flight or pts
                w = np.array([np.interp(i, [p[0] for p in path], [p[1][q] for p in path]) for q in (0, 1)])
                px = None
                for (k1, w1), (k2, w2) in zip(ks, ks[1:]):
                    if k1 <= i <= k2 and k2 - k1 <= 20:          # marked closely enough to draw on the video
                        g = w1 + (w2 - w1) * (i - k1) / (k2 - k1)
                        px = reg.dist(reg.proj(Hs[i], g[None])[0])[0]
                if px is None:
                    hit = [f for f, x, y in arg if f - 1 == i]
                    if hit: px = np.float64(next((x, y) for f, x, y in arg if f - 1 == i))
                ball[i] = dict(kind=kind, w=w, px=px, team=shot["attack"])
                last_w = w
        else:                                                   # grounded: stays where it was
            for i in r: ball[i] = dict(kind="down", w=last_w, team=shot["attack"])
    # snap marked flight positions to the white blob
    for i, q in ball.items():
        if q.get("px") is None: continue
        g = cv2.cvtColor(cv2.imread(fs[i]), cv2.COLOR_BGR2HSV); x, y = q["px"].astype(int)
        if not (30 < x < 1890 and 30 < y < 1050): q["px"] = None; continue
        roi = g[y - 22:y + 23, x - 22:x + 23]
        m = ((roi[..., 2] > 165) & (roi[..., 1] < 90)).astype(np.uint8)
        n, _, st, cen = cv2.connectedComponentsWithStats(m)
        cand = [cen[k] for k in range(1, n) if 8 <= st[k, 4] <= 300 and max(st[k, 2], st[k, 3]) <= 26]
        if cand:
            c = min(cand, key=lambda c: np.hypot(*(c - 22))); q["px"] = np.float64((x - 22 + c[0], y - 22 + c[1]))
    return dict(shot=shot, fs=fs, H=Hs, Hi=Hi, ppl=ppl, segs=segs, ball=ball, missing=missing)

def direction(shot, C):
    """+1 if the attacking side is going towards increasing X"""
    a, b = shot["play"]
    return {"s313": 1}.get(shot["dir"], -1) if C is None else C

if __name__ == "__main__":
    for shot in events.SHOTS:
        S = build(shot); a, b = shot["play"]
        pickle.dump(S, open(f"work/v2/{shot['dir']}_prep.pkl", "wb"))
        kinds = [S["ball"][i]["kind"] for i in range(a - 1, b)]
        track = [(i + 1, None if S["ball"][i].get("w") is None else S["ball"][i]["w"].round(1).tolist(), S["ball"][i]["kind"]) for i in range(a - 1, b, 24)]
        sp = [s["spd"].max() for s in S["segs"] if s["team"] < 2 and len(s["S"]) > 25]
        print(shot["dir"], "missing carrier", S["missing"][:5], "no ball", kinds.count(None), "speed p50/p90/max", np.percentile(sp, [50, 90, 100]).round(1))
        print("  ball", track)
