"""Tracking with no hand-checked crops and no manual overrides. Per-match setting: the two kit colours.
Kit groups are found by clustering torso/shorts/sock colours of everyone on the pitch.
usage: track_auto.py   -> work/v3/<passage>_tr.pkl, then team agreement with the reviewed tracks"""
# the .pkl files read here are this pipeline's own intermediate outputs
import sys, glob, pickle, numpy as np, cv2
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); import reg, events
from teams_auto import feature, kmeans
from scipy.optimize import linear_sum_assignment

KITS = {0: "blue", 1: "green"}                                  # match setting: France, South Africa
HUE = {"red": (0, 7), "yellow": (1,), "green": (2, 3), "blue": (4, 5), "purple": (6,)}     # columns of the hue histogram
RANGES = {"s313": (23, 300), "s_b": (36, 232), "s_c": (16, 156), "s_d": (80, 288), "s_e": (46, 212), "s_f": (16, 150)}
K = 6

def people(shot, a, b):
    """every detection standing on the pitch, with its ground position and colour feature"""
    fs = sorted(glob.glob(f"work/v2/{shot}/*.jpg")); det = pickle.load(open(f"work/v2/{shot}_det.pkl", "rb"))
    Hs = dict(pickle.load(open(f"work/v3/{shot}_H.pkl", "rb"))[0]); frames = {}   # automatic registration
    for i in range(a - 1, b):
        im = cv2.imread(fs[i])
        if i not in Hs:                                          # past the line-fitted range: camera motion only
            H = reg.motion(cv2.imread(fs[i - 1], 0), cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), det[i - 1]) @ Hs[i - 1]; Hs[i] = H / H[2, 2]
        Hi = np.linalg.inv(Hs[i]); rows = []
        for box, conf, poly in det[i]:
            x1, y1, x2, y2 = box
            low = poly[poly[:, 1] > y2 - 0.08 * (y2 - y1)] if len(poly) > 2 else []
            foot = np.array([low[:, 0].mean() if len(low) else (x1 + x2) / 2, y2 - 2])
            w = reg.proj(Hi, reg.und(foot)[None])[0][0]
            if not (-reg.DEAD - 0.5 < w[0] < 2 * reg.HALF + reg.DEAD and -1.5 < w[1] < reg.W + 1.5): continue
            f = feature(im, box, poly)
            rows.append(dict(box=box, conf=conf, poly=poly, foot=foot, w=w, f=f))
        rows.sort(key=lambda r: -r["conf"]); keep = []
        for r in rows:
            if all(np.linalg.norm(r["w"] - k["w"]) > 0.35 for k in keep): keep.append(r)
        frames[i] = keep
    return frames

def name_clusters(C):
    """give each colour cluster a team from the configured kit colours; what matches neither is an official or other"""
    names = []
    for c in C:
        shirt = c[:11] ** 2                                      # features are square-rooted shares
        white, dark, hue = shirt[0], shirt[1], shirt[3:11]
        share = {t: sum(hue[j] for j in HUE[col]) for t, col in KITS.items()}
        t = max(share, key=share.get)
        names.append(t if share[t] > 0.25 and share[t] > white else 2)
    return names

def fit_kits(all_frames):
    X = np.array([r["f"] for frames in all_frames.values() for i, rows in frames.items() if i % 4 == 0 for r in rows if r["f"] is not None and r["conf"] > 0.5])
    _, C = kmeans(X, K, 10)
    return C, name_clusters(C)

def prob(f, C, names):
    if f is None: return np.full(3, 1 / 3)
    d = ((C - f) ** 2).sum(1); q = np.exp(-(d - d.min()) / 0.15); q /= q.sum()
    p = np.zeros(3)
    for k, t in enumerate(names): p[t] += q[k]
    return p

def track(frames, first, last):
    tracks, live = [], []
    for i in range(first, last + 1):
        rows = frames[i]
        C = np.full((len(live), len(rows)), 1e6)
        for a, t in enumerate(live):
            gap = i - t["last"]; pred = t["pos"] + t["vel"] * min(gap, 10)
            for b, r in enumerate(rows):
                d = np.linalg.norm(r["w"] - pred)
                if d < 1.6 + 0.3 * gap: C[a, b] = d + 2.0 * np.abs(r["p"] - t["p"]).sum() + 0.05 * gap
        used = set()
        if C.size:
            for a, b in zip(*linear_sum_assignment(C)):
                if C[a, b] < 1e5:
                    t, r = live[a], rows[b]; gap = i - t["last"]
                    t["vel"] = 0.8 * t["vel"] + 0.2 * np.clip((r["w"] - t["pos"]) / gap, -0.4, 0.4)
                    t["pos"], t["last"] = r["w"], i; t["p"] = 0.9 * t["p"] + 0.1 * r["p"]; t["rows"][i] = r; used.add(b)
        for b, r in enumerate(rows):
            if b not in used and r["conf"] > 0.4:
                t = dict(pos=r["w"], vel=np.zeros(2), last=i, p=r["p"], rows={i: r}); tracks.append(t); live.append(t)
        live = [t for t in live if i - t["last"] <= 20]
    tracks = [t for t in tracks if len(t["rows"]) >= 10]
    for t in tracks:
        ks = sorted(t["rows"]); P = np.array([t["rows"][k]["p"] for k in ks])
        t["team"] = int(P.sum(0).argmax()); t["team_f"] = {}
        for n, k in enumerate(ks):
            t["team_f"][k] = int(P[max(0, n - 30):n + 31].sum(0).argmax())
    return tracks

def agreement():
    """same box in the reviewed run and here: same team?"""
    hit = np.zeros(3); tot = np.zeros(3)
    for shot in events.SHOTS:
        n = shot["dir"]; S = pickle.load(open(f"work/v2/{n}_prep.pkl", "rb"))
        d = pickle.load(open(f"work/v3/{n}_tr.pkl", "rb"))
        mine = {}
        for t in d["tracks"]:
            for i, r in t["rows"].items(): mine[(i, tuple(r["box"].astype(int)))] = t["team_f"][i]
        for i, ps in S["ppl"].items():
            for p in ps:
                if p["box"] is None: continue
                k = (i, tuple(p["box"].astype(int)))
                if k in mine: tot[p["team"]] += 1; hit[p["team"]] += mine[k] == p["team"]
    print("team agreement with the reviewed run: %.1f%% of %d boxes (FRA %.1f, RSA %.1f, officials %.1f)" %
          (100 * hit.sum() / tot.sum(), tot.sum(), *(100 * hit / np.maximum(tot, 1))))

if __name__ == "__main__":
    all_frames = {}
    for n, (a, b) in RANGES.items():
        all_frames[n] = people(n, a, b); print(n, "read", flush=True)
    C, names = fit_kits(all_frames)
    print("colour groups ->", [{0: "FRA", 1: "RSA", 2: "other"}[t] for t in names])
    for n, (a, b) in RANGES.items():
        frames = all_frames[n]
        for rows in frames.values():
            for r in rows: r["p"] = prob(r["f"], C, names)
        tracks = track(frames, a - 1, b - 1)
        pickle.dump(dict(tracks=tracks, first=a - 1, last=b - 1, kits=(C, names)), open(f"work/v3/{n}_tr.pkl", "wb"))
        print(n, "tracks", len(tracks))
    agreement()
