"""Smoothed player positions per frame from the automatic tracks (no manual drops or team overrides)."""
# the .pkl files read here are this pipeline's own intermediate outputs
import sys, glob, pickle, numpy as np
sys.path.insert(0, "work/v2"); import reg, events
from scipy.signal import savgol_filter
L, W, FPS = reg.HALF, reg.W, 25.0

def build(name, a, b):
    d = pickle.load(open(f"work/v3/{name}_tr.pkl", "rb"))
    ppl = {i: [] for i in range(a - 1, b)}
    for j, t in enumerate(d["tracks"]):
        keys = [k for k in sorted(t["rows"]) if a - 1 <= k < b]
        if not keys: continue
        chunks = [[keys[0]]]
        for p, k in zip(keys, keys[1:]):                      # cut at identity switches and impossible jumps
            jump = np.linalg.norm(t["rows"][k]["w"] - t["rows"][p]["w"])
            if k - p > 20 or t["team_f"][k] != t["team_f"][p] or jump > 1.0 + 0.4 * (k - p): chunks.append([k])
            else: chunks[-1].append(k)
        for c in chunks:
            if len(c) < 6: continue
            full = np.arange(c[0], c[-1] + 1); team = t["team_f"][c[0]]
            P = np.stack([np.interp(full, c, [t["rows"][k]["w"][q] for k in c]) for q in (0, 1)], 1)
            med = np.median(P, 0)
            if team < 2 and not (-reg.DEAD < med[0] < 2 * L + reg.DEAD and -0.8 < med[1] < W + 0.8): continue
            win = min(21, (len(full) - 1) // 2 * 2 + 1)
            S = savgol_filter(P, win, 2, axis=0, mode="interp") if win >= 5 else P
            spd = np.linalg.norm(np.gradient(S, axis=0) * FPS, axis=1) if len(S) > 2 else np.zeros(len(S))
            for n, i in enumerate(full):
                r = t["rows"].get(int(i))
                ppl[int(i)].append(dict(track=j, team=team, w=S[n], spd=float(spd[n]), box=None if r is None else r["box"], poly=None if r is None else r["poly"]))
    return ppl

def attack_direction(ppl):
    """each side stands on its own side of the ball, so France's and South Africa's median X show who faces which way"""
    diff = []
    for P in ppl.values():
        x = [[p["w"][0] for p in P if p["team"] == t] for t in (0, 1)]
        if len(x[0]) >= 3 and len(x[1]) >= 3: diff.append(np.median(x[1]) - np.median(x[0]))
    d = 1 if np.median(diff) > 0 else -1
    return {0: d, 1: -d}, float(np.median(diff))

if __name__ == "__main__":
    for shot in events.SHOTS:
        n, (a, b) = shot["dir"], shot["play"]
        ppl = build(n, a, b); d, m = attack_direction(ppl)
        S = pickle.load(open(f"work/v2/{n}_prep.pkl", "rb"))     # reviewed run: which end it calls X = 0 may differ from ours
        hand = {(i, tuple(p["box"].astype(int))): p["w"][0] for i, ps in S["ppl"].items() for p in ps if p["box"] is not None}
        pair = np.array([(p["w"][0], hand[k]) for i, ps in ppl.items() for p in ps if p["box"] is not None and (k := (i, tuple(p["box"].astype(int)))) in hand])
        same = np.sign(np.corrcoef(pair.T)[0, 1])
        truth = int(same) * (1 if n == "s313" else -1)          # direction of the attacking side in the reviewed version
        print(n, "attack direction automatic", d[shot["attack"]], "reviewed", truth, "median offset %.1f m" % m)
        pickle.dump(dict(ppl=ppl, direction=d), open(f"work/v3/{n}_ppl.pkl", "wb"))
