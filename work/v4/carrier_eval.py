"""On reviewed carried-ball frames of the six demo passages (never trained on): is the right player named as holder?"""
# the .pkl files read here are this pipeline's own intermediate outputs
import os, sys, pickle, numpy as np
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); sys.path.insert(0, "work/v4")
import events, events_auto
from mine import iou


def truth():
    """{passage: {local frame: carrier box}}"""
    out = {}
    for shot in events.SHOTS:
        n, (a, b) = shot["dir"], shot["play"]; S = pickle.load(open(f"work/v2/{n}_prep.pkl", "rb")); rows = {}
        for t in range(b - a + 1):
            q = S["ball"][a - 1 + t]
            if q.get("kind") != "hold" or q.get("carrier") is None: continue
            box = next((p["box"] for p in S["ppl"][a - 1 + t] if p["track"] == q["carrier"] and p["box"] is not None), None)
            if box is not None: rows[t] = box
        out[n] = rows
    return out


def score(holder_box, label):
    """holder_box(passage, local frame) -> box of the named holder, or None"""
    T = truth(); right = wrong = none = 0; per = {}
    for n, rows in T.items():
        r = 0
        for t, box in rows.items():
            got = holder_box(n, t)
            if got is None: none += 1
            elif iou(got, box) > 0.4: right += 1; r += 1
            else: wrong += 1
        per[n] = f"{r}/{len(rows)}"
    total = right + wrong + none
    print(f"{label}: {total} carried frames, right player {100 * right / total:.0f}%, wrong player {100 * wrong / total:.0f}%, nobody named {100 * none / total:.0f}%", per)


def current():
    B = pickle.load(open("work/v3/ball_m2.pkl", "rb")); held = {}
    for shot in events.SHOTS:
        n, (a, b) = shot["dir"], shot["play"]; D = pickle.load(open(f"work/v3/{n}_ppl.pkl", "rb"))
        R = events_auto.analyse(D["ppl"], B["paths"][n], B["passages"][n]["M"], a - 1, b - a + 1, D["direction"])
        held[n] = (R["holders"], D["ppl"], a - 1)
    def box(n, t):
        H, ppl, first = held[n]
        for j, x, y in H:
            if x <= t <= y:
                return next((p["box"] for p in ppl[first + t] if p["track"] == j and p["box"] is not None), None)
    score(box, "current pipeline")


def learned(label, use_ball=True, smooth=True, **kw):
    """the trained classifier, on the same passages"""
    import holder
    B = pickle.load(open("work/v3/ball_m2.pkl", "rb")); got = {}; air = named = 0
    for shot in events.SHOTS:
        n, (a, b) = shot["dir"], shot["play"]; D = pickle.load(open(f"work/v3/{n}_ppl.pkl", "rb"))
        S = holder.scores(n, D["ppl"], a - 1, b - a + 1); C = B["passages"][n]["cands"] if use_ball else None
        if smooth: path = holder.holders(S, b - a + 1, C, **kw)
        else:
            path = []
            for t in range(b - a + 1):
                best = max(S[t], key=lambda r: r[3], default=None)
                path.append(best[0] if best is not None and best[3] >= 0.5 else None)
        got[n] = (path, S)
        truth_ball = pickle.load(open(f"work/v2/{n}_prep.pkl", "rb"))["ball"]
        for t in range(b - a + 1):
            if truth_ball[a - 1 + t].get("kind") == "air": air += 1; named += path[t] is not None
    def box(n, t):
        path, S = got[n]
        return next((r[2] for r in S[t] if r[0] == path[t]), None)
    score(box, label)
    print(f"    ball in the air ({air} frames): wrongly gave it to someone in {100 * named / max(air, 1):.0f}%")


if __name__ == "__main__":
    current()
    if os.path.exists("work/v4/carrier.pt"):
        learned("classifier, each frame alone", use_ball=False, smooth=False)
        learned("classifier + sequence", use_ball=False)
        learned("classifier + sequence + ball detector")
