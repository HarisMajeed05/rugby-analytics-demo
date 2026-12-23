"""Choose the sequence settings over all eight reviewed passages; each passage is scored with settings chosen on the other seven."""
# the .pkl files read here are this pipeline's own intermediate outputs
import os, sys, pickle, itertools, numpy as np
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); sys.path.insert(0, "work/v4")
import events, holder
from carrier_eval import truth
from mine import iou

B = pickle.load(open("work/v3/ball_m2.pkl", "rb")); T = truth(); A = pickle.load(open("work/v4/aus_truth.pkl", "rb")); data = {}
for shot in events.SHOTS:
    n, (a, b) = shot["dir"], shot["play"]; D = pickle.load(open(f"work/v3/{n}_ppl.pkl", "rb")); first, N = a - 1, b - a + 1
    ref = pickle.load(open(f"work/v2/{n}_prep.pkl", "rb"))["ball"]
    marks = {t: ("box", box) for t, box in T[n].items()}
    marks.update({t: "air" for t in range(N) if ref[first + t].get("kind") == "air"})
    data[n] = (holder.scores(n, D["ppl"], first, N), N, B["passages"][n]["cands"], marks)
for n in A:
    D = pickle.load(open(f"work/v3/{n}_auto.pkl", "rb"))
    data[n] = (holder.scores(n, D["ppl"], 0, D["n"]), D["n"], D["cands"], A[n])
AUS = list(A)


def run(n, bias, start, ball, low):
    """(right, wrong, carried frames, air frames named, air frames, ruck frames named, ruck frames)"""
    S, N, C, marks = data[n]
    path = holder.holders(S, N, C, bias, start, 7.0, ball, low)
    r = np.zeros(7)
    for t, m in marks.items():
        got = next((x for x in S[t] if x[0] == path[t]), None)
        if m == "air": r[3] += got is not None; r[4] += 1
        elif m == "ruck": r[5] += got is not None; r[6] += 1
        else:
            r[2] += 1
            if got is None: continue
            _, team, box, _ = got
            ok = iou(box, m[1]) > 0.4 if m[0] == "box" else team == m[0] and box[0] <= m[1] <= box[2] and box[1] <= m[2] <= box[3]
            r[0 if ok else 1] += 1
    return r


GRID = list(itertools.product((-1.0, 0.0, 0.75, 1.5, 2.5), (2.5, 4.0, 6.0), (0.0, 1.0, 2.0), (-0.1, -0.3, -1.0, -3.0)))
R = {g: {n: run(n, *g) for n in data} for g in GRID}


def merit(g, names):
    """every passage counts the same: share right, less share wrong, less half the share named with nobody holding it"""
    out = 0.0
    for n in names:
        r = R[g][n]; out += (r[0] - r[1]) / max(r[2], 1) - 0.5 * (r[3] + r[5]) / max(r[4] + r[6], 1)
    return out


def show(label, r):
    print(f"{label}: right {100 * r[0] / r[2]:.0f}%, wrong {100 * r[1] / r[2]:.0f}% of {int(r[2])} carried frames; "
          f"named with ball in the air {100 * r[3] / max(r[4], 1):.0f}%, during a ruck {100 * r[5] / max(r[6], 1):.0f}%")


held = {n: R[max(GRID, key=lambda g: merit(g, [m for m in data if m != n]))][n] for n in data}
for n in data: print(f"  {n}: right {int(held[n][0])}, wrong {int(held[n][1])} of {int(held[n][2])}")
show("held out, six France passages", sum(held[n] for n in data if n not in AUS))
show("held out, two Australia passages", sum(held[n] for n in AUS))
best = max(GRID, key=lambda g: merit(g, list(data)))
print(f"single setting (bias, start, ball, low) = {best}")
show("  France (fitted, optimistic)", sum(R[best][n] for n in data if n not in AUS))
show("  Australia (fitted, optimistic)", sum(R[best][n] for n in AUS))
