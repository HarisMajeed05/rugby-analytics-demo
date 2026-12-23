"""Choose the sequence settings on five passages, score on the sixth; so the figure is not fitted to what it is measured on."""
# the .pkl files read here are this pipeline's own intermediate outputs
import sys, pickle, itertools, numpy as np
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); sys.path.insert(0, "work/v4")
import events, holder
from carrier_eval import truth
from mine import iou

B = pickle.load(open("work/v3/ball_m2.pkl", "rb")); T = truth(); data = {}
for shot in events.SHOTS:
    n, (a, b) = shot["dir"], shot["play"]; D = pickle.load(open(f"work/v3/{n}_ppl.pkl", "rb"))
    data[n] = (holder.scores(n, D["ppl"], a - 1, b - a + 1), b - a + 1, B["passages"][n]["cands"],
               pickle.load(open(f"work/v2/{n}_prep.pkl", "rb"))["ball"], a - 1)


def run(n, lo, hi, start, switch, ball, bias):
    """(right, wrong, carried frames, air frames named)"""
    S, N, C, truth_ball, first = data[n]
    E = {}
    logit = lambda p: float(np.log(np.clip(p, 1e-3, 0.999) / (1 - np.clip(p, 1e-3, 0.999))))
    for t in range(N):
        E[t] = []
        for j, team, box, p in S[t]:
            v = min(max(logit(p) - bias, lo), hi) + ball * holder.ball_on(box, C[t])
            E[t].append((j, team, box, 1 / (1 + np.exp(-v))))
    path = holder.holders(E, N, None, 0.0, start, switch, 0.0, -99.0, 99.0)
    right = wrong = 0
    for t, box in T[n].items():
        got = next((r[2] for r in S[t] if r[0] == path[t]), None)
        if got is None: continue
        if iou(got, box) > 0.4: right += 1
        else: wrong += 1
    air = sum(path[t] is not None for t in range(N) if truth_ball[first + t].get("kind") == "air")
    return np.array([right, wrong, len(T[n]), air])


GRID = list(itertools.product((-0.1, -0.3, -1.0, -5.0), (4.0, 7.0), (1.5, 2.5, 4.0), (4.0, 7.0), (0.0, 2.0, 5.0), (-1.0, 0.0, 1.5)))
R = {g: {n: run(n, *g) for n in data} for g in GRID}
merit = lambda g, names: sum(R[g][n][0] - R[g][n][1] - 0.5 * R[g][n][3] for n in names)          # right, minus wrong, minus naming a ball in flight
total = np.zeros(4)
for n in data:
    g = max(GRID, key=lambda g: merit(g, [m for m in data if m != n])); total += R[g][n]
    print(f"{n} left out: settings {g} -> right {R[g][n][0]}, wrong {R[g][n][1]} of {R[g][n][2]}")
print(f"\nheld-out total: right {100 * total[0] / total[2]:.0f}%, wrong {100 * total[1] / total[2]:.0f}%, named while the ball was in the air on {int(total[3])} frames")
best = max(GRID, key=lambda g: merit(g, list(data)))
S_ = sum(R[best].values())
print(f"single setting for new footage {best}: right {100 * S_[0] / S_[2]:.0f}%, wrong {100 * S_[1] / S_[2]:.0f}%  (fitted on all six, so optimistic)")
