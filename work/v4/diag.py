# the .pkl files read here are this pipeline's own intermediate outputs
import sys, pickle, numpy as np
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); sys.path.insert(0, "work/v4")
import events, holder
from carrier_eval import truth
from mine import iou
T = truth(); ranks, ps, others, found = [], [], [], 0
for shot in events.SHOTS:
    n, (a, b) = shot["dir"], shot["play"]; D = pickle.load(open(f"work/v3/{n}_ppl.pkl", "rb"))
    S = holder.scores(n, D["ppl"], a - 1, b - a + 1); row = []
    for t, box in T[n].items():
        m = max(S[t], key=lambda r: iou(r[2], box), default=None)
        if m is None or iou(m[2], box) <= 0.4: ranks.append(99); ps.append(0); row.append("-"); continue
        r = 1 + sum(q[3] > m[3] for q in S[t]); ranks.append(r); ps.append(m[3]); row.append(f"{t}:{m[3]:.2f}/{r}")
        others += [q[3] for q in S[t] if q is not m]
    print(n, " ".join(row[::5]))
ranks, ps, others = np.array(ranks), np.array(ps), np.array(others)
print("carrier has a detected, team-labelled box in %.0f%%" % (100 * (ranks < 99).mean()))
for k in (1, 2, 3): print(f"carrier ranked in the top {k}: {100 * (ranks <= k).mean():.0f}%")
for th in (0.5, 0.2, 0.1, 0.05): print(f"score over {th}: carrier {100 * (ps >= th).mean():.0f}%, any other player {100 * (others >= th).mean():.1f}%")
