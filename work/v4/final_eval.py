"""The settings the pipeline actually runs with, on the 315 reviewed carried frames."""
# the .pkl files read here are this pipeline's own intermediate outputs
import sys, pickle
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); sys.path.insert(0, "work/v4")
import events, holder
from carrier_eval import truth
from mine import iou
B = pickle.load(open("work/v3/ball_m2.pkl", "rb")); T = truth(); right = wrong = total = air = air_n = 0; per = {}
for shot in events.SHOTS:
    n, (a, b) = shot["dir"], shot["play"]; D = pickle.load(open(f"work/v3/{n}_ppl.pkl", "rb")); first, N = a - 1, b - a + 1
    S = holder.scores(n, D["ppl"], first, N); path = holder.who_has_it(n, D["ppl"], first, N, B["passages"][n]["cands"])
    ref = pickle.load(open(f"work/v2/{n}_prep.pkl", "rb"))["ball"]; r = 0
    for t, box in T[n].items():
        total += 1; got = next((x[2] for x in S[t] if x[0] == path[t]), None)
        if got is None: continue
        if iou(got, box) > 0.4: r += 1
        else: wrong += 1
    right += r; per[n] = f"{r}/{len(T[n])}"
    for t in range(N):
        if ref[first + t].get("kind") == "air": air_n += 1; air += path[t] is not None
print(f"carried frames {total}: right {100 * right / total:.0f}%, wrong {100 * wrong / total:.0f}%, nobody {100 * (total - right - wrong) / total:.0f}%  {per}")
print(f"ball in the air ({air_n} frames): someone named on {100 * air / air_n:.0f}%")
