# the .pkl files read here are this pipeline's own intermediate outputs
import sys, pickle, numpy as np
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); import events, events_auto
B = pickle.load(open("work/v3/ball_m2.pkl", "rb"))
for sh in events.SHOTS:
    n_, (a, b) = sh["dir"], sh["play"]; S = pickle.load(open(f"work/v2/{n_}_prep.pkl", "rb")); A = pickle.load(open(f"work/v3/{n_}_ppl.pkl", "rb"))
    R = events_auto.analyse(A["ppl"], B["paths"][n_], B["passages"][n_]["M"], a - 1, b - a + 1, A["direction"])
    ok = [R["possession"][t] == S["ball"][a - 1 + t]["team"] for t in range(b - a + 1) if S["ball"][a - 1 + t].get("team") is not None and R["possession"][t] is not None]
    H = events_auto.hands(A["ppl"], B["paths"][n_], a - 1, b - a + 1)
    print(n_, "possession %.0f%%" % (100 * np.mean(ok)), "hands (team:first-last)", [f"{g[1]}:{g[2]}-{g[3]}" for g in H], "rucks", R["rucks"])
