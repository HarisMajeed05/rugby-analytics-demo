"""Where does the ball tracker lose the ball?  usage: ball_diag.py <tag>"""
# the .pkl files read here are this pipeline's own intermediate outputs
import sys, pickle, numpy as np
sys.path.insert(0, "work/v2"); import events

D = pickle.load(open(f"work/v3/ball_{sys.argv[1]}.pkl", "rb"))
rows, sizes = {}, []
for shot in events.SHOTS:
    n = shot["dir"]; S = pickle.load(open(f"work/v2/{n}_prep.pkl", "rb")); first = shot["play"][0] - 1
    r = rows[n] = dict(marked=0, any=0, conf=[], rank=[], path=0)
    for i, q in S["ball"].items():
        if q.get("px") is None: continue
        t = i - first
        if not 0 <= t < len(D["passages"][n]["cands"]): continue
        r["marked"] += 1
        c = D["passages"][n]["cands"][t]
        near = [(k, x) for k, x in enumerate(c) if np.hypot(x[0] - q["px"][0], x[1] - q["px"][1]) < 25]
        if near:
            r["any"] += 1; r["rank"].append(near[0][0]); r["conf"].append(near[0][1][3]); sizes.append(near[0][1][2])
        p = D["paths"][n].get(t)
        r["path"] += p is not None and np.hypot(p[0] - q["px"][0], p[1] - q["px"][1]) < 25
for n, r in rows.items():
    c = np.array(r["conf"] or [0])
    print(f"{n}: marked {r['marked']}  in candidates {r['any']}  top candidate {sum(k == 0 for k in r['rank'])}  on path {r['path']}  "
          f"conf median {np.median(c):.2f}  >0.3: {(c > .3).sum()}")
T = sum(r["marked"] for r in rows.values())
for k in ("any", "path"):
    print(k, f"{100 * sum(r[k] for r in rows.values()) / T:.0f}%")
print("top-1", f"{100 * sum(sum(k == 0 for k in r['rank']) for r in rows.values()) / T:.0f}%", " ball size median px", round(float(np.median(sizes))))
