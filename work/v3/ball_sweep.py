"""Tune the path search on cached candidates.  usage: ball_sweep.py <tag>"""
# the .pkl files read here are this pipeline's own intermediate outputs
import sys, pickle, itertools, numpy as np
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); import events, ball_track as bt

D = pickle.load(open(f"work/v3/ball_{sys.argv[1]}.pkl", "rb"))["passages"]
res = []
for w in (0.0, 0.3, 0.5, 0.8):
    M = {n: dict(P, cands=[bt.merge(c, s, w) if w else c for c, s in zip(P["ours"], P["stock"])]) for n, P in D.items()}
    for bias, enter, gap, speed in itertools.product((0.0, 0.6, 1.2, 2.0), (4.0, 7.0, 10.0), (0.25, 0.7), (70.0,)):
        r = bt.evaluate({n: bt.best_path(P, bias=bias, enter=enter, gap_cost=gap, speed=speed) for n, P in M.items()}, verbose=False)
        res.append((r["found"] - r["wrong"], r, (w, bias, enter, gap, speed)))
    print("w", w, "done", flush=True)
res.sort(key=lambda x: -x[0])
for _, r, p in res[:8] + [max((x for x in res if x[2][0] == w), key=lambda x: x[0]) for w in (0.0, 0.3, 0.5, 0.8)]:
    print(f"w {p[0]} bias {p[1]} enter {p[2]} gap {p[3]} speed {p[4]:.0f} | found {100*r['found']:.0f} wrong {100*r['wrong']:.0f} | carried shown {100*r['held_shown']:.0f} right {100*r['held_right']:.0f}")
