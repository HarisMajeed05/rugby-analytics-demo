"""Score automatic possession and events against the reviewed log. usage: events_eval.py <ball tag | truth>"""
# the .pkl files read here are this pipeline's own intermediate outputs
import sys, pickle, numpy as np
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); import events, events_auto
sys.path.insert(0, "work/v4"); import holder
KINDS = {"RUCK": "RUCK", "MAUL": "RUCK", "KICK": "KICK", "PASS": "PASS", "OFFLOAD": "OFFLOAD", "CARRY": "CARRY", "TACKLE": "TACKLE", "TRY": "TRY"}
TOL = 40                                        # frames (1.6 s)

def truth_path(S, first, n):
    """the reviewed ball as an image path: marked pixels, or the chest of the reviewed carrier"""
    path = {}
    for t in range(n):
        q = S["ball"][first + t]
        if q.get("px") is not None: path[t] = (q["px"][0], q["px"][1])
        elif q.get("kind") == "hold" and q.get("carrier") is not None:
            for p in S["ppl"][first + t]:
                if p["track"] == q["carrier"] and p["box"] is not None:
                    x1, y1, x2, y2 = p["box"]; path[t] = ((x1 + x2) / 2, y1 + 0.45 * (y2 - y1))
    return path

def main(tag, holder_mode=None):
    """holder_mode: None (ball only), "fill" (classifier, then ball where it is silent) or "only" (classifier)"""
    D = pickle.load(open(f"work/v3/ball_{'m1s' if tag == 'truth' else tag}.pkl", "rb"))
    paths = None if tag == "truth" else D["paths"]
    found, expected, produced = {}, {}, {}
    ok = total = 0
    for shot in events.SHOTS:
        n_, (a, b) = shot["dir"], shot["play"]; S = pickle.load(open(f"work/v2/{n_}_prep.pkl", "rb")); first, n = a - 1, b - a + 1
        path = truth_path(S, first, n) if paths is None else paths[n_]
        A = pickle.load(open(f"work/v3/{n_}_ppl.pkl", "rb"))
        named = holder.who_has_it(n_, A["ppl"], first, n, D["passages"][n_]["cands"]) if holder_mode else None
        R = events_auto.analyse(A["ppl"], path, D["passages"][n_]["M"], first, n, A["direction"], named, holder_mode == "fill")
        for t in range(n):
            q = S["ball"][first + t]
            if q.get("team") is not None and R["possession"][t] is not None: total += 1; ok += R["possession"][t] == q["team"]
        ref = [(f - a, KINDS[k], team) for f, k, team, _ in shot["events"] if k in KINDS]
        got = [(e["f"], e["kind"], e["team"]) for e in R["events"] if e["kind"] in KINDS]
        used = set()
        for f, k, team in ref:
            expected[k] = expected.get(k, 0) + 1
            m = [i for i, (g, kk, tt) in enumerate(got) if i not in used and kk == k and tt == team and abs(g - f) <= TOL]
            if m: used.add(min(m, key=lambda i: abs(got[i][0] - f))); found[k] = found.get(k, 0) + 1
        for g, k, team in got: produced[k] = produced.get(k, 0) + 1
        print(n_, "expected", [(f, k, team) for f, k, team in ref], "\n      got     ", got)
    print(f"possession agreement: {100 * ok / max(total, 1):.0f}% of {total} frames")
    for k in sorted(set(KINDS.values())):
        print(f"  {k:8s} reviewed {expected.get(k, 0):2d}  detected {produced.get(k, 0):2d}  matching {found.get(k, 0):2d}")

if __name__ == "__main__":
    main(*sys.argv[1:])
