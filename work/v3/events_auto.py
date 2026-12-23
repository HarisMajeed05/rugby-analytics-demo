"""Possession and match events from player tracks plus a ball path, with no hand-marked input.
The ball is reliably seen in the air and mostly hidden in hands, so the logic is built on flights: who it left, who it
reached, and that player keeps it until it flies again. Two laws of the game help: a pass cannot travel forward, and a
ruck forms only after a tackle."""
import sys, numpy as np
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); import reg
FPS = 25.0

def box_gap(box, p):
    """pixels from a point to a player, in units of that player's height"""
    x1, y1, x2, y2 = box
    dx = max(x1 - p[0], 0, p[0] - x2); dy = max(y1 - p[1], 0, p[1] - y2)
    return np.hypot(dx, dy) / max(y2 - y1, x2 - x1, 1)

from flights import flights, nearest, heights
from ball_track import move

def bunch(P, radius=2.2, least=4):
    """largest knot of players: (centre, members) or None; needs both teams in it"""
    best = None
    for p in P:
        m = [q for q in P if np.linalg.norm(q["w"] - p["w"]) < radius]
        if len(m) >= least and len({q["team"] for q in m}) == 2 and (best is None or len(m) > len(best)): best = m
    return None if best is None else (np.median([q["w"] for q in best], 0), best)

def tries(ppl, path, first, n, attack_dir):
    """A try is the ball grounded in the in-goal: an attacker beyond the line goes to ground there (box wider than
    tall) and the ball is not seen lying or flying somewhere else."""
    out = []
    for tm in (0, 1):
        d = attack_dir[tm]; goal = 2 * reg.HALF if d > 0 else 0.0
        inside = [[p for p in ppl[first + t] if p["team"] == tm and 0.2 < d * (p["w"][0] - goal) < reg.DEAD] for t in range(n)]
        t = 0
        while t < n:
            if not inside[t]: t += 1; continue
            e = t
            while e + 1 < n and any(inside[e + 1:e + 4]): e += 1
            down = away = 0
            for u in range(t, e + 1):
                for p in inside[u]:
                    if p["box"] is None: continue
                    x1, y1, x2, y2 = p["box"]; down += (x2 - x1) > (y2 - y1)
                    c = path.get(u)
                    away += c is not None and box_gap(p["box"], c[:2]) > 1.0
            if e - t >= 5 and down >= 4 and away <= 0.2 * (e - t + 1): out.append((t, tm))
            t = e + 1
    return sorted(out)[:1]                                           # play stops at the first one

def hands(ppl, path, first, n):
    """Who the ball is with: [track, team, first, last, seen]. The ball detector finds it in hands often enough that
    a pass shows as the ball leaving one player and turning up with another, however slowly it crosses the picture."""
    segs = []
    for t in range(n):
        c = path.get(t)
        if c is None: continue
        near = sorted((box_gap(p["box"], c[:2]), k, p) for k, p in enumerate(ppl[first + t]) if p["box"] is not None and p["team"] < 2)
        if not near or near[0][0] > 0.12: continue
        p = near[0][2]
        if segs and segs[-1][0] == p["track"] and t - segs[-1][3] <= 8: segs[-1][3] = t; segs[-1][4] += 1
        else: segs.append([p["track"], p["team"], t, t, 1])
    segs = [g for g in segs if g[4] >= 3]
    # a few frames on an opponent between two team mates is the ball crossing in front of that opponent
    keep = []
    for k, g in enumerate(segs):
        if keep and k + 1 < len(segs) and g[1] != keep[-1][1] and segs[k + 1][1] == keep[-1][1] and g[3] - g[2] < 12: continue
        if keep and keep[-1][0] == g[0] and g[2] - keep[-1][3] <= 30: keep[-1][3] = g[3]; keep[-1][4] += g[4]
        else: keep.append(list(g))
    return keep

def named_holds(named, ppl, first, n, kicking):
    """[track, team, first, last, seen] from the carrier classifier's frame-by-frame answer"""
    segs = []
    for t in range(n):
        j = named[t]
        if j is None or any(a + 3 <= t <= b - 3 for a, b in kicking): continue
        p = next((q for q in ppl[first + t] if q["track"] == j), None)
        if p is None: continue
        if segs and segs[-1][0] == j and t - segs[-1][3] <= 30: segs[-1][3] = t; segs[-1][4] += 1
        else: segs.append([j, p["team"], t, t, 1])
    return [g for g in segs if g[4] >= 5]

def exchanges(ppl, path, M, first, n, H):
    """passes and turnovers between consecutive holders"""
    size = heights(ppl, first, n); out = []
    for a, b in zip(H, H[1:]):
        t0, t1 = a[3], b[2]
        if not 0 < t1 - t0 <= 40: continue
        travel = 0.0                                              # unknown when the ball itself was not seen
        if t0 in path and t1 in path:
            p = np.float64(path[t0][:2])
            for t in range(t0 + 1, t1 + 1): p = move(M[t], p)
            travel = np.linalg.norm(np.float64(path[t1][:2]) - p) / size[t1]
        thrower = next((q for q in ppl[first + t0] if q["track"] == a[0]), None)
        if a[1] == b[1]:
            # two people seen side by side and apart, or a ball that has clearly moved: otherwise only the track id changed
            both = [next((q for q in ppl[first + t1] if q["track"] == j), None) for j in (a[0], b[0])]
            apart = None not in both and np.linalg.norm(both[0]["w"] - both[1]["w"]) >= 1.5
            if travel < 0.5 and not apart: continue
            contact = thrower is not None and any(q["team"] == 1 - a[1] and np.linalg.norm(q["w"] - thrower["w"]) < 1.2 for q in ppl[first + t0])
            out.append(dict(f=t0, end=t1, kind="OFFLOAD" if contact and travel < 3 else "PASS", team=a[1]))
        elif b[3] - b[2] >= 12 and a[3] - a[2] >= 8:               # one side clearly had it, then the other
            out.append(dict(f=t1, end=t1, kind="TURNOVER", team=b[1]))
    return out

def analyse(ppl, path, M, first, n, attack_dir, named=None, fill=True):
    """path: {frame: (x, y, ...)} ball in the picture; M: camera motion per frame;
    attack_dir: {team: +1/-1}, the direction of increasing X that team attacks in
    named: per frame, the track the classifier says has the ball, or None; fill: also keep the ball-based holds it is silent on"""
    who = {}
    for t in range(n):
        for p in ppl[first + t]: who[(t, p["track"])] = p
    seen_by = {}
    for (t, j) in who: seen_by.setdefault(j, []).append(t)
    def at(t, j):
        return who[(min(seen_by[j], key=lambda s: abs(s - t)), j)]
    F, _ = flights(ppl, path, M, first, n)
    for f in F:
        f["from"] = nearest(ppl, path, M, first, n, f["a"], f["va"], -1)
        f["to"] = nearest(ppl, path, M, first, n, f["b"], f["vb"], 1)
    # one kick seen in pieces (lost at the top, picked up coming down) is one flight
    joined = []
    for f in F:
        if joined and f["from"] is None and joined[-1]["to"] is None and f["a"] - joined[-1]["b"] < 90:
            joined[-1].update(b=f["b"], to=f["to"], travel=joined[-1]["travel"] + f["travel"])
        else: joined.append(f)
    F = joined
    for f in F:
        t0 = None if f["from"] is None else at(f["from"][2], f["from"][1])
        t1 = None if f["to"] is None else at(f["to"][2], f["to"][1])
        f["thrower"], f["receiver"] = t0, t1
        secs = (f["b"] - f["a"]) / FPS
        long = f["travel"] >= 9 or (secs >= 1.2 and f["travel"] >= 6)        # travel is in player heights
        forward = None
        if t0 is not None and t1 is not None and f["from"][1] != f["to"][1]:
            forward = attack_dir[t0["team"]] * (t1["w"][0] - t0["w"][0])
        mates = forward is not None and t1["team"] == t0["team"]
        if forward is not None and not mates and not long and f["a"] < 10:       # picked from a pile: trust who caught it
            f["thrower"], f["from"], t0, mates = t1, f["to"], t1, True; forward = 0.0
        if long or (mates and forward > 2.0 and f["travel"] >= 3): f["kind"] = "KICK"
        elif mates:
            contact = any(q["team"] == 1 - t0["team"] and np.linalg.norm(q["w"] - t0["w"]) < 1.2 for q in ppl[first + f["a"]])
            f["kind"] = "OFFLOAD" if contact and f["travel"] < 3 else "PASS"      # given away while being held
        else: f["kind"] = None
    F = [f for f in F if f["kind"] or (f["to"] is not None and f["travel"] >= 3)]
    flying = np.zeros(n, bool)
    for f in F: flying[f["a"]:f["b"] + 1] = True

    knots = [bunch([p for p in ppl[first + t] if p["team"] < 2]) for t in range(n)]
    for f in F:
        t = f["a"]
        near = next((knots[u] for u in range(t, max(-1, t - 25), -1) if knots[u] is not None), None)
        if near is None or f["thrower"] is None or len(near[1]) < 6: continue
        if np.linalg.norm(f["thrower"]["w"] - near[0]) > 6 and f["a"] < 40:  # passage opens on a breakdown
            members = [p for p in near[1] if p["box"] is not None]
            if members:
                c = path[f["a"]]
                m = min(members, key=lambda p: box_gap(p["box"], c[:2]))
                if box_gap(m["box"], c[:2]) < 1.5: f["thrower"] = m; f["from"] = (0.0, m["track"], t)
    # rucks and mauls: a knot that stays put, with the ball in it or out of sight, and not while the ball is in the air
    flag = []
    for t in range(n):
        k = knots[t]; c = path.get(t)
        flag.append(k is not None and not flying[t]
                    and (c is None or min((box_gap(p["box"], c[:2]) for p in k[1] if p["box"] is not None), default=9) < 0.3))
    rucks, t = [], 0
    while t < n:
        if not flag[t]: t += 1; continue
        e, centre = t, knots[t][0]
        while e + 1 < n and not flying[e + 1] and any(flag[e + 1:e + 9]):
            nxt = knots[e + 1]
            if nxt is not None and flag[e + 1]:
                if np.linalg.norm(nxt[0] - centre) > 3.0: break      # that is a different knot of players
                centre = 0.8 * centre + 0.2 * nxt[0]
            e += 1
        if e - t >= (10 if t < 10 else 20): rucks.append((t, e))     # one already formed when the passage opens counts sooner
        t = e + 1

    opening = None                                                   # a ball leaving a pile as the passage opens: there was a ruck
    if F and F[0]["a"] < 10 and F[0]["thrower"] is not None and not any(a <= F[0]["a"] + 5 for a, b in rucks):
        if knots[F[0]["a"]] is not None and len(knots[F[0]["a"]][1]) >= 6: opening = F[0]["thrower"]["team"]

    # who holds the ball between flights: the receiver of one, or else the thrower of the next
    held = []                                                        # [track, first, last]
    for k, f in enumerate(F + [None]):
        start = 0 if k == 0 else F[k - 1]["b"] + 1
        stop = f["a"] if f else n
        if stop <= start: continue
        inside = [(a, b) for a, b in rucks if a < stop and b >= start]
        got = F[k - 1]["to"][1] if k and F[k - 1]["to"] is not None else None
        gives = f["from"][1] if f and f["from"] is not None else None
        if not inside:
            j = got if got is not None else gives
            if j is not None: held.append([j, start, stop - 1])
            continue
        if got is not None: held.append([got, start, max(start, inside[0][0] - 1)])   # carried, or caught straight into contact
        if gives is not None and stop > inside[-1][1] + 1: held.append([gives, inside[-1][1] + 1, stop - 1])

    kicking = [(f["a"], f["b"]) for f in F if f["kind"] == "KICK"]
    H = [h for h in hands(ppl, path, first, n)                          # a kicked ball passes in front of people
         if not any(a + 5 <= h[2] and h[3] <= b - 5 for a, b in kicking)]
    if named is not None:
        K = named_holds(named, ppl, first, n, kicking)
        other = [h for h in H if not any(k[2] <= h[3] and h[2] <= k[3] for k in K)] if fill else []
        H = sorted(K + other, key=lambda h: h[2])
    firm = [h for h in H if h[3] - h[2] >= 8]                           # long enough to say who has possession
    in_hand = np.zeros(n, bool)
    for j, tm, a, b, _ in firm: in_hand[a:b + 1] = True
    spans = []                                                        # the flight-based holds, only where hands say nothing
    for j, a, b in held:
        t = a
        while t <= b:
            if in_hand[t]: t += 1; continue
            e = t
            while e + 1 <= b and not in_hand[e + 1]: e += 1
            if not any(h[2] - 25 <= e and t <= h[3] + 25 for h in firm): spans.append([j, t, e])
            t = e + 1
    held = sorted(spans + [[j, a, b] for j, tm, a, b, _ in firm], key=lambda h: h[1])
    events = []
    team = lambda j, t: at(t, j)["team"]
    for f in F:
        if f["kind"] is None: continue
        side = f["thrower"]["team"] if f["thrower"] is not None else (1 - f["receiver"]["team"] if f["receiver"] is not None else 0)
        events.append(dict(f=f["a"], kind=f["kind"], team=side, end=f["b"]))
        if f["thrower"] is not None and f["receiver"] is not None and f["thrower"]["team"] != f["receiver"]["team"]:
            events.append(dict(f=f["b"], kind="TURNOVER", team=f["receiver"]["team"]))
    for j, a, b in held:
        tm = team(j, a); d = attack_dir[tm]
        ts = [t for t in seen_by[j] if a <= t <= b]
        if len(ts) >= 10:
            p0, p1 = who[(min(ts), j)], who[(max(ts), j)]
            if np.linalg.norm(p1["w"] - p0["w"]) > 2.5:
                events.append(dict(f=min(ts), kind="CARRY", team=tm, end=max(ts), metres=float(d * (p1["w"][0] - p0["w"][0])), track=j))
    runs = []                                  # one run whose player track broke off and restarted is still one carry
    for e in sorted((e for e in events if e["kind"] == "CARRY"), key=lambda e: e["f"]):
        a = runs[-1] if runs else None
        if a and a["team"] == e["team"] and a["track"] != e["track"] and -5 <= e["f"] - a["end"] <= 25 \
           and np.linalg.norm(who[(e["f"], e["track"])]["w"] - who[(a["end"], a["track"])]["w"]) < 1.5 + 0.3 * max(e["f"] - a["end"], 0):
            a["end"], a["track"] = e["end"], e["track"]; a["metres"] += e["metres"]
        else: runs.append(e)
    events = [e for e in events if e["kind"] != "CARRY"] + runs
    for x in exchanges(ppl, path, M, first, n, H):
        if any(a - 5 <= x["f"] <= b + 5 for a, b in kicking): continue
        if x["kind"] != "TURNOVER" and any(e["kind"] in ("PASS", "OFFLOAD") and abs(e["f"] - x["f"]) <= 15 for e in events): continue
        events.append(x)
    for a, b in rucks:
        before = [h for h in held if h[1] < a <= h[2] + 40]
        if before:
            tm = team(before[-1][0], a)
            if any(e["kind"] == "CARRY" and e["track"] == before[-1][0] and e["f"] <= a - 12 and a - e["end"] < 40 for e in events):   # a tackle ends a run
                events.append(dict(f=a, kind="TACKLE", team=1 - tm))
        else:
            near = [h for h in held if h[1] <= b + 40 and h[2] >= a - 40]
            tm = team(near[0][0], near[0][1]) if near else 0
        out_to = next((h for h in firm if a <= h[2] <= b + 50), None)
        if out_to is not None: tm = out_to[1]                          # the side that plays it out of the ruck had it
        events.append(dict(f=a, kind="RUCK", team=tm, end=b))
    poss, cur = [None] * n, None
    for t in range(n):
        for h in held:
            if h[1] <= t <= h[2]: cur = team(h[0], h[1])
        for f in F:
            if f["b"] == t and f["receiver"] is not None: cur = f["receiver"]["team"]
        poss[t] = cur
    if held:
        for t in range(held[0][1]): poss[t] = team(held[0][0], held[0][1])
    if opening is not None:
        opening = next((h[1] for h in firm if h[2] <= 40), opening)
        events.append(dict(f=0, kind="RUCK", team=opening, end=F[0]["a"]))
    for t0, tm in tries(ppl, path, first, n, attack_dir):
        since = max([f["b"] for f in F if f["b"] <= t0], default=0)         # whoever scores has had it since the last flight
        for t in range(since, n): poss[t] = tm
        held = [h for h in held if h[2] < since or team(h[0], h[1]) == tm]     # so no opponent was holding it either
        events = [e for e in events if not (e["f"] >= since and e["team"] != tm and e["kind"] in ("CARRY", "TURNOVER", "PASS"))]
        events.append(dict(f=t0, kind="TRY", team=tm))
    events.sort(key=lambda e: e["f"])
    return dict(events=events, possession=poss, holders=held, rucks=rucks, flights=F)
