"""Demo video made only from automatic results, drawn with the graphics of the accepted demo.
usage: render_auto.py <match> <out.mp4 | preview> <passage> [...]
A passage whose pitch registration scores below MIN_QUALITY is left out: a wrong map is worse than none."""
# the .pkl files read here are this pipeline's own intermediate outputs
import os, sys, json, glob, pickle, subprocess, numpy as np, cv2
from PIL import Image, ImageDraw
CFG = json.load(open("work/v3/passages.json", encoding="utf-8"))
match = CFG["matches"][sys.argv[1]]
os.environ["PITCH"] = "%s,%s" % tuple(match["pitch"])
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); sys.path.insert(0, "work/v4")
import reg, events, events_auto, holder, render2 as R
MIN_QUALITY = 0.5
L, W, FPS = reg.HALF, reg.W, 25
DEV = {s["dir"]: s for s in events.SHOTS}
R.NAME, R.SHORT = match["names"], match["short"]
if "colours" in match:
    R.RGB = [tuple(c) for c in match["colours"]] + [(235, 235, 235)]; R.BGR = [c[::-1] for c in R.RGB]

def load(name):
    """players, ball path and camera motion of one passage, indexed by frame number - 1"""
    if name in DEV:
        a, b = DEV[name]["play"]; D = pickle.load(open(f"work/v3/{name}_ppl.pkl", "rb")); B = pickle.load(open("work/v3/ball_m2.pkl", "rb"))
        return dict(ppl=D["ppl"], direction=D["direction"], first=a - 1, n=b - a + 1, path=B["paths"][name], M=B["passages"][name]["M"], cands=B["passages"][name]["cands"])
    D = pickle.load(open(f"work/v3/{name}_auto.pkl", "rb"))
    return dict(ppl=D["ppl"], direction=D["direction"], first=0, n=D["n"], path=D["path"], M=D["M"], cands=D["cands"])

def build(name):
    D = load(name); first, n, ppl, path = D["first"], D["n"], D["ppl"], D["path"]
    named = holder.who_has_it(name, ppl, first, n, D["cands"])          # who the classifier sees holding the ball
    res = events_auto.analyse(ppl, path, D["M"], first, n, D["direction"], named)
    Hs = dict(pickle.load(open(f"work/v3/{name}_H.pkl", "rb"))[0])
    fs = sorted(glob.glob(f"work/v2/{name}/*.jpg"))
    Hi = {i: np.linalg.inv(Hs[i]) for i in range(first, first + n)}
    ground = lambda t: reg.proj(Hi[first + t], reg.und(np.float64(path[t][:2]))[None])[0][0]
    # stretches of one player on one side: what speed and distance are measured on
    segs, open_ = [], {}
    for t in range(n):
        for p in ppl[first + t]:
            k = (p["track"], p["team"]); s = open_.get(k)
            if s is None or s["last"] != t - 1:
                s = open_[k] = dict(team=p["team"], first=first + t, S=[], last=t); segs.append(s); s["id"] = len(segs) - 1
            s["S"].append(p["w"]); s["last"] = t; p["seg"] = s["id"]
    for s in segs: s["S"] = np.float64(s["S"])
    at = lambda j, t: next((p for p in ppl[first + t] if p["track"] == j), None)
    ball = {first + t: dict(kind=None, team=None) for t in range(n)}
    for t in path:
        if t < n: ball[first + t] = dict(kind="loose", w=ground(t), px=np.float64(path[t][:2]), team=res["possession"][t])
    for j, a, b in res["holders"]:
        for t in range(a, b + 1):
            p = at(j, t)
            if p: ball[first + t] = dict(kind="hold", carrier=j, w=p["w"], team=p["team"])
    for t in range(n):                                                  # where the classifier names a carrier, show that player
        p = None if named[t] is None else at(named[t], t)
        if p: ball[first + t] = dict(kind="hold", carrier=named[t], w=p["w"], team=p["team"])
    ruck_team = [e["team"] for e in res["events"] if e["kind"] == "RUCK" and "end" in e]
    for (a, b), team in zip(res["rucks"], ruck_team[-len(res["rucks"]):] if res["rucks"] else []):
        centre = None
        for t in range(a, b + 1):
            knot = events_auto.bunch([p for p in ppl[first + t] if p["team"] < 2])
            if knot is not None and (centre is None or np.linalg.norm(knot[0] - centre) < 3):
                centre = knot[0] if centre is None else 0.8 * centre + 0.2 * knot[0]
            if centre is not None: ball[first + t] = dict(kind="ruck", w=centre, team=team)
    kicks = []
    for f in res["flights"]:
        a, b = f["a"], f["b"]
        start = f["thrower"]["w"] if f["thrower"] is not None else (ground(a) if a in path else None)
        end = f["receiver"]["w"] if f["receiver"] is not None else (ground(b) if b in path else None)
        if start is None or end is None: continue
        side = (f["thrower"] or f["receiver"] or {}).get("team", res["possession"][a])
        for t in range(a + 1, min(b, n - 1) + 1):
            u = (t - a) / max(b - a, 1)
            ball[first + t] = dict(kind="air", w=start + (end - start) * u, team=side, px=np.float64(path[t][:2]) if t in path else None)
        if f["kind"] == "KICK" and f["receiver"] is not None and f["thrower"] is not None:
            kicks.append((a, b, side, float(np.linalg.norm(end - start))))
    for e in res["events"]:
        if e["kind"] == "TRY":                                       # once grounded it stays there
            w = next((ball[first + t]["w"] for t in range(e["f"], -1, -1) if ball[first + t].get("w") is not None), None)
            for t in range(e["f"], n):
                if w is not None: ball[first + t] = dict(kind="down", w=w, team=e["team"])
    last = None                        # a ball seen high in the air projects to a far-off spot on the grass: keep it believable
    for t in range(n):
        q = ball[first + t]
        if q["kind"] is None or q.get("w") is None: last = None; continue
        if q["kind"] in ("loose", "air"):
            w = np.clip(q["w"], (-reg.DEAD, 0), (2 * L + reg.DEAD, W))
            if last is not None and np.linalg.norm(w - last) > 1.0: w = last + (w - last) / np.linalg.norm(w - last)   # 25 m/s at most
            q["w"] = w
        last = q["w"]
    segments, t = [], 0
    while t < n:
        k = ball[first + t]["kind"]; u = t
        while u + 1 < n and ball[first + u + 1]["kind"] == k: u += 1
        if k is not None: segments.append((k, first + t + 1, first + u + 1, None))
        t = u + 1
    msg = dict(PASS="Ball moved on", OFFLOAD="Released in contact", RUCK="Breakdown formed", TRY="Grounded over the line",
               TACKLE="Carrier brought down", TURNOVER="Ball changes hands")
    log = []
    for e in res["events"]:
        if e["kind"] == "KICK":
            d = next((k[3] for k in kicks if k[0] == e["f"]), None)
            m = "Ball put in behind" if d is None else f"About {d:.0f} m, kick to catch"
        elif e["kind"] == "CARRY": m = f"{e['metres']:.0f} m gained" if e["metres"] >= 1 else "Ball carried"
        else: m = msg[e["kind"]]
        log.append((first + e["f"] + 1, e["kind"], e["team"], m))
    freeze = (first + kicks[0][0] + 12, "kick") if kicks else (None, None)
    holds = [h for h in res["holders"] if h[2] - h[1] > 25]
    if not kicks and holds:
        h = max(holds, key=lambda h: h[2] - h[1]); freeze = (first + (h[1] + h[2]) // 2 + 1, "cover")
    shot = dict(dir=name, play=(first + 1, first + n), attack=next((p for p in res["possession"] if p is not None), 0),
                events=log, ball=segments, freeze=freeze)
    S = dict(shot=shot, fs=fs, H=Hs, Hi=Hi, ppl=ppl, segs=segs, ball=ball)
    return S, res, kicks, D["direction"]

def register_stats(name, res, kicks, first):
    """hand the running-statistics code this passage's automatic events"""
    names = dict(PASS="Passes", OFFLOAD="Offloads", CARRY="Carries", KICK="Kicks", TACKLE="Tackles", RUCK="Rucks + mauls", TRY="Tries")
    for e in res["events"]:
        if e["kind"] in names: R.COUNTS[names[e["kind"]]].append((name, first + e["f"] + 1, e["team"]))
    R.CARRIES[name] = [(first + e["f"] + 1, first + e["end"] + 1, e["team"]) for e in res["events"] if e["kind"] == "CARRY"]
    R.KICKS.pop(name, None)
    if kicks:
        a, b, team, _ = kicks[0]; R.KICKS[name] = (first + a + 1, first + b + 1)

def sequence(S, shot, res, direction, no, total, st, tops):
    name = shot["dir"]; a, b = shot["play"]; M = R.headings(S, a, b); trail, air = [], []; prev = None; seen = -9
    freeze_f, freeze_kind = shot["freeze"]
    for f in range(a, b + 1):
        i = f - 1; q = S["ball"][i]; holder = res["possession"][f - a]
        R.ATTACK_DIR[name] = direction[holder if holder is not None else shot["attack"]]
        poss, terr = list(st.poss), list(st.terr)
        st.step(S, name, f, tops)
        st.poss, st.terr = poss, terr                             # count these from the possession estimate on every frame
        if holder is not None:
            st.poss[holder] += 1
            x = next((S["ball"][j]["w"][0] for j in range(i, a - 2, -1) if S["ball"][j].get("w") is not None), None)
            if x is not None and (x > L) == (direction[holder] > 0): st.terr[holder] += 1
        if q["kind"] != prev: air = []
        prev = q["kind"]
        if q.get("w") is not None and q["kind"] is not None: trail.append(q["w"]); trail = trail[-30:]
        if q.get("px") is not None:
            if f - seen > 2: air = []
            seen = f; air.append(reg.proj(S["Hi"][i], reg.und(q["px"])[None])[0][0]); air = air[-9:]
        raw = cv2.imread(S["fs"][i]); frame = raw.copy()
        R.ground_layer(frame, S, name, i, f)
        R.screen_tags(frame, S, name, i, air)
        R.pitch_map(frame, S, name, i, M[i], trail if q["kind"] in ("air", "loose", "hold") else [])
        R.hud(frame, S, shot, f, st, no, total, False)
        if f - a < 9:
            x = int(R.ease((f - a + 1) / 10) * (R.SW + 500)) - 250
            cv2.fillPoly(frame, [np.array([(x, 0), (R.SW + 600, 0), (R.SW + 600, R.SH), (x - 250, R.SH)])], (24, 15, 10), cv2.LINE_AA)
            cv2.line(frame, (x, 0), (x - 250, R.SH), R.BGR[shot["attack"]], 10, cv2.LINE_AA)
        yield frame
        usable = freeze_kind == "kick" or (freeze_kind == "cover" and q["kind"] == "hold")
        if f == freeze_f and usable:
            for t in range(R.FREEZE + 12):
                fz = raw.copy(); R.tactical(fz, S, name, f, freeze_kind, t)
                R.pitch_map(fz, S, name, i, M[i], trail); R.hud(fz, S, shot, f, st, no, total, True)
                yield fz

def intro(bg, k, n, count):
    frame = bg.copy(); lay = Image.new("RGBA", (R.SW, R.SH), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    R.pitch_art(d, 820, 250, 1010, 600, k / (n * 0.7))
    a = R.ease(k / 14); x = 120 - (1 - a) * 80; al = lambda v: int(255 * v)
    d.rounded_rectangle((x, 290, x + 110, 302), 5, fill=R.RGB[1] + (al(a),)); d.rounded_rectangle((x + 118, 290, x + 170, 302), 5, fill=R.RGB[0] + (al(a),))
    R.text(d, (x, 330), "RUGBY MATCH", 138, alpha=al(a)); R.text(d, (x, 462), "INTELLIGENCE", 138, alpha=al(R.ease((k - 6) / 14)))
    c = R.ease((k - 16) / 14)
    R.text(d, (x + 4, 630), f"{R.NAME[0]}  v  {R.NAME[1]}", 50, alpha=al(c))
    R.text(d, (x + 4, 694), f"{count} passages of play, analysed automatically", 32, R.MUTED, style="SemiBold Condensed", alpha=al(c))
    cx = x + 4
    for m, s in enumerate(["PLAYER + TEAM TRACKING", "AUTO PITCH MAPPING", "BALL + EVENTS", "SPEED + DISTANCE"]):
        e = R.ease((k - 30 - 5 * m) / 10); w = R.tw(s, 28) + 44
        d.rounded_rectangle((cx, 780 + (1 - e) * 24, cx + w, 832 + (1 - e) * 24), 26, outline=(255, 255, 255, int(120 * e)), width=2)
        R.text(d, (cx + w / 2, 807 + (1 - e) * 24), s, 28, anchor="mm", alpha=al(e)); cx += w + 18
    R.paste(frame, lay)
    return (frame * (R.ease(k / 8) * R.ease((n - k) / 8))).astype(np.uint8)

def outro(bg, st, k, n, count):
    frame = bg.copy(); lay = Image.new("RGBA", (R.SW, R.SH), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    a = R.ease(k / 12)
    R.text(d, (960, 66), "MATCH INTELLIGENCE SUMMARY", 66, anchor="mm", alpha=int(255 * a))
    R.text(d, (960, 118), f"totals for the {count} passages shown", 28, R.MUTED, "mm", "SemiBold Condensed", int(255 * a))
    R.text(d, (250, 178), R.NAME[0], 46, R.RGB[0], "lm"); R.text(d, (1670, 178), R.NAME[1], 46, R.RGB[1], "rm")
    pt = lambda v: [100 * x / max(sum(v), 1) for x in v]
    rows = [("TRIES", st.n["Tries"], "{:.0f}"), ("POSSESSION", pt(st.poss), "{:.0f}%"), ("BALL IN OPPOSITION HALF", pt(st.terr), "{:.0f}%"),
            ("CARRIES", st.n["Carries"], "{:.0f}"), ("METRES CARRIED", st.metres_live(), "{:.0f} m"), ("PASSES", st.n["Passes"], "{:.0f}"),
            ("KICKS", st.n["Kicks"], "{:.0f}"), ("MEASURED KICK DISTANCE", st.kick_m, "{:.0f} m"), ("RUCKS + MAULS", st.n["Rucks + mauls"], "{:.0f}"),
            ("TOP SPEED, 1.5 s SUSTAINED", [v * 3.6 for v in st.top], "{:.1f} km/h"), ("DISTANCE, PLAYERS ON CAMERA", st.dist, "{:,.0f} m")]
    for j, (lab, v, fmt) in enumerate(rows):
        y = 240 + j * 66; e = R.ease((k - 8 - 3 * j) / 16); al = int(255 * R.ease((k - 4 - 3 * j) / 10))
        R.text(d, (960, y - 4), lab, 25, R.MUTED, "mm", "SemiBold Condensed", al)
        top = max(max(v), 1e-6)
        for t in (0, 1):
            ln = 470 * v[t] / top * e; x0, x1 = (790 - ln, 790) if t == 0 else (1130, 1130 + ln)
            d.rounded_rectangle((320, y + 14, 790, y + 24) if t == 0 else (1130, y + 14, 1600, y + 24), 5, fill=(255, 255, 255, int(28 * al / 255)))
            if ln > 4: d.rounded_rectangle((x0, y + 14, x1, y + 24), 5, fill=R.RGB[t] + (al,))
            R.text(d, (290, y + 8) if t == 0 else (1630, y + 8), fmt.format(v[t] * e), 38, R.INK, "rm" if t == 0 else "lm", alpha=al)
    R.text(d, (960, 1014), "Every number is detected automatically from the broadcast picture. Match events, speeds and distances are estimates.",
           23, R.MUTED, "mm", "SemiBold Condensed", int(255 * R.ease((k - 40) / 14)))
    R.paste(frame, lay)
    return (frame * (R.ease(k / 8) * R.ease((n - k) / 8))).astype(np.uint8)

def main(out_path, names):
    used = []
    for n in names:
        qf = f"work/v3/{n}_quality.json"
        q = json.load(open(qf))["quality"] if os.path.exists(qf) else 1.0
        if q >= MIN_QUALITY: used.append(n)
        else: print(f"{n}: left out, pitch registration quality {q:.2f} is below {MIN_QUALITY}")
    for k in R.COUNTS: R.COUNTS[k] = []
    st = R.Stats(); preview = out_path == "preview"
    out = None if preview else subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{R.SW}x{R.SH}", "-r", str(FPS), "-i", "-",
                            "-c:v", "libx264", "-preset", "slow", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path], stdin=subprocess.PIPE)
    count = 0; os.makedirs("work/v3/preview", exist_ok=True)
    def emit(fr):
        nonlocal count
        count += 1
        if out: out.stdin.write(fr.tobytes())
        elif count % 60 == 0: cv2.imwrite(f"work/v3/preview/{sys.argv[1]}_{count:04d}.jpg", fr)
    first_bg = last_bg = None
    for no, n in enumerate(used):
        S, res, kicks, direction = build(n); first = S["shot"]["play"][0] - 1
        register_stats(n, res, kicks, first)
        S["shot"]["title"] = "AUTOMATIC ANALYSIS"
        if first_bg is None:
            first_bg = R.backdrop(cv2.imread(S["fs"][first + 40]))
            for k in range(70): emit(intro(first_bg, k, 70, len(used)))
        for fr in sequence(S, S["shot"], res, direction, no + 1, len(used), st, R.speed_table(S, n)): emit(fr)
        last_bg = R.backdrop(cv2.imread(S["fs"][first + len(res["possession"]) - 10]))
        print(n, "done at frame", count, "events", [(e["kind"], R.SHORT[e["team"]]) for e in res["events"]], flush=True)
    for k in range(150): emit(outro(last_bg, st, k, 150, len(used)))
    if out: out.stdin.close(); out.wait()
    print("frames", count, "seconds", round(count / FPS, 1))
    print("stats", st.n, "poss", st.poss, "metres", [round(v) for v in st.metres_live()], "top km/h", [round(v * 3.6, 1) for v in st.top], "dist", [round(v) for v in st.dist])

if __name__ == "__main__":
    main(sys.argv[2], sys.argv[3:])
