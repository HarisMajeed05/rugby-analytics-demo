"""Final demo renderer: intro, six tracked sequences with live graphics and statistics, outro.
usage: render2.py            -> out/rugby_demo.mp4
       render2.py preview    -> work/v2/preview_*.jpg only"""
# the .pkl files read here are this pipeline's own intermediate outputs in work/v2, never outside data
import sys, pickle, subprocess, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, "work/v2"); import reg, events, prep

FPS = 25; SW, SH = 1920, 1080
L, W, D = reg.HALF, reg.W, reg.DEAD
NAME = ["FRANCE", "SOUTH AFRICA"]; SHORT = ["FRA", "RSA"]
RGB = [(58, 138, 255), (255, 190, 20), (235, 235, 235)]
BGR = [c[::-1] for c in RGB]
INK, MUTED, PANEL = (245, 248, 252), (150, 163, 180), (10, 15, 24)
ATTACK_DIR = {"s313": 1}                     # +1: the side on the ball runs towards increasing X (all other shots: -1)

CARRIES = {"s313": [(192, 300, 1)], "s_b": [(193, 208, 1), (209, 232, 1)], "s_c": [(52, 88, 0)], "s_d": [(186, 258, 1)], "s_e": [(83, 130, 0)], "s_f": [(56, 122, 1)]}
COUNTS = {  # stat: [(sequence, frame, team)]
    "Passes": [("s_b", 53, 1), ("s_e", 74, 0)],
    "Offloads": [("s_b", 209, 1)],
    "Carries": [(k, c[0], c[2]) for k, v in CARRIES.items() for c in v],
    "Kicks": [("s313", 30, 1), ("s_b", 65, 1), ("s_c", 89, 0), ("s_d", 86, 1)],
    "Tackles": [("s_d", 256, 0), ("s_e", 124, 1)],
    "Rucks + mauls": [("s313", 23, 1), ("s_b", 36, 1), ("s_c", 16, 0), ("s_e", 46, 0), ("s_e", 131, 0), ("s_f", 16, 1)],
    "Tries": [("s313", 283, 1), ("s_c", 136, 0), ("s_f", 123, 1)],
}
KICKS = {"s313": (30, 136), "s_b": (65, 193), "s_c": (89, 112)}     # kicks whose start and end are both visible
FREEZE = 26

# ------------------------------------------------------------------ text helpers
FONTS = {}
def font(size, style="Bold Condensed"):
    k = (size, style)
    if k not in FONTS:
        f = ImageFont.truetype("C:/Windows/Fonts/bahnschrift.ttf", size); f.set_variation_by_name(style); FONTS[k] = f
    return FONTS[k]

def text(d, xy, s, size, fill=INK, anchor="la", style="Bold Condensed", alpha=255):
    d.text(xy, s, font=font(size, style), fill=tuple(fill) + (alpha,), anchor=anchor)

def tw(s, size, style="Bold Condensed"):
    return font(size, style).getlength(s)

def panel(d, box, alpha=205, r=16, accent=None):
    d.rounded_rectangle(box, r, fill=PANEL + (alpha,), outline=(255, 255, 255, 34), width=1)
    if accent: d.rounded_rectangle((box[0], box[1] + 14, box[0] + 5, box[3] - 14), 2, fill=accent + (255,))

def paste(frame, layer, a=1.0):
    """alpha composite an RGBA PIL layer onto a BGR frame, only where the layer has content"""
    bb = layer.getbbox()
    if bb is None: return
    x0, y0, x1, y1 = bb
    o = np.asarray(layer.crop(bb), np.float32)
    al = o[..., 3:] / 255.0 * a
    roi = frame[y0:y1, x0:x1]
    roi[:] = (roi * (1 - al) + o[..., 2::-1] * al).astype(np.uint8)

def ease(t):
    t = float(np.clip(t, 0, 1)); return t * t * (3 - 2 * t)

# ------------------------------------------------------------------ running statistics
class Stats:
    def __init__(self):
        self.n = {k: [0, 0] for k in COUNTS}; self.poss = [0, 0]; self.terr = [0, 0]; self.metres = [0.0, 0.0]
        self.kick_m = [0.0, 0.0]; self.top = [0.0, 0.0]; self.dist = [0.0, 0.0]; self.done = {}

    def metres_live(self):
        return [self.metres[t] + sum(v for (k, tt), v in self.done.items() if tt == t) for t in (0, 1)]

    def step(self, S, name, f, top_tables):
        i = f - 1; q = S["ball"][i]
        for k, v in COUNTS.items():
            for s, fr, t in v:
                if s == name and fr == f: self.n[k][t] += 1
        if q["kind"] in ("hold", "ruck") and q.get("team") is not None:
            t = q["team"]; self.poss[t] += 1
            d = ATTACK_DIR.get(name, -1); x = q["w"][0]
            if (x > L) == (d > 0): self.terr[t] += 1
        for n, (a, b, t) in enumerate(CARRIES[name]):
            if a <= f <= b and q.get("w") is not None and q["kind"] == "hold":
                key = (name, n)
                if (key, t) not in self.done:
                    self.done[(key, t)] = 0.0; self.start = q["w"][0]
                self.done[(key, t)] = max(0.0, ATTACK_DIR.get(name, -1) * (q["w"][0] - self.start))
        if name in KICKS and f == KICKS[name][1]:
            a, b = KICKS[name]; team = next(t for s, fr, t in COUNTS["Kicks"] if s == name)
            self.kick_m[team] += float(np.linalg.norm(S["ball"][b - 1]["w"] - S["ball"][a - 1]["w"]))
        for p in S["ppl"][i]:
            if p["team"] < 2:
                self.dist[p["team"]] += min(p["spd"], 10.0) / FPS
                v = top_tables.get((name, p["seg"], i))
                if v is not None: self.top[p["team"]] = max(self.top[p["team"]], v)

def speed_table(S, name):
    """peak sustained speed: ground covered over 1.5 seconds; readings above 10 m/s are treated as camera error"""
    out = {}
    for n, s in enumerate(S["segs"]):
        P = s["S"]
        n_w = int(1.5 * FPS)
        for k in range(n_w, len(P)):
            v = float(np.linalg.norm(P[k] - P[k - n_w])) / 1.5
            if v <= 10.0: out[(name, n, s["first"] + k)] = v
    return out

# ------------------------------------------------------------------ pitch map
def headings(S, a, b):
    """rotation (never a mirror image) that turns the pitch map the same way the camera sees the pitch"""
    ang, det = [], []
    for i in range(a - 1, b):
        Hi = S["Hi"][i]
        P = reg.proj(Hi, reg.und(np.float64([(960, 640), (1060, 640), (960, 740)])))[0]
        A = np.stack([P[1] - P[0], P[2] - P[0]], 1) / 100
        U, _, Vt = np.linalg.svd(np.linalg.inv(A)); M = U @ Vt
        ang.append(M[:, 0]); det.append(np.sign(np.linalg.det(M)))
    ang = np.array(ang); k = np.exp(-0.5 * (np.arange(-18, 19) / 8.0) ** 2); k /= k.sum()
    pad = np.pad(ang, ((18, 18), (0, 0)), mode="edge")
    sm = np.stack([np.convolve(pad[:, q], k, "valid") for q in (0, 1)], 1)
    sm /= np.linalg.norm(sm, axis=1)[:, None]
    s = np.sign(np.median(det))
    return {a - 1 + n: np.array([[c, -s * sn], [sn, s * c]]) for n, (c, sn) in enumerate(sm)}

MAP_BOX = (1368, 28, 1892, 436)

def pitch_map(frame, S, name, i, M, trail):
    x0, y0, x1, y1 = MAP_BOX; w, h = x1 - x0, y1 - y0; Z = 2
    C = np.array([L, W / 2])
    corners = np.array([(-D, 0), (2 * L + D, 0), (2 * L + D, W), (-D, W)], float)
    R = (corners - C) @ M.T
    s = min((w - 40) / np.ptp(R[:, 0]), (h - 92) / np.ptp(R[:, 1]))
    mid = np.array([w / 2, (h + 32) / 2])
    def T(p):
        return (((np.asarray(p, float) - C) @ M.T * s + mid) * Z).round().astype(np.int32)
    lay = Image.new("RGBA", (SW, SH), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    panel(d, MAP_BOX, 215)
    text(d, (x0 + 22, y0 + 14), "LIVE PITCH MAP", 26)
    text(d, (x1 - 20, y0 + 19), "TURNED TO MATCH CAMERA", 17, MUTED, "ra", "SemiBold Condensed")
    paste(frame, lay)
    big = cv2.resize(frame[y0:y1, x0:x1], None, fx=Z, fy=Z, interpolation=cv2.INTER_LINEAR)
    cv2.fillPoly(big, [T(corners)], (44, 92, 40), cv2.LINE_AA)
    cv2.fillPoly(big, [T([(0, 0), (2 * L, 0), (2 * L, W), (0, W)])], (52, 108, 46), cv2.LINE_AA)
    for k in range(0, 8, 2):
        xa, xb = 2 * L * k / 8, 2 * L * (k + 1) / 8
        cv2.fillPoly(big, [T([(xa, 0), (xb, 0), (xb, W), (xa, W)])], (57, 118, 50), cv2.LINE_AA)
    atk = ATTACK_DIR.get(name, -1); q = S["ball"][i]
    for X in (0, 22, L, 2 * L - 22, 2 * L):
        cv2.line(big, tuple(T((X, 0))), tuple(T((X, W))), (215, 232, 215), 2, cv2.LINE_AA)
    for X in (L - 10, L + 10, 5, 2 * L - 5):
        for k in range(0, 14, 2):
            cv2.line(big, tuple(T((X, W * k / 14))), tuple(T((X, W * (k + 1) / 14))), (170, 196, 170), 1, cv2.LINE_AA)
    cv2.polylines(big, [T(corners)], True, (150, 180, 150), 2, cv2.LINE_AA)
    cv2.polylines(big, [T([(0, 0), (2 * L, 0), (2 * L, W), (0, W)])], True, (240, 250, 240), 2, cv2.LINE_AA)
    team = q.get("team")
    if team is not None:
        X = 2 * L if atk > 0 else 0
        cv2.line(big, tuple(T((X, 0))), tuple(T((X, W))), BGR[team], 7, cv2.LINE_AA)
    # what the camera is looking at
    edge = [(x, y) for x, y in [(40, 40), (500, 40), (960, 40), (1420, 40), (1880, 40), (1880, 540), (1880, 1040), (1420, 1040), (960, 1040), (500, 1040), (40, 1040), (40, 540)]]
    P, z = reg.proj(S["Hi"][i], reg.und(np.float64(edge)))
    P[:, 0] = np.clip(P[:, 0], -D, 2 * L + D); P[:, 1] = np.clip(P[:, 1], -2, W + 2)
    over = big.copy(); cv2.fillPoly(over, [T(P)], (255, 255, 255), cv2.LINE_AA)
    cv2.addWeighted(over, 0.11, big, 0.89, 0, big)
    cv2.polylines(big, [T(P)], True, (220, 235, 235), 1, cv2.LINE_AA)
    for p in S["ppl"][i]:
        wpos = np.clip(p["w"], (-D, -1.5), (2 * L + D, W + 1.5))
        c = T(wpos); rad = 11 if p["team"] < 2 else 6
        cv2.circle(big, tuple(c), rad + 3, (12, 18, 24), -1, cv2.LINE_AA)
        cv2.circle(big, tuple(c), rad, BGR[p["team"]], -1, cv2.LINE_AA)
        if q.get("carrier") == p["track"] and q["kind"] == "hold":
            cv2.circle(big, tuple(c), rad + 8, (255, 255, 255), 3, cv2.LINE_AA)
    if q.get("w") is not None and q["kind"] is not None:
        if len(trail) > 1:
            cv2.polylines(big, [T(np.array(trail))], False, (80, 240, 255), 3, cv2.LINE_AA)
        c = T(q["w"])
        cv2.ellipse(big, tuple(c), (10, 7), -35, 0, 360, (15, 20, 26), -1, cv2.LINE_AA)
        cv2.ellipse(big, tuple(c), (8, 5), -35, 0, 360, (90, 245, 255), -1, cv2.LINE_AA)
    frame[y0:y1, x0:x1] = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
    lay = Image.new("RGBA", (SW, SH), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    lx = x0 + 22
    for t, lab in ((0, NAME[0].title()), (1, NAME[1].title()), (2, "Officials")):
        d.ellipse((lx, y1 - 25, lx + 12, y1 - 13), fill=RGB[t] + (255,)); text(d, (lx + 18, y1 - 28), lab, 19, MUTED, style="SemiBold Condensed")
        lx += 30 + tw(lab, 19, "SemiBold Condensed") + 14
    d.ellipse((lx, y1 - 25, lx + 14, y1 - 14), fill=(255, 245, 90, 255)); text(d, (lx + 20, y1 - 28), "Ball", 19, MUTED, style="SemiBold Condensed")
    paste(frame, lay)

# ------------------------------------------------------------------ graphics on the grass
def ring_pts(S, i, w, r, n=40):
    a = np.linspace(0, 2 * np.pi, n)
    pts = w + r * np.stack([np.cos(a), np.sin(a)], 1)
    return world_px(S, i, pts)

def world_px(S, i, pts):
    u, z = reg.proj(S["H"][i], np.float64(pts))
    return reg.dist(u).astype(np.int32)

def player_mask(S, i):
    m = np.zeros((SH, SW), np.uint8)
    for p in S["ppl"][i]:
        if p["poly"] is not None and len(p["poly"]) > 2: cv2.fillPoly(m, [p["poly"].astype(np.int32)], 255)
    return cv2.GaussianBlur(m, (3, 3), 0)

def ground_layer(frame, S, name, i, t_anim, freeze=False):
    base = frame.copy(); ar = frame.copy(); glow = np.zeros_like(frame)
    q = S["ball"][i]; atk = ATTACK_DIR.get(name, -1); Xt = 2 * L if atk > 0 else 0.0
    if q.get("team") is not None and q.get("w") is not None and abs(q["w"][0] - Xt) < 24:
        ys = np.linspace(0, W, 60); line = world_px(S, i, np.stack([np.full(60, Xt), ys], 1))
        ok = (np.abs(line - (960, 540)) < (1400, 900)).all(1)
        if ok.sum() > 1:
            cv2.polylines(glow, [line[ok]], False, BGR[q["team"]], 16, cv2.LINE_AA)
            cv2.polylines(ar, [line[ok]], False, BGR[q["team"]], 4, cv2.LINE_AA)
    for p in S["ppl"][i]:
        if p["box"] is None: continue
        col = BGR[p["team"]]; carrier = q["kind"] == "hold" and q.get("carrier") == p["track"]
        x1, y1, x2, y2 = p["box"]; foot = np.float64(((x1 + x2) / 2, y2 - 4))
        w = reg.proj(S["Hi"][i], reg.und(foot)[None])[0][0]
        outer = ring_pts(S, i, w, 0.95 if carrier else 0.78)
        if p["team"] == 2:
            cv2.polylines(ar, [outer], True, col, 2, cv2.LINE_AA); continue
        fill = ar.copy(); cv2.fillPoly(fill, [outer], col, cv2.LINE_AA)
        cv2.addWeighted(fill, 0.30, ar, 0.70, 0, ar)
        cv2.polylines(ar, [outer], True, col, 3, cv2.LINE_AA)
        if carrier:
            cv2.polylines(glow, [outer], True, (255, 255, 255), 14, cv2.LINE_AA)
            cv2.polylines(ar, [outer], True, (255, 255, 255), 3, cv2.LINE_AA)
            pulse = (t_anim % 22) / 22.0
            cv2.polylines(ar, [ring_pts(S, i, w, 1.0 + 1.1 * pulse)], True, tuple(int(255 * (1 - pulse) + c * pulse) for c in col), 2, cv2.LINE_AA)
    if q["kind"] == "ruck" and q.get("w") is not None:
        pts = ring_pts(S, i, q["w"], 3.0, 64); col = BGR[q["team"]]
        off = int(t_anim / 2) % 4
        for k in range(off, 64 + off, 4):
            cv2.line(ar, tuple(pts[k % 64]), tuple(pts[(k + 2) % 64]), col, 4, cv2.LINE_AA)
    cv2.GaussianBlur(glow, (0, 0), 7, dst=glow)
    ar = cv2.add(ar, glow)
    m = player_mask(S, i).astype(np.float32)[..., None] / 255.0
    frame[:] = (ar * (1 - m) + base * m).astype(np.uint8)

def chip(d, cx, cy, s, col, size=28):
    w = tw(s, size) + 30
    d.rounded_rectangle((cx - w / 2, cy - size * 0.75, cx + w / 2, cy + size * 0.75), 9, fill=PANEL + (228,), outline=col + (255,), width=2)
    text(d, (cx, cy + 1), s, size, INK, "mm")

def nearest_opponents(S, i, carrier):
    me = next((p for p in S["ppl"][i] if p["track"] == carrier), None)
    if me is None: return None, []
    opp = sorted((float(np.linalg.norm(p["w"] - me["w"])), n, p) for n, p in enumerate(S["ppl"][i]) if p["team"] == 1 - me["team"])
    return me, [(dd, p) for dd, _, p in opp]

def screen_tags(frame, S, name, i, trail_air):
    """ball marker, carrier tag"""
    q = S["ball"][i]
    if q.get("px") is not None:
        x, y = q["px"].astype(int)
        glow = np.zeros_like(frame)
        cv2.circle(glow, (x, y), 24, (60, 230, 255), 8, cv2.LINE_AA)
        if len(trail_air) > 1:
            P = world_px(S, i, np.array(trail_air))
            for k in range(1, len(P)):
                cv2.line(glow, tuple(P[k - 1]), tuple(P[k]), (30, 190, 240), 2 + 8 * k // len(P), cv2.LINE_AA)
        frame[:] = cv2.add(frame, cv2.GaussianBlur(glow, (0, 0), 5))
        cv2.circle(frame, (x, y), 19, (90, 245, 255), 3, cv2.LINE_AA)
        lay = Image.new("RGBA", (SW, SH), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
        chip(d, x, max(y - 48, 30), "BALL", (255, 245, 90), 24); paste(frame, lay)
    if q["kind"] == "hold" and q.get("carrier") is not None:
        me = next((p for p in S["ppl"][i] if p["track"] == q["carrier"] and p["box"] is not None), None)
        if me:
            x = int((me["box"][0] + me["box"][2]) / 2); y = int(me["box"][1])
            cv2.fillConvexPoly(frame, np.array([(x - 13, y - 30), (x + 13, y - 30), (x, y - 10)]), (90, 245, 255), cv2.LINE_AA)
            lay = Image.new("RGBA", (SW, SH), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
            chip(d, x, y - 54, f"BALL  {min(me['spd'], 10.5) * 3.6:.0f} km/h", RGB[me["team"]], 26); paste(frame, lay)

# ------------------------------------------------------------------ freeze-frame analysis
def tactical(frame, S, name, f, kind, t):
    i = f - 1; a = ease(t / 10)
    frame[:] = (frame * (1 - 0.30 * a)).astype(np.uint8)
    ground_layer(frame, S, name, i, t)
    lay = Image.new("RGBA", (SW, SH), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    q = S["ball"][i]; head = ""; sub = ""
    inside = lambda p: -200 < p[0] < SW + 200 and -200 < p[1] < SH + 200
    if kind == "kick":
        k0, k1 = KICKS[name]; p0, p1 = S["ball"][k0 - 1]["w"], S["ball"][k1 - 1]["w"]
        ground = p0 + (p1 - p0) * np.linspace(0, 1, 60)[:, None]
        G = world_px(S, i, ground).astype(float)
        arc = G - np.stack([np.zeros(60), 190 * np.sin(np.linspace(0, np.pi, 60))], 1)
        n = max(2, int(60 * ease(t / 18)))
        for k in range(1, n):
            if inside(G[k]) and k % 3: d.line([tuple(G[k - 1]), tuple(G[k])], fill=(255, 255, 255, 140), width=3)
            if inside(arc[k]): d.line([tuple(arc[k - 1]), tuple(arc[k])], fill=(255, 245, 90, 255), width=6)
        ring = world_px(S, i, p1 + 3 * np.stack([np.cos(np.linspace(0, 6.29, 40)), np.sin(np.linspace(0, 6.29, 40))], 1))
        if inside(ring.mean(0)): d.line([tuple(map(int, p)) for p in ring], fill=(255, 245, 90, 255), width=4)
        head = f"KICK  {np.linalg.norm(p1 - p0):.0f} m"; sub = f"{(k1 - k0) / FPS:.1f} s in the air  |  {abs(p1[1] - p0[1]):.0f} m across the field"
    elif kind == "contest":
        c = S["ball"][i]["w"] if name != "s_b" else S["ball"][192]["w"]
        ring = world_px(S, i, c + 6 * np.stack([np.cos(np.linspace(0, 6.29, 60)), np.sin(np.linspace(0, 6.29, 60))], 1))
        d.line([tuple(map(int, p)) for p in ring], fill=(255, 245, 90, int(255 * a)), width=5)
        n = [sum(1 for p in S["ppl"][i] if p["team"] == k and np.linalg.norm(p["w"] - c) < 6) for k in (0, 1)]
        head = f"UNDER THE BALL:  FRA {n[0]}  v  {n[1]} RSA"; sub = "players within 6 m of the landing spot"
    else:
        if kind == "cover":
            carrier = q.get("carrier")
        else:
            carrier = q.get("carrier") if q.get("carrier") is not None else next((s[3] for s in events.SHOTS[[x["dir"] for x in events.SHOTS].index(name)]["ball"] if s[0] == "hold" and s[1] <= f + 4 <= s[2]), None)
        me, opp = nearest_opponents(S, i, carrier)
        if me:
            mp = world_px(S, i, [me["w"]])[0]
            for n, (dd, p) in enumerate(opp[:3]):
                op = world_px(S, i, [p["w"]])[0]; e = mp + (op - mp) * ease((t - 3 * n) / 10)
                d.line([tuple(map(int, mp)), tuple(map(int, e))], fill=(255, 255, 255, 230), width=3)
                if t > 3 * n + 8: chip(d, int(mp[0] + (op[0] - mp[0]) * 0.6), int(mp[1] + (op[1] - mp[1]) * 0.6), f"{dd:.1f} m", RGB[p["team"]], 24)
            sup = sum(1 for p in S["ppl"][i] if p["team"] == me["team"] and p["track"] != me["track"] and np.linalg.norm(p["w"] - me["w"]) < 10)
            foe = sum(1 for dd, _ in opp if dd < 10)
            head = f"SPACE ON THE BALL  {opp[0][0]:.1f} m" if opp else "SPACE ON THE BALL"
            sub = f"within 10 m:  {sup} support  v  {foe} defenders"
    if head:
        w = max(tw(head, 54), tw(sub, 28, "SemiBold Condensed")) + 70; x = 40
        y = 690 + (1 - a) * 30
        panel(d, (x, y, x + w, y + 130), int(230 * a), accent=(255, 245, 90))
        text(d, (x + 34, y + 18), head, 54, alpha=int(255 * a)); text(d, (x + 34, y + 84), sub, 28, MUTED, style="SemiBold Condensed", alpha=int(255 * a))
    paste(frame, lay)

# ------------------------------------------------------------------ interface
def hud(frame, S, shot, f, st, seq_no, n_seq, frozen):
    name = shot["dir"]; i = f - 1; q = S["ball"][i]; atk = ATTACK_DIR.get(name, -1)
    lay = Image.new("RGBA", (SW, SH), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    # score + possession
    panel(d, (28, 28, 668, 184), 215)
    d.rounded_rectangle((44, 44, 56, 100), 4, fill=RGB[0] + (255,)); d.rounded_rectangle((640, 44, 652, 100), 4, fill=RGB[1] + (255,))
    text(d, (70, 72), NAME[0], 36, anchor="lm"); text(d, (626, 72), NAME[1], 36, anchor="rm")
    text(d, (348, 66), f"{st.n['Tries'][0]} - {st.n['Tries'][1]}", 48, anchor="mm"); text(d, (348, 100), "TRIES IN THIS REEL", 15, MUTED, "mm", "SemiBold Condensed")
    tot = sum(st.poss); pf = st.poss[0] / tot if tot else 0.5
    text(d, (44, 130), f"{pf * 100:.0f}%", 28, RGB[0], "lm"); text(d, (652, 130), f"{(1 - pf) * 100:.0f}%", 28, RGB[1], "rm")
    text(d, (348, 130), "POSSESSION", 20, MUTED, "mm", "SemiBold Condensed")
    d.rounded_rectangle((44, 154, 652, 168), 7, fill=RGB[1] + (255,))
    d.rounded_rectangle((44, 154, 44 + max(14, 608 * pf), 168), 7, fill=RGB[0] + (255,))
    # sequence tag
    s = f"SEQUENCE {seq_no}/{n_seq}  |  {shot['title']}"
    w = tw(s, 26) + 44
    panel(d, (28, 196, 28 + w, 242), 190, 10); text(d, (50, 220), s, 26, anchor="lm")
    # ---- bottom left: the ball right now
    panel(d, (28, 884, 548, 1052), 220, accent=RGB[q["team"]] if q.get("team") is not None and q["kind"] in ("hold", "ruck") else (255, 245, 90))
    def cell(x, val, unit, lab):
        text(d, (x, 966), val, 56, anchor="ls"); text(d, (x + tw(val, 56) + 6, 966), unit, 24, MUTED, "ls", "SemiBold Condensed")
        text(d, (x, 1000), lab, 19, MUTED, style="SemiBold Condensed")
    Xt = 2 * L if atk > 0 else 0.0
    to_line = None if q.get("w") is None else max(0.0, atk * (Xt - q["w"][0]))
    if q["kind"] == "hold" and q.get("carrier") is not None:
        me, opp = nearest_opponents(S, i, q["carrier"])
        text(d, (54, 898), f"BALL CARRIER  |  {NAME[q['team']]}", 26)
        if me:
            cell(54, f"{min(me['spd'], 10.5) * 3.6:.0f}", "km/h", "SPEED")
            cell(214, f"{to_line:.0f}", "m", "TO TRY LINE")
            cell(374, f"{opp[0][0]:.1f}" if opp else "-", "m", "NEAREST DEFENDER")
    elif q["kind"] == "ruck" and q.get("w") is not None:
        seg = next(s for s in shot["ball"] if s[0] == "ruck" and s[1] <= f <= s[2])
        n = [sum(1 for p in S["ppl"][i] if p["team"] == k and np.linalg.norm(p["w"] - q["w"]) < 3.0) for k in (0, 1)]
        text(d, (54, 898), f"BREAKDOWN  |  {NAME[q['team']]} BALL", 26)
        cell(54, f"{(f - max(seg[1], shot['play'][0])) / FPS:.1f}", "s", "DURATION")
        cell(214, f"{n[q['team']]} v {n[1 - q['team']]}", "", "BODIES IN (ATT v DEF)")
        cell(414, f"{to_line:.0f}", "m", "TO TRY LINE")
    elif q["kind"] in ("air", "loose") and not (name == "s_d" and f < 116):
        text(d, (54, 898), "BALL IN THE AIR" if q["kind"] == "air" else "LOOSE BALL", 26)
        start = next(s[1] for s in shot["ball"] if s[1] <= f <= s[2])
        cell(54, f"{(f - max(start, shot['play'][0])) / FPS:.1f}", "s", "TIME")
        cell(214, f"{to_line:.0f}", "m", "TO TRY LINE")
    else:
        text(d, (54, 898), "BALL", 26)
        cell(54, "GROUNDED" if q["kind"] == "down" else "OUT OF VIEW", "", "STATUS")
    # ---- bottom centre: team comparison
    panel(d, (566, 884, 1354, 1052), 220)
    cols = [("PASSES", st.n["Passes"]), ("OFFLOADS", st.n["Offloads"]), ("CARRIES", st.n["Carries"]), ("METRES", [round(v) for v in st.metres_live()]),
            ("KICKS", st.n["Kicks"]), ("TACKLES", st.n["Tackles"]), ("RUCKS", st.n["Rucks + mauls"])]
    text(d, (590, 946), SHORT[0], 26, RGB[0], "lm"); text(d, (590, 1006), SHORT[1], 26, RGB[1], "lm")
    for k, (lab, v) in enumerate(cols):
        x = 690 + k * 100
        text(d, (x, 908), lab, 19, MUTED, "mm", "SemiBold Condensed")
        text(d, (x, 946), str(v[0]), 46, anchor="mm"); text(d, (x, 1006), str(v[1]), 46, anchor="mm")
    d.line((590, 976, 1330, 976), fill=(255, 255, 255, 40), width=1)
    # ---- bottom right: physical
    panel(d, (1372, 884, 1892, 1052), 220)
    text(d, (1396, 908), "TOP SPEED (1.5 s)", 19, MUTED, "lm", "SemiBold Condensed"); text(d, (1640, 908), "DISTANCE, PLAYERS ON CAMERA", 19, MUTED, "lm", "SemiBold Condensed")
    for t, y in ((0, 946), (1, 1006)):
        text(d, (1396, y), SHORT[t], 26, RGB[t], "lm")
        v = f"{st.top[t] * 3.6:.1f}"; text(d, (1466, y), v, 46, anchor="lm"); text(d, (1472 + tw(v, 46), y + 4), "km/h", 22, MUTED, "lm", "SemiBold Condensed")
        v = f"{st.dist[t]:,.0f}"; text(d, (1640, y), v, 46, anchor="lm"); text(d, (1646 + tw(v, 46), y + 4), "m", 22, MUTED, "lm", "SemiBold Condensed")
    # ---- event banner
    live = [e for e in shot["events"] if e[0] <= f < e[0] + 62]
    if live and not frozen:
        fr, kind, team, msg = live[-1]; age = f - fr
        a = ease(age / 6) * ease((62 - age) / 8); big = kind == "TRY"
        h = 112 if big else 76; size = 70 if big else 40
        label = f"{kind}  {NAME[team]}" if big else kind
        wl = tw(label, size) + 56; wm = tw(msg, 32, "SemiBold Condensed") + 56
        x = 28 - (1 - ease(age / 8)) * 260; y = 862 - h
        d.rounded_rectangle((x, y, x + wl, y + h), 12, fill=RGB[team] + (int(255 * a),))
        text(d, (x + 28, y + h / 2 + 2), label, size, (8, 12, 20), "lm", alpha=int(255 * a))
        d.rounded_rectangle((x + wl + 8, y, x + wl + 8 + wm, y + h), 12, fill=PANEL + (int(225 * a),))
        text(d, (x + wl + 36, y + h / 2 + 2), msg, 32, INK, "lm", "SemiBold Condensed", int(255 * a))
    paste(frame, lay)

# ------------------------------------------------------------------ intro / outro
def pitch_art(d, x, y, w, h, p):
    s = w / (2 * L + 2 * D)
    lines = [((-D, 0), (2 * L + D, 0)), ((2 * L + D, 0), (2 * L + D, W)), ((2 * L + D, W), (-D, W)), ((-D, W), (-D, 0))] + [((X, 0), (X, W)) for X in (0, 22, L - 10, L, L + 10, 2 * L - 22, 2 * L)]
    for n, (a, b) in enumerate(lines):
        t = ease(p * 1.8 - n * 0.07)
        if t <= 0: continue
        e = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
        d.line((x + (a[0] + D) * s, y + a[1] * s, x + (e[0] + D) * s, y + e[1] * s), fill=(120, 200, 160, 120), width=3)

def backdrop(img):
    b = cv2.GaussianBlur(img, (0, 0), 14)
    g = np.linspace(0.34, 0.16, SW, dtype=np.float32)[None, :, None]
    return (b * g + np.float32((26, 16, 8)) * 0.6).astype(np.uint8)

def intro_frame(bg, k, n):
    frame = bg.copy(); lay = Image.new("RGBA", (SW, SH), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    pitch_art(d, 820, 250, 1010, 600, k / (n * 0.7))
    a = ease(k / 14); x = 120 - (1 - a) * 80
    d.rounded_rectangle((x, 290, x + 110, 302), 5, fill=RGB[1] + (int(255 * a),)); d.rounded_rectangle((x + 118, 290, x + 170, 302), 5, fill=RGB[0] + (int(255 * a),))
    text(d, (x, 330), "RUGBY MATCH", 138, alpha=int(255 * a)); b = ease((k - 6) / 14)
    text(d, (x, 462), "INTELLIGENCE", 138, alpha=int(255 * b))
    c = ease((k - 16) / 14)
    text(d, (x + 4, 630), "FRANCE  v  SOUTH AFRICA", 50, alpha=int(255 * c))
    text(d, (x + 4, 694), "Six passages of play, tracked and measured", 32, MUTED, style="SemiBold Condensed", alpha=int(255 * c))
    cx = x + 4
    for m, s in enumerate(["PLAYER + TEAM TRACKING", "LIVE PITCH MAP", "BALL + EVENTS", "SPEED + DISTANCE"]):
        e = ease((k - 30 - 5 * m) / 10); w = tw(s, 28) + 44
        d.rounded_rectangle((cx, 780 + (1 - e) * 24, cx + w, 832 + (1 - e) * 24), 26, outline=(255, 255, 255, int(120 * e)), width=2)
        text(d, (cx + w / 2, 807 + (1 - e) * 24), s, 28, anchor="mm", alpha=int(255 * e)); cx += w + 18
    paste(frame, lay)
    fade = ease(k / 8) * ease((n - k) / 8)
    return (frame * fade).astype(np.uint8)

def outro_frame(bg, st, k, n):
    frame = bg.copy(); lay = Image.new("RGBA", (SW, SH), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    a = ease(k / 12)
    text(d, (960, 66), "MATCH INTELLIGENCE SUMMARY", 66, anchor="mm", alpha=int(255 * a))
    text(d, (960, 118), "totals for the six passages shown", 28, MUTED, "mm", "SemiBold Condensed", int(255 * a))
    text(d, (250, 178), "FRANCE", 46, RGB[0], "lm"); text(d, (1670, 178), "SOUTH AFRICA", 46, RGB[1], "rm")
    pt = lambda v: [100 * x / max(sum(v), 1) for x in v]
    m = st.metres_live()
    rows = [("TRIES", st.n["Tries"], "{:.0f}"), ("POSSESSION", pt(st.poss), "{:.0f}%"), ("BALL IN OPPOSITION HALF", pt(st.terr), "{:.0f}%"),
            ("CARRIES", st.n["Carries"], "{:.0f}"), ("METRES CARRIED", m, "{:.0f} m"), ("PASSES + OFFLOADS", [st.n["Passes"][t] + st.n["Offloads"][t] for t in (0, 1)], "{:.0f}"),
            ("KICKS", st.n["Kicks"], "{:.0f}"), ("MEASURED KICK DISTANCE", st.kick_m, "{:.0f} m"), ("TACKLES LOGGED", st.n["Tackles"], "{:.0f}"),
            ("RUCKS + MAULS", st.n["Rucks + mauls"], "{:.0f}"), ("TOP SPEED, 1.5 s SUSTAINED", [v * 3.6 for v in st.top], "{:.1f} km/h"), ("DISTANCE, PLAYERS ON CAMERA", st.dist, "{:,.0f} m")]
    for j, (lab, v, fmt) in enumerate(rows):
        y = 236 + j * 62; e = ease((k - 8 - 3 * j) / 16); al = int(255 * ease((k - 4 - 3 * j) / 10))
        text(d, (960, y - 4), lab, 25, MUTED, "mm", "SemiBold Condensed", al)
        top = max(max(v), 1e-6)
        for t in (0, 1):
            ln = 470 * v[t] / top * e
            x0, x1 = (790 - ln, 790) if t == 0 else (1130, 1130 + ln)
            tx = 790 - 470 if t == 0 else 1130 + 470
            d.rounded_rectangle((320, y + 14, 790, y + 24) if t == 0 else (1130, y + 14, 1600, y + 24), 5, fill=(255, 255, 255, int(28 * al / 255)))
            if ln > 4: d.rounded_rectangle((x0, y + 14, x1, y + 24), 5, fill=RGB[t] + (al,))
            text(d, (290, y + 8) if t == 0 else (1630, y + 8), fmt.format(v[t] * e), 38, INK, "rm" if t == 0 else "lm", alpha=al)
    text(d, (960, 1014), "Player positions come from camera registration on the pitch lines. Ball and match events are reviewed by an analyst. Speeds and distances are estimates.",
         23, MUTED, "mm", "SemiBold Condensed", int(255 * ease((k - 40) / 14)))
    paste(frame, lay)
    fade = ease(k / 8) * ease((n - k) / 8)
    return (frame * fade).astype(np.uint8)

# ------------------------------------------------------------------ assembly
def sequence(S, shot, seq_no, n_seq, st, tops):
    name = shot["dir"]; a, b = shot["play"]
    M = headings(S, a, b); trail, air = [], []; kind_prev = None; seen = -9
    freeze_f, freeze_kind = shot["freeze"]
    for f in range(a, b + 1):
        i = f - 1; q = S["ball"][i]
        st.step(S, name, f, tops)
        if name == "s_d" and f < 116: q = S["ball"][i] = dict(kind=None)      # ball not yet seen
        if q["kind"] != kind_prev: air = []
        kind_prev = q["kind"]
        if q.get("w") is not None and q["kind"] is not None:
            trail.append(q["w"]); trail = trail[-30:]
        if q.get("px") is not None:
            if f - seen > 2: air = []
            seen = f
            g = reg.proj(S["Hi"][i], reg.und(q["px"])[None])[0][0]; air.append(g); air = air[-9:]
        raw = cv2.imread(S["fs"][i])
        frame = raw.copy()
        ground_layer(frame, S, name, i, f)
        screen_tags(frame, S, name, i, air)
        pitch_map(frame, S, name, i, M[i], trail if q["kind"] in ("air", "loose", "hold") else [])
        hud(frame, S, shot, f, st, seq_no, n_seq, False)
        age = f - a
        if age < 9:                                                            # wipe in
            x = int(ease((age + 1) / 10) * (SW + 500)) - 250
            poly = np.array([(x, 0), (SW + 600, 0), (SW + 600, SH), (x - 250, SH)])
            cv2.fillPoly(frame, [poly], (24, 15, 10), cv2.LINE_AA)
            cv2.line(frame, (x, 0), (x - 250, SH), BGR[shot["attack"]], 10, cv2.LINE_AA)
        yield frame
        if f == freeze_f:
            for t in range(FREEZE):
                fz = raw.copy()
                tactical(fz, S, name, f, freeze_kind, t)
                pitch_map(fz, S, name, i, M[i], trail)
                hud(fz, S, shot, f, st, seq_no, n_seq, True)
                lay = Image.new("RGBA", (SW, SH), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
                panel(d, (862, 40, 1058, 92), 225, 10); text(d, (960, 68), "ANALYSIS", 28, (255, 245, 90), "mm"); paste(fz, lay)
                if PREVIEW and t == FREEZE - 1: cv2.imwrite(f"work/v2/freeze_{seq_no}.jpg", fz)
                yield fz

PREVIEW = False

def main(preview=False):
    global PREVIEW; PREVIEW = preview
    shots = events.SHOTS
    data = [pickle.load(open(f"work/v2/{s['dir']}_prep.pkl", "rb")) for s in shots]
    st = Stats(); n_intro, n_outro = 70, 150
    bg0 = backdrop(cv2.imread(data[0]["fs"][60])); bg1 = backdrop(cv2.imread(data[-1]["fs"][140]))
    out = None
    if not preview:
        out = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{SW}x{SH}", "-r", str(FPS), "-i", "-",
                                "-c:v", "libx264", "-preset", "slow", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "out/rugby_demo.mp4"], stdin=subprocess.PIPE)
    count = 0
    def emit(fr, tag=None):
        nonlocal count
        count += 1
        if out: out.stdin.write(fr.tobytes())
        elif count % 40 == 0: cv2.imwrite(f"work/v2/preview_{count:04d}.jpg", fr)
    for k in range(n_intro): emit(intro_frame(bg0, k, n_intro))
    for n, (S, shot) in enumerate(zip(data, shots)):
        for fr in sequence(S, shot, n + 1, len(shots), st, speed_table(S, shot["dir"])): emit(fr)
        print(shot["dir"], "done at frame", count, flush=True)
    for k in range(n_outro): emit(outro_frame(bg1, st, k, n_outro))
    if out:
        out.stdin.close(); out.wait()
    print("frames", count, "seconds", round(count / FPS, 1))
    print("stats", st.n, "poss", st.poss, "terr", st.terr, "metres", [round(v) for v in st.metres_live()], "kick", [round(v) for v in st.kick_m],
          "top km/h", [round(v * 3.6, 1) for v in st.top], "dist", [round(v) for v in st.dist])

if __name__ == "__main__":
    main(len(sys.argv) > 1)
