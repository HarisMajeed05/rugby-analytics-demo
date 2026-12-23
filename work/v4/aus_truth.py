"""Who has the ball on a5 and a16, marked by eye on the sheets drawn by ids.py. Saved as full-frame ball positions.
Coordinates below are as read on the sheet shown at 1817x2044 (sheet pixels = read * 1.0567)."""
# the .pkl files read and written here are this pipeline's own intermediate outputs
import pickle, numpy as np
AIR, RUCK = "air", "ruck"
READ = {"a5": {32: AIR, 40: (0, 1362, 1278), 48: (0, 450, 1785), 56: (0, 1362, 1785), 64: (0, 848, 415), 88: (1, 1362, 762),
               96: (1, 450, 1452), 104: (1, 1362, 1278), 112: (1, 450, 1785), 120: (1, 1240, 1915), 128: (1, 455, 255),
               144: (1, 138, 765), 151: (1, 955, 800)},
        "a16": {0: (0, 452, 255), 6: AIR, 12: (0, 455, 765), 18: AIR, 24: (0, 460, 1275), 30: (0, 1362, 1275), 36: AIR,
                42: (0, 1362, 1790), 54: (0, 1362, 245), 60: AIR, 72: (0, 445, 1280), 78: (0, 1365, 1272),
                **{t: RUCK for t in range(96, 167, 8)}}}
FRAMES = {"a5": [0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 151],
          "a16": [0, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90]}
out = {}
for n, marks in READ.items():
    D = pickle.load(open(f"work/v3/{n}_auto.pkl", "rb")); out[n] = {}
    for t, m in marks.items():
        if m in (AIR, RUCK): out[n][t] = m; continue
        team, sx, sy = m; i = FRAMES[n].index(t) % 8
        P = [p for p in D["ppl"][t] if p["box"] is not None and p["team"] in (0, 1)]
        c = D["path"].get(t)
        cx, cy = (c[0], c[1]) if c is not None else np.median([[(p["box"][0] + p["box"][2]) / 2, (p["box"][1] + p["box"][3]) / 2] for p in P], 0)
        if n == "a5" and t in (0, 8): cx, cy = 940, 300
        x0, y0 = int(np.clip(cx - 320, 0, 1280)), int(np.clip(cy - 180, 0, 720))
        out[n][t] = (team, x0 + (sx * 1.0567 - i % 2 * 960) / 1.5, y0 + (sy * 1.0567 - i // 2 * 540) / 1.5)
pickle.dump(out, open("work/v4/aus_truth.pkl", "wb"))
for n in out:
    D = pickle.load(open(f"work/v3/{n}_auto.pkl", "rb"))
    held = {t: m for t, m in out[n].items() if not isinstance(m, str)}
    have = sum(any(p["team"] == m[0] and p["box"] is not None and p["box"][0] <= m[1] <= p["box"][2] and p["box"][1] <= m[2] <= p["box"][3] for p in D["ppl"][t]) for t, m in held.items())
    print(n, len(held), "carried frames marked; a detected player of the right team covers the ball in", have)
