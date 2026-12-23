"""Crops of the reviewed ball carrier, to see how often the ball is visible in the picture at all."""
# the .pkl files read here are this pipeline's own intermediate outputs
import glob, pickle, numpy as np, cv2

tiles, total, per = [], 0, {}
for n in ("s313", "s_b", "s_c", "s_d", "s_e", "s_f"):
    S = pickle.load(open(f"work/v2/{n}_prep.pkl", "rb")); fs = sorted(glob.glob(f"work/v2/{n}/*.jpg")); first = S["shot"]["play"][0] - 1
    rows = []
    for i, q in sorted(S["ball"].items()):
        if q.get("kind") != "hold" or q.get("carrier") is None: continue
        box = next((p["box"] for p in S["ppl"][i] if p["track"] == q["carrier"] and p["box"] is not None), None)
        if box is not None: rows.append((i, box))
    per[n] = len(rows)
    for i, (x1, y1, x2, y2) in rows[::7]:
        im = cv2.imread(fs[i]); s = max(x2 - x1, y2 - y1) * 0.7; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        c = im[max(int(cy - s), 0):int(cy + s), max(int(cx - s), 0):int(cx + s)]
        t = cv2.resize(c, (320, 320), interpolation=cv2.INTER_CUBIC)
        cv2.putText(t, f"{len(tiles)} {n} {i}", (4, 16), 0, 0.5, (0, 255, 255), 1); tiles.append(t)
print("carried frames", per, "tiles", len(tiles))
for k in range(0, len(tiles), 30):
    g = tiles[k:k + 30]; g += [np.zeros_like(tiles[0])] * (30 - len(g))
    cv2.imwrite(f"work/v4/carriers_{k // 30}.jpg", np.vstack([np.hstack(g[i:i + 6]) for i in range(0, 30, 6)]))
