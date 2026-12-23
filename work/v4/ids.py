# the .pkl files read here are this pipeline's own intermediate outputs
import sys, glob, pickle, numpy as np, cv2
for n, ts in (("a5", [0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 151]), ("a16", [0, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90])):
    D = pickle.load(open(f"work/v3/{n}_auto.pkl", "rb")); fs = sorted(glob.glob(f"work/v2/{n}/*.jpg")); tiles = []
    for t in ts:
        im = cv2.imread(fs[t]); P = [p for p in D["ppl"][t] if p["box"] is not None and p["team"] in (0, 1)]
        pts = np.array([[(p["box"][0] + p["box"][2]) / 2, (p["box"][1] + p["box"][3]) / 2] for p in P])
        # a window around the play: where the ball path is, else the middle of the players
        c = D["path"].get(t); cx, cy = (c[0], c[1]) if c is not None else np.median(pts, 0)
        if n == "a5":
            aim = {0: (940, 300), 8: (940, 300)}.get(t)
            if aim: cx, cy = aim
        x0, y0 = int(np.clip(cx - 320, 0, 1280)), int(np.clip(cy - 180, 0, 720))
        for p in P:
            x1, y1, x2, y2 = (int(v) for v in p["box"])
            cv2.putText(im, str(p["track"]), ((x1 + x2) // 2 - 8, y1 - 2), 0, 0.55, (0, 0, 0) if p["team"] == 0 else (255, 255, 255), 2)
        w = im[y0:y0 + 360, x0:x0 + 640]; w = cv2.resize(w, (960, 540), interpolation=cv2.INTER_CUBIC)
        cv2.putText(w, str(t), (10, 34), 0, 1.1, (0, 0, 255), 3); tiles.append(w)
    for k in range(0, len(tiles), 8):
        img = np.zeros((4 * 540, 2 * 960, 3), np.uint8)
        for i, w in enumerate(tiles[k:k + 8]): img[i // 2 * 540:i // 2 * 540 + 540, i % 2 * 960:i % 2 * 960 + 960] = w
        cv2.imwrite(f"work/v4/ids_{n}_{k // 8}.jpg", img)
