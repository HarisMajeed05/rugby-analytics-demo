"""One row per stretch where the ball detector fired on one tracked player: ten crops across it and a little beyond."""
# the .pkl files read here are this pipeline's own intermediate outputs
import glob, os, pickle, numpy as np, cv2
MINE = "work/v4/mine"


def stretches():
    out = []
    for f in sorted(glob.glob(f"{MINE}/*.pkl")):
        rows = pickle.load(open(f, "rb")); tracks = {}
        for r in rows: tracks.setdefault(r["track"], []).append(r)
        for j, T in tracks.items():
            hits = [r for r in T if r["ball"] >= 0.3]
            groups = []
            for r in hits:
                if groups and r["t"] - groups[-1][-1]["t"] <= 6: groups[-1].append(r)
                else: groups.append([r])
            for g in groups:
                if len(g) < 2 and g[0]["ball"] < 0.6: continue
                a, b = g[0]["t"] - 6, g[-1]["t"] + 6
                span = [r for r in T if a <= r["t"] <= b]
                pick = sorted({int(round(i)) for i in np.linspace(0, len(span) - 1, min(10, len(span)))})
                out.append(dict(shot=os.path.basename(f)[:-4], track=j, rows=[span[i] for i in pick], hits=len(g)))
    return out


if __name__ == "__main__":
    S = stretches()
    pickle.dump(S, open("work/v4/stretches.pkl", "wb"))
    os.makedirs("work/v4/sheets", exist_ok=True)
    print("stretches", len(S), "by video", {v: sum(s["shot"].startswith(v) for s in S) for v in ("v0", "v1")})
    for k in range(0, len(S), 10):
        img = np.zeros((10 * 160, 40 + 10 * 160, 3), np.uint8)
        for y, s in enumerate(S[k:k + 10]):
            cv2.putText(img, str(y), (12, y * 160 + 90), 0, 0.9, (0, 255, 255), 2)
            for x, r in enumerate(s["rows"]):
                c = cv2.resize(cv2.imread(f"{MINE}/crops/{r['name']}.jpg"), (160, 160), interpolation=cv2.INTER_AREA)
                cv2.putText(c, str(x), (3, 14), 0, 0.45, (0, 255, 255), 1)
                img[y * 160:(y + 1) * 160, 40 + x * 160:40 + (x + 1) * 160] = c
            img[y * 160:y * 160 + 2] = (0, 255, 255)
        cv2.imwrite(f"work/v4/sheets/{k // 10:03d}.jpg", img)
