# the .pkl files read here are this pipeline's own intermediate outputs
import sys, pickle, numpy as np, cv2
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); sys.path.insert(0, "work/v4")
import events, holder
from carrier_eval import truth
from mine import crop, iou
T = truth(); out = []
for shot in events.SHOTS:
    n, (a, b) = shot["dir"], shot["play"]; D = pickle.load(open(f"work/v3/{n}_ppl.pkl", "rb"))
    S = holder.scores(n, D["ppl"], a - 1, b - a + 1); ts = sorted(T[n])
    img = np.zeros((200, 10 * 200, 3), np.uint8)
    for x, i in enumerate(np.linspace(0, len(ts) - 1, 10)):
        t = ts[int(i)]; im = cv2.imread(f"work/v2/{n}/{a + t:05d}.jpg")
        if im is None: im = cv2.imread(sorted(__import__('glob').glob(f"work/v2/{n}/*.jpg"))[a - 1 + t])
        c = cv2.resize(crop(im, T[n][t]), (200, 200))
        m = max(S[t], key=lambda r: iou(r[2], T[n][t]))
        cv2.putText(c, f"{n} {t} p={m[3]:.2f}", (4, 16), 0, 0.5, (0, 255, 255), 1)
        img[:, x * 200:x * 200 + 200] = c
    out.append(img); print(n, "frame size", im.shape, "median carrier box height", int(np.median([r[3] - r[1] for r in T[n].values()])))
cv2.imwrite("work/v4/test_carriers.jpg", np.vstack(out))
