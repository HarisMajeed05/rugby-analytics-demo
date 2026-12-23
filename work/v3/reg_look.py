"""Network line labels on an unseen passage (left) next to the verified ones (right)."""
# the .pkl files read here are this pipeline's own intermediate outputs
import sys, glob, numpy as np, cv2, torch
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3")
from reg_net import load_net, registrations, render, SIZE
from reg_solve import predict
COL = np.uint8([(0, 0, 0), (255, 255, 255), (0, 255, 255), (0, 128, 255), (0, 0, 255), (255, 0, 255), (255, 0, 0), (255, 255, 0), (0, 255, 0), (128, 0, 255)])
NAMES = "1 dead  2 try  3 5m  4 22  5 10m  6 half  |  7 touch  8 5m  9 15m"
rows = []
for shot in sys.argv[1:]:
    net = load_net(f"no_{shot}")
    fs = sorted(glob.glob(f"work/v2/{shot}/*.jpg")); H = registrations(shot); k = sorted(H)
    for i in (k[len(k) // 6], k[len(k) // 2], k[len(k) * 5 // 6]):
        im = cv2.imread(fs[i]); small = cv2.resize(im, SIZE)
        tiles = []
        for lab in (predict(net, im), cv2.resize(render(H[i]), SIZE, interpolation=cv2.INTER_NEAREST)):
            a = small.copy(); a[lab > 0] = COL[lab[lab > 0]]
            for c in range(1, 10):
                ys, xs = np.nonzero(lab == c)
                if len(xs) > 100: j = len(xs) // 2; cv2.putText(a, str(c), (int(xs[j]), int(ys[j])), 0, 1.2, (255, 255, 255), 3)
            cv2.putText(a, f"{shot} {i + 1}  {NAMES}", (8, 24), 0, 0.6, (0, 255, 255), 2); tiles.append(a)
        rows.append(np.hstack(tiles))
cv2.imwrite("work/v3/reg_look.jpg", cv2.resize(np.vstack(rows), None, fx=0.85, fy=0.85))
