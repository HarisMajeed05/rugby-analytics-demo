"""Draw the pitch model for the automatic (left) and hand-verified (right) registration.  usage: reg_cmp.py <passage>..."""
# the .pkl files read here are this pipeline's own intermediate outputs
import sys, glob, pickle, numpy as np, cv2
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); import reg
from reg_net import registrations
rows = []
for shot in sys.argv[1:]:
    fs = sorted(glob.glob(f"work/v2/{shot}/*.jpg")); A = pickle.load(open(f"work/v3/{shot}_H.pkl", "rb"))[0]; R = registrations(shot)
    keys = sorted(set(A) & set(R))
    for i in (keys[len(keys) // 6], keys[len(keys) // 2], keys[len(keys) * 5 // 6]):
        tiles = []
        for H, name in ((A[i], "AUTO"), (R[i], "HAND")):
            a = reg.draw(cv2.imread(fs[i]), H)
            for x in (0, 5, 22, reg.HALF, 2 * reg.HALF - 22, 2 * reg.HALF):
                for y in (25, 45, 10, 60):
                    q, z = reg.img_proj(H, np.float64([[x, y]]))
                    if z[0] * np.sign(H[2, 2]) > 0 and 40 < q[0, 0] < 1850 and 40 < q[0, 1] < 1040: cv2.putText(a, f"X{x:.0f}", tuple(q[0].astype(int)), 0, 1.3, (0, 255, 255), 3); break
            for y in (0, 5, 15, reg.W - 15, reg.W - 5, reg.W):
                for x in (10, 30, 3, 50, 70, 90):
                    q, z = reg.img_proj(H, np.float64([[x, y]]))
                    if z[0] * np.sign(H[2, 2]) > 0 and 40 < q[0, 0] < 1800 and 60 < q[0, 1] < 1040: cv2.putText(a, f"Y{y:.0f}", tuple(q[0].astype(int)), 0, 1.3, (255, 0, 255), 3); break
            cv2.putText(a, f"{shot} {i + 1} {name}", (20, 50), 0, 1.6, (0, 0, 255), 4); tiles.append(cv2.resize(a, (800, 450)))
        rows.append(np.hstack(tiles))
cv2.imwrite("work/v3/reg_cmp.jpg", np.vstack(rows))
