"""Is it one fixed camera? Split each verified homography into focal length, rotation and position."""
# the .pkl files read here are this pipeline's own intermediate outputs
import sys, pickle, numpy as np
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); import reg
from reg_net import registrations, SHOTS
T = np.float64([[1, 0, -960], [0, 1, -540], [0, 0, 1]])
def split(H):
    h = T @ H
    h1, h2 = h[:, 0], h[:, 1]
    A = np.array([h1[2] * h2[2], h1[2] ** 2 - h2[2] ** 2]); b = -np.array([h1[:2] @ h2[:2], h1[:2] @ h1[:2] - h2[:2] @ h2[:2]])
    f2 = float(A @ b / (A @ A))
    if f2 <= 0: return None
    f = np.sqrt(f2); M = np.diag([1 / f, 1 / f, 1]) @ h
    s = 2 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    r1, r2, t = M[:, 0] * s, M[:, 1] * s, M[:, 2] * s
    if t[2] < 0: r1, r2, t = -r1, -r2, -t
    U, _, Vt = np.linalg.svd(np.c_[r1, r2, np.cross(r1, r2)]); R = U @ Vt
    return f, -R.T @ t, R
for shot in SHOTS:
    out = [split(H) for H in registrations(shot).values()]; out = [o for o in out if o]
    C = np.array([o[1] for o in out]); f = np.array([o[0] for o in out])
    roll = np.degrees([np.arcsin(o[2][0] @ np.array([0, 0, 1])) for o in out])
    print(f"{shot}: n {len(out)}  position median {np.median(C, 0).round(1)}  spread {(np.percentile(C, 75, 0) - np.percentile(C, 25, 0)).round(1)}  "
          f"focal {np.median(f):.0f} [{f.min():.0f}-{f.max():.0f}]  roll {np.median(roll):.2f} +- {np.std(roll):.2f}")
