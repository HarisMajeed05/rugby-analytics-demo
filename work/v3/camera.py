"""A broadcast camera stays in one place: it only pans, tilts (rolls a little) and zooms.
world (x, y on the grass) -> undistorted pixels, from position C, rotation vector r and focal length f."""
import sys, numpy as np, cv2
from scipy.optimize import least_squares
sys.path.insert(0, "work/v2"); import reg

CENTRE = np.float64([960, 540])
GRID = np.float64([[x, y] for x in np.arange(-8, 103, 5.0) for y in np.arange(0, 70, 5.0)])

def lookat(C, target, roll=0.0):
    """rotation (world -> camera) of a level camera at C aimed at a point on the grass"""
    z = np.float64([target[0], target[1], 0]) - C; z /= np.linalg.norm(z)
    up = np.float64([0, 0, 1.0 if C[2] > 0 else -1.0])
    x = np.cross(z, up); x /= np.linalg.norm(x); y = np.cross(z, x)
    R = np.stack([x, y, z])
    return cv2.Rodrigues(cv2.Rodrigues(np.float64([0, 0, roll]))[0] @ R)[0][:, 0]

def homography(C, r, f):
    R = cv2.Rodrigues(np.float64(r))[0]
    K = np.float64([[f, 0, CENTRE[0]], [0, f, CENTRE[1]], [0, 0, 1]])
    H = K @ np.c_[R[:, 0], R[:, 1], -R @ C]
    return H / H[2, 2]

def project(C, r, f, xy):
    R = cv2.Rodrigues(np.float64(r))[0]
    p = (np.c_[xy, np.zeros(len(xy))] - C) @ R.T
    z = np.maximum(p[:, 2], 1e-3)
    return CENTRE + f * p[:, :2] / z[:, None], p[:, 2]

def samples(H, n=24):
    """world points that H puts inside the picture, and where it puts them (undistorted pixels)"""
    q, w = reg.proj(H, GRID)
    q_img = reg.dist(q)
    ok = (w * np.sign(H[2, 2]) > 0) & (q_img[:, 0] > 0) & (q_img[:, 0] < 1920) & (q_img[:, 1] > 0) & (q_img[:, 1] < 1080)
    i = np.flatnonzero(ok)
    if len(i) > n: i = i[np.linspace(0, len(i) - 1, n).astype(int)]
    return GRID[i], q[i]

def fit_position(Hs, inits=((47, -40, 20), (47, 110, 20), (47, -40, -20), (47, 110, -20), (-30, 35, 20), (125, 35, 20))):
    """one position for all these homographies; returns (C, cost per point in px, per-frame [(r, f)])"""
    S = [samples(H) for H in Hs]; S = [s for s in S if len(s[0]) >= 8]
    best = None
    for C0 in inits:
        C0 = np.float64(C0); x0 = list(C0)
        for xy, uv in S:
            mid = xy[np.argmin(np.linalg.norm(uv - CENTRE, axis=1))]
            d = np.linalg.norm(np.r_[mid, 0] - C0)
            span = np.linalg.norm(xy - mid, axis=1); px = np.linalg.norm(uv - uv[np.argmin(span)], axis=1)
            f = float(np.clip(np.median(px[span > 0] / span[span > 0]) * d * 1.3, 800, 8000))
            x0 += list(lookat(C0, mid)) + [f / 1000]
        def res(x):
            C = x[:3]; out = []
            for k, (xy, uv) in enumerate(S):
                q, z = project(C, x[3 + 4 * k:6 + 4 * k], x[6 + 4 * k] * 1000, xy)
                out.append((q - uv).ravel())
            return np.concatenate(out)
        from scipy.sparse import lil_matrix
        m = sum(2 * len(s[0]) for s in S); J = lil_matrix((m, len(x0)), dtype=int); row = 0
        for k, (xy, uv) in enumerate(S):
            J[row:row + 2 * len(xy), :3] = 1; J[row:row + 2 * len(xy), 3 + 4 * k:7 + 4 * k] = 1; row += 2 * len(xy)
        sol = least_squares(res, x0, loss="soft_l1", f_scale=5.0, jac_sparsity=J, max_nfev=150, x_scale="jac")
        cost = float(np.median(np.abs(res(sol.x))))
        if best is None or cost < best[1]:
            best = (sol.x[:3], cost, [(sol.x[3 + 4 * k:6 + 4 * k], sol.x[6 + 4 * k] * 1000) for k in range(len(S))])
    return best

if __name__ == "__main__":
    from reg_net import registrations, SHOTS
    for shot in SHOTS:
        Hs = registrations(shot); keys = sorted(Hs)
        C, cost, per = fit_position([Hs[i] for i in keys[::max(1, len(keys) // 24)]])
        f = np.array([p[1] for p in per])
        print(f"{shot}: camera at x {C[0]:.1f}  y {C[1]:.1f}  z {C[2]:.1f}   median error {cost:.1f} px   focal {f.min():.0f}-{f.max():.0f}", flush=True)
