"""Fit one camera position to the detected line pixels of many frames (pan/tilt/roll/zoom free per frame).
Optionally let lens distortion and pitch size float, to see what this stadium really measures."""
# the .pkl files read here are this pipeline's own intermediate outputs
import sys, glob, pickle, numpy as np, cv2
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); import reg, camera
from reg_net import registrations, SHOTS

def observations(shot, count=20):
    fs = sorted(glob.glob(f"work/v2/{shot}/*.jpg")); det = pickle.load(open(f"work/v2/{shot}_det.pkl", "rb"))
    Hs = registrations(shot); keys = sorted(Hs); out = []
    for i in keys[::max(1, len(keys) // count)]:
        gi, q, n, off = reg.matches(Hs[i], reg.response(cv2.imread(fs[i]), det[i]), 6, 14)
        ok = np.abs(off) < 3; gi, q = gi[ok], q[ok]
        if len(gi) < 100: continue
        if len(gi) > 200: s = np.linspace(0, len(gi) - 1, 200).astype(int); gi, q = gi[s], q[s]
        axis = (reg.MD[gi][:, 0] > 0.5).astype(int)          # 1: a line of constant Y, 0: constant X
        val = np.where(axis == 0, reg.MP[gi][:, 0], reg.MP[gi][:, 1]); along = np.where(axis == 0, reg.MP[gi][:, 1], reg.MP[gi][:, 0])
        out.append(dict(H=Hs[i], q=q, axis=axis, val=val, along=along, shot=shot, i=i))
    return out

def symbolic(axis, val):
    """each line value as a + b*HALF + c*W, so the dimensions can be fitted"""
    H, W, D = reg.HALF, reg.W, reg.DEAD; out = []
    xs = [(-D, 0), (0, 0), (22, 0), (0, 1), (-22, 2), (0, 2), (D, 2), (5, 0), (-10, 1), (10, 1), (-5, 2)]
    ys = [(0, 0), (0, 1), (5, 0), (15, 0), (-15, 1), (-5, 1)]
    for a, v in zip(axis, val):
        table, size = (xs, H) if a == 0 else (ys, W)
        c = min(table, key=lambda t: abs(t[0] + t[1] * size - v)); out.append(c)
    return np.float64(out)

def undist(q, k1):
    d = (q - reg.C) / 960.0
    return reg.C + d * (1 + k1 * (d ** 2).sum(-1, keepdims=True)) * 960

def residual(o, C, r, f, k1, half, width):
    size = np.where(o["axis"] == 0, half, width)
    val = o["sym"][:, 0] + o["sym"][:, 1] * size
    a = np.where((o["axis"] == 0)[:, None], np.c_[val, o["along"]], np.c_[o["along"], val])
    b = a + np.where((o["axis"] == 0)[:, None], [0, 1.0], [1.0, 0])
    pa, za = camera.project(C, r, f, a); pb, zb = camera.project(C, r, f, b)
    d = pb - pa; n = np.c_[-d[:, 1], d[:, 0]] / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)
    return ((undist(o["q"], k1) - pa) * n).sum(1)

def initial(o, C):
    xy, uv = camera.samples(o["H"], 40)
    mid = xy[np.argmin(np.linalg.norm(uv - camera.CENTRE, axis=1))]
    def res(x): return (camera.project(C, x[:3], x[3] * 1000, xy)[0] - uv).ravel()
    best = None
    for f in (1.5, 3.0, 6.0):
        s = least_squares(res, np.r_[camera.lookat(C, mid), f], loss="soft_l1", f_scale=10, max_nfev=60)
        if best is None or s.cost < best.cost: best = s
    return best.x

def calibrate(obs, C0, free=("k1",), k1=reg.K1, half=reg.HALF, width=reg.W, iters=60):
    for o in obs: o["sym"] = symbolic(o["axis"], o["val"])
    names = ["C0", "C1", "C2"] + [n for n in ("k1", "half", "width") if n in free]; ng = len(names)
    x0 = list(C0) + [{"k1": k1, "half": half, "width": width}[n] for n in names[3:]]
    for o in obs: x0 += list(initial(o, np.float64(C0)))
    def unpack(x):
        g = dict(k1=k1, half=half, width=width); g.update(zip(names[3:], x[3:ng])); return x[:3], g
    def res(x):
        C, g = unpack(x)
        return np.concatenate([residual(o, C, x[ng + 4 * k:ng + 4 * k + 3], x[ng + 4 * k + 3] * 1000, g["k1"], g["half"], g["width"]) for k, o in enumerate(obs)])
    J = lil_matrix((sum(len(o["q"]) for o in obs), len(x0)), dtype=int); row = 0
    for k, o in enumerate(obs):
        J[row:row + len(o["q"]), :ng] = 1; J[row:row + len(o["q"]), ng + 4 * k:ng + 4 * k + 4] = 1; row += len(o["q"])
    sol = least_squares(res, x0, loss="cauchy", f_scale=2.0, jac_sparsity=J, max_nfev=iters, x_scale="jac")
    r = np.abs(res(sol.x)); C, g = unpack(sol.x)
    return dict(C=C, **g, median=float(np.median(r)), inl=float((r < 3).mean()),
                poses=[(sol.x[ng + 4 * k:ng + 4 * k + 3], sol.x[ng + 4 * k + 3] * 1000) for k in range(len(obs))])

if __name__ == "__main__":
    for shot in SHOTS:
        obs = observations(shot)
        best = None
        for C0 in ((47, -40, 20), (47, 110, 20), (47, -40, -20), (47, 110, -20)):
            s = calibrate(obs, C0, iters=25)
            if best is None or s["inl"] > best["inl"]: best = s
        f = [p[1] for p in best["poses"]]
        print(f"{shot}: {len(obs)} frames  camera {best['C'].round(1)}  k1 {best['k1']:.3f}  median {best['median']:.2f} px  within 3 px {100 * best['inl']:.0f}%  focal {min(f):.0f}-{max(f):.0f}", flush=True)
    pickle.dump({s: observations(s) for s in SHOTS}, open("work/v3/line_obs.pkl", "wb"))
