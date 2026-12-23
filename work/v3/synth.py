"""Synthetic rugby broadcast frames with exact line labels, seen from random side, end and overhead cameras.
Markings follow the standard layout (measured on the top-down mosaic of the footage).
usage: synth.py  ->  work/v3/synth.jpg, a sheet of samples to look at"""
# the .pkl files read here are this pipeline's own intermediate outputs
import sys, glob, pickle, numpy as np, cv2
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); import reg, camera

L, WD, DEAD = 2 * reg.HALF, reg.W, reg.DEAD
H_ = reg.HALF
OUT = (768, 432); SS = 2                                             # render at twice the size, then shrink

def markings():
    """painted segments as (class, (x0, y0), (x1, y1))"""
    m = []
    for x in (-DEAD, L + DEAD): m.append((1, (x, 0), (x, WD)))
    for x in (0, L): m.append((2, (x, 0), (x, WD)))
    for x in (22, L - 22): m.append((4, (x, 0), (x, WD)))
    m.append((6, (H_, 0), (H_, WD)))
    centres = (5, 15, 25, WD / 2, WD - 25, WD - 15, WD - 5)
    for cls, xs in ((3, (5, L - 5)), (5, (H_ - 10, H_ + 10))):
        for x in xs:
            for c in centres: m.append((cls, (x, c - 2.5), (x, c + 2.5)))
    for y in (0, WD): m.append((7, (-DEAD, y), (L + DEAD, y)))
    ticks = ((5, 10), (19.5, 24.5), (H_ - 12.5, H_ - 7.5), (H_ - 2.5, H_ + 2.5), (H_ + 7.5, H_ + 12.5), (L - 24.5, L - 19.5), (L - 10, L - 5))
    for cls, ys in ((8, (5, WD - 5)), (9, (15, WD - 15))):
        for y in ys:
            for a, b in ticks: m.append((cls, (a, y), (b, y)))
    return m
MARKS = markings()

_crops = None
def crops():
    """player cut-outs, only for clutter"""
    global _crops
    if _crops is None:
        rng = np.random.default_rng(0); _crops = []
        for shot in ("s313", "s_b", "s_c", "s_d", "s_e", "s_f"):
            fs = sorted(glob.glob(f"work/v2/{shot}/*.jpg")); det = pickle.load(open(f"work/v2/{shot}_det.pkl", "rb"))
            for i in range(10, len(fs), 25):
                im = cv2.imread(fs[i])
                for b, _, _ in det[i]:
                    x1, y1, x2, y2 = np.clip(b.astype(int), 0, None)
                    if y2 - y1 > 45 and x2 - x1 > 12 and rng.random() < 0.3: _crops.append(im[y1:y2, x1:x2].copy())
    return _crops

class View:
    def __init__(self, rng):
        kind = rng.choice(["side", "end", "over"], p=[0.3, 0.3, 0.4])
        for _ in range(100):
            if kind == "side":
                C = np.float64([rng.uniform(-5, L + 5), rng.choice([-1, 1]) * rng.uniform(12, 50), rng.uniform(8, 32)])
                if C[1] > 0: C[1] += WD
                T = np.float64([np.clip(C[0] + rng.uniform(-35, 35), -8, L + 8), rng.uniform(-3, WD + 3)])
            elif kind == "end":
                end = rng.integers(2)
                x = rng.uniform(10, 55); x = -x if end == 0 else L + x
                C = np.float64([x, WD / 2 + rng.uniform(-30, 30), rng.uniform(9, 42)])
                T = np.float64([rng.uniform(-8, 55) if end == 0 else L - rng.uniform(-8, 55), rng.uniform(-3, WD + 3)])
            else:
                C = np.float64([rng.uniform(-12, L + 12), rng.uniform(-8, WD + 8), rng.uniform(10, 45)])
                ang, d = rng.uniform(0, 2 * np.pi), rng.uniform(0.5, 32)
                T = np.float64([np.clip(C[0] + d * np.cos(ang), -8, L + 8), np.clip(C[1] + d * np.sin(ang), -3, WD + 3)])
            dist = np.linalg.norm(np.r_[T, 0] - C)
            if dist > 12: break
        width = float(np.exp(rng.uniform(np.log(17), np.log(80))))   # metres across the picture at the target
        roll = rng.normal(0, 0.04) + (rng.uniform(-0.3, 0.3) if rng.random() < 0.1 else 0)
        self.C, self.r, self.f = C, camera.lookat(C, T, roll), 1920 * dist / width
        self.R = cv2.Rodrigues(np.float64(self.r))[0]
        self.k1 = rng.uniform(-0.04, 0.0)

    def __call__(self, P, scale):
        """3-D points -> pixels of a (1920x1080 * scale) picture, and depth"""
        p = (P - self.C) @ self.R.T
        z = p[:, 2]; u = self.f * p[:, :2] / np.maximum(z, 0.3)[:, None]
        d = u / 960.0; r2 = np.minimum((d ** 2).sum(1), 4.0)
        return (camera.CENTRE + u * (1 + self.k1 * r2)[:, None]) * scale, z

    def ground(self, a, b, width, step=2.0):
        """the quads of a painted strip from a to b on the grass"""
        a, b = np.float64(a), np.float64(b); d = b - a; n = max(1, int(np.linalg.norm(d) / step))
        t = np.linspace(0, 1, n + 1)[:, None]; side = np.float64([-d[1], d[0]]) / np.linalg.norm(d) * width / 2
        return a + d * t + side, a + d * t - side

def fill(img, view, a, b, width, color, scale, step=2.0):
    p, q = view.ground(a, b, width, step)
    z3 = np.zeros((len(p), 1))
    u, zu = view(np.hstack([p, z3]), scale); v, zv = view(np.hstack([q, z3]), scale)
    lim = 4 * max(img.shape)
    for i in range(len(p) - 1):
        quad = np.float64([u[i], u[i + 1], v[i + 1], v[i]])
        if min(zu[i], zu[i + 1], zv[i], zv[i + 1]) < 1.0 or np.abs(quad).max() > lim: continue
        if quad[:, 0].max() < 0 or quad[:, 0].min() > img.shape[1] or quad[:, 1].max() < 0 or quad[:, 1].min() > img.shape[0]: continue
        cv2.fillConvexPoly(img, np.round(quad * 8).astype(np.int32), color, cv2.LINE_AA if img.ndim == 3 else cv2.LINE_8, 3)

def polygon(img, view, pts3, color, scale):
    u, z = view(np.float64(pts3), scale)
    if z.min() < 1.0 or np.abs(u).max() > 6 * max(img.shape): return
    cv2.fillPoly(img, [np.round(u).astype(np.int32)], color, cv2.LINE_AA)

def noise(rng, w, h, cell, amp):
    n = rng.normal(0, amp, (h // cell + 2, w // cell + 2)).astype(np.float32)
    return cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)

def colour(rng, h, s, v):
    return [int(x) for x in cv2.cvtColor(np.uint8([[[rng.integers(*h), rng.integers(*s), rng.integers(*v)]]]), cv2.COLOR_HSV2BGR)[0, 0]]

def sample(rng, posts=False):
    view = View(rng)
    W2, H2 = OUT[0] * SS, OUT[1] * SS; scale = W2 / 1920
    hue = int(rng.integers(34, 66)); sat = int(rng.integers(100, 220)); val = int(rng.integers(65, 165))
    grass = np.float32(colour(rng, (hue, hue + 1), (sat, sat + 1), (val, val + 1)))
    img = np.empty((H2, W2, 3), np.uint8); img[:] = grass.astype(np.uint8)
    # mowing stripes
    band = rng.choice([4.0, 5.0, 6.0, 9.0, 11.0]); amp = rng.uniform(0.0, 0.14); along = rng.random() < 0.8
    if amp > 0.02:
        for k, x in enumerate(np.arange(-20, (L if along else WD) + 20, band)):
            col = [int(v) for v in np.clip(grass * (1 + amp * (1 if k % 2 else -1)), 0, 255)]
            c = x + band / 2
            fill(img, view, (c, -12) if along else (-20, c), (c, WD + 12) if along else (L + 20, c), band, col, scale, 4.0)
    # sponsor logos painted on the grass
    for _ in range(rng.integers(0, 4)):
        c = np.float64([rng.uniform(0, L), rng.uniform(0, WD)]); tint = [int(v) for v in np.clip(grass + rng.uniform(15, 90), 0, 255)]
        ang = rng.uniform(0, 2 * np.pi); a = np.float64([np.cos(ang), np.sin(ang)]); b = np.float64([-a[1], a[0]])
        for _ in range(rng.integers(3, 14)):
            o = c + a * rng.uniform(-7, 7) + b * rng.uniform(-2, 2)
            fill(img, view, o, o + a * rng.uniform(0.3, 2.5) + b * rng.uniform(-1.2, 1.2), rng.uniform(0.2, 1.0), tint, scale)
    # surroundings: a surface beyond the pitch, advertising boards, crowd behind them
    if rng.random() < 0.9:
        outer = colour(rng, (0, 180), (0, 200), (30, 200)) if rng.random() < 0.6 else [int(v) for v in grass * rng.uniform(0.7, 1.1)]
        gap = rng.uniform(2.5, 8)
        for a, b in (((-DEAD - 30, -gap - 15), (L + DEAD + 30, -gap - 15)), ((-DEAD - 30, WD + gap + 15), (L + DEAD + 30, WD + gap + 15))):
            fill(img, view, a, b, 30, outer, scale, 3.0)
        for a, b in (((-DEAD - gap - 15, -30), (-DEAD - gap - 15, WD + 30)), ((L + DEAD + gap + 15, -30), (L + DEAD + gap + 15, WD + 30))):
            fill(img, view, a, b, 30, outer, scale, 3.0)
        sides = [((-DEAD - gap, -gap), (L + DEAD + gap, -gap), (0, -1)), ((-DEAD - gap, WD + gap), (L + DEAD + gap, WD + gap), (0, 1)),
                 ((-DEAD - gap, -gap), (-DEAD - gap, WD + gap), (-1, 0)), ((L + DEAD + gap, -gap), (L + DEAD + gap, WD + gap), (1, 0))]
        crowd = np.clip(noise(rng, W2, H2, 7, 45)[..., None] + noise(rng, W2, H2, 3, 30)[..., None] + colour(rng, (0, 180), (20, 150), (50, 160)), 0, 255).astype(np.uint8)
        for a, b, out in sides:
            if (view.C[:2] - a) @ np.float64(out) > 0: continue          # the stand on the camera's own side hides nothing
            a, b, out = np.float64(a), np.float64(b), np.float64(out); n = int(np.linalg.norm(b - a) / 4)
            mask = np.zeros((H2, W2), np.uint8)
            for k in range(n):
                p, q = a + (b - a) * k / n, a + (b - a) * (k + 1) / n
                polygon(mask, view, [(*(p + out * 2), 1.2), (*(q + out * 2), 1.2), (*(q + out * 22), 14), (*(p + out * 22), 14)], 255, scale)
            img[mask > 0] = crowd[mask > 0]
            bc = colour(rng, (0, 180), (0, 255), (40, 255))
            for k in range(n):
                p, q = a + (b - a) * k / n, a + (b - a) * (k + 1) / n
                if rng.random() < 0.3: bc = colour(rng, (0, 180), (0, 255), (40, 255))
                polygon(img, view, [(*p, 0), (*q, 0), (*q, 1.1), (*p, 1.1)], bc, scale)
                if rng.random() < 0.5:
                    polygon(img, view, [(*(p + (q - p) * 0.1), 0.3), (*(p + (q - p) * 0.9), 0.3), (*(p + (q - p) * 0.9), 0.75), (*(p + (q - p) * 0.1), 0.75)],
                            colour(rng, (0, 180), (0, 80), (180, 255)), scale)
    # lines
    paint = np.float32(colour(rng, (20, 90), (0, 60), (170, 250)))
    mix = rng.uniform(0.6, 1.0); col = [int(v) for v in grass + (paint - grass) * mix]
    width = rng.uniform(0.09, 0.17)
    label = np.zeros((H2, W2), np.uint8)
    for cls, a, b in MARKS:
        fill(img, view, a, b, width, col, scale, 3.0)
        fill(label, view, a, b, max(width, 0.1), cls, scale, 3.0)
    label = cv2.resize(label, OUT, interpolation=cv2.INTER_NEAREST)
    # thicken thin labels to a learnable width
    out_lab = np.zeros_like(label)
    for cls in range(1, 10):
        m = (label == cls).astype(np.uint8)
        if m.any(): out_lab[cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0] = cls
    label = out_lab
    # goal posts, players, referee
    cover = np.zeros((H2, W2), np.uint8)
    white = colour(rng, (0, 180), (0, 25), (190, 255))
    def bar(a, b, r):
        u, z = view(np.float64([a, b]), scale)
        if z.min() < 1 or np.abs(u).max() > 6 * W2: return
        t = int(np.clip(r * 2 * view.f * scale / z.mean(), 2, 90))
        for target, c in ((img, white), (cover, 255)): cv2.line(target, tuple(u[0].astype(int)), tuple(u[1].astype(int)), c, t, cv2.LINE_AA)
    for x in (0, L):
        top = rng.uniform(9, 16)
        for y in (WD / 2 - 2.8, WD / 2 + 2.8): bar((x, y, 0), (x, y, top), 0.06); bar((x, y, 0), (x, y, 1.9), 0.3)
        bar((x, WD / 2 - 2.8, 3), (x, WD / 2 + 2.8, 3), 0.06)
    pool = crops(); n = int(rng.integers(0, 34))
    hot = np.float64([rng.uniform(0, L), rng.uniform(0, WD)])
    centre = reg.proj(np.linalg.inv(camera.homography(view.C, view.r, view.f)), np.float64([[960, 600]]))[0][0]
    feet = []
    for k in range(n):
        base = centre if rng.random() < 0.8 else hot
        feet.append(base + rng.normal(0, rng.choice([2.0, 8.0, 18.0]), 2))
    if feet:
        P = np.c_[np.float64(feet), np.zeros(len(feet))]
        u, z = view(P, scale)
        for j in np.argsort(-z):
            if z[j] < 4: continue
            h = view.f * scale / z[j] * rng.uniform(1.4, 2.0)
            if h < 6 or h > H2 * 0.8 or not (-50 < u[j, 0] < W2 + 50 and -50 < u[j, 1] < H2 + h): continue
            c = pool[rng.integers(len(pool))]; w = max(3, int(h * c.shape[1] / c.shape[0])); h = int(h)
            c = cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA if h < c.shape[0] else cv2.INTER_LINEAR)
            if rng.random() < 0.5: c = c[:, ::-1]
            x0, y0 = int(u[j, 0] - w / 2), int(u[j, 1] - h * 0.95)
            xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, W2), min(y0 + h, H2)
            if xb - xa < 2 or yb - ya < 2: continue
            yy, xx = np.mgrid[0:h, 0:w]
            m = ((((xx - w / 2) / (w * 0.40)) ** 2 + ((yy - h / 2) / (h * 0.50)) ** 2) < 1).astype(np.float32)
            m = m[ya - y0:yb - y0, xa - x0:xb - x0][..., None]
            roi = img[ya:yb, xa:xb]; roi[:] = (roi * (1 - m) + c[ya - y0:yb - y0, xa - x0:xb - x0] * m).astype(np.uint8)
            cover[ya:yb, xa:xb][m[..., 0] > 0] = 255
    label[cv2.resize(cover, OUT, interpolation=cv2.INTER_NEAREST) > 0] = 0
    if posts:                                                        # class 10: where each goal post meets the grass
        u, z = view(np.float64([(x, y, 0) for x in (0, L) for y in (WD / 2 - 2.8, WD / 2 + 2.8)]), OUT[0] / 1920)
        for q, d in zip(u, z):
            if d > 2 and -5 < q[0] < OUT[0] + 5 and -5 < q[1] < OUT[1] + 5: cv2.circle(label, (int(q[0]), int(q[1])), 6, 10, -1)
    # camera and broadcast effects
    f = img.astype(np.float32) + (noise(rng, W2, H2, 2, rng.uniform(2, 9)) + noise(rng, W2, H2, 40, rng.uniform(2, 14)))[..., None]
    yy = np.linspace(-1, 1, H2)[:, None]; xx = np.linspace(-1, 1, W2)[None]
    f *= (1 + rng.uniform(-0.15, 0.15) * xx + rng.uniform(-0.15, 0.15) * yy)[..., None]
    img = cv2.resize(np.clip(f, 0, 255).astype(np.uint8), OUT, interpolation=cv2.INTER_AREA)
    if rng.random() < 0.4:
        k = int(rng.integers(3, 10)); K = np.zeros((k, k), np.float32); ang = rng.uniform(0, np.pi)
        d = np.array((np.cos(ang), np.sin(ang))) * (k - 1) / 2; o = (k - 1) / 2
        cv2.line(K, (int(round(o - d[0])), int(round(o - d[1]))), (int(round(o + d[0])), int(round(o + d[1]))), 1.0, 1); img = cv2.filter2D(img, -1, K / K.sum())
    if rng.random() < 0.3: img = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.4, 1.3)))
    if rng.random() < 0.5: img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 90))])[1], 1)
    return img, label

if __name__ == "__main__":
    import time
    rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0); crops()
    COL = np.uint8([(0, 0, 0), (255, 255, 255), (0, 255, 255), (0, 128, 255), (0, 0, 255), (255, 0, 255), (255, 0, 0), (255, 255, 0), (0, 255, 0), (128, 0, 255)])
    rows = []; t = time.time()
    for k in range(8):
        im, lab = sample(rng); a = im.copy(); a[lab > 0] = COL[lab[lab > 0]]
        rows.append(np.hstack([im, a]))
    print("seconds per sample", round((time.time() - t) / 8, 3), "player cut-outs", len(crops()))
    cv2.imwrite("work/v3/synth.jpg", cv2.resize(np.vstack(rows), None, fx=0.66, fy=0.66))
