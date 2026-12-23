"""Apply the review of the mined labels, then rebuild the synthetic images from the good ball crops only."""
import glob, os, shutil, numpy as np, cv2
OUT = "work/v3/data"; rng = np.random.default_rng(1)
NOT_BALL = set(range(0, 48)) | {155, 156} | set(range(180, 187))      # pitch dashes, boots, a graphic, a kicking tee
PARTIAL = {82, 161, 162, 163}                                          # box misses the ball: drop the image
pos = sorted(glob.glob(f"{OUT}/images/*/pos_*.jpg"))                   # same order as the review sheets
label = lambda f: f.replace("images", "labels")[:-3] + "txt"
if not os.path.exists("work/v3/cleaned.flag"):
    for n, f in enumerate(pos):
        if n in NOT_BALL:
            open(label(f), "w").close(); os.replace(label(f), label(f).replace("pos_", "hard_")); os.replace(f, f.replace("pos_", "hard_"))
        elif n in PARTIAL: os.remove(f); os.remove(label(f))
    open("work/v3/cleaned.flag", "w").close()

def build_synthetic(count=4000):
    for f in glob.glob(f"{OUT}/images/train/syn_*") + glob.glob(f"{OUT}/labels/train/syn_*"): os.remove(f)
    balls, backs = [], []
    for f in glob.glob(f"{OUT}/images/train/*.jpg"):
        a = cv2.imread(f); L = [list(map(float, l.split()))[1:] for l in open(label(f)).read().splitlines()]
        for x, y, w, h in L:
            x, y, w, h = x * 640, y * 640, w * 640, h * 640
            c = a[max(int(y - h), 0):int(y + h), max(int(x - w), 0):int(x + w)]
            if c.shape[0] > 1.6 * h and c.shape[1] > 1.6 * w: balls.append((c.copy(), w, h))
        if not L: backs.append(a)
        elif len(L) == 1:                                              # erase the real ball to reuse the tile as background
            x, y, w, h = (np.array(L[0]) * 640).astype(int)
            m = np.zeros(a.shape[:2], np.uint8); cv2.ellipse(m, (x, y), (int(w * 0.8) + 2, int(h * 0.8) + 2), 0, 0, 360, 255, -1)
            backs.append(cv2.inpaint(a, m, 5, cv2.INPAINT_TELEA))
    for n in range(count):
        tile = backs[rng.integers(len(backs))].copy()
        if rng.random() < 0.5: tile = tile[:, ::-1].copy()
        crop, w, h = balls[rng.integers(len(balls))]
        target = float(np.exp(rng.uniform(np.log(9), np.log(48))))     # longest side of the pasted ball, pixels
        s = target / max(w, h); c = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        if rng.random() < 0.5: c = c[:, ::-1]
        ch, cw = c.shape[:2]
        if ch >= 600 or cw >= 600: continue
        x, y = int(rng.integers(20, 620 - cw)), int(rng.integers(20, 620 - ch))
        yy, xx = np.mgrid[0:ch, 0:cw]
        m = (((xx - cw / 2) / (w * s * 0.58)) ** 2 + ((yy - ch / 2) / (h * s * 0.58)) ** 2 < 1).astype(np.float32)
        m = cv2.GaussianBlur(m, (3, 3), 0)[..., None]
        roi = tile[y:y + ch, x:x + cw]; cc = np.clip(c.astype(np.float32) * rng.uniform(0.75, 1.15), 0, 255)
        roi[:] = (roi * (1 - m) + cc * m).astype(np.uint8)
        bw, bh = w * s, h * s; L = int(rng.integers(1, 14))
        if L > 3:
            ang = rng.uniform(0, np.pi); K = np.zeros((L, L), np.float32); d = np.array((np.cos(ang), np.sin(ang))) * (L - 1) / 2; o = (L - 1) / 2
            cv2.line(K, (int(o - d[0]), int(o - d[1])), (int(o + d[0]), int(o + d[1])), 1.0, 1); K /= K.sum()
            x1, y1 = max(x - L, 0), max(y - L, 0); tile[y1:y + ch + L, x1:x + cw + L] = cv2.filter2D(tile[y1:y + ch + L, x1:x + cw + L], -1, K)
            bw += L * abs(np.cos(ang)) * 0.7; bh += L * abs(np.sin(ang)) * 0.7
        if rng.random() < 0.25:                                        # partly hidden, as in hands or behind a player
            oy = y + int(ch * rng.uniform(0.55, 0.75)); patch = backs[rng.integers(len(backs))]
            px, py = rng.integers(0, 640 - cw), rng.integers(0, 640 - ch)
            tile[oy:y + ch, x:x + cw] = patch[py:py + y + ch - oy, px:px + cw]
        cv2.imwrite(f"{OUT}/images/train/syn_{n:05d}.jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 96))])
        open(f"{OUT}/labels/train/syn_{n:05d}.txt", "w").write(f"0 {(x + cw / 2) / 640:.5f} {(y + ch / 2) / 640:.5f} {bw / 640:.5f} {bh / 640:.5f}\n")
    print("ball crops", len(balls), "backgrounds", len(backs), "train images", len(glob.glob(f"{OUT}/images/train/*.jpg")))

if __name__ == "__main__":
    build_synthetic()
