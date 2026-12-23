"""Train the ball-carrier classifier on the hand-labelled player crops. usage: train.py [epochs]
Run again after a crash or power cut: it carries on from the last finished epoch."""
# the .pkl and .pt files read here are this pipeline's own intermediate outputs
import sys, os, glob, pickle, random, numpy as np, cv2, torch, torchvision
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
sys.path.insert(0, "work/v4")
from mine import iou

MINE = "work/v4/mine"
CK, OUT = "work/v4/carrier_r3.ck", "work/v4/carrier_r3.pt"
MEAN, STD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])


def examples():
    """(crop name, label, shot). Labelled crops, the crops between two equal labels, and everyone else in a frame that has a carrier."""
    S = pickle.load(open("work/v4/stretches.pkl", "rb"))
    rows = {os.path.basename(f)[:-4]: pickle.load(open(f, "rb")) for f in glob.glob(f"{MINE}/*.pkl")}
    lab = {}
    for line in open("work/v4/labels.txt"):
        if line.startswith("#") or not line.strip(): continue
        sheet, row, marks = line.split(); s = S[int(sheet) * 10 + int(row)]
        track = [r for r in rows[s["shot"]] if r["track"] == s["track"]]
        picked = [(r["t"], m, r["name"]) for r, m in zip(s["rows"], marks)]
        for t, m, name in picked:
            if m != "?": lab[name] = (m == "y", s["shot"])
        for (t0, m0, _), (t1, m1, _) in zip(picked, picked[1:]):
            if m0 == m1 != "?" and t1 - t0 <= 5:
                for r in track:
                    if t0 < r["t"] < t1: lab.setdefault(r["name"], (m0 == "y", s["shot"]))
    S2 = pickle.load(open("work/v4/stretches2.pkl", "rb"))             # the longer stretches win over the first round
    for line in open("work/v4/labels2.txt"):
        if line.startswith("#") or not line.strip(): continue
        sheet, row, marks = line.split(); s = S2[int(sheet) * 7 + int(row)]
        assert len(marks) == len(s["rows"]), ("label length", sheet, row, len(marks), len(s["rows"]))
        track = [r for r in rows[s["shot"]] if r["track"] == s["track"]]
        picked = [(r["t"], m, r["name"]) for r, m in zip(s["rows"], marks)]
        for t, m, name in picked:
            if m != "?": lab[name] = (m == "y", s["shot"])
        for (t0, m0, _), (t1, m1, _) in zip(picked, picked[1:]):
            if m0 == m1 != "?" and t1 - t0 <= 5:
                for r in track:
                    if t0 < r["t"] < t1: lab[r["name"]] = (m0 == "y", s["shot"])
    S3 = pickle.load(open("work/v4/stretches3.pkl", "rb"))             # corrections: what the model was surest about
    for line in open("work/v4/labels3.txt"):
        if line.startswith("#") or not line.strip(): continue
        sheet, row, marks = line.split(); s = S3[int(sheet) * 12 + int(row)]
        assert len(marks) == len(s["rows"]), ("label length", sheet, row, len(marks), len(s["rows"]))
        track = [r for r in rows[s["shot"]] if r["track"] == s["track"]]
        picked = [(r["t"], m, r["name"]) for r, m in zip(s["rows"], marks)]
        for t, m, name in picked:
            if m != "?": lab[name] = (m == "y", s["shot"])
        for (t0, m0, _), (t1, m1, _) in zip(picked, picked[1:]):
            if m0 == m1 != "?" and t1 - t0 <= 12:
                for r in track:
                    if t0 < r["t"] < t1: lab.setdefault(r["name"], (m0 == "y", s["shot"]))
    by_name = {r["name"]: r for R in rows.values() for r in R}
    carriers = {}
    for name, (y, shot) in lab.items():
        if y: carriers.setdefault((shot, by_name[name]["t"]), []).append(by_name[name])
    out = [(n, int(y), s) for n, (y, s) in lab.items()]
    rng = random.Random(0)
    for shot, R in rows.items():
        for r in R:
            if r["name"] in lab: continue
            C = carriers.get((shot, r["t"]))
            if C:                                                       # someone else has it, unless the two overlap
                if all(iou(r["box"], c["box"]) < 0.05 for c in C) and rng.random() < 0.35: out.append((r["name"], 0, shot))
            elif r["ball"] == 0 and rng.random() < 0.03: out.append((r["name"], 0, shot))
    return out


def tensor(im):
    return torch.from_numpy(((im[..., ::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1).copy())


def paste(im, patch, alpha, x, y, length, hide):
    """put a ball cut-out into the crop at (x, y); `hide` covers one side of it, as an arm would"""
    u = random.uniform
    s = length / max(patch.shape[:2]); w, h = max(int(patch.shape[1] * s), 4), max(int(patch.shape[0] * s), 4)
    p = cv2.resize(patch, (w, h), interpolation=cv2.INTER_AREA); a = cv2.resize(alpha, (w, h)).astype(np.float32) / 255
    if hide:
        t = u(0, 2 * np.pi); yy, xx = np.mgrid[0:h, 0:w]
        a[(xx - w / 2) * np.cos(t) / w + (yy - h / 2) * np.sin(t) / h > u(0.05, 0.25)] = 0
    x0, y0 = int(x - w / 2), int(y - h / 2)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, 224), min(y0 + h, 224)
    if xb <= xa or yb <= ya: return
    a = a[ya - y0:yb - y0, xa - x0:xb - x0, None]; p = p[ya - y0:yb - y0, xa - x0:xb - x0]
    im[ya:yb, xa:xb] = (p * a + im[ya:yb, xa:xb] * (1 - a)).astype(np.uint8)


def pretend(im, size, balls, y):
    """make some non-holders into holders, and put a loose ball near others, so only a ball on the body counts"""
    u = random.uniform
    W, H = size; L = u(0.13, 0.2) * max(W, H); patch, alpha = random.choice(balls)
    if y == 0 and random.random() < 0.2:
        paste(im, patch, alpha, 112 + u(-0.4, 0.4) * W, 112 + u(-0.25, 0.08) * H, L, random.random() < 0.5); return 1
    if random.random() < 0.15:
        side = random.choice((-1, 1))
        paste(im, patch, alpha, 112 + side * u(0.5 * W + 0.7 * L, 0.5 * W + 2.5 * L), u(30, 200), L, False)
    return y


class Crops(Dataset):
    def __init__(self, ex, train, sizes=None, balls=None): self.ex, self.train, self.sizes, self.balls = ex, train, sizes, balls
    def __len__(self): return len(self.ex)

    def __getitem__(self, i):
        name, y, _ = self.ex[i]; im = cv2.imread(f"{MINE}/crops/{name}.jpg")
        if self.train:
            y = pretend(im, self.sizes[name], self.balls, y)
            u = random.uniform
            M = cv2.getRotationMatrix2D((112, 112), u(-12, 12), u(0.85, 1.25)); M[:, 2] += (u(-14, 14), u(-14, 14))
            im = cv2.warpAffine(im, M, (224, 224), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if random.random() < 0.5: im = im[:, ::-1]
            if random.random() < 0.5:                                   # a smaller, softer player, as in a wide shot
                s = random.randint(72, 200); im = cv2.resize(cv2.resize(im, (s, s), interpolation=cv2.INTER_AREA), (224, 224))
            if random.random() < 0.3:                                   # motion blur
                L = random.choice((3, 5, 7)); K = np.zeros((L, L), np.float32); K[L // 2] = 1 / L
                R = cv2.getRotationMatrix2D((L // 2, L // 2), u(0, 180), 1); K = cv2.warpAffine(K, R, (L, L)); im = cv2.filter2D(np.ascontiguousarray(im), -1, K / K.sum())
            hsv = cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 0] = (hsv[..., 0] + u(-6, 6)) % 180; hsv[..., 1] *= u(0.7, 1.3); hsv[..., 2] *= u(0.7, 1.3)
            im = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
        return tensor(im), float(y)


def model():
    net = torchvision.models.convnext_small(weights=torchvision.models.ConvNeXt_Small_Weights.IMAGENET1K_V1)
    net.classifier[2] = torch.nn.Linear(net.classifier[2].in_features, 1)
    return net


def auc(y, p):
    order = np.argsort(p); ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p) + 1)
    pos = np.asarray(y) == 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / max(pos.sum() * (~pos).sum(), 1))


if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    ex = examples(); shots = sorted({s for _, _, s in ex})
    val_shots = set(shots[3::6])                                        # whole shots, only for watching progress
    tr = [e for e in ex if e[2] not in val_shots]; va = [e for e in ex if e[2] in val_shots]
    npos = sum(y for _, y, _ in tr); nneg = len(tr) - npos
    print(f"train {len(tr)} crops ({npos} holding), check {len(va)} ({sum(y for _, y, _ in va)} holding)", flush=True)
    sizes = {}
    for f in glob.glob(f"{MINE}/*.pkl"):
        for r in pickle.load(open(f, "rb")):
            x1, y1, x2, y2 = r["box"]; s = 224 / (1.3 * max(x2 - x1, y2 - y1)); sizes[r["name"]] = ((x2 - x1) * s, (y2 - y1) * s)
    balls = pickle.load(open("work/v4/balls.pkl", "rb"))
    weights = [0.25 / npos if y else 0.75 / nneg for _, y, _ in tr]
    dl = DataLoader(Crops(tr, True, sizes, balls), batch_size=32, sampler=WeightedRandomSampler(weights, 6400), num_workers=4, persistent_workers=True, drop_last=True)
    vl = DataLoader(Crops(va, False), batch_size=64, num_workers=2)
    net = model().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=6e-5, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=6e-5, total_steps=epochs * len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda"); start = 0
    if os.path.exists(CK):
        c = torch.load(CK, map_location="cuda", weights_only=True)
        net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"]); sch.load_state_dict(c["sch"]); scaler.load_state_dict(c["scaler"]); start = c["epoch"] + 1
    for ep in range(start, epochs):
        net.train(); total = 0
        for x, y in dl:
            with torch.autocast("cuda"):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x.cuda())[:, 0], y.cuda().float() * 0.94 + 0.03)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step(); total += loss.item()
        net.eval(); P, Y = [], []
        with torch.no_grad(), torch.autocast("cuda"):
            for x, y in vl: P += net(x.cuda())[:, 0].sigmoid().cpu().tolist(); Y += y.tolist()
        P, Y = np.array(P), np.array(Y)
        print(f"epoch {ep}: loss {total / len(dl):.3f}, ranking score on check shots {auc(Y, P):.3f}, holders found at 0.5: {(P[Y == 1] >= 0.5).mean():.2f}, false alarms {(P[Y == 0] >= 0.5).mean():.3f}", flush=True)
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), scaler=scaler.state_dict(), epoch=ep), CK + ".tmp")
        os.replace(CK + ".tmp", CK)
    torch.save(net.state_dict(), OUT)
    print("TRAINING FINISHED")
