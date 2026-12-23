"""Which pitch line is which: a U-Net labels line pixels by type; the camera is then solved from those labels.
train: reg_net.py train <held-out passage or none> <name>
Labels come from the verified registrations of the demo passages; a held-out passage gives an honest test."""
# the .pkl files read here are this pipeline's own intermediate outputs
import sys, glob, pickle, numpy as np, cv2, torch, torchvision
sys.path.insert(0, "work/v2"); import reg
import torch.nn.functional as F

SIZE = (768, 432)
HALF, W, DEAD = reg.HALF, reg.W, reg.DEAD
# class -> world coordinates it may stand for (the pitch is symmetric, so an end or a side cannot be told from the type)
XTYPE = {1: (-DEAD, 2 * HALF + DEAD), 2: (0, 2 * HALF), 3: (5, 2 * HALF - 5), 4: (22, 2 * HALF - 22), 5: (HALF - 10, HALF + 10), 6: (HALF,)}
YTYPE = {7: (0, W), 8: (5, W - 5), 9: (15, W - 15)}
NCLS = 10
SHOTS = ("s313", "s_b", "s_c", "s_d", "s_e", "s_f")

def render(H, size=(1920, 1080)):
    m = np.zeros((size[1], size[0]), np.uint8)
    for table, axis in ((XTYPE, 0), (YTYPE, 1)):
        for cls, vals in table.items():
            for val in vals:
                lo, hi = (0, W) if axis == 0 else ((-DEAD, 2 * HALF + DEAD) if val in (0, W) else (0, 2 * HALF))
                t = np.linspace(lo, hi, 700)
                p = np.c_[np.full_like(t, val), t] if axis == 0 else np.c_[t, np.full_like(t, val)]
                q, z = reg.img_proj(H, p)
                for j in range(len(q) - 1):
                    if z[j] * np.sign(H[2, 2]) > 0 and z[j + 1] * np.sign(H[2, 2]) > 0 and np.abs(q[j:j + 2]).max() < 4000:
                        cv2.line(m, tuple(q[j].astype(int)), tuple(q[j + 1].astype(int)), cls, 9)
    return m

def registrations(shot):
    Hs, stats = pickle.load(open(f"work/v2/{shot}_H2.pkl", "rb"))
    return {i: H for i, H in Hs.items() if not stats.get(i, {}).get("weak", False)}

def load(shots, step=4):
    X, Y = [], []
    for shot in shots:
        fs = sorted(glob.glob(f"work/v2/{shot}/*.jpg")); Hs = registrations(shot)
        for i in sorted(Hs)[::step]:
            X.append(cv2.resize(cv2.imread(fs[i]), SIZE, interpolation=cv2.INTER_AREA))
            Y.append(cv2.resize(render(Hs[i]), SIZE, interpolation=cv2.INTER_NEAREST))
    return X, Y

class UNet(torch.nn.Module):
    def __init__(self, ncls=NCLS):
        super().__init__()
        r = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1)
        self.stem = torch.nn.Sequential(r.conv1, r.bn1, r.relu); self.pool = r.maxpool
        self.layers = torch.nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        def block(i, o): return torch.nn.Sequential(torch.nn.Conv2d(i, o, 3, padding=1, bias=False), torch.nn.BatchNorm2d(o), torch.nn.ReLU())
        self.up = torch.nn.ModuleList([block(512 + 256, 256), block(256 + 128, 128), block(128 + 64, 64), block(64 + 64, 64)])
        self.head = torch.nn.Conv2d(64, ncls, 1)

    def forward(self, x):
        feats = [self.stem(x)]; y = self.pool(feats[0])
        for l in self.layers: y = l(y); feats.append(y)
        for block, skip in zip(self.up, feats[-2::-1]):
            y = block(torch.cat([F.interpolate(y, size=skip.shape[2:], mode="bilinear", align_corners=False), skip], 1))
        return F.interpolate(self.head(y), size=x.shape[2:], mode="bilinear", align_corners=False)

MEAN = np.float32([0.485, 0.456, 0.406]); STD = np.float32([0.229, 0.224, 0.225])
tensor = lambda im: torch.from_numpy(((im[..., ::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1).copy())

def augment(im, mask, rng):
    w, h = SIZE
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    ang, s = rng.uniform(-35, 35), float(np.exp(rng.uniform(np.log(0.65), np.log(1.7))))
    R = cv2.getRotationMatrix2D((w / 2, h / 2), ang, s)
    d = cv2.transform(c[None], R)[0] + rng.uniform(-0.09, 0.09, (4, 2)) * (w, h) + rng.uniform(-0.2, 0.2, 2) * (w, h)
    M = cv2.getPerspectiveTransform(c, d.astype(np.float32))
    im = cv2.warpPerspective(im, M, SIZE, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    mask = cv2.warpPerspective(mask, M, SIZE, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    if rng.random() < 0.5: im, mask = im[:, ::-1], mask[:, ::-1]
    hsv = cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-6, 6)) % 180
    hsv[..., 1] *= rng.uniform(0.7, 1.3); hsv[..., 2] *= rng.uniform(0.7, 1.25)
    im = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.3: im = cv2.GaussianBlur(im, (0, 0), float(rng.uniform(0.3, 1.6)))
    return im, mask

class Data(torch.utils.data.Dataset):
    def __init__(self, X, Y, n): self.X, self.Y, self.n = X, Y, n
    def __len__(self): return self.n
    def __getitem__(self, k):
        rng = np.random.default_rng(int(torch.randint(0, 2 ** 31, (1,))))
        j = rng.integers(len(self.X)); im, m = augment(self.X[j], self.Y[j], rng)
        return tensor(im), torch.from_numpy(np.ascontiguousarray(m).astype(np.int64))

def load_net(name):
    state = torch.load(f"models/regnet_{name}.pt", weights_only=True)
    net = UNet(state["head.weight"].shape[0]); net.load_state_dict(state)
    return net.cuda().eval() if "cpu" not in sys.argv else net.eval()

def train(held, name, iters=3000, batch=6):
    torch.manual_seed(0)
    X, Y = load([s for s in SHOTS if s != held])
    print("training frames", len(X), flush=True)
    net = UNet().cuda().train()
    opt = torch.optim.AdamW(net.parameters(), lr=4e-4, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-4, total_steps=iters)
    scaler = torch.amp.GradScaler()
    weight = torch.tensor([0.08] + [1.0] * (NCLS - 1)).cuda()
    dl = torch.utils.data.DataLoader(Data(X, Y, iters * batch), batch_size=batch, num_workers=4)
    for it, (x, y) in enumerate(dl):
        with torch.autocast("cuda"):
            loss = F.cross_entropy(net(x.cuda()), y.cuda(), weight=weight, ignore_index=255)
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
        if it % 250 == 0: print(it, round(float(loss), 4), flush=True)
    torch.save(net.state_dict(), f"models/regnet_{name}.pt")

if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], sys.argv[3])
