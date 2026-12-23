"""Same test with stock ImageNet ConvNeXt embeddings of the masked player, alone and combined with the colour features."""
# the .pkl files read here are this pipeline's own intermediate outputs
import pickle, glob, sys, numpy as np, cv2, torch, torchvision
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); import events
from teams_auto import feature, kmeans

net = torchvision.models.convnext_small(weights=torchvision.models.ConvNeXt_Small_Weights.IMAGENET1K_V1).cuda().eval()
MEAN, STD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])

def embed_crop(im, box, poly):
    x1, y1, x2, y2 = box.astype(int); x1, y1 = max(x1, 0), max(y1, 0); c = im[y1:y2, x1:x2]
    m = np.zeros(c.shape[:2], np.uint8); cv2.fillPoly(m, [(poly - (x1, y1)).astype(np.int32)], 1)
    c = np.where(m[..., None] > 0, c, 114).astype(np.uint8)[: int(0.75 * c.shape[0])]
    return ((cv2.resize(c, (128, 160))[..., ::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)

feats, emb, truth, key = [], [], [], []
for shot in events.SHOTS:
    n = shot["dir"]; fs = sorted(glob.glob(f"work/v2/{n}/*.jpg")); d = pickle.load(open(f"work/v2/{n}_tr.pkl", "rb"))
    need = {}
    for j, t in enumerate(d["tracks"]):
        if j in events.DROP.get(n, ()): continue
        ks = sorted(t["rows"])
        for i in ks[::max(1, len(ks) // 15)]: need.setdefault(i, []).append(j)
    for i, js in sorted(need.items()):
        im = cv2.imread(fs[i]); batch = []
        for j in js:
            r = d["tracks"][j]["rows"][i]; f = feature(im, r["box"], r["poly"])
            if f is None: continue
            force = events.TEAM.get(n, {}).get(j)
            feats.append(f); truth.append(force if force is not None else d["tracks"][j]["team_f"][i]); key.append((n, j))
            batch.append(embed_crop(im, r["box"], r["poly"]))
        if batch:
            with torch.no_grad():
                x = torch.from_numpy(np.stack(batch)).cuda()
                emb.extend(torch.flatten(net.avgpool(net.features[:6](x)), 1).cpu().numpy())
truth = np.array(truth); C0 = np.array(feats); E = np.array(emb); E /= np.linalg.norm(E, axis=1, keepdims=True)
U, S, Vt = np.linalg.svd(E - E.mean(0), full_matrices=False); P = U[:, :16] * S[:16]
for label, X in (("embedding", P), ("colour + embedding", np.hstack([C0, 2 * P]))):
    for k in (3, 4, 6, 8):
        lab, _ = kmeans(X, k, 10); votes = {}
        for q, l in zip(key, lab): votes.setdefault(q, np.zeros(k))[l] += 1
        pred = np.array([votes[q].argmax() for q in key])
        name = [np.bincount(truth[pred == c], minlength=3).argmax() if (pred == c).any() else 2 for c in range(k)]
        p = np.array(name)[pred]
        print(f"{label} k={k}: agreement {100 * (p == truth).mean():.1f}%  per class", [round(float(100 * (p[truth == t] == t).mean()), 1) for t in range(3)])
