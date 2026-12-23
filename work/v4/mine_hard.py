"""Third labelling round: the crops the current model is surest about and nobody has labelled, to correct it where it is wrong."""
# the .pkl and .pt files read here are this pipeline's own intermediate outputs
import sys, os, glob, pickle, numpy as np, cv2, torch
sys.path.insert(0, "work/v4")
from train import model, tensor, examples
net = model(); net.load_state_dict(torch.load("work/v4/carrier_syn.pt", map_location="cpu", weights_only=True)); net.cuda().eval()
rows = {os.path.basename(f)[:-4]: pickle.load(open(f, "rb")) for f in glob.glob("work/v4/mine/*.pkl")}
known = {n for n, _, _ in examples()}
flat = [(shot, r) for shot, R in rows.items() for r in R]
P = []
for k in range(0, len(flat), 128):
    x = torch.stack([tensor(cv2.imread(f"work/v4/mine/crops/{r['name']}.jpg")) for _, r in flat[k:k + 128]]).cuda()
    with torch.no_grad(), torch.autocast("cuda"): P += net(x)[:, 0].sigmoid().float().cpu().tolist()
pickle.dump({r["name"]: p for (_, r), p in zip(flat, P)}, open("work/v4/mine_scores.pkl", "wb"))
by = {}
for (shot, r), p in zip(flat, P):
    if r["name"] not in known and p >= 0.6: by.setdefault((shot, r["track"]), []).append(r)
S = []
for key, R in sorted(by.items()):
    R.sort(key=lambda r: r["t"]); group = [R[0]]
    for r in R[1:] + [None]:
        if r is not None and r["t"] - group[-1]["t"] <= 12: group.append(r); continue
        if len(group) >= 2:
            pick = sorted({int(round(i)) for i in np.linspace(0, len(group) - 1, min(8, len(group)))})
            S.append(dict(shot=key[0], track=key[1], n=len(group), rows=[group[i] for i in pick]))
        group = [r]
pickle.dump(S, open("work/v4/stretches3.pkl", "wb"))
os.makedirs("work/v4/sheets3", exist_ok=True)
for k in range(0, len(S), 12):
    img = np.zeros((12 * 163, 40 + 8 * 160, 3), np.uint8)
    for y, s in enumerate(S[k:k + 12]):
        cv2.putText(img, str(y), (8, y * 163 + 90), 0, 0.8, (0, 255, 255), 2)
        for x, r in enumerate(s["rows"]):
            c = cv2.resize(cv2.imread(f"work/v4/mine/crops/{r['name']}.jpg"), (160, 160), interpolation=cv2.INTER_AREA)
            img[y * 163 + 3:y * 163 + 163, 40 + x * 160:200 + x * 160] = c
        img[y * 163:y * 163 + 3] = (0, 255, 255)
    cv2.imwrite(f"work/v4/sheets3/{k // 12:02d}.jpg", img)
print(len(flat), "crops;", len(S), "unlabelled stretches the model calls 'holding';", (len(S) + 11) // 12, "sheets")
