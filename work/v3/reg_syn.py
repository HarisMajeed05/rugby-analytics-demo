"""Train the line network on synthetic frames only, so no demo passage is ever seen.
usage: reg_syn.py [iters [name [start weights]]]   with start weights, goal-post bases are added as a tenth class
Checkpoints every 500 steps; run again after a crash and it continues."""
# the checkpoint read here is this script's own output
import sys, os, numpy as np, cv2, torch
import torch.nn.functional as F
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3")
from reg_net import UNet, tensor, NCLS
import synth

POSTS = len(sys.argv) > 3                                            # read by the loader processes too

class Data(torch.utils.data.Dataset):
    def __init__(self, first, n): self.first, self.n = first, n
    def __len__(self): return self.n
    def __getitem__(self, k):
        rng = np.random.default_rng(self.first + k)
        im, lab = synth.sample(rng, posts=True) if POSTS else synth.sample(rng)
        return tensor(im), torch.from_numpy(lab.astype(np.int64))

def worker(_):
    cv2.setNumThreads(0); torch.set_num_threads(1); synth.crops()

if __name__ == "__main__":
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 24000; batch = 10
    name = sys.argv[2] if len(sys.argv) > 2 else "syn"; ncls = NCLS + 1 if POSTS else NCLS
    ck = f"work/v3/reg_{name}.ck"; torch.manual_seed(0)
    net = UNet(ncls)
    if POSTS:
        state = torch.load(sys.argv[3], weights_only=True)
        for k in ("head.weight", "head.bias"): state[k] = torch.cat([state[k], state[k][:1]])
        net.load_state_dict(state)
    net = net.cuda().train()
    opt = torch.optim.AdamW(net.parameters(), lr=4e-4, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4 if POSTS else 6e-4, total_steps=iters, pct_start=0.08)
    scaler = torch.amp.GradScaler(); start = 0
    if os.path.exists(ck):
        S = torch.load(ck, weights_only=False)
        net.load_state_dict(S["net"]); opt.load_state_dict(S["opt"]); sch.load_state_dict(S["sch"]); start = S["it"]
        print("continuing from step", start, flush=True)
    weight = torch.tensor([0.1] + [1.0] * (ncls - 1)).cuda()
    dl = torch.utils.data.DataLoader(Data(start * batch, (iters - start) * batch), batch_size=batch, num_workers=10, worker_init_fn=worker, prefetch_factor=3)
    for it, (x, y) in enumerate(dl, start):
        with torch.autocast("cuda"):
            out = net(x.cuda()); y = y.cuda()
            loss = F.cross_entropy(out, y, weight=weight)
            # overlap term: thin lines are a small share of the pixels
            p = out.softmax(1)[:, 1:]; t = F.one_hot(y, ncls).permute(0, 3, 1, 2)[:, 1:].float()
            dice = 1 - ((2 * (p * t).sum((0, 2, 3)) + 1) / (p.sum((0, 2, 3)) + t.sum((0, 2, 3)) + 1)).mean()
            loss = loss + 0.5 * dice
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
        if it % 500 == 0: print(it, round(float(loss), 4), "dice", round(1 - float(dice), 3), flush=True)
        if (it + 1) % 500 == 0 or it + 1 == iters:
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), it=it + 1), ck)
            torch.save(net.state_dict(), f"models/regnet_{name}.pt")
    print("done", flush=True)
