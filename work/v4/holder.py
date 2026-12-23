"""Who has the ball in each frame: classifier score for every player, then the most consistent sequence through time.
usage: holder.py <passage>...   ->  work/v4/scores_<passage>.pkl"""
# the .pkl and .pt files read here are this pipeline's own intermediate outputs
import sys, os, glob, pickle, numpy as np, cv2, torch
sys.path.insert(0, "work/v4")
from mine import crop
from train import model, tensor

_net = None
WEIGHTS = os.environ.get("CARRIER", "work/v4/carrier_r3.pt")


def scores(name, ppl=None, first=0, n=None):
    """{local frame: [(track, team, box, probability of holding)]} for the two teams, cached on disk"""
    cache = f"work/v4/scores_{name}_{os.path.basename(WEIGHTS)[:-3]}.pkl"
    boxes = [tuple((p["track"], int(p["box"][0]), int(p["box"][1])) for p in ppl[first + t] if p["box"] is not None and p["team"] in (0, 1)) for t in range(n)]
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(WEIGHTS):
        out = pickle.load(open(cache, "rb"))
        if [tuple((r[0], int(r[2][0]), int(r[2][1])) for r in out.get(t, [])) for t in range(n)] == boxes: return out     # same players as when scored
    global _net
    if _net is None:
        _net = model(); _net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True)); _net.cuda().eval()
    fs = sorted(glob.glob(f"work/v2/{name}/*.jpg")); out = {}
    for t in range(n):
        im = cv2.imread(fs[first + t]); P = [p for p in ppl[first + t] if p["box"] is not None and p["team"] in (0, 1)]
        if not P: out[t] = []; continue
        x = torch.stack([tensor(c) for p in P for c in (lambda c: (c, c[:, ::-1]))(crop(im, p["box"]))]).cuda()
        with torch.no_grad(), torch.autocast("cuda"):
            q = _net(x)[:, 0].sigmoid().float().cpu().numpy().reshape(-1, 2).mean(1)          # the crop and its mirror image
        out[t] = [(p["track"], p["team"], np.asarray(p["box"]), float(v)) for p, v in zip(P, q)]
    pickle.dump(out, open(cache, "wb"))
    return out


def ball_on(box, cands):
    """strongest ball detection on this player"""
    x1, y1, x2, y2 = box; m = 0.12 * (y2 - y1)
    return max((c[3] for c in cands if x1 - m <= c[0] <= x2 + m and y1 - m <= c[1] <= y2 + 0.5 * m), default=0.0)


def holders(S, n, cands=None, bias=1.5, start=6.0, switch=7.0, ball=1.0, low=-0.3, high=4.0):
    """Viterbi over 'which player' or 'nobody'. Changing costs something, so one odd frame cannot hand the ball over.
    cands: per-frame ball candidates (x, y, size, confidence), used as extra evidence
    A low score counts only slightly against a player (`low`): the ball is often out of sight while they still have it."""
    logit = lambda p: float(np.log(np.clip(p, 0.001, 0.999) / (1 - np.clip(p, 0.001, 0.999))))
    states, emit = [], []
    for t in range(n):
        e = {None: 0.0}
        for j, team, box, p in S.get(t, []):
            e[j] = min(max(logit(p) - bias, low), high) + (ball * ball_on(box, cands[t]) if cands is not None else 0.0)
        states.append(list(e)); emit.append(e)
    score = {s: emit[0][s] for s in states[0]}; back = [{}]
    for t in range(1, n):
        new, bk = {}, {}
        for s in states[t]:
            def arrive(r):
                if r == s: return score[r]
                if r is None or s is None: return score[r] - start
                return score[r] - switch
            r = max(score, key=arrive); new[s] = arrive(r) + emit[t][s]; bk[s] = r
        score = new; back.append(bk)
    s = max(score, key=score.get); path = [None] * n
    for t in range(n - 1, -1, -1):
        path[t] = s; s = back[t].get(s)
    return path


def who_has_it(name, ppl, first, n, cands):
    """track id of the carrier, or None, for each frame of a passage"""
    return holders(scores(name, ppl, first, n), n, cands)
