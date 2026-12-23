"""Line pixels and post bases the network sees in every 4th frame of each passage.  usage: reg_cache.py <model> [cpu]"""
# the .pkl files read here are this pipeline's own intermediate outputs
import sys, glob, pickle, numpy as np, cv2, torch
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); import reg
from reg_net import load_net, tensor, SIZE
from reg_solve import points_of
RANGES = {"s313": (23, 300), "s_b": (36, 232), "s_c": (16, 156), "s_d": (80, 288), "s_e": (46, 212), "s_f": (16, 150)}

def label(net, im):
    with torch.no_grad():
        dev = next(net.parameters()).device
        p = net(tensor(cv2.resize(im, SIZE, interpolation=cv2.INTER_AREA))[None].to(dev)).softmax(1)[0]
    conf, lab = p.max(0); lab[conf < 0.5] = 0
    return lab.cpu().numpy().astype(np.uint8)

def ground(im):
    """the playing surface: large green areas, with a little margin for the lines along their edge"""
    hsv = cv2.cvtColor(cv2.resize(im, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    g = ((hsv[..., 0] > 28) & (hsv[..., 0] < 90) & (hsv[..., 1] > 70)).astype(np.uint8)
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    n, comp, stats, _ = cv2.connectedComponentsWithStats(g)
    big = [k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] > 0.03 * g.size]
    return cv2.dilate(np.isin(comp, big).astype(np.uint8), np.ones((9, 9), np.uint8))

def observe(net, im):
    lab = label(net, im)
    lab[(lab != 10) & (ground(im) == 0)] = 0                     # "lines" in the stands are roof lights and hoardings
    n, _, stats, cent = cv2.connectedComponentsWithStats((lab == 10).astype(np.uint8))
    posts = np.float64([cent[k] for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= 15]).reshape(-1, 2) * (1920 / SIZE[0])
    return points_of(lab, limit=600), (reg.und(posts) if len(posts) else posts)

if __name__ == "__main__":
    net = load_net(sys.argv[1])
    if "cpu" in sys.argv: net.cpu(); torch.set_num_threads(4)
    out = {}
    for shot, (a, b) in RANGES.items():
        fs = sorted(glob.glob(f"work/v2/{shot}/*.jpg"))
        out[shot] = {i: observe(net, cv2.imread(fs[i])) for i in range(a - 1, b, 4)}
        print(shot, "done", flush=True)
    pickle.dump(out, open(f"work/v3/obs_{sys.argv[1]}.pkl", "wb"))
