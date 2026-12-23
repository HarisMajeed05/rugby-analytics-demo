"""One command for any passage of a match: frames -> players -> pitch registration -> tracks and teams -> ball -> events.
usage: auto.py <match> <passage> [...]      passages and per-match settings are in passages.json
Each step is skipped when its output exists. Result: work/v3/<passage>_auto.pkl"""
# the .pkl files read here are this pipeline's own intermediate outputs
import os, sys, json, glob, pickle, subprocess, numpy as np, cv2
CFG = json.load(open("work/v3/passages.json", encoding="utf-8"))
match = CFG["matches"][sys.argv[1]]
os.environ["PITCH"] = "%s,%s" % tuple(match["pitch"])                    # before any module builds the pitch model
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); sys.path.insert(0, "work/v4")
import reg, reg_auto, track_auto, prep_auto, ball_track, events_auto, holder
from ultralytics import YOLO
BALL = "work/v3/runs/m2/weights/best.pt"

def frames(name, P):
    out = f"work/v2/{name}"
    if glob.glob(f"{out}/*.jpg"): return
    os.makedirs(out)
    cap = cv2.VideoCapture(CFG["videos"][P["video"]]); fps = cap.get(cv2.CAP_PROP_FPS); step = max(1, round(fps / 25))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(P["from"] * fps))
    for k in range(int((P["to"] - P["from"]) * fps / step)):
        ok, f = cap.read()
        for _ in range(step - 1): cap.grab()
        if not ok: break
        if f.shape[1] != 1920: f = cv2.resize(f, (1920, 1080))
        cv2.imwrite(f"{out}/{k + 1:04d}.jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 95])

def cut(a, b):
    """True when two neighbouring frames are different camera views: hardly any corner of one can be followed into the other"""
    a, b = cv2.resize(a, (480, 270)), cv2.resize(b, (480, 270))
    p = cv2.goodFeaturesToTrack(a, 400, 0.01, 6)
    if p is None: return True
    q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(21, 21), maxLevel=3)
    back, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, winSize=(21, 21), maxLevel=3)
    ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(p - back, axis=2)[:, 0] < 1.0)
    return ok.mean() < 0.25

def unbroken(name):
    """a passage must be one continuous view: keep the longest stretch between cuts and renumber it"""
    fs = sorted(glob.glob(f"work/v2/{name}/*.jpg")); g = [cv2.imread(f, 0) for f in fs]
    edges = [0] + [i for i in range(1, len(g)) if cut(g[i - 1], g[i])] + [len(g)]
    if len(edges) == 2: return
    a, b = max(zip(edges, edges[1:]), key=lambda s: s[1] - s[0])
    print(f"{name}: camera cuts at frames {edges[1:-1]}, keeping {a + 1}-{b}", flush=True)
    for i, f in enumerate(fs):
        if not a <= i < b: os.remove(f)
    for k, f in enumerate(fs[a:b]): os.rename(f, f"work/v2/{name}/{k + 1:04d}.jpg")
    for f in (f"work/v2/{name}_det.pkl", f"work/v3/{name}_M.pkl", f"work/v3/{name}_H.pkl"):
        if os.path.exists(f): os.remove(f)

def register(name):
    res = {m: reg_auto.run("syn2", name, m) for m in ("anchor", "auto")}
    best = max(res, key=lambda m: res[m][0])
    pickle.dump(res[best][1:], open(f"work/v3/{name}_H.pkl", "wb"))
    print(f"{name}: registration kept {best}, quality {res[best][0]:.3f}", flush=True)
    json.dump(dict(quality=res[best][0], mode=best), open(f"work/v3/{name}_quality.json", "w"))

if __name__ == "__main__":
    names = sys.argv[2:]; N = {}
    for n in names:
        frames(n, CFG["passages"][n]); unbroken(n); N[n] = len(glob.glob(f"work/v2/{n}/*.jpg"))
        if not os.path.exists(f"work/v2/{n}_det.pkl"): subprocess.run([sys.executable, "-B", "work/v2/det.py", n], check=True)
        reg_auto.RANGES[n] = (1, N[n])
        if not os.path.exists(f"work/v3/{n}_H.pkl"): register(n)
    track_auto.KITS = {int(k): v for k, v in match["kits"].items()}
    people = {n: track_auto.people(n, 1, N[n]) for n in names}
    if match.get("kits_from"):                                          # colours already learnt from this match
        C, teams = pickle.load(open(match["kits_from"], "rb"))["kits"]
    else:
        C, teams = track_auto.fit_kits(people)
    print("colour groups ->", [("team 0", "team 1", "other")[t] for t in teams], flush=True)
    ball, stock = YOLO(BALL), YOLO("models/yolo26x.pt")
    for n in names:
        fr = people[n]
        for rows in fr.values():
            for r in rows: r["p"] = track_auto.prob(r["f"], C, teams)
        tracks = track_auto.track(fr, 0, N[n] - 1)
        pickle.dump(dict(tracks=tracks, first=0, last=N[n] - 1, kits=(C, teams)), open(f"work/v3/{n}_tr.pkl", "wb"))
        ppl = prep_auto.build(n, 1, N[n]); direction, _ = prep_auto.attack_direction(ppl)
        P = ball_track.passage(ball, stock, dict(dir=n, play=(1, N[n]))); path = ball_track.best_path(P)
        named = holder.who_has_it(n, ppl, 0, N[n], P["cands"])
        R = events_auto.analyse(ppl, path, P["M"], 0, N[n], direction, named)
        pickle.dump(dict(match=sys.argv[1], n=N[n], ppl=ppl, direction=direction, path=path, M=P["M"], cands=P["cands"], result=R),
                    open(f"work/v3/{n}_auto.pkl", "wb"))
        counts = {}
        for e in R["events"]: counts[e["kind"]] = counts.get(e["kind"], 0) + 1
        print(f"{n}: {N[n]} frames, {len(tracks)} tracks, ball seen {100 * len(path) / N[n]:.0f}%, events",
              [(round(e['f'] / 25, 1), e['kind'], e['team']) for e in R["events"]], flush=True)
