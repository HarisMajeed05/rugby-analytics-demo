"""Contact sheets of a passage with the named carrier boxed, to check the answer by eye. usage: verify.py <passage>..."""
# the .pkl files read here are this pipeline's own intermediate outputs
import sys, glob, pickle, numpy as np, cv2
sys.path.insert(0, "work/v4"); import holder
for n in sys.argv[1:]:
    D = pickle.load(open(f"work/v3/{n}_auto.pkl", "rb")); fs = sorted(glob.glob(f"work/v2/{n}/*.jpg"))
    named = holder.who_has_it(n, D["ppl"], 0, D["n"], D["cands"]); ts = list(range(0, D["n"], 8))
    for k in range(0, len(ts), 15):
        img = np.zeros((5 * 360, 3 * 640, 3), np.uint8)
        for i, t in enumerate(ts[k:k + 15]):
            im = cv2.imread(fs[t])
            p = next((q for q in D["ppl"][t] if q["track"] == named[t]), None) if named[t] is not None else None
            if p is not None and p["box"] is not None:
                x1, y1, x2, y2 = (int(v) for v in p["box"]); cv2.rectangle(im, (x1, y1), (x2, y2), (0, 0, 255), 6)
            im = cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA)
            cv2.putText(im, str(t), (6, 22), 0, 0.7, (0, 255, 255), 2)
            img[i // 3 * 360:i // 3 * 360 + 360, i % 3 * 640:i % 3 * 640 + 640] = im
        cv2.imwrite(f"work/v4/verify_{n}_{k // 15}.jpg", img)
    print(n, D["n"], "frames", (len(ts) + 14) // 15, "sheets; named on", sum(x is not None for x in named), "frames")
