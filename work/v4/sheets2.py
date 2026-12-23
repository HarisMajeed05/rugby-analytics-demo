"""Second labelling round: the same carriers over a longer stretch, to get the frames where the ball is tucked out of sight."""
# the .pkl files read here are this pipeline's own intermediate outputs
import os, pickle, numpy as np, cv2
MINE = "work/v4/mine"
S = pickle.load(open("work/v4/stretches.pkl", "rb"))
spans, order = {}, []
for line in open("work/v4/labels.txt"):
    if line.startswith("#") or not line.strip(): continue
    sheet, row, marks = line.split(); s = S[int(sheet) * 10 + int(row)]
    held = [r["t"] for r, m in zip(s["rows"], marks) if m == "y"]
    if len(held) < 2: continue
    key = (s["shot"], s["track"])
    if key not in spans: spans[key] = [min(held), max(held)]; order.append(key)
    else: spans[key] = [min(spans[key][0], min(held)), max(spans[key][1], max(held))]
rows = []
for shot, track in order:
    a, b = spans[shot, track]
    T = [r for r in pickle.load(open(f"{MINE}/{shot}.pkl", "rb")) if r["track"] == track and a - 20 <= r["t"] <= b + 20]
    pick = sorted({int(round(i)) for i in np.linspace(0, len(T) - 1, min(16, len(T)))})
    rows.append(dict(shot=shot, track=track, rows=[T[i] for i in pick]))
pickle.dump(rows, open("work/v4/stretches2.pkl", "wb"))
os.makedirs("work/v4/sheets2", exist_ok=True)
for k in range(0, len(rows), 7):
    img = np.zeros((7 * 2 * 160, 40 + 8 * 160, 3), np.uint8)
    for y, s in enumerate(rows[k:k + 7]):
        cv2.putText(img, str(y), (12, y * 320 + 160), 0, 0.9, (0, 255, 255), 2)
        for x, r in enumerate(s["rows"]):
            c = cv2.resize(cv2.imread(f"{MINE}/crops/{r['name']}.jpg"), (160, 160), interpolation=cv2.INTER_AREA)
            cv2.putText(c, str(x), (3, 14), 0, 0.45, (0, 255, 255), 1)
            img[y * 320 + (x // 8) * 160:y * 320 + (x // 8) * 160 + 160, 40 + (x % 8) * 160:200 + (x % 8) * 160] = c
        img[y * 320:y * 320 + 3] = (0, 255, 255)
    cv2.imwrite(f"work/v4/sheets2/{k // 7:02d}.jpg", img)
print(len(rows), "carrier stretches,", (len(rows) + 6) // 7, "sheets")
