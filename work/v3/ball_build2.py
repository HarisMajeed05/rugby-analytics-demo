"""Add the reviewed round-two labels to the training set and rebuild the synthetic images from all good ball crops."""
import glob, os, shutil, re, sys
sys.path.insert(0, "work/v3")

def span(text):
    out = set()
    for part in text.split():
        a, _, b = part.partition("-"); out |= set(range(int(a), int(b or a) + 1))
    return out

# review of the 460 mined positives (contact sheets work/v3/rev2_*.jpg)
NOT_BALL = span("4-5 7-14 27-30 35-36 63-79 155 160-161 164 237-238 243-244 246-248 251-264 269-284 287-292 307 322-330 415-420 422-434")
UNSURE = span("6 32-34 80-83 88-107 122-127 133-136 239-242 245 285-286 387-388 400 421")

if __name__ == "__main__":
    pos = sorted(glob.glob("work/v3/data2/images/pos_*.jpg")); assert len(pos) == 460, len(pos)
    tags = sorted({re.search(r"_(v\ds\d+)_", f).group(1) for f in pos}); held = set(tags[5::8])
    for f in glob.glob("work/v3/data/*/*/m2*"): os.remove(f)
    count = {}
    def add(f, kind, label_text):
        tag = re.search(r"_(v\ds\d+)_", f).group(1); split = "val" if tag in held else "train"
        name = f"m2{kind}_" + os.path.basename(f)[4:-4]
        shutil.copy(f, f"work/v3/data/images/{split}/{name}.jpg"); open(f"work/v3/data/labels/{split}/{name}.txt", "w").write(label_text)
        count[(split, kind)] = count.get((split, kind), 0) + 1
    for n, f in enumerate(pos):
        if n in UNSURE: continue
        add(f, "hard" if n in NOT_BALL else "pos", "" if n in NOT_BALL else open(f.replace("images", "labels")[:-3] + "txt").read())
    for f in glob.glob("work/v3/data2/images/neg_*.jpg"): add(f, "neg", "")
    for f in glob.glob("work/v3/data/labels/*.cache"): os.remove(f)
    print("added", count)
    from ball_clean import build_synthetic
    build_synthetic(5000)
    for s in ("train", "val"):
        L = glob.glob(f"work/v3/data/labels/{s}/*.txt")
        print(s, len(L), "with a ball", sum(os.path.getsize(f) > 0 for f in L))
