"""Geometry check with no network: solve the camera from perfect line labels and compare with the registration that drew them."""
import sys, numpy as np, cv2
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3")
from reg_net import registrations, render, SIZE, SHOTS, XTYPE, YTYPE
from reg_solve import solve, error, lines_of
for shot in SHOTS:
    ref = registrations(shot); rows = []
    for i in sorted(ref)[::20]:
        lab = cv2.resize(render(ref[i]), SIZE, interpolation=cv2.INTER_NEAREST)
        rng = np.random.default_rng(0)
        nx = sum(len(lines_of(lab, c, rng)) for c in XTYPE); ny = sum(len(lines_of(lab, c, rng)) for c in YTYPE)
        s = solve(lab)
        rows.append((nx >= 2 and ny >= 2, None if s is None else error(s[1], ref[i])))
    err = [e for _, e in rows if e is not None]
    print(f"{shot}: enough lines in {sum(a for a, _ in rows)}/{len(rows)} frames, solved {len(err)}, within 1 m: {sum(e < 1 for e in err)}, median error {np.median(err) if err else float('nan'):.2f} m", flush=True)
