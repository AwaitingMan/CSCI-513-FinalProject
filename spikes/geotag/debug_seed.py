import numpy as np, fusion_sim as F
from noise_profiles import PROFILES
prof = PROFILES["consumer_ahrs"]
calib = F.calibrate(prof, range(0, 20))
for sd in range(20, 50):
    v, d, scouts, coord, _ = F.run_seed(sd, prof, calib, confirm=False)
    rep = [tr for tr in coord.tracks if coord.conf(tr) >= F.REPORT]
    r = F.score([t["x"] for t in rep], v)
    if r[0] < 0.9:
        print("seed", sd, "recall", r[0], "fvr", round(r[1], 3), "n_rep", len(rep))
        for j, p in enumerate(v):
            near = sorted(coord.tracks, key=lambda t: np.linalg.norm(t["x"] - p))[0]
            dist = np.linalg.norm(near["x"] - p)
            nn = min(np.linalg.norm(p - q) for k, q in enumerate(v) if k != j)
            print(f"  victim {j}: nearest track {dist:.2f} m conf {coord.conf(near):.2f} looks {len(near['looks'])} truths {near['truths'][:4]} nn-victim {nn:.1f} m")
        break
