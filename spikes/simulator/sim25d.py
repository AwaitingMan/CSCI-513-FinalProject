"""Spike: lightweight 2.5D kinematic multi-drone sim with a rendered downward camera.

Ground = real post-disaster orthophoto (LINZ Hawke's Bay Cyclone Gabrielle 2023, 0.1 m/px, CC BY 4.0).
Victims = real aerial person crops (RGBA) composited at known world positions in camera space.
Camera image = exact plane-induced homography of the orthophoto (pinhole, with attitude tilt) + sprites.

Usage: python -I sim25d.py <ortho.tiff> <crops_dir> <out_dir> [--seed N] [--duration S] [--cam-hz F] [--no-frames]
"""
import argparse, glob, hashlib, json, os, time
import numpy as np, cv2, tifffile

G = 9.81


class World:
    def __init__(self, ortho_path, crops_dir, gsd=0.1, n_victims=12, seed=0):
        a = tifffile.imread(ortho_path, key=0)[..., :3]  # full-res RGB
        self.ortho = np.ascontiguousarray(a[..., ::-1])  # BGR for OpenCV
        self.gsd = gsd
        self.Hpx, self.Wpx = self.ortho.shape[:2]
        self.Wm, self.Hm = self.Wpx * gsd, self.Hpx * gsd
        # world (x east, y north, metres) -> ortho pixel
        self.A = np.array([[1 / gsd, 0, 0], [0, -1 / gsd, self.Hm / gsd], [0, 0, 1]])
        self.sprites = [cv2.imread(f, cv2.IMREAD_UNCHANGED) for f in sorted(glob.glob(os.path.join(crops_dir, "*.png")))]
        rng = np.random.default_rng(seed)
        # Victims only where the orthophoto has data (alpha>0) and inside a margin
        self.victims = []
        while len(self.victims) < n_victims:
            x, y = rng.uniform(20, self.Wm - 20), rng.uniform(20, self.Hm - 20)
            c, r = int(x / gsd), int((self.Hm - y) / gsd)
            if self.ortho[r, c].sum() == 0:
                continue
            self.victims.append(dict(id=len(self.victims), x=float(x), y=float(y), yaw=float(rng.uniform(0, 2 * np.pi)),
                                     sprite=int(rng.integers(len(self.sprites))), length_m=float(rng.uniform(1.5, 1.8))))


class Camera:
    def __init__(self, w=1280, h=960, hfov_deg=70.0):
        self.w, self.h = w, h
        f = (w / 2) / np.tan(np.radians(hfov_deg) / 2)
        self.K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])

    @staticmethod
    def R_world_cam(yaw, roll, pitch):
        fwd = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        right = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
        z = np.array([0, 0, -1.0])
        x = right
        y = np.cross(z, x)
        R = np.stack([x, y, z], axis=1)  # columns = camera axes in world (nadir camera)
        # small body tilt: pitch about body-right axis, roll about body-forward axis
        def rot(axis, ang):
            axis = axis / np.linalg.norm(axis)
            Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            return np.eye(3) + np.sin(ang) * Kx + (1 - np.cos(ang)) * Kx @ Kx
        return rot(right, pitch) @ rot(fwd, roll) @ R

    def ground_homography(self, pos, R_wc):
        """H maps world ground plane (x, y, 1) -> image pixel (u, v, 1)."""
        Rcw = R_wc.T
        t = -Rcw @ pos
        return self.K @ np.column_stack([Rcw[:, 0], Rcw[:, 1], t])


def render(world, cam, pos, yaw, roll, pitch, rng, noise=True):
    R_wc = Camera.R_world_cam(yaw, roll, pitch)
    H = cam.ground_homography(pos, R_wc)
    M = world.A @ np.linalg.inv(H)  # image px -> ortho px
    img = cv2.warpPerspective(world.ortho, M, (cam.w, cam.h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT)
    gt = []
    for v in world.victims:
        p = H @ np.array([v["x"], v["y"], 1.0])
        u, w_ = p[0] / p[2], p[1] / p[2]
        if not (-60 < u < cam.w + 60 and -60 < w_ < cam.h + 60):
            continue
        spr = world.sprites[v["sprite"]]
        sh, sw = spr.shape[:2]
        L = v["length_m"]; Wd = L * sw / sh
        ax = np.array([np.cos(v["yaw"]), np.sin(v["yaw"])]); pr = np.array([-ax[1], ax[0]])
        c = np.array([v["x"], v["y"]])
        # sprite top (head) along +ax, bottom along -ax
        corners_w = [c + ax * L / 2 - pr * Wd / 2, c + ax * L / 2 + pr * Wd / 2, c - ax * L / 2 + pr * Wd / 2, c - ax * L / 2 - pr * Wd / 2]
        cw = np.array([H @ np.array([q[0], q[1], 1.0]) for q in corners_w]); cw = cw[:, :2] / cw[:, 2:]
        x0, y0 = np.floor(cw.min(0)).astype(int) - 1; x1, y1 = np.ceil(cw.max(0)).astype(int) + 1
        X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x1, cam.w), min(y1, cam.h)
        if X1 <= X0 or Y1 <= Y0:
            continue
        src = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])
        P = cv2.getPerspectiveTransform(src, np.float32(cw - [X0, Y0]))
        patch = cv2.warpPerspective(spr, P, (X1 - X0, Y1 - Y0), flags=cv2.INTER_AREA)
        al = patch[..., 3:4].astype(np.float32) / 255.0
        roi = img[Y0:Y1, X0:X1].astype(np.float32)
        img[Y0:Y1, X0:X1] = (patch[..., :3] * al + roi * (1 - al)).astype(np.uint8)
        gt.append(dict(id=v["id"], bbox=[int(X0), int(Y0), int(X1), int(Y1)], center_px=[float(u), float(w_)]))
    if noise:  # simple sensor model: slight blur + Gaussian read noise
        img = cv2.GaussianBlur(img, (3, 3), 0.6)
        cv2.setRNGSeed(int(rng.integers(2**31)))  # seeded from the run RNG -> deterministic
        nz = np.empty(img.shape, np.int16); cv2.randn(nz, 0, 2.0)
        img = cv2.add(img.astype(np.int16), nz, dtype=cv2.CV_8U)
    return img, gt


def lawnmower(x0, x1, y0, y1, spacing, z):
    wps, flip = [], False
    for x in np.arange(x0 + spacing / 2, x1, spacing):
        ys = (y1 - spacing / 2, y0 + spacing / 2) if flip else (y0 + spacing / 2, y1 - spacing / 2)
        wps += [(x, ys[0], z), (x, ys[1], z)]; flip = not flip
    return wps


def run(args):
    if os.environ.get('CV_THREADS'):
        cv2.setNumThreads(int(os.environ['CV_THREADS']))
    t_load = time.perf_counter()
    world = World(args.ortho, args.crops, n_victims=args.victims, seed=args.seed)
    cam = Camera()
    t_load = time.perf_counter() - t_load
    rng = np.random.default_rng(args.seed)
    n = 4  # 0..2 scouts, 3 coordinator
    alt, footprint = 40.0, 2 * 40.0 * np.tan(np.radians(35))
    third = world.Wm / 3
    plans = [lawnmower(i * third, (i + 1) * third, 0, world.Hm, footprint * 0.8, alt) for i in range(3)]
    plans.append([(world.Wm / 2, world.Hm / 2, 60.0)])
    pos = np.array([[world.Wm / 2 - 6 + 4 * i, 5.0, 0.0] for i in range(n)])
    vel = np.zeros((n, 3)); acc = np.zeros((n, 3)); yaw = np.full(n, np.pi / 2)
    wp_idx = np.zeros(n, int)
    vmax, amax, dt = 8.0, 4.0, args.dt
    wind = np.zeros((n, 3))
    trace, frames_meta, nframes, t_render = [], [], 0, 0.0
    steps = int(args.duration / dt); cam_every = max(1, int(round(1.0 / (args.cam_hz * dt))))
    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    for k in range(steps):
        t = k * dt
        tgt = np.array([plans[i][min(wp_idx[i], len(plans[i]) - 1)] for i in range(n)])
        if t < 3.0:
            tgt = np.column_stack([pos[:, :2], np.full(n, alt)])  # vertical take-off
        err = tgt - pos
        dist = np.linalg.norm(err, axis=1)
        for i in range(n):
            if dist[i] < 1.0 and t >= 3.0:
                wp_idx[i] = min(wp_idx[i] + 1, len(plans[i]))
        sp = np.minimum(vmax, 0.8 * dist)[:, None]
        v_des = np.where(dist[:, None] > 1e-6, err / np.maximum(dist[:, None], 1e-6) * sp, 0)
        a_cmd = (v_des - vel) / 0.6
        an = np.linalg.norm(a_cmd, axis=1, keepdims=True)
        a_cmd = np.where(an > amax, a_cmd / an * amax, a_cmd)
        wind += (-wind / 5.0) * dt + 0.3 * np.sqrt(dt) * rng.standard_normal((n, 3)) * [1, 1, 0.2]  # OU gust accel
        acc = a_cmd + wind
        vel += acc * dt
        pos += vel * dt
        pos[:, 2] = np.maximum(pos[:, 2], 0)
        hv = np.linalg.norm(vel[:, :2], axis=1)
        yaw = np.where(hv > 0.5, np.arctan2(vel[:, 1], vel[:, 0]), yaw)
        trace.append(np.concatenate([[t], pos.ravel(), vel.ravel()]))
        if not args.no_frames and k % cam_every == 0 and t >= 5.0:
            for i in range(3):
                # attitude from acceleration (small-angle quadrotor tilt), heading-relative
                ab = acc[i]; c, s = np.cos(yaw[i]), np.sin(yaw[i])
                a_fwd, a_left = c * ab[0] + s * ab[1], -s * ab[0] + c * ab[1]
                pitch, roll = np.arctan2(a_fwd, G), np.arctan2(-a_left, G)
                tr = time.perf_counter()
                img, gt = render(world, cam, pos[i].copy(), yaw[i], roll, pitch, rng)
                t_render += time.perf_counter() - tr
                nframes += 1
                name = f"scout{i}_t{t:07.2f}.png"
                if args.save_all or (nframes <= 3 * 4) or any(True for _ in gt):
                    if args.save_all or nframes <= 12 or len(frames_meta) < 40:
                        cv2.imwrite(os.path.join(args.out, name), img)
                frames_meta.append(dict(scout=i, t=round(t, 3), pose=[*pos[i].round(4).tolist(), float(yaw[i]), float(roll), float(pitch)], gt=gt))
    wall = time.perf_counter() - t0
    tr = np.array(trace)
    h = hashlib.sha256(tr.round(9).tobytes()).hexdigest()
    summary = dict(seed=args.seed, sim_seconds=args.duration, dt=dt, wall_s=round(wall, 3), load_s=round(t_load, 3),
                   rtf=round(args.duration / wall, 1), frames=nframes, render_ms_per_frame=round(1000 * t_render / max(nframes, 1), 2),
                   trace_sha256=h, victims=len(world.victims), frames_with_victims=sum(1 for f in frames_meta if f["gt"]),
                   waypoints_done=wp_idx.tolist(), waypoints_total=[len(p) for p in plans])
    np.save(os.path.join(args.out, "trace.npy"), tr)
    json.dump(dict(summary=summary, victims=world.victims, frames=frames_meta), open(os.path.join(args.out, "run.json"), "w"))
    if args.overview:
        overview(world, tr, frames_meta, cam, os.path.join(args.out, "overview.png"))
    print(json.dumps(summary))
    return summary


def overview(world, tr, frames_meta, cam, path):
    s = 0.125  # downscale
    img = cv2.resize(world.ortho, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    def px(x, y):
        return int(x / world.gsd * s), int((world.Hm - y) / world.gsd * s)
    cols = [(0, 140, 255), (255, 200, 0), (80, 255, 80), (255, 0, 255)]
    for f in frames_meta[::6]:  # camera footprints
        x, y, z, yaw, roll, pitch = f["pose"]
        H = cam.ground_homography(np.array([x, y, z]), Camera.R_world_cam(yaw, roll, pitch))
        Hi = np.linalg.inv(H)
        cs = np.array([Hi @ np.array([u, v, 1.0]) for u, v in [(0, 0), (cam.w, 0), (cam.w, cam.h), (0, cam.h)]]); cs = cs[:, :2] / cs[:, 2:]
        cv2.polylines(img, [np.array([px(*q) for q in cs], np.int32)], True, cols[f["scout"]], 1)
    for i in range(4):
        pts = np.array([px(tr[k, 1 + 3 * i], tr[k, 2 + 3 * i]) for k in range(0, len(tr), 10)], np.int32)
        cv2.polylines(img, [pts], False, cols[i], 2)
        cv2.circle(img, tuple(pts[-1]), 6, cols[i], -1)
    for v in world.victims:
        cv2.drawMarker(img, px(v["x"], v["y"]), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 12, 2)
    cv2.putText(img, "2.5D sim overview: 3 scouts + coordinator (magenta), red X = victims (GT)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.imwrite(path, img)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ortho"); ap.add_argument("crops"); ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--duration", type=float, default=600)
    ap.add_argument("--dt", type=float, default=0.05); ap.add_argument("--cam-hz", type=float, default=1.0)
    ap.add_argument("--victims", type=int, default=25)
    ap.add_argument("--no-frames", action="store_true"); ap.add_argument("--save-all", action="store_true")
    ap.add_argument("--overview", action="store_true")
    run(ap.parse_args())
