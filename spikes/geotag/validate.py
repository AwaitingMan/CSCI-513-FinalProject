"""Cross-checks of geotag_core against OpenCV, cameratransform, pyproj; replicate PX4 SITL GPS noise."""
import numpy as np, cv2, cameratransform as ct, pyproj
from scipy.spatial.transform import Rotation as Rot
from geotag_core import Intrinsics, pixel_to_ground, ground_to_pixel, R_world_cam

rng = np.random.default_rng(0)
I = Intrinsics()
print(f"f_px={I.f_px:.1f}  HFOV={np.degrees(2*np.arctan(I.width/2/I.f_px)):.2f} deg  "
      f"VFOV={np.degrees(2*np.arctan(I.height/2/I.f_px)):.2f} deg")
for h in (20, 40, 60, 80):
    w, hh = I.footprint(h)
    print(f"h={h:3d} m  GSD={100*I.gsd(h):.2f} cm/px  footprint={w:.1f} x {hh:.1f} m")

# 1) round trip pixel -> ground -> pixel with random poses
N = 2000
uv = np.c_[rng.uniform(0, I.width, N), rng.uniform(0, I.height, N)]
C = np.c_[rng.uniform(-50, 50, N), rng.uniform(-50, 50, N), rng.uniform(20, 80, N)]
r, p, y = np.radians(rng.normal(0, 5, N)), np.radians(rng.normal(0, 5, N)), rng.uniform(-np.pi, np.pi, N)
G = pixel_to_ground(uv, C, r, p, y, I)
uv2, ok = ground_to_pixel(np.c_[G, np.zeros(N)], C, r, p, y, I)
print("roundtrip max pixel err:", np.abs(uv2 - uv).max(), " all in view:", ok.all())

# 2) OpenCV projectPoints vs our forward projection
errs = []
for i in range(200):
    R_wc = R_world_cam(r[i], p[i], y[i])
    R_cw = R_wc.T
    rvec, _ = cv2.Rodrigues(R_cw)
    tvec = -R_cw @ C[i]
    pts, _ = cv2.projectPoints(np.r_[G[i], 0.0][None, None, :], rvec, tvec, I.K, None)
    errs.append(np.abs(pts.ravel() - uv[i]).max())
print("OpenCV projectPoints max pixel diff:", max(errs))

# 3) cameratransform spaceFromImage vs our back-projection (independent implementation)
maxd = 0
for trial in range(50):
    tilt, croll, head = rng.uniform(0, 10), rng.uniform(-10, 10), rng.uniform(0, 360)
    h, px, py = rng.uniform(20, 80), rng.uniform(-30, 30), rng.uniform(-30, 30)
    cam = ct.Camera(ct.RectilinearProjection(focallength_px=I.f_px, image=(I.width, I.height)),
                    ct.SpatialOrientation(elevation_m=h, tilt_deg=tilt, roll_deg=croll,
                                          heading_deg=head, pos_x_m=px, pos_y_m=py))
    R_ct = cam.orientation.R                         # world -> ct camera frame (looks along -z, y up)
    R_wc = (np.diag([1, -1, -1]) @ R_ct).T           # -> OpenCV optical frame -> camera-to-world
    e = Rot.from_matrix(R_wc @ np.linalg.inv(np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1.0]]))).as_euler("ZYX")
    q = np.c_[rng.uniform(0, I.width, 20), rng.uniform(0, I.height, 20)]
    ours = pixel_to_ground(q, [px, py, h], e[2], e[1], e[0], I)
    theirs = cam.spaceFromImage(q, Z=0)[:, :2]
    maxd = max(maxd, np.nanmax(np.abs(ours - theirs)))
print("cameratransform spaceFromImage max ground diff (m):", maxd)

# 4) pyproj: lat/lon/h <-> local ENU (topocentric) and round trip
lat0, lon0, h0 = 34.0224, -118.2851, 60.0   # arbitrary origin (USC campus area)
to_enu = pyproj.Transformer.from_pipeline(
    f"+proj=pipeline +step +proj=cart +ellps=WGS84 +step +proj=topocentric +ellps=WGS84 "
    f"+lat_0={lat0} +lon_0={lon0} +h_0={h0}")
lon, lat, hh = lon0 + 0.002, lat0 + 0.001, h0
e_, n_, u_ = to_enu.transform(lon, lat, hh)
lo2, la2, h2 = to_enu.transform(e_, n_, u_, direction="INVERSE")
print(f"pyproj ENU of (+0.001 lat, +0.002 lon): E={e_:.3f} N={n_:.3f} U={u_:.4f};"
      f" roundtrip dlat={abs(la2-lat):.2e} dlon={abs(lo2-lon):.2e}")
print(f"pyproj {pyproj.__version__}, cameratransform {ct.__version__ if hasattr(ct,'__version__') else '?'}, cv2 {cv2.__version__}")

# 5) replicate PX4 SITL gazebo GPS bias process (gazebo_gps_plugin.cpp, defaults from header)
dt, rw, tau = 1 / 5.0, 2.0, 60.0
b = np.zeros((4000, 2)); steps = 30000
x = np.zeros((4000, 2)); hist = []
for k in range(steps):
    w = rw * np.sqrt(dt) * rng.standard_normal((4000, 2))
    x = x + w * dt - x / tau
    if k in (steps - 1 - 50, steps - 1): hist.append(x.copy())
sd = x.std(axis=0)
rho = np.corrcoef(hist[0][:, 0], hist[1][:, 0])[0, 1]
print(f"PX4-SITL GPS bias: stationary std per axis = {sd.round(3)} m; corr at 10 s lag = {rho:.3f}"
      f" (=> e-folding ~{-10/np.log(rho):.1f} s; theory 60 steps*dt = {60*dt:.0f} s)")
