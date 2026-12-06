"""Spike: gym-pybullet-drones, 4 Crazyflie CF2X drones, PID waypoints, downward camera on an orthophoto-textured plane.
Usage: python -I gpd_spike.py <ortho_texture.png> <out_dir> [duration_s] [cam_hz] [img_w] [img_h]
"""
import sys, os, time, json, hashlib
import numpy as np, pybullet as p
from PIL import Image
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import DroneModel, Physics

tex_path, out = sys.argv[1], sys.argv[2]
dur = float(sys.argv[3]) if len(sys.argv) > 3 else 60
cam_hz = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
IW = int(sys.argv[5]) if len(sys.argv) > 5 else 640
IH = int(sys.argv[6]) if len(sys.argv) > 6 else 480
os.makedirs(out, exist_ok=True)
N, ALT, SPEED = 4, 10.0, 3.0
init = np.array([[-3 + 2 * i, 0, 0.1] for i in range(N)])
env = CtrlAviary(drone_model=DroneModel.CF2X, num_drones=N, initial_xyzs=init, physics=Physics.PYB,
                 pyb_freq=240, ctrl_freq=48, gui=False, record=False, obstacles=False, user_debug_gui=False)
cid = env.CLIENT
# Textured ground quad: 96 m x 144 m (orthophoto downsampled), slightly above the default plane
Wm, Hm = 96.0, 144.0
v = [[-Wm / 2, -20, 0.01], [Wm / 2, -20, 0.01], [Wm / 2, Hm - 20, 0.01], [-Wm / 2, Hm - 20, 0.01]]
vis = p.createVisualShape(p.GEOM_MESH, vertices=v, indices=[0, 1, 2, 0, 2, 3], uvs=[[0, 1], [1, 1], [1, 0], [0, 0]],
                          normals=[[0, 0, 1]] * 4, physicsClientId=cid)
body = p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis, physicsClientId=cid)
tex = p.loadTexture(tex_path, physicsClientId=cid)
p.changeVisualShape(body, -1, textureUniqueId=tex, physicsClientId=cid)
ctrl = [DSLPIDControl(drone_model=DroneModel.CF2X) for _ in range(N)]
# Waypoints: scouts do a 2-lane lawnmower in their own strip, coordinator hovers higher
wps = []
for i in range(3):
    x = -30 + 30 * i
    wps.append([(x - 6, 5, ALT), (x - 6, 100, ALT), (x + 6, 100, ALT), (x + 6, 5, ALT)])
wps.append([(0, 50, ALT + 5)])
idx = [0] * N
carrot = init.copy(); carrot[:, 2] = 0.1
action = np.zeros((N, 4))
steps = int(dur * env.CTRL_FREQ)
cam_every = max(1, int(env.CTRL_FREQ / cam_hz))
proj = p.computeProjectionMatrixFOV(fov=55.0, aspect=IW / IH, nearVal=0.1, farVal=200.0)
t_cam, nimg, trace = 0.0, 0, []
t0 = time.perf_counter()
for k in range(steps):
    obs, _, _, _, _ = env.step(action)
    dt = env.CTRL_TIMESTEP
    for j in range(N):
        tgt = np.array(wps[j][min(idx[j], len(wps[j]) - 1)])
        d = tgt - carrot[j]; dist = np.linalg.norm(d)
        step = min(dist, SPEED * dt if carrot[j][2] > ALT - 0.5 else 2.0 * dt)
        if carrot[j][2] < ALT - 0.5 and j < 3:  # climb first
            d = np.array([0, 0, ALT - carrot[j][2]]); dist = np.linalg.norm(d); step = min(dist, 2.0 * dt)
        if dist > 1e-6:
            carrot[j] += d / dist * step
        if np.linalg.norm(obs[j][0:3] - tgt) < 0.5:
            idx[j] += 1
        action[j, :], _, _ = ctrl[j].computeControlFromState(control_timestep=dt, state=obs[j], target_pos=carrot[j])
    trace.append(np.concatenate([obs[j][0:3] for j in range(N)]))
    if k % cam_every == 0 and k > 0:
        tc = time.perf_counter()
        for j in range(3):
            pos = obs[j][0:3]
            view = p.computeViewMatrix(cameraEyePosition=pos - [0, 0, 0.05], cameraTargetPosition=pos - [0, 0, 10],
                                       cameraUpVector=[0, 1, 0], physicsClientId=cid)
            w, h, rgb, _, _ = p.getCameraImage(IW, IH, viewMatrix=view, projectionMatrix=proj, renderer=p.ER_TINY_RENDERER,
                                               flags=p.ER_NO_SEGMENTATION_MASK, physicsClientId=cid)
            nimg += 1
            if nimg <= 6 or abs(k * dt - 20) < 1e-6 or abs(k * dt - 40) < 1e-6:
                Image.fromarray(np.reshape(rgb, (h, w, 4))[..., :3].astype(np.uint8)).save(os.path.join(out, f"gpd_scout{j}_t{k * dt:06.2f}.png"))
        t_cam += time.perf_counter() - tc
wall = time.perf_counter() - t0
tr = np.array(trace)
res = dict(sim_s=dur, wall_s=round(wall, 2), rtf=round(dur / wall, 2), images=nimg, cam_ms=round(1000 * t_cam / max(nimg, 1), 1),
           rtf_without_cam=round(dur / (wall - t_cam), 2), img=[IW, IH], final_pos=tr[-1].round(2).tolist(), wp_idx=idx,
           trace_sha256=hashlib.sha256(tr.round(9).tobytes()).hexdigest())
np.save(os.path.join(out, "trace.npy"), tr)
print(json.dumps(res))
env.close()
