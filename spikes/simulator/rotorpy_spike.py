"""Spike: RotorPy (pure-Python quadrotor dynamics + SE3 controller) for 4 drones, waypoint carrots.
Usage: python -I rotorpy_spike.py [duration_s] [rate_hz]
"""
import sys, time, json, hashlib
import numpy as np
from rotorpy.vehicles.multirotor import Multirotor
from rotorpy.vehicles.hummingbird_params import quad_params
from rotorpy.controllers.quadrotor_control import SE3Control

dur = float(sys.argv[1]) if len(sys.argv) > 1 else 120
rate = float(sys.argv[2]) if len(sys.argv) > 2 else 100
dt = 1 / rate
N, ALT, SPEED = 4, 40.0, 6.0
wps = [[(x, 0, ALT), (x, 200, ALT), (x + 30, 200, ALT), (x + 30, 0, ALT)] for x in (-100, 0, 100)] + [[(0, 100, 60)]]
veh = [Multirotor(quad_params) for _ in range(N)]
ctl = [SE3Control(quad_params) for _ in range(N)]
st = []
for i in range(N):
    s = {k: np.array(v, float) for k, v in veh[i].initial_state.items()}
    s['x'] = np.array([-6 + 4 * i, -10, 0.0]); st.append(s)
carrot = [s['x'].copy() for s in st]; idx = [0] * N
trace = []
t0 = time.perf_counter()
for k in range(int(dur * rate)):
    t = k * dt
    for i in range(N):
        tgt = np.array(wps[i][min(idx[i], len(wps[i]) - 1)])
        if carrot[i][2] < ALT - 0.5 and i < 3:
            tgt = np.array([carrot[i][0], carrot[i][1], ALT])
        d = tgt - carrot[i]; dist = np.linalg.norm(d)
        v = d / dist * min(SPEED, dist / dt) if dist > 1e-9 else np.zeros(3)
        carrot[i] = carrot[i] + v * dt
        if np.linalg.norm(st[i]['x'] - tgt) < 1.0:
            idx[i] += 1
        flat = {'x': carrot[i], 'x_dot': v, 'x_ddot': np.zeros(3), 'x_dddot': np.zeros(3), 'x_ddddot': np.zeros(3), 'yaw': 0.0, 'yaw_dot': 0.0, 'yaw_ddot': 0.0}
        u = ctl[i].update(t, st[i], flat)
        st[i] = veh[i].step(st[i], u, dt)
    trace.append(np.concatenate([s['x'] for s in st]))
wall = time.perf_counter() - t0
tr = np.array(trace)
print(json.dumps(dict(sim_s=dur, rate_hz=rate, wall_s=round(wall, 2), rtf=round(dur / wall, 2), wp_idx=idx,
                      final=tr[-1].round(1).tolist(), sha=hashlib.sha256(tr.round(9).tobytes()).hexdigest()[:16])))
