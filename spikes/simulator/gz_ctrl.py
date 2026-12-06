"""Waypoint controller + camera grabber for the Gazebo spike (runs alongside `gz sim -s`).
Usage: python gz_ctrl.py <out_dir> <wall_timeout_s>
"""
import sys, os, time, threading, json
import numpy as np
from gz.transport13 import Node
from gz.msgs10.odometry_pb2 import Odometry
from gz.msgs10.twist_pb2 import Twist
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.image_pb2 import Image
from gz.msgs10.world_stats_pb2 import WorldStatistics

out, timeout = sys.argv[1], float(sys.argv[2])
os.makedirs(out, exist_ok=True)
names = ["scout0", "scout1", "scout2", "coord"]
ALT = 10.0
wps = {n: [(x - 4, 10, ALT), (x - 4, 40, ALT), (x + 4, 40, ALT)] for n, x in zip(names[:3], (-20, 0, 20))}
wps["coord"] = [(0, 20, ALT + 5)]
state = {n: None for n in names}
idx = {n: 0 for n in names}
lock = threading.Lock()
saved = {n: 0 for n in names[:3]}
img_count = {n: 0 for n in names[:3]}
stats = {"sim": 0.0, "real": 0.0, "rtf": 0.0}
node = Node()


def odom_cb_factory(n):
    def cb(msg):
        with lock:
            q = msg.pose.orientation
            yaw = np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            state[n] = np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z, yaw])
    return cb


def img_cb_factory(n):
    def cb(msg):
        img_count[n] += 1
        if saved[n] < 4 and state[n] is not None and state[n][2] > ALT - 1:
            a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
            with open(os.path.join(out, f"gz_{n}_{saved[n]}.ppm"), "wb") as f:
                f.write(b"P6 %d %d 255\n" % (msg.width, msg.height)); f.write(a.tobytes())
            saved[n] += 1
    return cb


def stats_cb(msg):
    stats["sim"] = msg.sim_time.sec + msg.sim_time.nsec * 1e-9
    stats["real"] = msg.real_time.sec + msg.real_time.nsec * 1e-9
    stats["rtf"] = msg.real_time_factor


for n in names:
    node.subscribe(Odometry, f"/model/{n}/odometry", odom_cb_factory(n))
for n in names[:3]:
    node.subscribe(Image, f"/{n}/down_cam", img_cb_factory(n))
node.subscribe(WorldStatistics, "/world/sar/stats", stats_cb)
pubs = {n: node.advertise(f"/{n}/cmd_vel", Twist) for n in names}
ens = {n: node.advertise(f"/{n}/enable", Boolean) for n in names}
time.sleep(1.0)
t0 = time.time()
while time.time() - t0 < timeout:
    for n in names:
        b = Boolean(); b.data = True; ens[n].publish(b)
        with lock:
            p = state[n]
        if p is None:
            continue
        tgt = np.array(wps[n][min(idx[n], len(wps[n]) - 1)])
        e = tgt - p[:3]
        if np.linalg.norm(e) < 0.7 and idx[n] < len(wps[n]):
            idx[n] += 1
        v = np.clip(0.8 * e, -3, 3)
        c, s = np.cos(p[3]), np.sin(p[3])  # world -> body frame (twist is body-frame)
        v = np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]])
        tw = Twist(); tw.linear.x, tw.linear.y, tw.linear.z = float(v[0]), float(v[1]), float(v[2])
        pubs[n].publish(tw)
    time.sleep(0.02)
print(json.dumps(dict(stats=stats, idx=idx, imgs_received=img_count, saved=saved,
                      pos={n: (state[n][:3].round(2).tolist() if state[n] is not None else None) for n in names})))
