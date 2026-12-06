"""2.5D point-mass kinematics for the fleet (port of the spike's dynamics, vectorised over drones).

Each drone tracks a desired velocity with a first-order lag (tau 0.6 s), |a_cmd| <= a_max, |v_des| <= v_max,
vertical speed <= 4 m/s (assumed), plus Ornstein-Uhlenbeck wind-gust acceleration (spike values: mean-reversion
time 5 s, intensity 0.3 m/s^2/sqrt(s), vertical 0.2x; stationary std about 0.47 m/s^2 horizontal; per drone,
independent: an assumption). Integration: semi-implicit Euler at dt = 0.05 s, so positions are piecewise linear
between physics steps (the trace logger's closest-approach maths relies on this).

The waypoint follower steers on the drone's ESTIMATED position (GNSS + baro), as a real autopilot does, so the
true track carries the time-correlated GNSS error. Planners need an NFZ margin for this.

Attitude: yaw follows the horizontal velocity heading (rate limited to 90 deg/s, assumed) when moving faster than
0.5 m/s; roll and pitch are the small-angle quadrotor tilt needed for the total acceleration.
"""
from __future__ import annotations

import math

import numpy as np

G = 9.81
TAU_V = 0.6
VZ_MAX = 4.0
YAW_RATE_MAX = np.radians(90.0)
WIND_TAU_S = 5.0
WIND_SIGMA = 0.3
WIND_VERT = 0.2
WP_RADIUS_M = 1.0
LAND_SPEED = 1.5         # normal landing descent (assumed)
DEAD_LAND_SPEED = 2.0    # failed scout's automatic emergency landing descent (assumed; decision 2: it lands)
AIRBORNE_Z = 0.3

# flight modes
GROUND, FLYING, LANDING, LANDED, DEAD_LANDING, DEAD_LANDED, DRIFT = range(7)
MODE_NAMES = ["GROUND", "FLYING", "LANDING", "LANDED", "DEAD_LANDING", "DEAD_LANDED", "DRIFT"]


class Fleet:
    def __init__(self, ids, launch: dict, v_max: float, a_max: float, wind_rng: np.random.Generator):
        self.ids = list(ids)
        n = len(self.ids)
        self.pos = np.array([launch[i] for i in self.ids], float)
        self.vel = np.zeros((n, 3))
        self.acc = np.zeros((n, 3))
        self.yaw = np.full(n, np.pi / 2)
        self.roll = np.zeros(n)
        self.pitch = np.zeros(n)
        self.wind = np.zeros((n, 3))
        self.mode = np.full(n, GROUND, int)
        self.hold = self.pos.copy()                   # hover / hold target (estimated frame)
        self.waypoints: list[list] = [[] for _ in range(n)]
        self.wp_idx = np.zeros(n, int)                # index of the waypoint currently being flown to
        self.v_override: list = [None] * n
        self.v_max, self.a_max = float(v_max), float(a_max)
        self.rng = wind_rng

    # ------------------------------------------------------------------ commands
    def set_waypoints(self, i: int, wps) -> None:
        self.waypoints[i] = [tuple(float(c) for c in w) for w in wps]
        self.wp_idx[i] = 0
        if self.mode[i] in (GROUND, LANDED) and self.waypoints[i]:
            self.mode[i] = FLYING
        elif self.mode[i] == LANDING and self.waypoints[i]:
            self.mode[i] = FLYING

    def land(self, i: int) -> None:
        if self.mode[i] == FLYING:
            self.mode[i] = LANDING

    def kill(self, i: int, silent_drift: bool) -> None:
        if silent_drift:
            if self.mode[i] in (FLYING, LANDING):
                self.mode[i] = DRIFT
        else:
            self.mode[i] = DEAD_LANDING if self.pos[i, 2] > AIRBORNE_Z else DEAD_LANDED
            self.waypoints[i] = []
            self.v_override[i] = None

    def airborne(self) -> np.ndarray:
        return self.pos[:, 2] > AIRBORNE_Z

    # ------------------------------------------------------------------ physics
    def step(self, dt: float, est_pos: np.ndarray) -> None:
        n = len(self.ids)
        v_des = np.zeros((n, 3))
        for i in range(n):
            m = self.mode[i]
            if m in (GROUND, LANDED, DEAD_LANDED):
                continue
            if m in (LANDING, DEAD_LANDING):
                v_des[i] = (0.0, 0.0, -(LAND_SPEED if m == LANDING else DEAD_LAND_SPEED))
                continue
            if self.v_override[i] is not None and m == FLYING:
                v_des[i] = self.v_override[i]
                continue
            wps = self.waypoints[i]
            k = int(self.wp_idx[i])
            ex, ey, ez = (float(v) for v in est_pos[i])
            while k < len(wps):
                w = wps[k]
                if math.sqrt((w[0] - ex) ** 2 + (w[1] - ey) ** 2 + (w[2] - ez) ** 2) < WP_RADIUS_M:
                    k += 1
                    self.hold[i] = w
                else:
                    break
            self.wp_idx[i] = k
            tx, ty, tz = (float(v) for v in (wps[k] if k < len(wps) else self.hold[i]))
            dx, dy, dz = tx - ex, ty - ey, tz - ez
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            if d > 1e-6:
                sp = min(self.v_max, 0.8 * d) / d
                v_des[i] = (dx * sp, dy * sp, dz * sp)
        # limits
        hs = np.linalg.norm(v_des[:, :2], axis=1)
        sc = np.where(hs > self.v_max, self.v_max / np.maximum(hs, 1e-9), 1.0)
        v_des[:, :2] *= sc[:, None]
        v_des[:, 2] = np.clip(v_des[:, 2], -VZ_MAX, VZ_MAX)
        a_cmd = (v_des - self.vel) / TAU_V
        an = np.linalg.norm(a_cmd, axis=1, keepdims=True)
        a_cmd = np.where(an > self.a_max, a_cmd / np.maximum(an, 1e-9) * self.a_max, a_cmd)
        self.wind += (-self.wind / WIND_TAU_S) * dt + WIND_SIGMA * np.sqrt(dt) * self.rng.standard_normal((n, 3)) * [1.0, 1.0, WIND_VERT]
        on_ground = (self.mode == GROUND) | (self.mode == LANDED) | (self.mode == DEAD_LANDED)
        acc = np.where(on_ground[:, None], 0.0, a_cmd + self.wind)
        self.acc = acc
        self.vel = np.where(on_ground[:, None], 0.0, self.vel + acc * dt)
        self.pos = self.pos + self.vel * dt
        # touchdown
        for i in range(n):
            if self.pos[i, 2] <= 0.0:
                self.pos[i, 2] = 0.0
                if self.vel[i, 2] < 0:
                    self.vel[i, 2] = 0.0
                if self.mode[i] == LANDING:
                    self.mode[i], self.vel[i] = LANDED, 0.0
                elif self.mode[i] == DEAD_LANDING:
                    self.mode[i], self.vel[i] = DEAD_LANDED, 0.0
        # attitude
        hv = np.linalg.norm(self.vel[:, :2], axis=1)
        tgt = np.arctan2(self.vel[:, 1], self.vel[:, 0])
        dyaw = (tgt - self.yaw + np.pi) % (2 * np.pi) - np.pi
        step = np.clip(dyaw, -YAW_RATE_MAX * dt, YAW_RATE_MAX * dt)
        self.yaw = np.where(hv > 0.5, (self.yaw + step + np.pi) % (2 * np.pi) - np.pi, self.yaw)
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        a_fwd = c * acc[:, 0] + s * acc[:, 1]
        a_left = -s * acc[:, 0] + c * acc[:, 1]
        self.pitch = np.arctan2(a_fwd, G)
        self.roll = np.arctan2(-a_left, G)
        self.pitch[on_ground] = 0.0
        self.roll[on_ground] = 0.0
