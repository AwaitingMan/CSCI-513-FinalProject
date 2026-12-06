"""Navigation sensor errors (NoiseProfile, team decision 3; docs/research/03-geotagging.md section 3).

- GNSS horizontal: first-order Gauss-Markov bias per drone and axis, sigma gnss_sigma_xy_m (2.12 m), time constant
  gnss_tau_s (60 s), started from its stationary distribution, updated every physics step. Not white per frame.
- Baro altitude: Gauss-Markov bias, sigma baro_sigma_m (0.5 m), same time constant as GNSS (assumed; the profile
  gives only a sigma).
- Roll / pitch: white per frame, sigma roll_pitch_sigma_deg (1 deg).
- Yaw: half the variance a per-drone constant bias, half white per frame (as in the research fusion simulation;
  the split is an assumption), total sigma yaw_sigma_deg (2 deg).
- Velocity estimate: true velocity (GNSS Doppler velocity is accurate to about 0.05 m/s; UNVERIFIED, not modelled).
"""
from __future__ import annotations

import numpy as np

from swarm.interfaces import NoiseProfile


class NavSensors:
    def __init__(self, noise: NoiseProfile, n: int, rng: np.random.Generator):
        self.noise = noise
        self.rng = rng
        self.gnss = rng.standard_normal((n, 2)) * noise.gnss_sigma_xy_m
        self.baro = rng.standard_normal(n) * noise.baro_sigma_m
        self.yaw_bias = rng.standard_normal(n) * np.radians(noise.yaw_sigma_deg) / np.sqrt(2.0)

    def step(self, dt: float) -> None:
        phi = np.exp(-dt / self.noise.gnss_tau_s)
        q = np.sqrt(1.0 - phi * phi)
        n = len(self.baro)
        self.gnss = phi * self.gnss + q * self.noise.gnss_sigma_xy_m * self.rng.standard_normal((n, 2))
        self.baro = phi * self.baro + q * self.noise.baro_sigma_m * self.rng.standard_normal(n)

    def est_pos(self, true_pos: np.ndarray) -> np.ndarray:
        e = true_pos.copy()
        e[:, :2] += self.gnss
        e[:, 2] += self.baro
        return e

    def frame_attitude(self, i: int, roll: float, pitch: float, yaw: float, rng: np.random.Generator):
        rp = np.radians(self.noise.roll_pitch_sigma_deg)
        ys = np.radians(self.noise.yaw_sigma_deg) / np.sqrt(2.0)
        z = rng.standard_normal(3)
        y = yaw + self.yaw_bias[i] + ys * z[2]
        return float(roll + rp * z[0]), float(pitch + rp * z[1]), float((y + np.pi) % (2 * np.pi) - np.pi)
