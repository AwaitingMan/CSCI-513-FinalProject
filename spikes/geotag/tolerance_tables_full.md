
**single observation (1 frame)** - median / p95 (m); PASS = median <= 3.0 m

| Alt | RTK + gimbal-IMU 0.3deg | RTK + AHRS 1/2deg | SIM nominal (PX4-SITL GPS) | Consumer GNSS + AHRS 1/2deg | Consumer GNSS + low-cost 2/5deg |
|---|---|---|---|---|---|
| 20 m | 0.18 / 0.38 PASS | 0.53 / 1.15 PASS | 1.31 / 2.68 PASS | 2.56 / 5.34 PASS | 2.77 / 5.75 PASS |
| 30 m | 0.25 / 0.52 PASS | 0.78 / 1.66 PASS | 1.45 / 2.99 PASS | 2.68 / 5.48 PASS | 3.06 / 6.40 **FAIL** |
| 40 m | 0.32 / 0.68 PASS | 1.03 / 2.23 PASS | 1.59 / 3.33 PASS | 2.71 / 5.69 PASS | 3.31 / 7.06 **FAIL** |
| 60 m | 0.47 / 1.00 PASS | 1.54 / 3.35 PASS | 1.98 / 4.14 PASS | 3.00 / 6.32 PASS | 4.07 / 8.93 **FAIL** |
| 80 m | 0.63 / 1.33 PASS | 2.03 / 4.53 PASS | 2.37 / 4.98 PASS | 3.21 / 6.76 **FAIL** | 4.98 / 10.99 **FAIL** |

**7 frames, same scout, one pass (GPS + yaw bias shared)** - median / p95 (m); PASS = median <= 3.0 m

| Alt | RTK + gimbal-IMU 0.3deg | RTK + AHRS 1/2deg | SIM nominal (PX4-SITL GPS) | Consumer GNSS + AHRS 1/2deg | Consumer GNSS + low-cost 2/5deg |
|---|---|---|---|---|---|
| 20 m | 0.07 / 0.15 PASS | 0.20 / 0.43 PASS | 1.20 / 2.47 PASS | 2.52 / 5.21 PASS | 2.55 / 5.21 PASS |
| 30 m | 0.10 / 0.20 PASS | 0.30 / 0.65 PASS | 1.24 / 2.51 PASS | 2.58 / 5.27 PASS | 2.61 / 5.31 PASS |
| 40 m | 0.12 / 0.26 PASS | 0.40 / 0.84 PASS | 1.24 / 2.61 PASS | 2.54 / 5.24 PASS | 2.64 / 5.46 PASS |
| 60 m | 0.18 / 0.38 PASS | 0.60 / 1.26 PASS | 1.32 / 2.72 PASS | 2.64 / 5.43 PASS | 2.85 / 5.82 PASS |
| 80 m | 0.24 / 0.50 PASS | 0.80 / 1.66 PASS | 1.45 / 2.99 PASS | 2.62 / 5.40 PASS | 3.08 / 6.27 **FAIL** |

**3 independent scouts x 1 frame** - median / p95 (m); PASS = median <= 3.0 m

| Alt | RTK + gimbal-IMU 0.3deg | RTK + AHRS 1/2deg | SIM nominal (PX4-SITL GPS) | Consumer GNSS + AHRS 1/2deg | Consumer GNSS + low-cost 2/5deg |
|---|---|---|---|---|---|
| 20 m | 0.10 / 0.22 PASS | 0.31 / 0.65 PASS | 0.76 / 1.57 PASS | 1.48 / 3.08 PASS | 1.59 / 3.35 PASS |
| 30 m | 0.14 / 0.30 PASS | 0.46 / 0.97 PASS | 0.82 / 1.71 PASS | 1.54 / 3.14 PASS | 1.78 / 3.63 PASS |
| 40 m | 0.19 / 0.40 PASS | 0.61 / 1.29 PASS | 0.93 / 1.94 PASS | 1.56 / 3.30 PASS | 1.94 / 4.11 PASS |
| 60 m | 0.27 / 0.58 PASS | 0.91 / 1.92 PASS | 1.15 / 2.41 PASS | 1.71 / 3.57 PASS | 2.40 / 5.17 PASS |
| 80 m | 0.37 / 0.76 PASS | 1.23 / 2.60 PASS | 1.39 / 2.96 PASS | 1.88 / 3.91 PASS | 2.98 / 6.24 PASS |

**3 scouts x 7 frames** - median / p95 (m); PASS = median <= 3.0 m

| Alt | RTK + gimbal-IMU 0.3deg | RTK + AHRS 1/2deg | SIM nominal (PX4-SITL GPS) | Consumer GNSS + AHRS 1/2deg | Consumer GNSS + low-cost 2/5deg |
|---|---|---|---|---|---|
| 20 m | 0.04 / 0.09 PASS | 0.12 / 0.25 PASS | 0.69 / 1.44 PASS | 1.44 / 3.02 PASS | 1.47 / 3.05 PASS |
| 30 m | 0.06 / 0.12 PASS | 0.17 / 0.36 PASS | 0.69 / 1.48 PASS | 1.46 / 3.03 PASS | 1.51 / 3.13 PASS |
| 40 m | 0.07 / 0.15 PASS | 0.23 / 0.49 PASS | 0.72 / 1.51 PASS | 1.47 / 3.04 PASS | 1.53 / 3.14 PASS |
| 60 m | 0.11 / 0.22 PASS | 0.34 / 0.72 PASS | 0.76 / 1.60 PASS | 1.48 / 3.06 PASS | 1.63 / 3.37 PASS |
| 80 m | 0.14 / 0.29 PASS | 0.46 / 0.98 PASS | 0.83 / 1.75 PASS | 1.52 / 3.16 PASS | 1.77 / 3.65 PASS |

**Terrain (40 m, SIM nominal noise)** - median / p95 (m)

| relief A | flat_ground_noise_free | flat_ground_with_noise | dem_raycast_exact_dem | dem_raycast_dem_bias_1m |
|---|---|---|---|---|
| 0.0 m | 0.00 / 0.00 | 1.59 / 3.37 | 1.59 / 3.37 | 1.64 / 3.48 |
| 1.0 m | 0.12 / 0.46 | 1.58 / 3.32 | 1.58 / 3.32 | 1.62 / 3.41 |
| 2.5 m | 0.33 / 1.16 | 1.65 / 3.45 | 1.60 / 3.26 | 1.63 / 3.38 |
| 5.0 m | 0.64 / 2.33 | 1.81 / 3.92 | 1.58 / 3.42 | 1.62 / 3.53 |
| 10.0 m | 1.24 / 4.64 | 2.18 / 5.57 | 1.56 / 3.52 | 1.60 / 3.61 |
