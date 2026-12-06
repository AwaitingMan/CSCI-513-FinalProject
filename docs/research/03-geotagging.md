# 03 — Geotagging: pixel to ground, noise model, multi-scout fusion, confidence

Author: geotagging research agent. Date: 2026-10-31. Status: research spike, not production code.

Every claim below has one of three labels. **VERIFIED** means I ran it here; the script and output are listed in section 10. **SOURCED** means it comes from a URL in section 11, and most of these come from search-result excerpts because many hosts are blocked here. **UNCERTAIN** means it is an assumption or a value I could not confirm.

Prototype code and outputs live in `spikes/geotag/`, written `$G` below. Copies are kept in the repo.

---

## 0. Summary and recommendation

1. **Projection.** Use a pinhole camera model plus the drone pose, then intersect the pixel ray with the ground.
   - On a flat map, intersect with the plane `z = z_ground`.
   - On a map with a heightmap, ray-cast against the simulator's heightmap. This is a march plus bisection, about 30 lines of numpy.
   - Work in a local ENU frame in metres. Convert to lat/lon with `pyproj` only for display.
   - Write the core in about 60 lines of numpy and use `scipy.spatial.transform.Rotation` for attitude. `cameratransform` and OpenCV both install on Python 3.13 here. I used them as independent cross-checks, and my implementation matches both to about 1e-11 px and 1e-13 m (VERIFIED). See section 2 for why `cameratransform` is a poor fit as the core.
2. **Noise model.** Lock it in the scenario config before evaluation. Sourced 1-sigma values are in section 3.
   - I recommend the "consumer GNSS + AHRS" profile as the honest default: GPS 2.12 m per axis (u-blox NEO-M8N, 2.5 m CEP), roll/pitch 1.0 deg, yaw 2.0 deg (VectorNav VN-100 class), barometer 0.5 m.
   - "SIM nominal" (GPS about 1.0 m per axis, matching what PX4 SITL injects by default) is the alternative.
   - GPS error dominates below about 60 m. Roll/pitch error dominates above that (VERIFIED, `mc_error_budget.png`).
3. **T-PER-3 verdict: feasible at 30–40 m nominal survey altitude.**
   - At 40 m, single-observation median error is 1.59 m (SIM nominal) or 2.71–2.74 m (consumer GNSS + AHRS). Both are below 3.0 m.
   - Consumer GNSS + AHRS stays below 3.0 m up to 60 m (3.00 m, borderline) and fails at 80 m (3.21 m).
   - The low-cost-attitude profile fails at 30 m and above unless observations are fused.
   - Fusing observations from 3 independent scouts brings every profile below 3.0 m at every altitude from 20 to 80 m (section 5).
4. **Association and fusion.** I recommend a two-stage pipeline:
   - (a) Each scout groups its own consecutive-frame detections into one tag per look. Within a pass it gates on the non-GPS covariance and uses Hungarian assignment.
   - (b) The coordinator runs gated global nearest neighbour: Mahalanobis distance, chi-square gate 9.21 (2 dof, 99%), Hungarian assignment via `scipy.optimize.linear_sum_assignment`. It fuses position with a static Kalman update (inverse-covariance weighting) and fuses confidence by summing log-odds, including negative evidence from looks that covered the spot and saw nothing.
   - On 40 held-out seeds with confirmation revisits, this gives the following (VERIFIED):

     | Profile | Mean recall | Mean false-victim rate | Runs passing both T-COORD-1 thresholds |
     |---|---|---|---|
     | SIM nominal | 0.995 | 0.020 | 100% |
     | Consumer GNSS + AHRS | 0.968 | 0.024 | 92.5% |

   - DBSCAN with a score threshold, the best naive baseline, gives a mean false-victim rate of 0.127–0.276 and fails T-COORD-1 in 40–95% of runs.
5. **Confidence and confirmation.**
   - Tag confidence is a calibrated probability that a look is a real person. It comes from logistic regression on detector score and hit ratio, fit on tuning seeds only.
   - Track confidence is the sigmoid of the accumulated log-odds.
   - Policy: confidence >= 0.85 with position sigma <= 1.5 m gives CONFIRMED. Confidence <= 0.15 gives REJECTED. Anything in between gives TENTATIVE, and the coordinator sends a confirmation revisit at 25 m, preferably by a different scout. The final list is every track with confidence >= 0.5.
   - This satisfies T-COORD-3. Revisits cut the false-victim rate from 0.036 to 0.020 (SIM nominal) and from 0.062 to 0.024 (consumer GNSS).

---

## 1. How pixel-to-ground geolocation is done

### 1.1 Camera model (pinhole)

Intrinsics: `K = [[fx,0,cx],[0,fy,cy],[0,0,1]]`, with `fx = f_mm * W_px / sensor_w_mm`. Lens distortion is usually removed first, for example with `cv2.undistortPoints`. A simulator renders a pure pinhole image, so no undistortion is needed there.

For the prototype I used Raspberry Pi Camera v2 optics, rendered at 1280x960:
- Focal length 3.04 mm, sensor 3.68 x 2.76 mm, HFOV 62.2 deg (SOURCED: retailer spec pages; raspberrypi.com is blocked here).
- This gives `fx = 1057.4 px`, HFOV 62.37 deg, VFOV 48.83 deg (VERIFIED, `validate_output.txt`).

**Ground sampling distance (GSD).** Pix4D gives `H = DW*FR/SW` and `DW = imW*GSD/100` (SOURCED). Rearranging:

`GSD [m/px] = sensor_width_mm * H / (focal_mm * image_width_px)`

| H (m) | GSD (cm/px) | Footprint (m) |
|---|---|---|
| 20 | 1.89 | 24.2 x 18.2 |
| 40 | 3.78 | 48.4 x 36.3 |
| 60 | 5.67 | 72.6 x 54.5 |
| 80 | 7.57 | 96.8 x 72.6 |

(VERIFIED.) A 0.5 m wide person is about 13 px wide at 40 m and about 7 px at 80 m. The detection agent should confirm that its detector works at that pixel size, because this, not geometry, may cap the usable altitude.

### 1.2 Frames and extrinsics

- **World:** local ENU tangent plane (x East, y North, z Up), metres, origin set in the mission config.
- **Body:** FLU (forward, left, up), following ROS REP-103 conventions.
- **Camera:** OpenCV optical frame (x right, y down, z along the optical axis).
- **Downward camera with image-up = body-forward:** `R_body_cam = [[0,-1,0],[-1,0,0],[0,0,-1]]`, with columns giving the camera axes in body coordinates.
- **Camera to world:** `R_wc = R_wb(yaw,pitch,roll) · R_bg(gimbal) · R_body_cam`, with `R_wb = Rz(yaw) Ry(pitch) Rx(roll)` (intrinsic Z-Y-X).
  - With a 2-axis stabilised gimbal, `R_wb · R_bg` collapses to "yaw plus small residual tilt".
  - Model the residual as the gimbal pointing error. In the noise model I fold body and gimbal attitude error into one roll/pitch sigma and one yaw sigma.

### 1.3 Back-projection (the math)

For a pixel `(u,v)` (undistorted), camera position `C`, and ground height `z_g`:

```
d_c = K^-1 [u, v, 1]^T                   # ray in camera frame
d_w = R_wc d_c                           # ray in world frame
s   = (z_g - C_z) / d_w,z                # flat ground; require s > 0 (d_w,z < 0)
P   = C + s d_w                          # ground point; geotag = (P_x, P_y)
```

- **Non-flat terrain (DEM ray cast):** find the first `s > 0` where `C_z + s d_w,z = h(C_xy + s d_w,xy)`. Do it with a coarse march (0.5 m steps along the ray) plus 40 bisection steps. This is implemented and VERIFIED in `tolerance.py:ray_cast_dem`.
- **Forward projection (used for truth rendering and tests):** `p_c = R_wc^T (P - C)`, `[u,v] = (K p_c)[:2] / p_c,z`. It is valid when `p_c,z > 0` and the point falls inside the image.
- **Lat/lon:** `pyproj` pipeline `+proj=cart +ellps=WGS84 | +proj=topocentric +lat_0 +lon_0 +h_0`. It converts ENU to geodetic and back with a round-trip error of 1e-14 deg (VERIFIED). I recommend running the whole simulation in ENU metres and converting only for display.

### 1.4 First-order covariance of one geotag

`Σ_geo = J diag(σ²) J^T`, where `J = ∂P_xy/∂[C_x, C_y, C_z, roll, pitch, yaw, u, v]`. I computed `J` by central differences (16 extra back-projections). See `geotag_core.py:geotag_covariance`.

Useful closed-form intuition near nadir:
- GPS adds error 1:1 (`∂P_xy/∂C_xy = I`).
- Roll/pitch error δθ adds about `h·δθ`. At 40 m and 1 deg that is 0.70 m per axis, and it grows with `1/cos²` off-nadir.
- Yaw error δψ adds `r·δψ`, where r is the ground distance from nadir. It is zero at the image centre and up to about 30 m · 0.035 rad ≈ 1.06 m at the 40 m footprint corner for 2 deg.
- Altitude error δh adds `δh·tanθ_off`, which is at most about 0.75·δh at the image corner (corner off-nadir angle 37 deg).
- Pixel error adds `GSD·δpx`.

**Consistency check (VERIFIED).** The Jacobian covariance is statistically consistent with Monte Carlo errors. Mean NEES was 1.955–1.965 against an ideal of 2.0, and 98.9–99.2% of errors fell inside the 9.21 gate, for all profiles at 40 m and 80 m (`mc_results.json`). So Mahalanobis gating on this covariance is well founded for single observations.

### 1.5 Error sources: what the literature says

- **Attitude often dominates.** One IEEE paper on pixel-based geolocation identifies sensor Euler-angle errors as the main contributor (SOURCED, abstract only). A Remote Sensing 2023 paper reports that UAV position error matters more than attitude error for one-shot localisation in its setup (SOURCED, excerpt). This matches my result that the answer depends on altitude: GPS dominates at low altitude and attitude at high altitude (VERIFIED, section 4).
- **Error grows with range**, which in our nadir case means altitude and off-nadir angle (SOURCED: Applied Sciences 2021 systematic-error paper).
- **Detection pixel error and lens distortion** are listed as error sources (SOURCED). Both are small in our simulation (see section 4).
- **Typical magnitudes.** A BYU fixed-wing MAV study localised a target to within 3 m. Another MAV study reports errors of the order of tens of metres from position, attitude and camera-angle errors (SOURCED, abstracts; I could not open the full texts).
- **Timing/synchronisation.** Position error is ground speed times latency, for example 0.25 m at 5 m/s with 50 ms. A forum report says a PWM-triggered camera geotag was up to 10 m off (SOURCED, anecdotal). In simulation, stamp each rendered frame with the pose at render time; the remaining error is then only what we choose to inject.
- **Vendor gimbal pointing claim:** better than 0.3 deg for a gimbal with an IMU on the optical bench (SOURCED, vendor marketing, UNCERTAIN).

---

## 2. Libraries (installed and tested here, Python 3.13.18, own venv)

| Library | Installed version | Works on 3.13? | Use |
|---|---|---|---|
| numpy / scipy | 2.5.4 / 1.18.1 | yes (VERIFIED) | core math; `Rotation`; `linear_sum_assignment` (Hungarian) |
| pyproj | 3.8.0 | yes (VERIFIED) | ENU <-> WGS84 (topocentric pipeline) |
| opencv-python(-headless) | 4.14.0 (cv2 reports) | yes (VERIFIED) | `projectPoints`, `undistortPoints`; my projection matches to 2.6e-11 px |
| cameratransform | 1.2.1 | yes (VERIFIED) | `spaceFromImage`, `gpsFromImage`; matches my back-projection to 4e-14 m |
| scikit-learn | 1.9.1 | yes (VERIFIED) | `DBSCAN` baseline, `LogisticRegression` calibration |
| filterpy | 2.0.0 | yes (installs) | KF utilities; not needed, since the static KF is 3 lines |

**Why `cameratransform` is not the core.**
- Its orientation is (tilt, roll-about-optical-axis, heading), a Z-X-Z Euler set (VERIFIED by reading `spatial.py`).
- At `tilt = 0` (pure nadir) the heading and roll axes coincide, which is gimbal lock. Body roll/pitch noise on a nadir camera therefore has to be converted through a singular parameterisation.
- Its camera frame looks along -z with y up, unlike OpenCV. I verified the mapping `R_cv = diag(1,-1,-1) R_ct`.
- It is still a good independent test oracle, and `gpsFromImage` is convenient for the dashboard.
- Installing it pulled in full `opencv-python` alongside headless (VERIFIED; see the pip output). If the repo uses headless only, pin it carefully.

---

## 3. Noise model (1-sigma) with sources

| Source | SIM nominal | Consumer GNSS + AHRS (recommended) | Pessimistic | Basis |
|---|---|---|---|---|
| GPS horizontal, per axis | 1.0 m | 2.12 m | 2.12 m | Nominal: PX4 SITL Gazebo GPS plugin. I replicated its bias update rule with default params (random walk 2.0 (m/s)/√Hz, 5 Hz, decay 1/60 per step), giving a stationary std of **0.97 m per axis** and an e-folding time of about 11–12 s (VERIFIED from source code, `validate_output.txt`). Consumer: u-blox NEO-M8N **2.5 m CEP** standalone (SOURCED), so σ = CEP/1.1774 = 2.12 m for a circular normal. |
| GPS temporal correlation | Gauss-Markov τ = 60 s | same | same | UNCERTAIN. A forum comment puts real GNSS error correlation at minutes; PX4 SITL's effective value is about 12 s (VERIFIED). |
| Altitude above ground | 0.5 m | 0.5 m | 1.0 m | Bosch BMP388 relative accuracy ±8 Pa ≈ ±0.66 m (datasheet), ±0.5 m (Adafruit) (SOURCED). |
| Roll / pitch (body + gimbal) | 1.0 deg | 1.0 deg | 2.0 deg | VectorNav VN-100: 0.5 deg RMS static, **1.0 deg RMS dynamic** (SOURCED). Pessimistic value = 2x, UNCERTAIN. |
| Yaw / heading | 2.0 deg | 2.0 deg | 5.0 deg | VN-100 magnetic heading **2.0 deg RMS** (SOURCED). In the fusion simulation, half the variance is a per-scout constant bias and half is per-frame white noise (UNCERTAIN). |
| Detection-centre pixel error | 3 px | 3 px | 6 px | UNCERTAIN assumption (about 10–25% of a 13–45 px person box at 40 m). The perception agent should replace it with the measured box-centre error. |
| Timing (pose vs exposure) | 20 ms × 5 m/s | same | 50 ms | UNCERTAIN assumption. In simulation this can be zero by construction. |
| RTK GNSS (table scenarios only) | 0.021 m per axis | | | NEO-M8P RTK **0.025 m + 1 ppm CEP** (SOURCED). |
| Gimbal with IMU on bench (table only) | 0.3 deg (r/p/yaw) | | | Vendor claim, better than 0.3 deg (SOURCED, marketing, UNCERTAIN). |

The profiles are in `$G/noise_profiles.py` (nominal, consumer_ahrs, pessimistic) and `$G/tolerance.py` (`SCEN`, five scenarios).

**Important for the simulator team.** Inject GPS error as a time-correlated, per-scout process (first-order Gauss-Markov), not as white noise per frame. With white noise, averaging frames from one pass would cut GPS error by √N, which is false: the 7-frame one-pass result below shows almost no GPS reduction. Independent receivers on different scouts are independent in the simulation by construction. On real hardware, nearby receivers share part of their error (atmospheric and ephemeris errors are the reason differential GPS works), so the 3-scout gains below are an upper bound for real hardware (UNCERTAIN magnitude).

---

## 4. Monte Carlo: single-detection error vs altitude, attitude and GPS (VERIFIED)

Setup: `$G/mc_error.py`, 20,000 detections per point. Detections are uniform over the image. True drone wobble is roll/pitch N(0, 3 deg) and yaw is uniform; the truth wobble is known exactly. The estimated pose is the truth plus noise from the profile.

![vs altitude](../../spikes/geotag/mc_error_vs_altitude.png)

Median / p90 single-detection error (m), from `mc_results.json`:

| Altitude | SIM nominal | Consumer GNSS + AHRS | Pessimistic |
|---|---|---|---|
| 20 m | 1.32 / 2.38 | 2.59 / 4.68 | 2.80 / 5.07 |
| 40 m | 1.59 / 2.91 | 2.74 / 4.97 | 3.38 / 6.19 |
| 60 m | 1.97 / 3.61 | 2.98 / 5.43 | 4.16 / 7.68 |
| 80 m | 2.40 / 4.41 | 3.27 / 5.99 | 5.06 / 9.40 |

**Error budget, one source at a time.** Median (m) at 40 m and 80 m, from `mc_error_budget.png` and `mc_results.json`:

| Source | Nominal 40 m | Nominal 80 m | Consumer 40 m | Pessimistic 40 m | Pessimistic 80 m |
|---|---|---|---|---|---|
| GPS | 1.19 | 1.19 | 2.53 | 2.53 | 2.53 |
| altitude | 0.12 | 0.12 | 0.12 | 0.25 | 0.25 |
| roll/pitch | 0.89 | 1.79 | 0.89 | 1.79 | 3.57 |
| yaw | 0.34 | 0.68 | 0.34 | 0.85 | 1.70 |
| pixel | 0.13 | 0.27 | 0.13 | 0.27 | 0.54 |
| timing | 0.07 | 0.07 | 0.07 | 0.17 | 0.17 |
| **all** | **1.59** | **2.40** | **2.74** | **3.38** | **5.06** |

What this shows:
- GPS error does not depend on altitude, while attitude error grows linearly with altitude.
- Pixel, timing and altitude errors are minor.
- In the sweeps (`mc_error_sweeps.png`), at 40 m with GPS σ = 1 m, median error reaches 3 m between 2.5 and 2.75 deg roll/pitch σ (2.87 m and 3.11 m; yaw σ is twice that). With 0 to 3 deg of attitude noise and no GPS error, median error goes from 0.22 to 3.12 m at 40 m.

![budget](../../spikes/geotag/mc_error_budget.png)
![sweeps](../../spikes/geotag/mc_error_sweeps.png)

---

## 5. Tolerance table: altitude x sensor grade, single and fused (VERIFIED)

Generated by `$G/tolerance.py` (6,000 trials per cell) and rendered by `$G/make_tables.py` from `tolerance_results.json`. No numbers are typed by hand.

Each cell is the median / 95th-percentile horizontal error. PASS means median <= 3.0 m (T-PER-3).

Fusion here is the equal-weight mean of N observations of one victim at the same altitude. Within one pass, the GPS error and the yaw bias are shared across frames. Across scouts, all errors are independent.

Scenario columns (σ values from section 3):
- RTK + gimbal-IMU: GPS 0.021 m, altitude 0.05 m (UNCERTAIN), attitude 0.3/0.3 deg.
- RTK + AHRS: GPS 0.021 m, attitude 1/2 deg.
- SIM nominal: GPS 1.0 m, attitude 1/2 deg.
- Consumer GNSS + AHRS: GPS 2.12 m, attitude 1/2 deg.
- Consumer GNSS + low-cost attitude: GPS 2.12 m, attitude 2/5 deg, 6 px.

All scenarios use 3 px pixel error (6 px for the low-cost one) and 0.1 m along-track timing error.

**Single observation (1 frame)**

| Alt | RTK + gimbal-IMU 0.3deg | RTK + AHRS 1/2deg | SIM nominal (PX4-SITL GPS) | Consumer GNSS + AHRS 1/2deg | Consumer GNSS + low-cost 2/5deg |
|---|---|---|---|---|---|
| 20 m | 0.18 / 0.38 PASS | 0.53 / 1.15 PASS | 1.31 / 2.68 PASS | 2.56 / 5.34 PASS | 2.77 / 5.75 PASS |
| 30 m | 0.25 / 0.52 PASS | 0.78 / 1.66 PASS | 1.45 / 2.99 PASS | 2.68 / 5.48 PASS | 3.06 / 6.40 **FAIL** |
| 40 m | 0.32 / 0.68 PASS | 1.03 / 2.23 PASS | 1.59 / 3.33 PASS | 2.71 / 5.69 PASS | 3.31 / 7.06 **FAIL** |
| 60 m | 0.47 / 1.00 PASS | 1.54 / 3.35 PASS | 1.98 / 4.14 PASS | 3.00 / 6.32 PASS (borderline) | 4.07 / 8.93 **FAIL** |
| 80 m | 0.63 / 1.33 PASS | 2.03 / 4.53 PASS | 2.37 / 4.98 PASS | 3.21 / 6.76 **FAIL** | 4.98 / 10.99 **FAIL** |

**7 frames, same scout, one pass (GPS and yaw bias shared)**

| Alt | RTK + gimbal-IMU | RTK + AHRS | SIM nominal | Consumer GNSS + AHRS | Consumer + low-cost |
|---|---|---|---|---|---|
| 20 m | 0.07 / 0.15 PASS | 0.20 / 0.43 PASS | 1.20 / 2.47 PASS | 2.52 / 5.21 PASS | 2.55 / 5.21 PASS |
| 30 m | 0.10 / 0.20 PASS | 0.30 / 0.65 PASS | 1.24 / 2.51 PASS | 2.58 / 5.27 PASS | 2.61 / 5.31 PASS |
| 40 m | 0.12 / 0.26 PASS | 0.40 / 0.84 PASS | 1.24 / 2.61 PASS | 2.54 / 5.24 PASS | 2.64 / 5.46 PASS |
| 60 m | 0.18 / 0.38 PASS | 0.60 / 1.26 PASS | 1.32 / 2.72 PASS | 2.64 / 5.43 PASS | 2.85 / 5.82 PASS |
| 80 m | 0.24 / 0.50 PASS | 0.80 / 1.66 PASS | 1.45 / 2.99 PASS | 2.62 / 5.40 PASS | 3.08 / 6.27 **FAIL** |

**3 independent scouts x 1 frame**

| Alt | RTK + gimbal-IMU | RTK + AHRS | SIM nominal | Consumer GNSS + AHRS | Consumer + low-cost |
|---|---|---|---|---|---|
| 20 m | 0.10 / 0.22 PASS | 0.31 / 0.65 PASS | 0.76 / 1.57 PASS | 1.48 / 3.08 PASS | 1.59 / 3.35 PASS |
| 30 m | 0.14 / 0.30 PASS | 0.46 / 0.97 PASS | 0.82 / 1.71 PASS | 1.54 / 3.14 PASS | 1.78 / 3.63 PASS |
| 40 m | 0.19 / 0.40 PASS | 0.61 / 1.29 PASS | 0.93 / 1.94 PASS | 1.56 / 3.30 PASS | 1.94 / 4.11 PASS |
| 60 m | 0.27 / 0.58 PASS | 0.91 / 1.92 PASS | 1.15 / 2.41 PASS | 1.71 / 3.57 PASS | 2.40 / 5.17 PASS |
| 80 m | 0.37 / 0.76 PASS | 1.23 / 2.60 PASS | 1.39 / 2.96 PASS | 1.88 / 3.91 PASS | 2.98 / 6.24 PASS |

**3 scouts x 7 frames**

| Alt | RTK + gimbal-IMU | RTK + AHRS | SIM nominal | Consumer GNSS + AHRS | Consumer + low-cost |
|---|---|---|---|---|---|
| 20 m | 0.04 / 0.09 PASS | 0.12 / 0.25 PASS | 0.69 / 1.44 PASS | 1.44 / 3.02 PASS | 1.47 / 3.05 PASS |
| 30 m | 0.06 / 0.12 PASS | 0.17 / 0.36 PASS | 0.69 / 1.48 PASS | 1.46 / 3.03 PASS | 1.51 / 3.13 PASS |
| 40 m | 0.07 / 0.15 PASS | 0.23 / 0.49 PASS | 0.72 / 1.51 PASS | 1.47 / 3.04 PASS | 1.53 / 3.14 PASS |
| 60 m | 0.11 / 0.22 PASS | 0.34 / 0.72 PASS | 0.76 / 1.60 PASS | 1.48 / 3.06 PASS | 1.63 / 3.37 PASS |
| 80 m | 0.14 / 0.29 PASS | 0.46 / 0.98 PASS | 0.83 / 1.75 PASS | 1.52 / 3.16 PASS | 1.77 / 3.65 PASS |

How to read these tables:
- **Without RTK, the GPS error is a floor that one scout cannot average away.** In the consumer GNSS columns, 7 frames from one pass barely help (2.71 to 2.54 m at 40 m). A second independent scout is what helps (to 1.56 m).
- **With RTK, attitude is the only lever.** Fusing frames then helps strongly (1.03 to 0.40 m at 40 m), because attitude noise is mostly white from frame to frame.
- **Which combinations fail T-PER-3 on a single observation:** consumer GNSS + low-cost attitude at 30 m and above, and consumer GNSS + AHRS at 80 m (60 m is borderline at 3.00 m). Every combination passes at 20 m. After fusing 3 scouts, every combination passes at every altitude.

### 5.1 Non-flat terrain: flat-ground assumption vs DEM (VERIFIED)

Setup: terrain `z = A·sin(2πx/60)·cos(2πy/60)`. The drone is at 40 m above the datum (altitude measured relative to take-off) with SIM nominal noise. Values are median / p95 (m).

| Relief A | Flat-ground error alone (noise-free) | Flat-ground + noise | DEM ray cast, exact DEM | DEM ray cast, DEM with σ = 1 m error |
|---|---|---|---|---|
| 0 m | 0.00 / 0.00 | 1.59 / 3.37 | 1.59 / 3.37 | 1.64 / 3.48 |
| 1 m | 0.12 / 0.46 | 1.58 / 3.32 | 1.58 / 3.32 | 1.62 / 3.41 |
| 2.5 m | 0.33 / 1.16 | 1.65 / 3.45 | 1.60 / 3.26 | 1.63 / 3.38 |
| 5 m | 0.64 / 2.33 | 1.81 / 3.92 | 1.58 / 3.42 | 1.62 / 3.53 |
| 10 m | 1.24 / 4.64 | 2.18 / 5.57 | 1.56 / 3.52 | 1.60 / 3.61 |

- The flat-ground error is `Δz·tan(θ_off)`: zero at nadir and about 0.75·Δz at the image corner (37 deg off-nadir).
- With 10 m of relief, the flat-ground p95 error grows by 2.2 m. DEM ray casting removes it.
- Recommendation: if the scenario generator makes terrain, the geotagger should ray-cast against the simulator's heightmap. The heightmap is map data, not victim truth, so T-PER-3 is not violated. It should also use the height above the take-off datum, not the height above the ground directly below the drone.
- A real-world public DEM would add its own error. SRTM's specification is 16 m LE90 (about 10 m RMSE) (SOURCED), far worse than the σ = 1 m case above, so outside simulation a coarse DEM is a major error source (UNCERTAIN magnitude for our use).

![tolerance+terrain](../../spikes/geotag/tolerance_and_terrain.png)

---

## 6. Association, fusion and confidence (what is standard, what I recommend)

### 6.1 What the literature does (SOURCED)

- **Distance-gated clustering with weighted centres.** A multi-robot triage platform (arXiv 2512.08754) attaches a detection to an existing cluster if it falls within 2 m of the centre. It updates centres with a weighted mean that trusts image-centre detections more.
- **Clustering to associate and refine positions in multi-UAS search** (UMD / ARL, SciTech 2024, `cdcl.umd.edu/papers/scitech24.pdf`).
- **Probabilistic map fusion with a sensor model** that covers both positive and negative observations, used in UAV human-body detection (Rudol & Doherty et al., arXiv 2408.16501). Their 2008 AeroConf paper does thermal + colour detection and geolocation.
- **GLIDE** (arXiv 2509.14210): two UAVs georeference YOLO detections and pass them to a ground vehicle.
- **Standard tracking practice:** Mahalanobis distance as the assignment cost, solved with the Hungarian algorithm (MOTLEE, arXiv 2304.12175). Chi-square gating with 9.21 as the 99% threshold for 2-D measurements (pytcl docs). Global nearest neighbour avoids the conflicting assignments that greedy nearest neighbour makes (pytcl docs).
- **Log-odds (binary Bayes filter) updates.** Thrun, Burgard & Fox, *Probabilistic Robotics*, Chapters 4 and 9 (via course slides). Used for UAV target search with a downward binary camera whose reliability depends on altitude; a target counts as found above 95% (arXiv 2212.08214). Also used with an altitude-dependent inverse sensor model (arXiv 1809.03870).
- **Noisy-OR** `1 - Π(1 - p_i)` assumes independent sufficient causes (UNO, arXiv 1911.05611). It can only increase, it cannot use "looked and saw nothing", and it saturates on repeated correlated frames. I recommend log-odds instead.

### 6.2 Recommended pipeline (implemented in `$G/fusion_sim.py`)

**Stage A: on the scout, per look.**
1. For each frame and each detection, compute the geotag `z` and its non-GPS covariance `R_rest` (Jacobian with σ_xy = 0).
2. Associate detections to the scout's active tracklets:
   - `d² = (z - x)ᵀ(P + R_rest)⁻¹(z - x) < 9.21`, solved with `linear_sum_assignment`.
   - The GPS term is left out of the gate because it is common to every frame in the pass.
3. Update the tracklet: `K = P(P+R)⁻¹; x += K(z-x); P = (I-K)P`.
4. Close a tracklet once it has gone more than 3 s without being seen. Then emit one **Tag** with:
   - `est = x`
   - `cov = P_rest + σ_gps² I`, so the GPS error is added back once
   - `n_hits`, `n_frames_in_view`, `mean_score`, `max_score`

   One tag per look also cuts message traffic over the lossy comms channel (T-COORD-4).

**Stage B: on the coordinator.**
1. **Gate and assign** a batch of tags against the tracks:
   - `d² = (z - x)ᵀ(P + R)⁻¹(z - x)`, gate 9.21, Hungarian assignment.
   - Unassigned tags are checked sequentially against tracks created earlier in the same batch, then start new tracks.
2. **Fuse position** with a static Kalman update. This is equivalent to the inverse-covariance-weighted mean: `x = (Σ R_i⁻¹)⁻¹ Σ R_i⁻¹ z_i`.
3. **Fuse confidence** with the binary Bayes filter in log-odds form:
   - First look: `l = logit(p_look)`.
   - Each later positive look: `l += logit(p_look) - logit(π)`, where π is the base rate of true looks in the calibration set. This turns a calibrated posterior into a likelihood ratio.
   - Each look whose footprint covered the track (with a 5 m inner margin) but produced no associated tag: `l += log(1 - Pd_look) - log(1 - q_look)`.
   - `Pd_look` is the probability that a look over a real victim produces a tag (0.997). `q_look` is the same for a persistent false source (0.945). Both are estimated on tuning seeds with Laplace smoothing, giving -2.80 per miss (VERIFIED).
   - Clamp `l` to [-6, 6].
   - This needs scouts to report a footprint or coverage record per look, which the coverage tracking for T-COORD-2 needs anyway.
4. **Tag confidence `p_look`** (T-PER-4): logistic regression on `[logit(mean_score), n_hits/n_frames_in_view, log n_hits]`.
   - Fit on tuning seeds 0–19 only (1,023 tags, base rate π = 0.42).
   - Why: a raw detector score is not a probability. Calibration makes the log-odds sum meaningful.
   - The perception agent should refit it on the detector's validation split, for example with Platt or isotonic scaling.
   - Brier score of final track confidence on held-out seeds: 0.006 (VERIFIED).

**Threshold policy for confirmation (T-COORD-3).**

| Track state | Condition | Coordinator action |
|---|---|---|
| CONFIRMED | conf >= τ_hi = 0.85 **and** sqrt(λ_max(P)) <= 1.5 m | none; report |
| REJECTED | conf <= τ_lo = 0.15 | none; keep for audit |
| TENTATIVE | otherwise (or CONFIRMED but position sigma > 1.5 m) | confirmation task: revisit at 25 m, hover about 5 frames over the track, preferably by a scout that has not yet seen it (independent GPS error), at most 2 tasks per track; rank tasks by conf·(1−conf)/distance |
| Final list | conf >= 0.5 at mission end | report as victim |

- The thresholds 0.15, 0.85, 0.5 and 1.5 m, and the revisit altitude, are tuning parameters. Choose them on tuning seeds only (TARGETS rule 3).
- A confirmation look changes the track state through the same log-odds update. This is the state change T-COORD-3 asks for, and the log should record the old state, the new state, and the task id.

**Scoring note for the coordinator (not my decision).** T-COORD-1 needs a match radius between reported victims and truth. I used 5 m with Hungarian matching. Under consumer GNSS, the fused p90 error is 3.5 m, so a 5 m radius is tight. The team must fix this radius before evaluation and must not change it afterwards.

---

## 7. Hands-on fusion results (VERIFIED, held-out seeds 100–139)

**Scenario.**
- Area 240 x 240 m, 10 victims (minimum separation 3 m), 5 persistent decoys.
- Decoys are person-like false sources: detected with probability 0.35 per frame, score drawn from Beta(3,3).
- Random clutter: Poisson 0.05 per frame, score drawn from Beta(2,5).
- Victims: P_D = 0.87 at 40 m and 0.93 at 25 m, score drawn from Beta(6,2).
- These detector numbers are **UNCERTAIN placeholders**. Replace them with the perception agent's measured values.
- Flight: 3 scouts, sector strips with 5 m overlap, 3 lawnmower lanes each at 40 m, 5 m/s, 1 frame/s, then up to 2 rounds of confirmation tasks.
- Calibration used tuning seeds 0–19. Every number below is from held-out seeds 100–139 and comes from `fusion_results_<profile>.json`.

**Mean recall / mean false-victim rate / fraction of runs meeting both T-COORD-1 thresholds:**

| Method | SIM nominal | Consumer GNSS + AHRS | Pessimistic |
|---|---|---|---|
| A: no merge (every frame detection with score >= 0.5) | 1.00 / 0.911 / 0% | 0.993 / 0.911 / 0% | 0.997 / 0.911 / 0% |
| B: greedy 2 m radius merge | 1.00 / 0.692 / 0% | 0.985 / 0.749 / 0% | 0.995 / 0.840 / 0% |
| C: DBSCAN eps 3 m, min 2 | 0.99 / 0.303 / 0% | 0.953 / 0.356 / 0% | 0.938 / 0.402 / 0% |
| C2: DBSCAN + cluster mean score >= 0.6 | 0.99 / 0.127 / 60% | 0.953 / 0.197 / 30% | 0.935 / 0.276 / 5% |
| D: proposed, no confirmation | 0.993 / 0.036 / 95% | 0.943 / 0.062 / 80% | 0.920 / 0.062 / 77.5% |
| **E: proposed + confirmation** | **0.995 / 0.020 / 100%** | **0.968 / 0.024 / 92.5%** | **0.968 / 0.024 / 92.5%** |

**Confirmation workload:** mean of 2.1 (nominal), 9.7 (consumer) and 10.4 (pessimistic) confirmation tasks per run. The worst run had recall 0.9 (nominal), 0.8 (consumer) and 0.7 (pessimistic).

**Error reduction through the pipeline (median / p90, m):**

| Level | SIM nominal | Consumer GNSS + AHRS | Pessimistic |
|---|---|---|---|
| single frame detection | 1.58 / 2.88 | 2.75 / 4.99 | 3.17 / 5.91 |
| scout look tag | 1.36 / 2.54 | 2.69 / 4.84 | 2.82 / 5.26 |
| coordinator fused victim | **1.07 / 1.94** | **1.89 / 3.48** | **2.00 / 3.60** |

**Fused error by number of distinct scouts that observed the track** (consumer GNSS): 1 scout 2.14 m, 2 scouts 1.96 m, 3 scouts 1.43 m (n = 123 / 179 / 97 tracks).

![fusion example](../../spikes/geotag/fusion_example_seed100_nominal.png)

Seed 100, nominal: 133 frame detections become 53 tags, which become 11 reported victims. Recall is 1.00 and the false-victim rate is 0.09, because one decoy was accepted at confidence 0.74.

Other findings (all VERIFIED):
- **Fused-track covariance is overconfident.** Mean NEES was 2.96 (nominal), 3.87 (consumer) and 3.73 (pessimistic), against 2.0 ideal. The cause is that the coordinator treats looks from the same scout as independent while their GPS bias is correlated across lanes (τ = 60 s).
- **Inflation does not fix it.** On tuning seeds 20–49 (consumer profile), inflating tag covariance by 1.5x, 2x or 3x reduced the fraction of runs passing T-COORD-1 from 0.83 to 0.80, 0.63 and 0.37, because larger gates merge nearby victims. I kept no inflation.
- **Confidence-weighted position updates (R/p_look) also did worse** on tuning seeds (0.83 to 0.80 pass). Both mitigations are off in the final run, and the held-out numbers above use the untouched defaults.
- **The remaining failure mode** (seed 34 debug): a one-off clutter tag lands within the gate of a victim track and drags it, or two looks share a large GPS bias. The fused estimate then ends 6.1–6.6 m from truth and scores as both a miss and a false victim. A better fix, not implemented, is to track GPS bias per scout, or to use covariance intersection for same-scout looks.
- **Determinism bug caught.** Majority voting with `max(set(...))` over tuples of strings depended on PYTHONHASHSEED. I replaced it with `collections.Counter.most_common`, and the results are now identical across hash seeds. The team should watch for set iteration order breaking T-SIM-2 trace hashing.

---

## 8. Proposed Tag message schema (improves the handoff draft)

The handoff draft was `{scout_id, timestamp, est_x, est_y, confidence, sensor_range}`. Changes:
- Add covariance, needed for the gate and for fusion.
- Split timestamps into first and last sighting.
- Add the evidence counts behind the confidence, plus provenance (look or task id).
- Replace `sensor_range`, which is ambiguous, with `altitude_agl_m` plus a separate per-look coverage message used for negative evidence.

```python
from dataclasses import dataclass, field
from typing import Optional, Literal

@dataclass(frozen=True)
class Tag:                                   # scout -> coordinator, one per look (tracklet)
    schema_version: int                      # = 1
    tag_id: str                              # f"{scout_id}-{seq}", unique, for dedup over lossy comms
    scout_id: int
    look_id: str                             # survey lane id or confirmation task id
    task_id: Optional[str]                   # set if this look answers a confirmation task
    t_first: float                           # sim time (s) of first detection in the look
    t_last: float                            # sim time (s) of last detection
    frame: Literal["ENU"]                    # local tangent plane; origin in mission config
    est_x: float; est_y: float               # metres
    est_z: float                             # ground height used (flat plane or DEM), metres
    cov_xx: float; cov_xy: float; cov_yy: float   # m^2, full 2x2 incl. GPS term (PSD, cov_xx*cov_yy >= cov_xy^2)
    sigma_gps_m: float                       # GPS part of cov (lets coordinator handle same-scout correlation)
    confidence: float                        # [0,1], calibrated P(real person | this look)   (T-PER-4)
    det_score_mean: float; det_score_max: float   # raw detector scores, [0,1]
    n_hits: int                              # frames with an associated detection
    n_frames_in_view: int                    # frames in which the location was inside the image
    altitude_agl_m: float                    # mean camera height above ground during the look
    geotag_method: Literal["flat", "dem"]

@dataclass(frozen=True)
class LookCoverage:                          # scout -> coordinator, one per look; enables negative evidence
    scout_id: int; look_id: str; t_start: float; t_end: float
    altitude_agl_m: float
    footprint_polys: list = field(default_factory=list)   # list of [[x,y]*4] ground footprints (ENU), or a swept polygon
```

Coordinator track state, kept internal and logged:
`track_id, x, y, P(2x2), log_odds, confidence, state ∈ {TENTATIVE, CONFIRMED, REJECTED}, tag_ids[], scouts_seen[], confirm_tasks[]`.

The schema test for T-PER-4 should check that `0 <= confidence <= 1`, that all values are finite, and that the covariance is positive semi-definite.

---

## 9. Feasibility verdict and risks

**T-PER-3 verdict: feasible at 30–40 m nominal survey altitude**, measured per tag (look level), with pose noise on:

| Profile | Per-tag median at 40 m | Fused victim median at 40 m |
|---|---|---|
| SIM nominal | 1.36 m | 1.07 m |
| Consumer GNSS + AHRS | 2.69 m (thin margin) | 1.89 m |

- Single frames at 40 m give 1.59 m (nominal) and about 2.7 m (consumer).
- I recommend 40 m. It balances footprint (48 x 36 m, which helps coverage for T-COORD-2) against person size in pixels (about 13 px) and geotag error.
- Do not use 80 m with consumer GNSS. The single-observation median there is 3.21 m.
- T-PER-3 does not say whether "geotag" means the per-tag or the fused-victim estimate. The coordinator should decide and log which before evaluation. The fused level is easier to pass.

**Risks.**
1. **The noise model decides pass or fail.** Moving GPS σ from 1.0 to 2.12 m nearly doubles the error. Lock the profile with its sources in config before running held-out seeds (TARGETS rule 1). Do not pick the profile because it passes.
2. **Assumed independence of GPS between scouts** is true in simulation but optimistic for real hardware (section 3).
3. **Detector pixel error and box-centre bias.**
   - For a standing person, the centre of the bounding box is about 0.9 m above the ground. Off-nadir this projects with a bias of up to 0.9·tan 37° ≈ 0.68 m at the image corner (derived, not simulated). Use the bottom-centre of the box for upright people.
   - At 40 m a person is only about 13 px wide. The detector AP50 at that size is the perception agent's risk.
4. **Overconfident fused covariance** (NEES about 3–3.9) and clutter dragging a track can cause misses and false victims under consumer GNSS. Under that profile, T-COORD-1 passed in 92.5% of held-out runs, not 100% (section 7).
5. **The detector model in the fusion simulation is a placeholder**, so the T-COORD-1 numbers here are indicative only.
6. **Terrain.** Flat-ground projection over 10 m of relief adds up to about 2 m at p95. Use DEM ray casting if the map has height.
7. **Timing.** If images and poses come from different threads or ROS topics, latency × speed error appears (0.25 m at 50 ms, 5 m/s). Stamp each frame with the pose at render time.

---

## 10. Artifacts (all VERIFIED runs; `$G` = `spikes/geotag`)

The venv is at a local venv (Python 3.13.18). Run each script from `$G` with that venv's `bin/python`.

| File | What |
|---|---|
| `$G/geotag_core.py` | camera model, `pixel_to_ground`, `ground_to_pixel`, Jacobian covariance |
| `$G/noise_profiles.py` | nominal / consumer_ahrs / pessimistic σ values |
| `$G/validate.py` -> `validate_output.txt` | round trip, OpenCV, cameratransform, pyproj and PX4 GPS-process checks |
| `$G/mc_error.py` -> `mc_results.json`, `mc_error_vs_altitude.png`, `mc_error_budget.png`, `mc_error_sweeps.png` | section 4 |
| `$G/tolerance.py` -> `tolerance_results.json`, `tolerance_and_terrain.png`; `make_tables.py` -> `tolerance_tables_full.md` | section 5 |
| `$G/fusion_sim.py <profile>` -> `fusion_results_{nominal,consumer_ahrs,pessimistic}.json`, `fusion_{nominal,consumer_ahrs,pessimistic}.png`, `fusion_example_seed100_nominal.png` | section 7 (about 70 s per profile) |
| `$G/tune/` | covariance-inflation and confidence-weighting experiments (tuning seeds 20–49) |
| `$G/debug_seed.py` | failure-mode inspection (tuning seed 34) |

---

## 11. Sources

Several of these I saw only as search-result excerpts, because the hosts are blocked here (arxiv, readthedocs, raspberrypi.com, BYU and LiU servers).

- Pix4D, GSD / flight height: https://support.pix4d.com/hc/en-us/articles/202557469 ; Geonadir GSD worked example: https://help.geonadir.com/en/articles/11567009-how-is-a-dataset-gsd-calculated
- Raspberry Pi Camera v2 specs (3.04 mm, 62.2 x 48.8 deg, IMX219 3.68 x 2.76 mm): https://www.elektor.com/raspberry-pi-camera-module-v2 , https://www.makerlab-electronics.com/products/raspberry-pi-camera-module-v2-8-megapixels
- u-blox NEO-M8 product summary (2.0 / 2.5 m CEP): https://stgaws.robu.in/wp-content/uploads/2017/09/NEO-M8-FW3_ProductSummary_UBX-16000345.pdf ; NEO-M8N board listing: https://openelab.io/pl/products/u-blox-neo-m8n-0
- u-blox NEO-M8P datasheet (RTK 0.025 m + 1 ppm CEP): https://content.u-blox.com/sites/default/files/NEO-M8P_DataSheet_UBX-15016656.pdf ; https://roboflock-documentation.readthedocs.io/en/latest/_sources/hardware_docs/neo_m8p.rst.txt
- VectorNav VN-100 (2.0 deg magnetic heading, 0.5 / 1.0 deg pitch/roll): https://www.vectornav.com/products/VN-100 ; https://metromatics.com.au/wp-content/uploads/2025/12/VN100SMD-Datasheet-v7.0-DS100-SMD-70-R1.pdf
- Bosch BMP388 datasheet (±8 Pa ≈ ±0.66 m): https://cdn.sparkfun.com/assets/3/a/e/0/5/BST-BMP388-DS001.pdf ; Adafruit guide: https://learn.adafruit.com/adafruit-bmp388-bmp390-bmp3xx
- PX4 SITL Gazebo GPS plugin source (read and replicated): https://github.com/PX4/PX4-SITL_gazebo-classic/blob/main/src/gazebo_gps_plugin.cpp , https://github.com/PX4/PX4-SITL_gazebo-classic/blob/main/include/gazebo_gps_plugin.h ; PX4 Gazebo docs (gpsNoise): https://docs.px4.io/v1.12/en/simulation/gazebo.html ; GPS noise PR discussion: https://github.com/PX4/PX4-SITL_gazebo-classic/pull/82
- Gimbal pointing (vendor claim, better than 0.3 deg): https://insideunmannedsystems.com/?p=21408 , https://www.unmannedsystemstechnology.com/2017/04/octopus-isr-systems-selects-vectornav-gpsins-precision-gimbal-geo-lock/ (I am not sure which of the two pages carries the quote); NIFC UAS data accuracy: https://uas.nifc.gov/sites/default/files/sites/default/files/inline-files/UASD_Data%20Accuracy.pdf
- Geolocation error analyses: IEEE (Euler-angle errors dominate): https://www.infona.pl/resource/bwmeta1.element.ieee-art-000004408156 ; Applied Sciences 11:11067 (2021): https://mdpi-res.com/d_attachment/applsci/applsci-11-11067/article_deploy/applsci-11-11067.pdf ; Remote Sensing 15(2):389 (2023), doi 10.3390/rs15020389 ; BYU fixed-wing MAV geolocation (within 3 m): https://scholarsarchive.byu.edu/facpub/1502 ; AFRL tightly coupled INS/GPS/imaging: https://www.mobilityengineeringtech.com/component/content/article/5299-afrl-0121
- Timing/geotag latency (anecdotal): https://discuss.px4.io/t/v1-3-0-beta-testing/283?page=6 ; https://discuss.ardupilot.org/t/solution-to-the-mission-planner-image-tagging-issues/21365
- SRTM accuracy: https://pubs.usgs.gov/of/2011/1127/srtm.html ; Rodriguez et al. 2006: https://data-ww3.ifremer.fr/BIB/Rodriguez_etal_PERS2006.pdf
- cameratransform: Gerum et al., SoftwareX 10 (2019) 100333, doi 10.1016/j.softx.2019.100333, https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7453838/ ; docs https://cameratransform.readthedocs.io/en/stable/getting_started.html
- Multi-robot triage clustering (2 m gate, weighted centres): https://arxiv.org/pdf/2512.08754 ; GLIDE: https://arxiv.org/pdf/2509.14210 ; Rudol et al. 2024: https://arxiv.org/abs/2408.16501v1 ; Rudol & Doherty 2008: https://www.ida.liu.se/divisions/aiics/publications/AEROCONF-2008-Human-Body-Detection.pdf ; UMD/ARL multi-UAS clustering: https://cdcl.umd.edu/papers/scitech24.pdf
- Data association / gating: pytcl docs https://pytcl.readthedocs.io/en/stable/user_guide/data_association.html ; MOTLEE https://arxiv.org/pdf/2304.12175 ; MathWorks assignment methods https://www.mathworks.com/help/fusion/ug/introduction-to-assignment-methods-in-tracking-systems.html
- Log-odds / occupancy: https://arxiv.org/pdf/2212.08214 ; https://arxiv.org/pdf/1809.03870 ; https://homepages.inf.ed.ac.uk/msridhar/Teaching/MobileRobotics/Slides/S9_Mapping.pdf ; https://courses.cs.washington.edu/courses/cse571/07au/slides/08-mapping-occupancy.pdf
- Noisy-OR: UNO https://arxiv.org/pdf/1911.05611
