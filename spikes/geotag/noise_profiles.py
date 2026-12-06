"""Noise profiles (1-sigma). Sources and reasoning: docs/research/03-geotagging.md section 3."""
import numpy as np
D = np.radians
PROFILES = {
    # GPS 1.0 m/axis ~ PX4 SITL default GPS bias process (replicated: 0.97 m); baro 0.5 m (BMP388 +-0.5..0.66 m);
    # roll/pitch 1.0 deg (VN-100 dynamic), yaw 2.0 deg (VN-100 magnetic heading); pixel 3 px & 20 ms timing = assumptions
    "nominal": dict(sigma_xy=1.0, sigma_z=0.5, sigma_rp=D(1.0), sigma_yaw=D(2.0), sigma_px=3.0,
                    sigma_t=0.020, speed=5.0),
    # GPS = NEO-M8N 2.5 m CEP standalone -> sigma = CEP/1.1774 = 2.12 m/axis; 2x attitude, 2.5x yaw, 2x pixel (assumed)
    "pessimistic": dict(sigma_xy=2.5 / 1.1774, sigma_z=1.0, sigma_rp=D(2.0), sigma_yaw=D(5.0), sigma_px=6.0,
                        sigma_t=0.050, speed=5.0),
    # recommended evaluation profile: consumer GNSS (NEO-M8N 2.5 m CEP) + AHRS-class attitude (VN-100), baro 0.5 m
    "consumer_ahrs": dict(sigma_xy=2.5 / 1.1774, sigma_z=0.5, sigma_rp=D(1.0), sigma_yaw=D(2.0), sigma_px=3.0,
                          sigma_t=0.020, speed=5.0),
}
