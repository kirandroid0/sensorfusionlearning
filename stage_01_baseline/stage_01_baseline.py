import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

from ekf_core import (
    generate_simulation, run_ekf, calculate_gps_only,
    calculate_imu_only, position_rmse, DT, N
)

SEED = 75

truth, imu_accel, imu_gyro, gps = generate_simulation(SEED)

# Baseline uses the Van Loan covariance model.
ekf_rmse, estimated, ekf_error, uncertainty = run_ekf(
    truth, imu_accel, imu_gyro, gps, model="van_loan"
)

gps_only = calculate_gps_only(gps)
imu_only = calculate_imu_only(imu_accel, imu_gyro, gps)

gps_rmse = position_rmse(gps_only, truth)
imu_rmse = position_rmse(imu_only, truth)

print("========== STAGE 1: BASELINE ==========")
print(f"Seed: {SEED}")
print(f"GPS-only RMSE: {gps_rmse:.4f} m")
print(f"IMU-only RMSE: {imu_rmse:.4f} m")
print(f"EKF RMSE:      {ekf_rmse:.4f} m")

time = np.arange(N) * DT

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(truth[:, 0], truth[:, 1], label="Ground truth")
valid_gps = ~np.isnan(gps[:, 0])
axes[0].scatter(gps[valid_gps, 0], gps[valid_gps, 1],
                s=14, label="GPS measurements")
axes[0].plot(gps_only[:, 0], gps_only[:, 1],
             label="GPS-only (zero-order hold)")
axes[0].plot(imu_only[:, 0], imu_only[:, 1],
             label="IMU-only dead reckoning")
axes[0].plot(estimated[:, 0], estimated[:, 1],
             label="EKF")
axes[0].set_title("Localization trajectories")
axes[0].set_xlabel("X position (m)")
axes[0].set_ylabel("Y position (m)")
axes[0].legend()
axes[0].grid()

axes[1].plot(time, ekf_error, label="EKF position error")
axes[1].plot(time, uncertainty, label="EKF position uncertainty")
axes[1].set_title("EKF error and uncertainty")
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("Distance (m)")
axes[1].legend()
axes[1].grid()

plt.tight_layout()
plt.show()
