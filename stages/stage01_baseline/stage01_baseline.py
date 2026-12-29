"""
Stage 1: baseline comparison of GPS only, IMU only, and the fused EKF.

GPS is noisy but does not drift; the IMU is smooth but drifts because its
biases are integrated. The EKF should beat both.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

from ekf_core import (
    TIME, calculate_gps_only, calculate_imu_only, generate_simulation, run_ekf,
)
from ekf_math import position_rmse
from plotting import finish

SEED = 75


def main():
    truth, imu_accel, imu_gyro, gps = generate_simulation(SEED)
    ekf_rmse, estimated, ekf_error, uncertainty = run_ekf(
        truth, imu_accel, imu_gyro, gps
    )
    gps_only = calculate_gps_only(gps)
    imu_only = calculate_imu_only(imu_accel, imu_gyro, gps)

    print("========== STAGE 1: BASELINE ==========")
    print(f"Seed: {SEED}")
    print(f"GPS-only RMSE: {position_rmse(gps_only, truth):.4f} m")
    print(f"IMU-only RMSE: {position_rmse(imu_only, truth):.4f} m")
    print(f"EKF RMSE:      {ekf_rmse:.4f} m")

    fig, (trajectory, error) = plt.subplots(
        1, 2, figsize=(13, 5), layout="constrained"
    )
    fixes = gps[~np.isnan(gps[:, 0])]
    trajectory.scatter(*fixes.T, s=14, label="GPS measurements")
    for path, label in (
        (truth, "Ground truth"),
        (gps_only, "GPS-only (last fix held)"),
        (imu_only, "IMU-only dead reckoning"),
        (estimated, "EKF"),
    ):
        trajectory.plot(path[:, 0], path[:, 1], label=label)
    finish(trajectory, "Localization trajectories",
           "X position (m)", "Y position (m)")

    error.plot(TIME, ekf_error, label="EKF position error")
    error.plot(TIME, uncertainty, label="EKF position uncertainty")
    finish(error, "EKF error and uncertainty", "Time (s)", "Distance (m)")
    plt.show()


if __name__ == "__main__":
    main()
