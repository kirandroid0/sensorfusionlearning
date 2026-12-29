"""
Stage 4: mathematically consistent EKF.

Uses RK4 motion and exact covariance discretisation (common/ekf_van_loan.py),
then checks that the covariance stays symmetric and positive semi-definite,
with and without a GPS outage. Sensor biases are constant in this stage.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

import ekf_van_loan as ekf
from ekf_math import position_rmse
from plotting import box_figure, line_figure

SEED = 75
NUMBER_OF_SEEDS = 50
OUTAGE = (15.0, 25.0)  # seconds
TOLERANCE = 1e-10      # allowed rounding error in the covariance checks


def run_experiment(seed):
    truth, imu_accel, imu_gyro, gps = ekf.generate_sensor_data(
        seed, drifting_bias=False
    )
    gps_only = ekf.gps_only_estimate(gps)
    imu_only = ekf.imu_only_estimate(gps[0], imu_accel, imu_gyro)
    normal = ekf.run_ekf(imu_accel, imu_gyro, gps, ekf.QC_CONSTANT_BIAS)
    outage = ekf.run_ekf(
        imu_accel, imu_gyro, gps, ekf.QC_CONSTANT_BIAS, outage=OUTAGE
    )

    print("\n========== SINGLE RUN RESULTS ==========")
    print("GPS-only RMSE:", position_rmse(gps_only, truth))
    print("IMU-only RMSE:", position_rmse(imu_only, truth))
    print("EKF RMSE:", position_rmse(normal["estimates"], truth))
    print("EKF with GPS outage RMSE:", position_rmse(outage["estimates"], truth))
    print("Maximum normal uncertainty:", np.max(normal["uncertainty"]))
    print("Maximum outage uncertainty:", np.max(outage["uncertainty"]))

    print("\n========== COVARIANCE VALIDATION ==========")
    for name, result in (("Normal", normal), ("Outage", outage)):
        min_eigenvalue = np.min(result["min_eigenvalues"])
        asymmetry = np.max(result["symmetry_errors"])
        print(f"{name} GPS:")
        print("Minimum eigenvalue:", min_eigenvalue,
              "PASS" if min_eigenvalue >= -TOLERANCE else "WARNING: not PSD")
        print("Maximum symmetry error:", asymmetry,
              "PASS" if asymmetry <= TOLERANCE else "WARNING: not symmetric")

    return truth, gps, gps_only, imu_only, normal, outage


def monte_carlo_evaluation():
    errors = {"GPS-only": [], "IMU-only": [], "EKF": []}
    for seed in range(NUMBER_OF_SEEDS):
        truth, imu_accel, imu_gyro, gps = ekf.generate_sensor_data(
            seed, drifting_bias=False
        )
        estimates = {
            "GPS-only": ekf.gps_only_estimate(gps),
            "IMU-only": ekf.imu_only_estimate(gps[0], imu_accel, imu_gyro),
            "EKF": ekf.run_ekf(
                imu_accel, imu_gyro, gps, ekf.QC_CONSTANT_BIAS
            )["estimates"],
        }
        for name, estimate in estimates.items():
            errors[name].append(position_rmse(estimate, truth))

    print("\n========== MONTE CARLO RESULTS ==========")
    for name, values in errors.items():
        print(f"\n{name}")
        print("Mean RMSE:", np.mean(values))
        print("Standard deviation:", np.std(values))
        print("Minimum:", np.min(values))
        print("Maximum:", np.max(values))
    return errors


def plot_results(truth, gps, gps_only, imu_only, normal, outage):
    ax = line_figure(
        "Vehicle Trajectory Comparison", "X position (m)", "Y position (m)",
        [(path[:, 0], path[:, 1], label) for path, label in (
            (truth, "Ground truth"), (gps_only, "GPS-only"),
            (imu_only, "IMU-only"), (normal["estimates"], "EKF"),
        )],
        size=(10, 7), equal=True,
    )
    ax.scatter(gps[:, 0], gps[:, 1], s=20, label="GPS")
    ax.legend()

    def error(result):
        return np.linalg.norm(result["estimates"][:, :2] - truth[:, :2], axis=1)

    for title, ylabel, normal_line, outage_line in (
        ("Position Error During GPS Outage", "Position error (m)",
         error(normal), error(outage)),
        ("EKF Position Uncertainty", "Position uncertainty (m)",
         normal["uncertainty"], outage["uncertainty"]),
    ):
        ax = line_figure(title, "Time (s)", ylabel, [
            (ekf.TIME, normal_line, "Normal GPS"),
            (ekf.TIME, outage_line, "GPS outage"),
        ])
        ax.axvspan(*OUTAGE, alpha=0.2, label="GPS outage interval")
        ax.legend()


def main():
    plot_results(*run_experiment(SEED))
    box_figure("Monte Carlo Localization Performance", "Position RMSE (m)",
               monte_carlo_evaluation())
    print("\nStage 4 validation completed.")
    plt.show()


if __name__ == "__main__":
    main()
