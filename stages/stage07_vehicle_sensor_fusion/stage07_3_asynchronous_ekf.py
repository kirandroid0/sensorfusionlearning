"""
SENSOR FUSION LEARNING
STAGE 7.3: ASYNCHRONOUS IMU-GPS EKF INTEGRATION

Loads Stage 7.2 CSV datasets and runs two filters:
1. Standard EKF: accepts every GPS measurement.
2. Adaptive robust EKF: gates or downweights GPS using NIS.

State: [x, y, v, heading, accel_bias, gyro_bias]
IMU: 100 Hz, GPS: 1 Hz.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

DATA_DIR = Path("stage07_2_data")
OUTPUT_DIR = Path("stage07_3_results")
MANOEUVRES = ("straight", "constant_turn", "s_curve", "lane_change")

DT = 0.01
GPS_STD = 2.0
ACCEL_NOISE_STD = 0.15
GYRO_NOISE_STD = 0.01
ACCEL_BIAS_RW_STD = 0.025
GYRO_BIAS_RW_STD = 0.0025

# Stage 6 adaptive GPS-rejection settings.
ADAPTIVE_GATE = 11.83
HARD_REJECTION_GATE = 25.0
MAX_COVARIANCE_INFLATION = 5.0

STATE_SIZE = 6
H = np.array([
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
])
R_GPS = np.diag([GPS_STD**2, GPS_STD**2])


def load_dataset(manoeuvre):
    truth_path = DATA_DIR / f"{manoeuvre}_ground_truth.csv"
    imu_path = DATA_DIR / f"{manoeuvre}_imu.csv"
    gps_path = DATA_DIR / f"{manoeuvre}_gps.csv"

    for path in (truth_path, imu_path, gps_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run stage07_2_sensor_simulation.py first."
            )

    truth = np.genfromtxt(truth_path, delimiter=",", names=True)
    imu = np.genfromtxt(imu_path, delimiter=",", names=True)
    gps = np.genfromtxt(gps_path, delimiter=",", names=True)

    if len(truth) != 6001 or len(imu) != 6001 or len(gps) != 61:
        raise ValueError(
            f"Unexpected sample counts for {manoeuvre}: "
            f"truth={len(truth)}, IMU={len(imu)}, GPS={len(gps)}"
        )
    if not np.allclose(truth["time"], imu["time"], atol=1e-9):
        raise ValueError("Ground-truth and IMU timestamps do not align.")
    if not np.allclose(np.diff(imu["time"]), DT, atol=1e-8):
        raise ValueError("IMU data is not sampled at 100 Hz.")
    if not np.allclose(np.diff(gps["time"]), 1.0, atol=1e-8):
        raise ValueError("GPS data is not sampled at 1 Hz.")

    return truth, imu, gps


def wrap_angle(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def predict(state, covariance, accel_measurement, gyro_measurement):
    """One 100 Hz EKF prediction using measured longitudinal acceleration."""
    x, y, velocity, heading, accel_bias, gyro_bias = state
    accel = accel_measurement - accel_bias
    yaw_rate = gyro_measurement - gyro_bias

    c = np.cos(heading)
    s = np.sin(heading)

    predicted = state.copy()
    predicted[0] = x + velocity * c * DT + 0.5 * accel * c * DT**2
    predicted[1] = y + velocity * s * DT + 0.5 * accel * s * DT**2
    predicted[2] = velocity + accel * DT
    predicted[3] = wrap_angle(heading + yaw_rate * DT)

    F = np.eye(STATE_SIZE)
    F[0, 2] = c * DT
    F[0, 3] = -velocity * s * DT - 0.5 * accel * s * DT**2
    F[0, 4] = -0.5 * c * DT**2
    F[1, 2] = s * DT
    F[1, 3] = velocity * c * DT + 0.5 * accel * c * DT**2
    F[1, 4] = -0.5 * s * DT**2
    F[2, 4] = -DT
    F[3, 5] = -DT

    # Discrete process-noise mapping for accel, gyro, and both bias random walks.
    G = np.zeros((STATE_SIZE, 4))
    G[0, 0] = 0.5 * c * DT**2
    G[1, 0] = 0.5 * s * DT**2
    G[2, 0] = DT
    G[3, 1] = DT
    G[4, 2] = np.sqrt(DT)
    G[5, 3] = np.sqrt(DT)
    noise_cov = np.diag([
        ACCEL_NOISE_STD**2,
        GYRO_NOISE_STD**2,
        ACCEL_BIAS_RW_STD**2,
        GYRO_BIAS_RW_STD**2,
    ])
    Q = G @ noise_cov @ G.T

    predicted_covariance = F @ covariance @ F.T + Q
    predicted_covariance = 0.5 * (
        predicted_covariance + predicted_covariance.T
    )
    return predicted, predicted_covariance


def gps_update(state, covariance, measurement, mode):
    """GPS correction. mode is 'standard' or 'adaptive'."""
    innovation = measurement - H @ state
    S = H @ covariance @ H.T + R_GPS
    nis = float(innovation.T @ np.linalg.solve(S, innovation))
    accepted = True
    inflation = 1.0
    R_used = R_GPS

    if mode == "adaptive":
        if nis >= HARD_REJECTION_GATE:
            accepted = False
        elif nis > ADAPTIVE_GATE:
            inflation = min(
                MAX_COVARIANCE_INFLATION,
                nis / ADAPTIVE_GATE,
            )
            R_used = R_GPS * inflation

    if not accepted:
        return state, covariance, nis, False, inflation

    S_used = H @ covariance @ H.T + R_used
    K = np.linalg.solve(S_used, H @ covariance).T
    updated_state = state + K @ innovation
    updated_state[3] = wrap_angle(updated_state[3])

    # Joseph-form covariance update for numerical stability.
    I_KH = np.eye(STATE_SIZE) - K @ H
    updated_covariance = (
        I_KH @ covariance @ I_KH.T + K @ R_used @ K.T
    )
    updated_covariance = 0.5 * (
        updated_covariance + updated_covariance.T
    )
    return updated_state, updated_covariance, nis, True, inflation


def run_filter(truth, imu, gps, mode):
    n = len(imu)
    states = np.zeros((n, STATE_SIZE))
    covariances = np.zeros((n, STATE_SIZE, STATE_SIZE))
    nis_values = np.full(n, np.nan)
    gps_accepted = np.zeros(n, dtype=bool)
    gps_inflation = np.full(n, np.nan)

    # Initial position comes from the first GPS fix. Initial speed/heading
    # are deliberately simple assumptions and are shared by both filters.
    state = np.array([gps["x"][0], gps["y"][0], 5.0, 0.0, 0.0, 0.0])
    covariance = np.diag([4.0, 4.0, 4.0, 0.5, 0.2, 0.05])

    gps_indices = np.rint(gps["time"] / DT).astype(int)
    gps_by_index = {int(index): i for i, index in enumerate(gps_indices)}

    states[0] = state
    covariances[0] = covariance

    for k in range(1, n):
        state, covariance = predict(
            state,
            covariance,
            float(imu["accel_x"][k - 1]),
            float(imu["gyro_z"][k - 1]),
        )

        if k in gps_by_index:
            j = gps_by_index[k]
            measurement = np.array([gps["x"][j], gps["y"][j]])
            state, covariance, nis, accepted, inflation = gps_update(
                state, covariance, measurement, mode
            )
            nis_values[k] = nis
            gps_accepted[k] = accepted
            gps_inflation[k] = inflation

        states[k] = state
        covariances[k] = covariance

    position_error = states[:, :2] - np.column_stack((truth["x"], truth["y"]))
    position_rmse = float(np.sqrt(np.mean(np.sum(position_error**2, axis=1))))

    return {
        "states": states,
        "covariances": covariances,
        "nis": nis_values,
        "gps_accepted": gps_accepted,
        "gps_inflation": gps_inflation,
        "position_rmse": position_rmse,
        "position_error": position_error,
    }


def save_and_plot(manoeuvre, truth, gps, standard, adaptive):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    time = truth["time"]

    output = np.column_stack([
        time,
        standard["states"],
        adaptive["states"],
        standard["position_error"],
        adaptive["position_error"],
    ])
    header = (
        "time,standard_x,standard_y,standard_v,standard_heading,"
        "standard_accel_bias,standard_gyro_bias,adaptive_x,adaptive_y,"
        "adaptive_v,adaptive_heading,adaptive_accel_bias,adaptive_gyro_bias,"
        "standard_error_x,standard_error_y,adaptive_error_x,adaptive_error_y"
    )
    np.savetxt(
        OUTPUT_DIR / f"{manoeuvre}_ekf_estimates.csv",
        output, delimiter=",", header=header, comments="",
    )

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Stage 7.3: Asynchronous IMU-GPS EKF, {manoeuvre.replace('_', ' ').title()}")

    axes[0, 0].plot(truth["x"], truth["y"], label="Ground truth", linewidth=2)
    axes[0, 0].plot(standard["states"][:, 0], standard["states"][:, 1], label="Standard EKF")
    axes[0, 0].plot(adaptive["states"][:, 0], adaptive["states"][:, 1], label="Adaptive EKF")
    axes[0, 0].scatter(gps["x"], gps["y"], s=12, alpha=0.5, label="GPS")
    outliers = gps["outlier"].astype(bool)
    axes[0, 0].scatter(gps["x"][outliers], gps["y"][outliers], marker="x", s=65, label="Injected outlier")
    axes[0, 0].set_title("Trajectory comparison")
    axes[0, 0].set_xlabel("X (m)")
    axes[0, 0].set_ylabel("Y (m)")
    axes[0, 0].axis("equal")
    axes[0, 0].grid(True)
    axes[0, 0].legend()

    axes[0, 1].plot(time, standard["position_error"][:, 0], label="Standard X error")
    axes[0, 1].plot(time, adaptive["position_error"][:, 0], label="Adaptive X error")
    axes[0, 1].plot(time, standard["position_error"][:, 1], label="Standard Y error", alpha=0.7)
    axes[0, 1].plot(time, adaptive["position_error"][:, 1], label="Adaptive Y error", alpha=0.7)
    axes[0, 1].set_title("Position error components")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Error (m)")
    axes[0, 1].grid(True)
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].plot(time, standard["states"][:, 2], label="Estimated speed")
    axes[1, 0].plot(time, truth["velocity"], label="True speed", alpha=0.8)
    axes[1, 0].set_title("Speed estimation")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("m/s")
    axes[1, 0].grid(True)
    axes[1, 0].legend()

    gps_times = gps["time"]
    standard_nis = standard["nis"][np.isfinite(standard["nis"])]
    adaptive_nis = adaptive["nis"][np.isfinite(adaptive["nis"])]
    axes[1, 1].plot(gps_times[1:], standard_nis, "o-", label="Standard NIS")
    axes[1, 1].plot(gps_times[1:], adaptive_nis, "x--", label="Adaptive NIS")
    axes[1, 1].axhline(9.21, linestyle=":", label="99% 2D chi-square reference")
    axes[1, 1].set_title("GPS innovation consistency")
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_ylabel("NIS")
    axes[1, 1].grid(True)
    axes[1, 1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{manoeuvre}_ekf_comparison.png", dpi=160)
    plt.show()


def main():
    summary_rows = []
    for manoeuvre in MANOEUVRES:
        truth, imu, gps = load_dataset(manoeuvre)
        standard = run_filter(truth, imu, gps, mode="standard")
        adaptive = run_filter(truth, imu, gps, mode="adaptive")

        # GPS outlier classification
        gps_indices = np.rint(gps["time"] / DT).astype(int)

        accepted = adaptive["gps_accepted"][gps_indices[1:]]
        actual_outliers = gps["outlier"].astype(bool)[1:]

        rejected = ~accepted

        TP = int(np.sum(rejected & actual_outliers))
        FP = int(np.sum(rejected & ~actual_outliers))
        FN = int(np.sum(accepted & actual_outliers))
        TN = int(np.sum(accepted & ~actual_outliers))

        print("\nGPS OUTLIER CLASSIFICATION")
        print(f"True positives:  {TP}")
        print(f"False positives: {FP}")
        print(f"False negatives: {FN}")
        print(f"True negatives:  {TN}")

        

        accepted_count = int(np.sum(adaptive["gps_accepted"]))
        # The first GPS fix initializes position and is not a filter update.
        rejected = (len(gps) - 1) - accepted_count
        summary_rows.append((
            manoeuvre,
            standard["position_rmse"],
            adaptive["position_rmse"],
            accepted_count,
            rejected,
        ))

        print(f"\n========== {manoeuvre.upper()} ==========")
        print(f"Standard EKF position RMSE: {standard['position_rmse']:.3f} m")
        print(f"Adaptive EKF position RMSE: {adaptive['position_rmse']:.3f} m")
        print(f"Adaptive GPS updates accepted: {accepted_count}")
        print(f"Adaptive GPS updates rejected: {rejected}")
        print("Validation: completed")

        save_and_plot(manoeuvre, truth, gps, standard, adaptive)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = np.array([
        [row[1], row[2], row[3], row[4]] for row in summary_rows
    ])
    np.savetxt(
        OUTPUT_DIR / "summary.csv",
        summary,
        delimiter=",",
        header="standard_position_rmse,adaptive_position_rmse,gps_updates_accepted,gps_updates_rejected",
        comments="",
    )

    print("\n========== OVERALL SUMMARY ==========")
    for row in summary_rows:
        print(
            f"{row[0]:<15} standard={row[1]:.3f} m, "
            f"adaptive={row[2]:.3f} m, "
            f"accepted={row[3]}, rejected={row[4]}"
        )
    print(f"\nResults saved in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
