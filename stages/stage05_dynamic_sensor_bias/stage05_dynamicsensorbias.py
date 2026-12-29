import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm

# ============================================================
# SENSOR FUSION LEARNING
# Stage 5: Dynamic Sensor Bias Estimation
# ============================================================

# 1. SIMULATION PARAMETERS
DT = 0.1
DURATION = 40.0
N = int(DURATION / DT)
TIME = np.arange(N) * DT

GPS_INTERVAL = 10
GPS_STD = 2.0
ACCEL_STD = 0.15
GYRO_STD = 0.01
NUMBER_OF_SEEDS = 50

# Initial true sensor biases
TRUE_ACCEL_BIAS_INITIAL = 0.15       # m/s^2
TRUE_GYRO_BIAS_INITIAL = 0.015       # rad/s

# True bias random-walk strengths used by the simulated sensors.
# Units are per square-root second.
TRUE_ACCEL_BIAS_RW_STD = 0.025
TRUE_GYRO_BIAS_RW_STD = 0.0025

# Bias random-walk strengths assumed by the dynamic-bias EKF.
# These are starting values for this simulation, not universal sensor specs.
FILTER_ACCEL_BIAS_RW_STD = 0.025
FILTER_GYRO_BIAS_RW_STD = 0.0025

# Continuous-time process-noise spectral-density matrix:
# [accelerometer white noise, gyro white noise,
#  accelerometer bias random walk, gyro bias random walk]
QC_CONSTANT_BIAS = np.diag([
    ACCEL_STD**2,
    GYRO_STD**2,
    0.0,
    0.0
])

QC_DYNAMIC_BIAS = np.diag([
    ACCEL_STD**2,
    GYRO_STD**2,
    FILTER_ACCEL_BIAS_RW_STD**2,
    FILTER_GYRO_BIAS_RW_STD**2
])


# 2. VEHICLE MODEL
def wrap_angle(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def true_acceleration(t):
    if t < 8.0:
        return 0.5
    if t < 28.0:
        return 0.0
    return -0.2


def true_yaw_rate(t):
    if 8.0 <= t < 28.0:
        return 0.05
    return 0.0


def vehicle_dynamics(state, acceleration, yaw_rate):
    x, y, v, theta, ba, bg = state
    return np.array([
        v * np.cos(theta),
        v * np.sin(theta),
        acceleration,
        yaw_rate,
        0.0,
        0.0
    ])


# 3. RK4 STATE INTEGRATION
def rk4_predict(state, acceleration, yaw_rate, dt):
    k1 = vehicle_dynamics(state, acceleration, yaw_rate)
    k2 = vehicle_dynamics(state + 0.5 * dt * k1, acceleration, yaw_rate)
    k3 = vehicle_dynamics(state + 0.5 * dt * k2, acceleration, yaw_rate)
    k4 = vehicle_dynamics(state + dt * k3, acceleration, yaw_rate)

    predicted = state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    predicted[3] = wrap_angle(predicted[3])
    return predicted


# 4. CONTINUOUS-TIME JACOBIAN
def calculate_Fc(state):
    _, _, v, theta, _, _ = state
    Fc = np.zeros((6, 6))

    Fc[0, 2] = np.cos(theta)
    Fc[0, 3] = -v * np.sin(theta)
    Fc[1, 2] = np.sin(theta)
    Fc[1, 3] = v * np.cos(theta)
    Fc[2, 4] = -1.0
    Fc[3, 5] = -1.0
    return Fc


# 5. VAN LOAN DISCRETISATION
def calculate_van_loan(state, dt, Qc):
    Fc = calculate_Fc(state)

    # Noise inputs: acceleration, yaw rate, accel-bias drift, gyro-bias drift.
    L = np.zeros((6, 4))
    L[2, 0] = 1.0
    L[3, 1] = 1.0
    L[4, 2] = 1.0
    L[5, 3] = 1.0

    W = L @ Qc @ L.T

    M = np.zeros((12, 12))
    M[:6, :6] = Fc
    M[:6, 6:] = W
    M[6:, 6:] = -Fc.T

    E = expm(M * dt)
    Phi = E[:6, :6]
    V = E[:6, 6:]
    Qd = V @ Phi.T
    Qd = 0.5 * (Qd + Qd.T)
    return Phi, Qd


# 6. EKF INITIALISATION
def initialise_ekf(first_gps):
    state = np.array([
        first_gps[0], first_gps[1],
        5.0, 0.0, 0.0, 0.0
    ])

    P = np.diag([4.0, 4.0, 2.0, 0.5, 0.2, 0.05])

    H = np.zeros((2, 6))
    H[0, 0] = 1.0
    H[1, 1] = 1.0

    R = np.diag([GPS_STD**2, GPS_STD**2])
    return state, P, H, R


# 7. EKF PREDICTION
def ekf_predict(state, P, imu_accel, imu_gyro, dt, Qc):
    corrected_accel = imu_accel - state[4]
    corrected_gyro = imu_gyro - state[5]

    predicted_state = rk4_predict(
        state, corrected_accel, corrected_gyro, dt
    )

    Phi, Qd = calculate_van_loan(state, dt, Qc)
    predicted_P = Phi @ P @ Phi.T + Qd
    predicted_P = 0.5 * (predicted_P + predicted_P.T)

    return predicted_state, predicted_P


# 8. EKF GPS CORRECTION
def ekf_update(state, P, gps_measurement, H, R):
    innovation = gps_measurement - H @ state
    S = H @ P @ H.T + R

    K = np.linalg.solve(S, H @ P).T
    corrected_state = state + K @ innovation
    corrected_state[3] = wrap_angle(corrected_state[3])

    I = np.eye(6)
    A = I - K @ H

    # Joseph form helps preserve covariance symmetry and PSD.
    corrected_P = A @ P @ A.T + K @ R @ K.T
    corrected_P = 0.5 * (corrected_P + corrected_P.T)
    return corrected_state, corrected_P


# 9. SENSOR DATA GENERATION WITH TIME-VARYING TRUE BIASES
def generate_sensor_data(seed):
    rng = np.random.default_rng(seed)

    true_state = np.zeros((N, 6))
    true_state[0] = [
        0.0, 0.0, 5.0, 0.0,
        TRUE_ACCEL_BIAS_INITIAL,
        TRUE_GYRO_BIAS_INITIAL
    ]

    true_accel_bias = np.zeros(N)
    true_gyro_bias = np.zeros(N)
    true_accel_bias[0] = TRUE_ACCEL_BIAS_INITIAL
    true_gyro_bias[0] = TRUE_GYRO_BIAS_INITIAL

    imu_accel = np.zeros(N)
    imu_gyro = np.zeros(N)
    gps = np.full((N, 2), np.nan)

    for k in range(N):
        t = TIME[k]
        acceleration = true_acceleration(t)
        yaw_rate = true_yaw_rate(t)

        # Measurements contain true motion, current bias, and white noise.
        imu_accel[k] = (
            acceleration + true_accel_bias[k]
            + rng.normal(0.0, ACCEL_STD)
        )
        imu_gyro[k] = (
            yaw_rate + true_gyro_bias[k]
            + rng.normal(0.0, GYRO_STD)
        )

        if k % GPS_INTERVAL == 0:
            gps[k] = (
                true_state[k, :2]
                + rng.normal(0.0, GPS_STD, size=2)
            )

        if k < N - 1:
            # Bias random walk: variance grows in proportion to elapsed time.
            true_accel_bias[k + 1] = (
                true_accel_bias[k]
                + TRUE_ACCEL_BIAS_RW_STD * np.sqrt(DT)
                * rng.normal()
            )
            true_gyro_bias[k + 1] = (
                true_gyro_bias[k]
                + TRUE_GYRO_BIAS_RW_STD * np.sqrt(DT)
                * rng.normal()
            )

            true_state[k + 1] = rk4_predict(
                true_state[k], acceleration, yaw_rate, DT
            )
            true_state[k + 1, 4] = true_accel_bias[k + 1]
            true_state[k + 1, 5] = true_gyro_bias[k + 1]

    return (
        true_state, imu_accel, imu_gyro, gps,
        true_accel_bias, true_gyro_bias
    )


# 10. GPS-ONLY BASELINE
def gps_only_estimate(gps):
    estimate = np.zeros((N, 2))
    last_position = gps[0].copy()

    for k in range(N):
        if not np.isnan(gps[k, 0]):
            last_position = gps[k].copy()
        estimate[k] = last_position

    return estimate


# 11. IMU-ONLY DEAD RECKONING
def imu_only_estimate(first_gps, imu_accel, imu_gyro):
    estimate = np.zeros((N, 2))
    state = np.array([
        first_gps[0], first_gps[1], 5.0, 0.0, 0.0, 0.0
    ])

    for k in range(N):
        estimate[k] = state[:2]
        if k < N - 1:
            state = rk4_predict(state, imu_accel[k], imu_gyro[k], DT)

    return estimate


# 12. COMPLETE EKF WITH DIAGNOSTICS
def run_ekf(first_gps, imu_accel, imu_gyro, gps,
            Qc, gps_outage=False):
    state, P, H, R = initialise_ekf(first_gps)

    estimates = np.zeros((N, 6))
    covariances = np.zeros((N, 6, 6))
    uncertainty = np.zeros(N)
    min_eigenvalues = np.zeros(N)
    symmetry_errors = np.zeros(N)

    for k in range(N):
        estimates[k] = state
        covariances[k] = P

        uncertainty[k] = np.sqrt(max(0.0, P[0, 0] + P[1, 1]))
        min_eigenvalues[k] = np.min(np.linalg.eigvalsh(P))
        symmetry_errors[k] = np.max(np.abs(P - P.T))

        if not np.all(np.isfinite(P)):
            raise ValueError(f"Non-finite covariance at step {k}")

        if k == N - 1:
            break

        state, P = ekf_predict(
            state, P, imu_accel[k], imu_gyro[k], DT, Qc
        )

        gps_available = not np.isnan(gps[k + 1, 0])
        if gps_outage and 15.0 <= TIME[k + 1] < 25.0:
            gps_available = False

        if gps_available:
            state, P = ekf_update(state, P, gps[k + 1], H, R)

    return (
        estimates, uncertainty, min_eigenvalues,
        symmetry_errors, covariances
    )


# 13. METRICS
def calculate_rmse(estimate, truth):
    errors = estimate[:, :2] - truth[:, :2]
    return np.sqrt(np.mean(np.sum(errors**2, axis=1)))


def calculate_bias_rmse(estimated_bias, true_bias):
    return np.sqrt(np.mean((estimated_bias - true_bias)**2))


# 14. SINGLE EXPERIMENT
def run_experiment(seed=75):
    (
        truth, imu_accel, imu_gyro, gps,
        true_ba, true_bg
    ) = generate_sensor_data(seed)

    gps_estimate = gps_only_estimate(gps)
    imu_estimate = imu_only_estimate(gps[0], imu_accel, imu_gyro)

    constant_result = run_ekf(
        gps[0], imu_accel, imu_gyro, gps, QC_CONSTANT_BIAS
    )
    dynamic_result = run_ekf(
        gps[0], imu_accel, imu_gyro, gps, QC_DYNAMIC_BIAS
    )

    constant_estimate = constant_result[0]
    dynamic_estimate = dynamic_result[0]

    print("\n========== STAGE 5 SINGLE EXPERIMENT ==========")
    print(f"Seed: {seed}")
    print(f"GPS-only position RMSE: {calculate_rmse(gps_estimate, truth):.4f} m")
    print(f"IMU-only position RMSE: {calculate_rmse(imu_estimate, truth):.4f} m")
    print(f"Constant-bias EKF position RMSE: {calculate_rmse(constant_estimate, truth):.4f} m")
    print(f"Dynamic-bias EKF position RMSE: {calculate_rmse(dynamic_estimate, truth):.4f} m")

    print("\nBias estimation RMSE:")
    print(
        "Constant-bias EKF accelerometer:",
        f"{calculate_bias_rmse(constant_estimate[:, 4], true_ba):.6f} m/s^2"
    )
    print(
        "Dynamic-bias EKF accelerometer:",
        f"{calculate_bias_rmse(dynamic_estimate[:, 4], true_ba):.6f} m/s^2"
    )
    print(
        "Constant-bias EKF gyroscope:",
        f"{calculate_bias_rmse(constant_estimate[:, 5], true_bg):.6f} rad/s"
    )
    print(
        "Dynamic-bias EKF gyroscope:",
        f"{calculate_bias_rmse(dynamic_estimate[:, 5], true_bg):.6f} rad/s"
    )

    print("\nCovariance checks for dynamic-bias EKF:")
    print(f"Minimum covariance eigenvalue: {np.min(dynamic_result[2]):.10e}")
    print(f"Maximum covariance symmetry error: {np.max(dynamic_result[3]):.10e}")

    return {
        "truth": truth,
        "gps": gps,
        "gps_estimate": gps_estimate,
        "imu_estimate": imu_estimate,
        "constant_result": constant_result,
        "dynamic_result": dynamic_result,
        "true_ba": true_ba,
        "true_bg": true_bg
    }


# 15. MONTE CARLO EVALUATION
def monte_carlo_evaluation():
    gps_errors = []
    imu_errors = []
    constant_errors = []
    dynamic_errors = []
    constant_ba_errors = []
    dynamic_ba_errors = []
    constant_bg_errors = []
    dynamic_bg_errors = []

    for seed in range(NUMBER_OF_SEEDS):
        (
            truth, imu_accel, imu_gyro, gps,
            true_ba, true_bg
        ) = generate_sensor_data(seed)

        gps_estimate = gps_only_estimate(gps)
        imu_estimate = imu_only_estimate(gps[0], imu_accel, imu_gyro)

        constant_result = run_ekf(
            gps[0], imu_accel, imu_gyro, gps, QC_CONSTANT_BIAS
        )
        dynamic_result = run_ekf(
            gps[0], imu_accel, imu_gyro, gps, QC_DYNAMIC_BIAS
        )

        constant_estimate = constant_result[0]
        dynamic_estimate = dynamic_result[0]

        gps_errors.append(calculate_rmse(gps_estimate, truth))
        imu_errors.append(calculate_rmse(imu_estimate, truth))
        constant_errors.append(calculate_rmse(constant_estimate, truth))
        dynamic_errors.append(calculate_rmse(dynamic_estimate, truth))

        constant_ba_errors.append(
            calculate_bias_rmse(constant_estimate[:, 4], true_ba)
        )
        dynamic_ba_errors.append(
            calculate_bias_rmse(dynamic_estimate[:, 4], true_ba)
        )
        constant_bg_errors.append(
            calculate_bias_rmse(constant_estimate[:, 5], true_bg)
        )
        dynamic_bg_errors.append(
            calculate_bias_rmse(dynamic_estimate[:, 5], true_bg)
        )

    results = {
        "GPS-only": gps_errors,
        "IMU-only": imu_errors,
        "Constant-bias EKF": constant_errors,
        "Dynamic-bias EKF": dynamic_errors,
        "Constant EKF accel-bias RMSE": constant_ba_errors,
        "Dynamic EKF accel-bias RMSE": dynamic_ba_errors,
        "Constant EKF gyro-bias RMSE": constant_bg_errors,
        "Dynamic EKF gyro-bias RMSE": dynamic_bg_errors
    }

    print("\n========== STAGE 5 MONTE CARLO RESULTS ==========")
    for name, values in results.items():
        print(f"\n{name}")
        print(f"Mean: {np.mean(values):.6f}")
        print(f"Std:  {np.std(values):.6f}")
        print(f"Min:  {np.min(values):.6f}")
        print(f"Max:  {np.max(values):.6f}")

    return results


# 16. PLOTS
def plot_single_experiment(result):
    truth = result["truth"]
    gps = result["gps"]
    gps_estimate = result["gps_estimate"]
    imu_estimate = result["imu_estimate"]
    constant_estimate = result["constant_result"][0]
    dynamic_estimate = result["dynamic_result"][0]

    plt.figure(figsize=(10, 7))
    plt.plot(truth[:, 0], truth[:, 1], label="Ground truth", linewidth=2)
    plt.scatter(gps[:, 0], gps[:, 1], label="GPS", s=18)
    plt.plot(gps_estimate[:, 0], gps_estimate[:, 1], label="GPS-only")
    plt.plot(imu_estimate[:, 0], imu_estimate[:, 1], label="IMU-only")
    plt.plot(constant_estimate[:, 0], constant_estimate[:, 1],
             label="Constant-bias EKF")
    plt.plot(dynamic_estimate[:, 0], dynamic_estimate[:, 1],
             label="Dynamic-bias EKF")
    plt.xlabel("X position (m)")
    plt.ylabel("Y position (m)")
    plt.title("Stage 5: Trajectory Comparison")
    plt.legend()
    plt.grid()
    plt.axis("equal")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(TIME, result["true_ba"], label="True accelerometer bias")
    plt.plot(TIME, constant_estimate[:, 4],
             label="Constant-bias EKF estimate")
    plt.plot(TIME, dynamic_estimate[:, 4],
             label="Dynamic-bias EKF estimate")
    plt.xlabel("Time (s)")
    plt.ylabel("Accelerometer bias (m/s²)")
    plt.title("Accelerometer Bias Tracking")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(TIME, result["true_bg"], label="True gyroscope bias")
    plt.plot(TIME, constant_estimate[:, 5],
             label="Constant-bias EKF estimate")
    plt.plot(TIME, dynamic_estimate[:, 5],
             label="Dynamic-bias EKF estimate")
    plt.xlabel("Time (s)")
    plt.ylabel("Gyroscope bias (rad/s)")
    plt.title("Gyroscope Bias Tracking")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 5))
    constant_error = np.linalg.norm(
        constant_estimate[:, :2] - truth[:, :2], axis=1
    )
    dynamic_error = np.linalg.norm(
        dynamic_estimate[:, :2] - truth[:, :2], axis=1
    )
    plt.plot(TIME, constant_error, label="Constant-bias EKF")
    plt.plot(TIME, dynamic_error, label="Dynamic-bias EKF")
    plt.xlabel("Time (s)")
    plt.ylabel("Position error (m)")
    plt.title("Position Error Comparison")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()


def plot_monte_carlo(results):
    names = [
        "GPS-only", "IMU-only",
        "Constant-bias EKF", "Dynamic-bias EKF"
    ]
    plt.figure(figsize=(9, 5))
    plt.boxplot([results[name] for name in names], labels=names)
    plt.ylabel("Position RMSE (m)")
    plt.title("Stage 5 Monte Carlo Position Performance")
    plt.grid(axis="y")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(9, 5))
    plt.boxplot([
        results["Constant EKF accel-bias RMSE"],
        results["Dynamic EKF accel-bias RMSE"]
    ], labels=["Constant-bias EKF", "Dynamic-bias EKF"])
    plt.ylabel("Accelerometer bias RMSE (m/s²)")
    plt.title("Accelerometer Bias Estimation Performance")
    plt.grid(axis="y")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(9, 5))
    plt.boxplot([
        results["Constant EKF gyro-bias RMSE"],
        results["Dynamic EKF gyro-bias RMSE"]
    ], labels=["Constant-bias EKF", "Dynamic-bias EKF"])
    plt.ylabel("Gyroscope bias RMSE (rad/s)")
    plt.title("Gyroscope Bias Estimation Performance")
    plt.grid(axis="y")
    plt.tight_layout()
    plt.show()


# 17. MAIN
if __name__ == "__main__":
    single_result = run_experiment(seed=75)
    plot_single_experiment(single_result)

    monte_carlo_results = monte_carlo_evaluation()
    plot_monte_carlo(monte_carlo_results)

    print("\nStage 5 dynamic sensor bias experiment completed.")
