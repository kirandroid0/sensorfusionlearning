
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm


# ============================================================
# 1. SIMULATION PARAMETERS
# ============================================================

DT = 0.1
DURATION = 40.0

N = int(DURATION / DT)
TIME = np.arange(N) * DT

GPS_INTERVAL = 10

GPS_STD = 2.0
ACCEL_STD = 0.15
GYRO_STD = 0.01

TRUE_ACCEL_BIAS = 0.15
TRUE_GYRO_BIAS = 0.015

NUMBER_OF_SEEDS = 50

# Illustrative continuous-time noise spectral densities.
QC = np.diag([
    ACCEL_STD**2,
    GYRO_STD**2,
    0.0,
    0.0
])


# ============================================================
# 2. VEHICLE MODEL
# ============================================================

def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def true_acceleration(t):

    if t < 8.0:
        return 0.5

    elif t < 28.0:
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


# ============================================================
# 3. RK4 STATE INTEGRATION
# ============================================================

def rk4_predict(state, acceleration, yaw_rate, dt):

    k1 = vehicle_dynamics(
        state, acceleration, yaw_rate
    )

    k2 = vehicle_dynamics(
        state + 0.5 * dt * k1,
        acceleration, yaw_rate
    )

    k3 = vehicle_dynamics(
        state + 0.5 * dt * k2,
        acceleration, yaw_rate
    )

    k4 = vehicle_dynamics(
        state + dt * k3,
        acceleration, yaw_rate
    )

    predicted = state + (dt / 6.0) * (
        k1 + 2*k2 + 2*k3 + k4
    )

    predicted[3] = wrap_angle(predicted[3])

    return predicted


# ============================================================
# 4. CONTINUOUS-TIME JACOBIAN
# ============================================================

def calculate_Fc(state):

    x, y, v, theta, ba, bg = state

    Fc = np.zeros((6, 6))

    Fc[0, 2] = np.cos(theta)
    Fc[0, 3] = -v * np.sin(theta)

    Fc[1, 2] = np.sin(theta)
    Fc[1, 3] = v * np.cos(theta)

    Fc[2, 4] = -1.0
    Fc[3, 5] = -1.0

    return Fc


# ============================================================
# 5. VAN LOAN DISCRETISATION
# ============================================================

def calculate_van_loan(state, dt, Qc):

    Fc = calculate_Fc(state)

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


# ============================================================
# 6. EKF INITIALISATION
# ============================================================

def initialise_ekf(first_gps):

    state = np.array([
        first_gps[0],
        first_gps[1],
        5.0,
        0.0,
        0.0,
        0.0
    ])

    P = np.diag([
        4.0,
        4.0,
        2.0,
        0.5,
        0.2,
        0.05
    ])

    H = np.zeros((2, 6))

    H[0, 0] = 1.0
    H[1, 1] = 1.0

    R = np.diag([
        GPS_STD**2,
        GPS_STD**2
    ])

    return state, P, H, R


# ============================================================
# 7. EKF PREDICTION
# ============================================================

def ekf_predict(state, P, imu_accel, imu_gyro, dt):

    corrected_accel = imu_accel - state[4]
    corrected_gyro = imu_gyro - state[5]

    predicted_state = rk4_predict(
        state,
        corrected_accel,
        corrected_gyro,
        dt
    )

    Phi, Qd = calculate_van_loan(
        state,
        dt,
        QC
    )

    predicted_P = (
        Phi @ P @ Phi.T + Qd
    )

    predicted_P = 0.5 * (
        predicted_P + predicted_P.T
    )

    return predicted_state, predicted_P


# ============================================================
# 8. EKF GPS CORRECTION
# ============================================================

def ekf_update(state, P, gps_measurement, H, R):

    innovation = gps_measurement - H @ state

    S = H @ P @ H.T + R

    K = np.linalg.solve(
        S,
        H @ P
    ).T

    corrected_state = state + K @ innovation

    corrected_state[3] = wrap_angle(
        corrected_state[3]
    )

    I = np.eye(6)

    A = I - K @ H

    corrected_P = (
        A @ P @ A.T
        + K @ R @ K.T
    )

    corrected_P = 0.5 * (
        corrected_P + corrected_P.T
    )

    return corrected_state, corrected_P


# ============================================================
# 9. SENSOR DATA GENERATION
# ============================================================

def generate_sensor_data(seed):

    rng = np.random.default_rng(seed)

    true_state = np.zeros((N, 6))

    true_state[0] = [
        0.0, 0.0, 5.0, 0.0,
        TRUE_ACCEL_BIAS,
        TRUE_GYRO_BIAS
    ]

    imu_accel = np.zeros(N)
    imu_gyro = np.zeros(N)

    gps = np.full((N, 2), np.nan)

    for k in range(N):

        t = TIME[k]

        acceleration = true_acceleration(t)
        yaw_rate = true_yaw_rate(t)

        imu_accel[k] = (
            acceleration
            + TRUE_ACCEL_BIAS
            + rng.normal(0, ACCEL_STD)
        )

        imu_gyro[k] = (
            yaw_rate
            + TRUE_GYRO_BIAS
            + rng.normal(0, GYRO_STD)
        )

        if k % GPS_INTERVAL == 0:

            gps[k] = (
                true_state[k, :2]
                + rng.normal(0, GPS_STD, size=2)
            )

        if k < N - 1:

            true_state[k + 1] = rk4_predict(
                true_state[k],
                acceleration,
                yaw_rate,
                DT
            )

            true_state[k + 1, 4] = TRUE_ACCEL_BIAS
            true_state[k + 1, 5] = TRUE_GYRO_BIAS

    return true_state, imu_accel, imu_gyro, gps


# ============================================================
# 10. GPS-ONLY BASELINE
# ============================================================

def gps_only_estimate(gps):

    estimate = np.zeros((N, 2))

    last_position = gps[0].copy()

    for k in range(N):

        if not np.isnan(gps[k, 0]):
            last_position = gps[k].copy()

        estimate[k] = last_position

    return estimate


# ============================================================
# 11. IMU-ONLY DEAD RECKONING
# ============================================================

def imu_only_estimate(first_gps, imu_accel, imu_gyro):

    estimate = np.zeros((N, 2))

    state = np.array([
        first_gps[0],
        first_gps[1],
        5.0,
        0.0,
        0.0,
        0.0
    ])

    for k in range(N):

        estimate[k] = state[:2]

        state = rk4_predict(
            state,
            imu_accel[k],
            imu_gyro[k],
            DT
        )

    return estimate


# ============================================================
# 12. COMPLETE EKF WITH DIAGNOSTICS
# ============================================================


def run_ekf(
    first_gps,
    imu_accel,
    imu_gyro,
    gps,
    gps_outage=False
):

    state, P, H, R = initialise_ekf(first_gps)

    estimates = np.zeros((N, 6))
    covariances = np.zeros((N, 6, 6))

    uncertainty = np.zeros(N)

    min_eigenvalues = np.zeros(N)
    symmetry_errors = np.zeros(N)

    for k in range(N):

        estimates[k] = state
        covariances[k] = P

        uncertainty[k] = np.sqrt(
            max(0.0, P[0, 0] + P[1, 1])
        )

        min_eigenvalues[k] = np.min(
            np.linalg.eigvalsh(P)
        )

        symmetry_errors[k] = np.max(
            np.abs(P - P.T)
        )

        if not np.all(np.isfinite(P)):
            raise ValueError(
                f"Non-finite covariance at step {k}"
            )

        if k == N - 1:
            break

        state, P = ekf_predict(
            state,
            P,
            imu_accel[k],
            imu_gyro[k],
            DT
        )

        gps_available = not np.isnan(
            gps[k + 1, 0]
        )

        if gps_outage:

            next_time = TIME[k + 1]

            if 15.0 <= next_time < 25.0:
                gps_available = False

        if gps_available:

            state, P = ekf_update(
                state,
                P,
                gps[k + 1],
                H,
                R
            )

    return (
        estimates,
        uncertainty,
        min_eigenvalues,
        symmetry_errors,
        covariances
    )

# ============================================================
# 13. RMSE
# ============================================================

def calculate_rmse(estimate, truth):

    errors = estimate[:, :2] - truth[:, :2]

    return np.sqrt(
        np.mean(np.sum(errors**2, axis=1))
    )


# ============================================================
# 14. SINGLE EXPERIMENT
# ============================================================

def run_experiment(seed=75):

    truth, imu_accel, imu_gyro, gps = (
        generate_sensor_data(seed)
    )

    gps_estimate = gps_only_estimate(gps)

    imu_estimate = imu_only_estimate(
        gps[0],
        imu_accel,
        imu_gyro
    )

    (
        ekf_estimate,
        uncertainty,
        min_eig,
        symmetry
    ) = run_ekf(
        gps[0],
        imu_accel,
        imu_gyro,
        gps,
        gps_outage=False
    )

    (
        outage_estimate,
        outage_uncertainty,
        outage_min_eig,
        outage_symmetry
    ) = run_ekf(
        gps[0],
        imu_accel,
        imu_gyro,
        gps,
        gps_outage=True
    )

    print("\n========== SINGLE RUN RESULTS ==========")

    print("GPS-only RMSE:",
          calculate_rmse(gps_estimate, truth))

    print("IMU-only RMSE:",
          calculate_rmse(imu_estimate, truth))

    print("EKF RMSE:",
          calculate_rmse(ekf_estimate, truth))

    print("EKF with GPS outage RMSE:",
          calculate_rmse(outage_estimate, truth))

    print("Maximum normal uncertainty:",
          np.max(uncertainty))

    print("Maximum outage uncertainty:",
          np.max(outage_uncertainty))

    # Covariance validation
    print("\n========== COVARIANCE VALIDATION ==========")

    print("Normal GPS:")
    print("Minimum eigenvalue:",
          np.min(min_eig))

    print("Maximum symmetry error:",
          np.max(symmetry))

    print("\nGPS outage:")
    print("Minimum eigenvalue:",
          np.min(outage_min_eig))

    print("Maximum symmetry error:",
          np.max(outage_symmetry))

    tolerance = 1e-10

    if np.min(min_eig) < -tolerance:
        print("WARNING: Normal covariance is not PSD.")

    else:
        print("Normal covariance: PASS")

    if np.min(outage_min_eig) < -tolerance:
        print("WARNING: Outage covariance is not PSD.")

    else:
        print("Outage covariance: PASS")

    if np.max(symmetry) > tolerance:
        print("WARNING: Normal covariance symmetry error.")

    else:
        print("Normal symmetry: PASS")

    if np.max(outage_symmetry) > tolerance:
        print("WARNING: Outage covariance symmetry error.")

    else:
        print("Outage symmetry: PASS")

    # Finite value checks
    assert np.all(np.isfinite(ekf_estimate))
    assert np.all(np.isfinite(outage_estimate))

    return (
        truth,
        gps,
        gps_estimate,
        imu_estimate,
        ekf_estimate,
        outage_estimate,
        uncertainty,
        outage_uncertainty
    )


# ============================================================
# 15. MONTE CARLO EVALUATION
# ============================================================

def monte_carlo_evaluation():

    gps_errors = []
    imu_errors = []
    ekf_errors = []

    for seed in range(NUMBER_OF_SEEDS):

        truth, imu_accel, imu_gyro, gps = (
            generate_sensor_data(seed)
        )

        gps_estimate = gps_only_estimate(gps)

        imu_estimate = imu_only_estimate(
            gps[0],
            imu_accel,
            imu_gyro
        )

        ekf_estimate, _, _, _ = run_ekf(
            gps[0],
            imu_accel,
            imu_gyro,
            gps,
            gps_outage=False
        )

        gps_errors.append(
            calculate_rmse(gps_estimate, truth)
        )

        imu_errors.append(
            calculate_rmse(imu_estimate, truth)
        )

        ekf_errors.append(
            calculate_rmse(ekf_estimate, truth)
        )

    print("\n========== MONTE CARLO RESULTS ==========")

    for name, values in [
        ("GPS-only", gps_errors),
        ("IMU-only", imu_errors),
        ("EKF", ekf_errors)
    ]:

        print(f"\n{name}")

        print("Mean RMSE:", np.mean(values))
        print("Standard deviation:", np.std(values))
        print("Minimum:", np.min(values))
        print("Maximum:", np.max(values))

    return gps_errors, imu_errors, ekf_errors


# ============================================================
# 16. TRAJECTORY AND ERROR PLOTS
# ============================================================

def plot_results(results):

    (
        truth,
        gps,
        gps_estimate,
        imu_estimate,
        ekf_estimate,
        outage_estimate,
        uncertainty,
        outage_uncertainty
    ) = results

    # Trajectory comparison
    plt.figure(figsize=(10, 7))

    plt.plot(
        truth[:, 0],
        truth[:, 1],
        label="Ground Truth",
        linewidth=2
    )

    plt.scatter(
        gps[:, 0],
        gps[:, 1],
        label="GPS",
        s=20
    )

    plt.plot(
        gps_estimate[:, 0],
        gps_estimate[:, 1],
        label="GPS-only"
    )

    plt.plot(
        imu_estimate[:, 0],
        imu_estimate[:, 1],
        label="IMU-only"
    )

    plt.plot(
        ekf_estimate[:, 0],
        ekf_estimate[:, 1],
        label="EKF"
    )

    plt.xlabel("X position (m)")
    plt.ylabel("Y position (m)")
    plt.title("Vehicle Trajectory Comparison")

    plt.legend()
    plt.grid()
    plt.axis("equal")
    plt.tight_layout()
    plt.show()

    # Position error
    ekf_error = np.linalg.norm(
        ekf_estimate[:, :2] - truth[:, :2],
        axis=1
    )

    outage_error = np.linalg.norm(
        outage_estimate[:, :2] - truth[:, :2],
        axis=1
    )

    plt.figure(figsize=(10, 5))

    plt.plot(TIME, ekf_error, label="Normal GPS")
    plt.plot(TIME, outage_error, label="GPS outage")

    plt.axvspan(
        15, 25,
        alpha=0.2,
        label="GPS outage interval"
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Position error (m)")
    plt.title("Position Error During GPS Outage")

    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

    # Position uncertainty
    plt.figure(figsize=(10, 5))

    plt.plot(
        TIME,
        uncertainty,
        label="Normal GPS"
    )

    plt.plot(
        TIME,
        outage_uncertainty,
        label="GPS outage"
    )

    plt.axvspan(
        15, 25,
        alpha=0.2,
        label="GPS outage interval"
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Position uncertainty (m)")
    plt.title("EKF Position Uncertainty")

    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()


# ============================================================
# 17. MONTE CARLO PLOT
# ============================================================

def plot_monte_carlo(gps_errors, imu_errors, ekf_errors):

    plt.figure(figsize=(9, 5))

    plt.boxplot(
        [gps_errors, imu_errors, ekf_errors],
        tick_labels=[
            "GPS-only",
            "IMU-only",
            "EKF"
        ]
    )

    plt.ylabel("Position RMSE (m)")
    plt.title("Monte Carlo Localization Performance")

    plt.grid(axis="y")
    plt.tight_layout()
    plt.show()


# ============================================================
# 18. MAIN
# ============================================================

if __name__ == "__main__":

    results = run_experiment(seed=75)

    plot_results(results)

    gps_errors, imu_errors, ekf_errors = (
        monte_carlo_evaluation()
    )

    plot_monte_carlo(
        gps_errors,
        imu_errors,
        ekf_errors
    )

    print("\nStage 4 validation completed.")
