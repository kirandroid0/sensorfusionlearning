
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm

# ============================================================
# SENSOR FUSION LEARNING
# Stage 6: GPS Outlier Detection and Recovery
# ============================================================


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

NUMBER_OF_SEEDS = 50

GPS_GATE_THRESHOLD = 9.21

# Experimental adaptive recovery parameters.
HARD_REJECTION_THRESHOLD = 36.0
MAX_R_INFLATION = 10.0

TRUE_ACCEL_BIAS_INITIAL = 0.15
TRUE_GYRO_BIAS_INITIAL = 0.015

TRUE_ACCEL_BIAS_RW_STD = 0.025
TRUE_GYRO_BIAS_RW_STD = 0.0025

FILTER_ACCEL_BIAS_RW_STD = 0.025
FILTER_GYRO_BIAS_RW_STD = 0.0025


# ============================================================
# 2. PROCESS NOISE MATRIX
# ============================================================

QC_DYNAMIC_BIAS = np.diag([
    ACCEL_STD**2,
    GYRO_STD**2,
    FILTER_ACCEL_BIAS_RW_STD**2,
    FILTER_GYRO_BIAS_RW_STD**2
])


# ============================================================
# 3. VEHICLE MODEL
# ============================================================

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


# ============================================================
# 4. RK4 STATE INTEGRATION
# ============================================================

def rk4_predict(state, acceleration, yaw_rate, dt):

    k1 = vehicle_dynamics(
        state, acceleration, yaw_rate
    )

    k2 = vehicle_dynamics(
        state + 0.5 * dt * k1,
        acceleration,
        yaw_rate
    )

    k3 = vehicle_dynamics(
        state + 0.5 * dt * k2,
        acceleration,
        yaw_rate
    )

    k4 = vehicle_dynamics(
        state + dt * k3,
        acceleration,
        yaw_rate
    )

    predicted = state + (dt / 6.0) * (
        k1 + 2*k2 + 2*k3 + k4
    )

    predicted[3] = wrap_angle(predicted[3])

    return predicted


# ============================================================
# 5. CONTINUOUS-TIME JACOBIAN
# ============================================================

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


# ============================================================
# 6. VAN LOAN DISCRETISATION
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
# 7. EKF INITIALISATION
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
# 8. EKF PREDICTION
# ============================================================

def ekf_predict(state, P, imu_accel, imu_gyro, dt, Qc):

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
        Qc
    )

    predicted_P = Phi @ P @ Phi.T + Qd

    predicted_P = 0.5 * (
        predicted_P + predicted_P.T
    )

    return predicted_state, predicted_P


# ============================================================
# 9. EKF GPS CORRECTION
# ============================================================

def ekf_update(state, P, gps_measurement, H, R):

    innovation = gps_measurement - H @ state

    S = H @ P @ H.T + R

    K = np.linalg.solve(S, H @ P).T

    corrected_state = state + K @ innovation

    corrected_state[3] = wrap_angle(
        corrected_state[3]
    )

    I = np.eye(6)

    A = I - K @ H

    # Joseph covariance update.

    corrected_P = (
        A @ P @ A.T
        + K @ R @ K.T
    )

    corrected_P = 0.5 * (
        corrected_P + corrected_P.T
    )

    return corrected_state, corrected_P


# ============================================================
# 10. MAHALANOBIS DISTANCE
# ============================================================

def calculate_mahalanobis_distance(
    state,
    P,
    gps_measurement,
    H,
    R
):

    innovation = gps_measurement - H @ state

    S = H @ P @ H.T + R

    distance_squared = (
        innovation.T
        @ np.linalg.solve(S, innovation)
    )

    return float(distance_squared)


# ============================================================
# 11. SENSOR DATA GENERATION
# ============================================================

def generate_sensor_data(seed):

    rng = np.random.default_rng(seed)

    true_state = np.zeros((N, 6))

    true_state[0] = [
        0.0,
        0.0,
        5.0,
        0.0,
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

        imu_accel[k] = (
            acceleration
            + true_accel_bias[k]
            + rng.normal(0.0, ACCEL_STD)
        )

        imu_gyro[k] = (
            yaw_rate
            + true_gyro_bias[k]
            + rng.normal(0.0, GYRO_STD)
        )

        if k % GPS_INTERVAL == 0:

            gps[k] = (
                true_state[k, :2]
                + rng.normal(
                    0.0,
                    GPS_STD,
                    size=2
                )
            )

        if k < N - 1:

            true_accel_bias[k + 1] = (
                true_accel_bias[k]
                + TRUE_ACCEL_BIAS_RW_STD
                * np.sqrt(DT)
                * rng.normal()
            )

            true_gyro_bias[k + 1] = (
                true_gyro_bias[k]
                + TRUE_GYRO_BIAS_RW_STD
                * np.sqrt(DT)
                * rng.normal()
            )

            true_state[k + 1] = rk4_predict(
                true_state[k],
                acceleration,
                yaw_rate,
                DT
            )

            true_state[k + 1, 4] = true_accel_bias[k + 1]
            true_state[k + 1, 5] = true_gyro_bias[k + 1]

    return (
        true_state,
        imu_accel,
        imu_gyro,
        gps,
        true_accel_bias,
        true_gyro_bias
    )


# ============================================================
# 12. GPS OUTLIER INJECTION
# ============================================================

def inject_gps_outliers(gps):

    corrupted_gps = gps.copy()

    outlier_mask = np.zeros(N, dtype=bool)

    outlier_events = [
        (12.0, 25.0, -20.0),
        (20.0, -30.0, 25.0),
        (30.0, 20.0, 30.0)
    ]

    for t, offset_x, offset_y in outlier_events:

        index = int(round(t / DT))

        if index % GPS_INTERVAL != 0:
            raise ValueError(
                f"Outlier at {t}s does not coincide with GPS update."
            )

        if np.isnan(corrupted_gps[index, 0]):
            raise ValueError(
                f"No GPS measurement available at {t}s."
            )

        corrupted_gps[index, 0] += offset_x
        corrupted_gps[index, 1] += offset_y

        outlier_mask[index] = True

    return corrupted_gps, outlier_mask


# ============================================================
# 13. GPS-ONLY BASELINE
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
# 14. IMU-ONLY DEAD RECKONING
# ============================================================

def imu_only_estimate(
    first_gps,
    imu_accel,
    imu_gyro
):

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

        if k < N - 1:

            state = rk4_predict(
                state,
                imu_accel[k],
                imu_gyro[k],
                DT
            )

    return estimate


# ============================================================
# 15. COMPLETE EKF WITH THREE MODES
# ============================================================

def run_ekf(
    first_gps,
    imu_accel,
    imu_gyro,
    gps,
    Qc,
    mode="standard",
    truth=None
):

    valid_modes = [
        "standard",
        "hard",
        "adaptive"
    ]

    if mode not in valid_modes:
        raise ValueError(
            f"Invalid mode. Choose one of {valid_modes}"
        )

    state, P, H, R = initialise_ekf(first_gps)

    estimates = np.zeros((N, 6))
    covariances = np.zeros((N, 6, 6))

    uncertainty = np.zeros(N)
    min_eigenvalues = np.zeros(N)
    symmetry_errors = np.zeros(N)

    mahalanobis_distances = np.full(N, np.nan)

    gps_accepted = np.zeros(N, dtype=bool)
    gps_available = np.zeros(N, dtype=bool)

    innovations = np.full((N, 2), np.nan)
    innovation_norms = np.full(N, np.nan)

    innovation_covariances = np.full((N, 2, 2), np.nan)
    innovation_covariance_traces = np.full(N, np.nan)

    predicted_position_errors = np.full(N, np.nan)

    adaptive_scales = np.ones(N)
    recovery_updates = np.zeros(N, dtype=bool)

    for k in range(N):

        # Store the current posterior estimate.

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

        # Predict to the next time step.

        state, P = ekf_predict(
            state,
            P,
            imu_accel[k],
            imu_gyro[k],
            DT,
            Qc
        )

        next_index = k + 1

        measurement_available = not np.isnan(
            gps[next_index, 0]
        )

        gps_available[next_index] = measurement_available

        if not measurement_available:
            continue

        # ----------------------------------------------------
        # Innovation diagnostics
        # ----------------------------------------------------

        innovation = gps[next_index] - state[:2]

        innovations[next_index] = innovation

        innovation_norms[next_index] = np.linalg.norm(
            innovation
        )

        S = H @ P @ H.T + R

        innovation_covariances[next_index] = S

        innovation_covariance_traces[next_index] = np.trace(S)

        distance_squared = calculate_mahalanobis_distance(
            state,
            P,
            gps[next_index],
            H,
            R
        )

        mahalanobis_distances[next_index] = distance_squared

        if truth is not None:

            predicted_position_errors[next_index] = np.linalg.norm(
                state[:2] - truth[next_index, :2]
            )

        # ----------------------------------------------------
        # Measurement acceptance logic
        # ----------------------------------------------------

        effective_R = R.copy()

        if mode == "standard":

            accept_measurement = True

        elif mode == "hard":

            accept_measurement = (
                distance_squared <= GPS_GATE_THRESHOLD
            )

        else:

            # Adaptive covariance inflation.

            if distance_squared <= GPS_GATE_THRESHOLD:

                accept_measurement = True

            elif distance_squared >= HARD_REJECTION_THRESHOLD:

                accept_measurement = False

            else:

                inflation_factor = min(
                    MAX_R_INFLATION,
                    max(
                        1.0,
                        distance_squared / GPS_GATE_THRESHOLD
                    )
                )

                effective_R = R * inflation_factor

                accept_measurement = True

                adaptive_scales[next_index] = inflation_factor

                recovery_updates[next_index] = True

        gps_accepted[next_index] = accept_measurement

        # ----------------------------------------------------
        # GPS correction
        # ----------------------------------------------------

        if accept_measurement:

            state, P = ekf_update(
                state,
                P,
                gps[next_index],
                H,
                effective_R
            )

    diagnostics = {
        "mahalanobis_distances": mahalanobis_distances,
        "gps_accepted": gps_accepted,
        "gps_available": gps_available,
        "innovations": innovations,
        "innovation_norms": innovation_norms,
        "innovation_covariances": innovation_covariances,
        "innovation_covariance_traces": innovation_covariance_traces,
        "predicted_position_errors": predicted_position_errors,
        "adaptive_scales": adaptive_scales,
        "recovery_updates": recovery_updates
    }

    return (
        estimates,
        uncertainty,
        min_eigenvalues,
        symmetry_errors,
        covariances,
        diagnostics
    )


# ============================================================
# 16. PERFORMANCE METRICS
# ============================================================

def calculate_rmse(estimate, truth):

    errors = estimate[:, :2] - truth[:, :2]

    return np.sqrt(
        np.mean(np.sum(errors**2, axis=1))
    )


def calculate_bias_rmse(estimated_bias, true_bias):

    return np.sqrt(
        np.mean((estimated_bias - true_bias)**2)
    )


# ============================================================
# 17. OUTLIER DETECTION METRICS
# ============================================================

def calculate_detection_metrics(
    diagnostics,
    outlier_mask
):

    available = diagnostics["gps_available"]

    accepted = diagnostics["gps_accepted"]

    rejected = available & (~accepted)

    true_positive = np.sum(
        rejected & outlier_mask
    )

    false_positive = np.sum(
        rejected & (~outlier_mask) & available
    )

    false_negative = np.sum(
        accepted & outlier_mask
    )

    true_negative = np.sum(
        accepted & (~outlier_mask) & available
    )

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive > 0
        else 0.0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative > 0
        else 0.0
    )

    accuracy = (
        (true_positive + true_negative)
        / (
            true_positive + true_negative
            + false_positive + false_negative
        )
        if (
            true_positive + true_negative
            + false_positive + false_negative
        ) > 0
        else 0.0
    )

    return {
        "TP": int(true_positive),
        "FP": int(false_positive),
        "FN": int(false_negative),
        "TN": int(true_negative),
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy
    }


# ============================================================
# 18. CONSECUTIVE REJECTION ANALYSIS
# ============================================================

def calculate_longest_rejection_streak(
    diagnostics,
    outlier_mask
):

    available = diagnostics["gps_available"]

    accepted = diagnostics["gps_accepted"]

    rejected_valid = (
        available
        & (~accepted)
        & (~outlier_mask)
    )

    rejected_sequence = rejected_valid[available]

    current_streak = 0
    maximum_streak = 0

    for rejected in rejected_sequence:

        if rejected:

            current_streak += 1

        else:

            current_streak = 0

        maximum_streak = max(
            maximum_streak,
            current_streak
        )

    return maximum_streak


# ============================================================
# 19. SINGLE EXPERIMENT
# ============================================================

def run_experiment(seed=75):

    (
        truth,
        imu_accel,
        imu_gyro,
        original_gps,
        true_ba,
        true_bg
    ) = generate_sensor_data(seed)

    corrupted_gps, outlier_mask = inject_gps_outliers(
        original_gps
    )

    gps_estimate = gps_only_estimate(corrupted_gps)

    imu_estimate = imu_only_estimate(
        corrupted_gps[0],
        imu_accel,
        imu_gyro
    )

    results = {}

    for mode in ["standard", "hard", "adaptive"]:

        results[mode] = run_ekf(
            corrupted_gps[0],
            imu_accel,
            imu_gyro,
            corrupted_gps,
            QC_DYNAMIC_BIAS,
            mode=mode,
            truth=truth
        )

    print("\n========== STAGE 6 RECOVERY EXPERIMENT ==========")

    print(f"Seed: {seed}")

    print("\nPOSITION RMSE")

    print(
        f"GPS-only: "
        f"{calculate_rmse(gps_estimate, truth):.4f} m"
    )

    print(
        f"IMU-only: "
        f"{calculate_rmse(imu_estimate, truth):.4f} m"
    )

    for mode in ["standard", "hard", "adaptive"]:

        print(
            f"{mode.title()} EKF: "
            f"{calculate_rmse(results[mode][0], truth):.4f} m"
        )

    print("\nOUTLIER DETECTION")

    for mode in ["standard", "hard", "adaptive"]:

        metrics = calculate_detection_metrics(
            results[mode][5],
            outlier_mask
        )

        print(f"\n{mode.title()} EKF")

        print(f"TP: {metrics['TP']}")
        print(f"FP: {metrics['FP']}")
        print(f"FN: {metrics['FN']}")
        print(f"TN: {metrics['TN']}")

        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")

    adaptive_diagnostics = results["adaptive"][5]

    print("\nADAPTIVE RECOVERY")

    print(
        "Number of adaptive updates:",
        np.sum(adaptive_diagnostics["recovery_updates"])
    )

    print(
        "Maximum R inflation:",
        np.max(adaptive_diagnostics["adaptive_scales"])
    )

    print("\nCOVARIANCE CHECKS")

    for mode in ["standard", "hard", "adaptive"]:

        print(
            f"{mode.title()} minimum eigenvalue:",
            f"{np.min(results[mode][2]):.10e}"
        )

        print(
            f"{mode.title()} maximum symmetry error:",
            f"{np.max(results[mode][3]):.10e}"
        )

    return {
        "truth": truth,
        "original_gps": original_gps,
        "corrupted_gps": corrupted_gps,
        "outlier_mask": outlier_mask,
        "gps_estimate": gps_estimate,
        "imu_estimate": imu_estimate,
        "results": results,
        "true_ba": true_ba,
        "true_bg": true_bg
    }


# ============================================================
# 20. MONTE CARLO EVALUATION
# ============================================================

def monte_carlo_evaluation():

    modes = ["standard", "hard", "adaptive"]

    rmse_results = {
        mode: [] for mode in modes
    }

    metric_results = {
        mode: {
            "TP": [],
            "FP": [],
            "FN": [],
            "TN": [],
            "precision": [],
            "recall": [],
            "accuracy": []
        }
        for mode in modes
    }

    seed_diagnostics = {
        mode: [] for mode in modes
    }

    for seed in range(NUMBER_OF_SEEDS):

        (
            truth,
            imu_accel,
            imu_gyro,
            original_gps,
            true_ba,
            true_bg
        ) = generate_sensor_data(seed)

        corrupted_gps, outlier_mask = inject_gps_outliers(
            original_gps
        )

        for mode in modes:

            result = run_ekf(
                corrupted_gps[0],
                imu_accel,
                imu_gyro,
                corrupted_gps,
                QC_DYNAMIC_BIAS,
                mode=mode,
                truth=truth
            )

            estimate = result[0]

            diagnostics = result[5]

            rmse = calculate_rmse(
                estimate,
                truth
            )

            metrics = calculate_detection_metrics(
                diagnostics,
                outlier_mask
            )

            rmse_results[mode].append(rmse)

            for metric in [
                "TP",
                "FP",
                "FN",
                "TN",
                "precision",
                "recall",
                "accuracy"
            ]:

                metric_results[mode][metric].append(
                    metrics[metric]
                )

            seed_diagnostics[mode].append({
                "seed": seed,
                "rmse": rmse,
                "false_positives": metrics["FP"],
                "longest_rejection_streak":
                    calculate_longest_rejection_streak(
                        diagnostics,
                        outlier_mask
                    )
            })

    # --------------------------------------------------------
    # RMSE statistics
    # --------------------------------------------------------

    print("\n========== STAGE 6 RECOVERY MONTE CARLO ==========")

    print(f"Number of seeds: {NUMBER_OF_SEEDS}")

    for mode in modes:

        values = np.array(rmse_results[mode])

        print(f"\n{mode.upper()} EKF RMSE")

        print(f"Mean: {np.mean(values):.6f}")
        print(f"Std: {np.std(values):.6f}")
        print(f"Min: {np.min(values):.6f}")
        print(f"Max: {np.max(values):.6f}")
        print(f"Median: {np.median(values):.6f}")
        print(f"95th percentile: {np.percentile(values, 95):.6f}")

    # --------------------------------------------------------
    # Detection totals
    # --------------------------------------------------------

    print("\n========== OUTLIER DETECTION TOTALS ==========")

    for mode in modes:

        print(f"\n{mode.upper()} EKF")

        for metric in ["TP", "FP", "FN", "TN"]:

            total = np.sum(
                metric_results[mode][metric]
            )

            print(f"{metric}: {total}")

        tp = np.sum(metric_results[mode]["TP"])
        fp = np.sum(metric_results[mode]["FP"])
        fn = np.sum(metric_results[mode]["FN"])
        tn = np.sum(metric_results[mode]["TN"])

        precision = (
            tp / (tp + fp)
            if tp + fp > 0 else 0.0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn > 0 else 0.0
        )

        accuracy = (
            (tp + tn) / (tp + tn + fp + fn)
            if tp + tn + fp + fn > 0 else 0.0
        )

        print(f"Aggregate precision: {precision:.4f}")
        print(f"Aggregate recall: {recall:.4f}")
        print(f"Aggregate accuracy: {accuracy:.4f}")

    # --------------------------------------------------------
    # Worst-performing seeds
    # --------------------------------------------------------

    print("\n========== WORST-PERFORMING SEEDS ==========")

    for mode in modes:

        worst = sorted(
            seed_diagnostics[mode],
            key=lambda item: item["rmse"],
            reverse=True
        )[:5]

        print(f"\n{mode.upper()} EKF")

        for item in worst:

            print(
                f"Seed: {item['seed']} | "
                f"RMSE: {item['rmse']:.4f} m | "
                f"False positives: {item['false_positives']} | "
                f"Longest rejection streak: "
                f"{item['longest_rejection_streak']}"
            )

    return {
        "rmse": rmse_results,
        "metrics": metric_results,
        "seed_diagnostics": seed_diagnostics
    }


# ============================================================
# 21. DETAILED SEED INSPECTION
# ============================================================

def inspect_seed(seed, mode="hard"):

    (
        truth,
        imu_accel,
        imu_gyro,
        original_gps,
        true_ba,
        true_bg
    ) = generate_sensor_data(seed)

    corrupted_gps, outlier_mask = inject_gps_outliers(
        original_gps
    )

    result = run_ekf(
        corrupted_gps[0],
        imu_accel,
        imu_gyro,
        corrupted_gps,
        QC_DYNAMIC_BIAS,
        mode=mode,
        truth=truth
    )

    estimates = result[0]
    diagnostics = result[5]

    distances = diagnostics["mahalanobis_distances"]
    innovations = diagnostics["innovations"]
    innovation_norms = diagnostics["innovation_norms"]

    accepted = diagnostics["gps_accepted"]
    available = diagnostics["gps_available"]

    covariance_traces = diagnostics[
        "innovation_covariance_traces"
    ]

    adaptive_scales = diagnostics["adaptive_scales"]

    print(
        f"\n========== SEED {seed}, MODE {mode.upper()} =========="
    )

    print(
        f"{'Time':>7} | "
        f"{'Distance^2':>11} | "
        f"{'Innov norm':>11} | "
        f"{'Trace(S)':>11} | "
        f"{'Type':>8} | "
        f"{'Decision':>9} | "
        f"{'R scale':>8}"
    )

    indices = np.where(available)[0]

    for k in indices:

        measurement_type = (
            "OUTLIER" if outlier_mask[k] else "VALID"
        )

        decision = (
            "ACCEPTED" if accepted[k] else "REJECTED"
        )

        print(
            f"{TIME[k]:7.1f} | "
            f"{distances[k]:11.3f} | "
            f"{innovation_norms[k]:11.3f} | "
            f"{covariance_traces[k]:11.3f} | "
            f"{measurement_type:>8} | "
            f"{decision:>9} | "
            f"{adaptive_scales[k]:8.2f}"
        )

    metrics = calculate_detection_metrics(
        diagnostics,
        outlier_mask
    )

    print("\nSEED SUMMARY")

    print(
        f"Position RMSE: "
        f"{calculate_rmse(estimates, truth):.4f} m"
    )

    print(f"TP: {metrics['TP']}")
    print(f"FP: {metrics['FP']}")
    print(f"FN: {metrics['FN']}")
    print(f"TN: {metrics['TN']}")

    print(
        "Longest valid GPS rejection streak:",
        calculate_longest_rejection_streak(
            diagnostics,
            outlier_mask
        )
    )

    # Position error plot.

    position_error = np.linalg.norm(
        estimates[:, :2] - truth[:, :2],
        axis=1
    )

    gps_indices = np.where(available)[0]

    plt.figure(figsize=(11, 5))

    plt.plot(
        TIME,
        position_error,
        label="Position estimation error"
    )

    plt.scatter(
        TIME[gps_indices[~accepted[gps_indices]]],
        position_error[gps_indices[~accepted[gps_indices]]],
        marker="x",
        s=70,
        label="Rejected GPS"
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Position error (m)")

    plt.title(
        f"Seed {seed}: Position Error, {mode.title()} EKF"
    )

    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

    # Mahalanobis distance plot.

    plt.figure(figsize=(11, 5))

    plt.plot(
        TIME[gps_indices],
        distances[gps_indices],
        marker="o",
        label="Squared Mahalanobis distance"
    )

    plt.axhline(
        GPS_GATE_THRESHOLD,
        linestyle="--",
        label="Normal threshold"
    )

    if mode == "adaptive":

        plt.axhline(
            HARD_REJECTION_THRESHOLD,
            linestyle=":",
            label="Hard rejection threshold"
        )

    plt.scatter(
        TIME[outlier_mask],
        distances[outlier_mask],
        marker="x",
        s=100,
        label="Injected outliers"
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Squared Mahalanobis distance")

    plt.title(
        f"Seed {seed}: GPS Gating Statistic"
    )

    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()


# ============================================================
# 22. SINGLE EXPERIMENT PLOTS
# ============================================================

def plot_single_experiment(result):

    truth = result["truth"]

    original_gps = result["original_gps"]
    corrupted_gps = result["corrupted_gps"]
    outlier_mask = result["outlier_mask"]

    estimates = result["results"]

    # --------------------------------------------------------
    # Plot 1: Trajectory comparison
    # --------------------------------------------------------

    plt.figure(figsize=(11, 7))

    plt.plot(
        truth[:, 0],
        truth[:, 1],
        label="Ground truth",
        linewidth=2
    )

    valid_gps = ~np.isnan(original_gps[:, 0])

    plt.scatter(
        original_gps[valid_gps, 0],
        original_gps[valid_gps, 1],
        label="Original GPS",
        s=20
    )

    plt.scatter(
        corrupted_gps[outlier_mask, 0],
        corrupted_gps[outlier_mask, 1],
        label="Injected GPS outliers",
        marker="x",
        s=100
    )

    for mode in ["standard", "hard", "adaptive"]:

        estimate = estimates[mode][0]

        plt.plot(
            estimate[:, 0],
            estimate[:, 1],
            label=f"{mode.title()} EKF"
        )

    plt.xlabel("X position (m)")
    plt.ylabel("Y position (m)")

    plt.title("Stage 6: GPS Outlier Detection and Recovery")

    plt.legend()
    plt.grid()
    plt.axis("equal")
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # Plot 2: Position error comparison
    # --------------------------------------------------------

    plt.figure(figsize=(11, 5))

    for mode in ["standard", "hard", "adaptive"]:

        estimate = estimates[mode][0]

        error = np.linalg.norm(
            estimate[:, :2] - truth[:, :2],
            axis=1
        )

        plt.plot(
            TIME,
            error,
            label=f"{mode.title()} EKF"
        )

    plt.xlabel("Time (s)")
    plt.ylabel("Position error (m)")

    plt.title("Stage 6: Position Error Comparison")

    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # Plot 3: Adaptive R inflation
    # --------------------------------------------------------

    adaptive_scales = estimates["adaptive"][5]["adaptive_scales"]

    gps_indices = np.where(
        np.isfinite(adaptive_scales)
    )[0]

    plt.figure(figsize=(11, 5))

    plt.plot(
        TIME[gps_indices],
        adaptive_scales[gps_indices],
        marker="o",
        label="Measurement covariance inflation"
    )

    plt.xlabel("Time (s)")
    plt.ylabel("R inflation factor")

    plt.title("Adaptive GPS Measurement Covariance")

    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()


# ============================================================
# 23. MONTE CARLO PLOTS
# ============================================================

def plot_monte_carlo(results):

    modes = ["standard", "hard", "adaptive"]

    # --------------------------------------------------------
    # Plot 1: RMSE distribution
    # --------------------------------------------------------

    plt.figure(figsize=(10, 5))

    plt.boxplot(
        [
            results["rmse"][mode]
            for mode in modes
        ],
        tick_labels=[
            mode.title() + " EKF"
            for mode in modes
        ]
    )

    plt.ylabel("Position RMSE (m)")

    plt.title("Stage 6 Monte Carlo Position Performance")

    plt.grid(axis="y")
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # Plot 2: Outlier detection counts
    # --------------------------------------------------------

    metrics = results["metrics"]

    x = np.arange(len(modes))

    width = 0.25

    true_positives = [
        np.sum(metrics[mode]["TP"])
        for mode in modes
    ]

    false_positives = [
        np.sum(metrics[mode]["FP"])
        for mode in modes
    ]

    false_negatives = [
        np.sum(metrics[mode]["FN"])
        for mode in modes
    ]

    plt.figure(figsize=(10, 5))

    plt.bar(
        x - width,
        true_positives,
        width,
        label="True positives"
    )

    plt.bar(
        x,
        false_positives,
        width,
        label="False positives"
    )

    plt.bar(
        x + width,
        false_negatives,
        width,
        label="False negatives"
    )

    plt.xticks(
        x,
        [mode.title() for mode in modes]
    )

    plt.ylabel("Measurement count")

    plt.title("GPS Outlier Detection Performance")

    plt.legend()
    plt.grid(axis="y")
    plt.tight_layout()
    plt.show()


# ============================================================
# 24. MAIN
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # Single experiment
    # --------------------------------------------------------

    single_result = run_experiment(seed=75)

    plot_single_experiment(single_result)

    # --------------------------------------------------------
    # Monte Carlo evaluation
    # --------------------------------------------------------

    monte_carlo_results = monte_carlo_evaluation()

    plot_monte_carlo(monte_carlo_results)

    # --------------------------------------------------------
    # Inspect problematic seeds
    # --------------------------------------------------------

    inspect_seed(46, mode="hard")

    inspect_seed(46, mode="adaptive")

    inspect_seed(14, mode="hard")

    inspect_seed(14, mode="adaptive")

    print("\nStage 6 GPS outlier detection and recovery completed.")
