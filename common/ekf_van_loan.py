"""
Simulation and EKF used by stages 4 to 6 (10 Hz IMU, 1 Hz GPS).

Compared with ekf_core.py: RK4 motion, exact covariance discretisation,
optionally drifting sensor biases, and optional gating of GPS outliers.
"""

from dataclasses import dataclass
from math import cos, sin

import numpy as np

from ekf_math import (
    discretise, gps_correction, innovation_statistics, process_noise_block,
    wrap_angle,
)

# -------------------- CONFIGURATION --------------------

DT = 0.1
DURATION = 40.0
N = int(DURATION / DT)
TIME = np.arange(N) * DT
GPS_INTERVAL = 10  # IMU samples per GPS fix

GPS_STD = 2.0
ACCEL_STD = 0.15
GYRO_STD = 0.01
R = np.diag([GPS_STD**2, GPS_STD**2])

INITIAL_ACCEL_BIAS = 0.15   # m/s^2
INITIAL_GYRO_BIAS = 0.015   # rad/s
ACCEL_BIAS_RW_STD = 0.025   # m/s^2 per sqrt(s)
GYRO_BIAS_RW_STD = 0.0025   # rad/s per sqrt(s)

# Spectral densities: accel noise, gyro noise, accel bias drift, gyro bias drift.
QC_CONSTANT_BIAS = (ACCEL_STD**2, GYRO_STD**2, 0.0, 0.0)
QC_DYNAMIC_BIAS = (
    ACCEL_STD**2, GYRO_STD**2, ACCEL_BIAS_RW_STD**2, GYRO_BIAS_RW_STD**2,
)

# (time s, x offset m, y offset m)
OUTLIER_EVENTS = ((12.0, 25.0, -20.0), (20.0, -30.0, 25.0), (30.0, 20.0, 30.0))


@dataclass(frozen=True)
class Gate:
    """
    GPS outlier handling, based on the squared Mahalanobis distance d2:
    d2 <= soft: accept; soft < d2 < hard: accept with inflated R; else reject.
    With soft == hard this is a plain accept/reject gate.
    """
    soft: float
    hard: float
    max_inflation: float = 1.0


# 9.21 is the 99th percentile of chi-square with 2 degrees of freedom.
HARD_GATE = Gate(soft=9.21, hard=9.21)


# -------------------- MOTION --------------------

def true_inputs(t):
    """Accelerate, turn at constant speed, then brake."""
    accel = 0.5 if t < 8.0 else (0.0 if t < 28.0 else -0.2)
    yaw_rate = 0.05 if 8.0 <= t < 28.0 else 0.0
    return accel, yaw_rate


def rk4_predict(state, acceleration, yaw_rate, dt):
    """
    One RK4 step with constant inputs.

    Speed and heading are linear in time and do not depend on position, so
    RK4's two midpoint slopes coincide and it reduces to Simpson's rule.
    """
    x, y, v, heading, ba, bg = state.tolist()
    v_mid, v_end = v + 0.5 * dt * acceleration, v + dt * acceleration
    h_mid, h_end = heading + 0.5 * dt * yaw_rate, heading + dt * yaw_rate
    return np.array([
        x + dt / 6 * (v * cos(heading) + 4 * v_mid * cos(h_mid) + v_end * cos(h_end)),
        y + dt / 6 * (v * sin(heading) + 4 * v_mid * sin(h_mid) + v_end * sin(h_end)),
        v_end,
        wrap_angle(h_end),
        ba,
        bg,
    ])


# -------------------- SENSOR DATA --------------------

def generate_sensor_data(seed, drifting_bias=True):
    """
    Returns truth (N, 6), IMU acceleration, IMU yaw rate, and GPS (NaN = no fix).
    The true biases are columns 4 and 5 of truth.
    """
    rng = np.random.default_rng(seed)
    truth = np.zeros((N, 6))
    truth[0] = [0.0, 0.0, 5.0, 0.0, INITIAL_ACCEL_BIAS, INITIAL_GYRO_BIAS]
    imu_accel = np.zeros(N)
    imu_gyro = np.zeros(N)
    gps = np.full((N, 2), np.nan)

    # Drawn sample by sample: the draw order defines what each seed means.
    for k in range(N):
        accel, yaw_rate = true_inputs(TIME[k])
        imu_accel[k] = accel + truth[k, 4] + rng.normal(0.0, ACCEL_STD)
        imu_gyro[k] = yaw_rate + truth[k, 5] + rng.normal(0.0, GYRO_STD)
        if k % GPS_INTERVAL == 0:
            gps[k] = truth[k, :2] + rng.normal(0.0, GPS_STD, size=2)

        if k < N - 1:
            truth[k + 1] = rk4_predict(truth[k], accel, yaw_rate, DT)
            if drifting_bias:
                # Random walk: variance grows with time, so steps scale as sqrt(dt).
                truth[k + 1, 4] += ACCEL_BIAS_RW_STD * np.sqrt(DT) * rng.normal()
                truth[k + 1, 5] += GYRO_BIAS_RW_STD * np.sqrt(DT) * rng.normal()

    return truth, imu_accel, imu_gyro, gps


def inject_gps_outliers(gps):
    """Copy of gps with OUTLIER_EVENTS added, and a mask marking them."""
    corrupted = gps.copy()
    outlier_mask = np.zeros(N, dtype=bool)
    for t, offset_x, offset_y in OUTLIER_EVENTS:
        index = int(round(t / DT))
        if np.isnan(corrupted[index, 0]):
            raise ValueError(f"No GPS measurement available at {t}s.")
        corrupted[index] += (offset_x, offset_y)
        outlier_mask[index] = True
    return corrupted, outlier_mask


# -------------------- BASELINES --------------------

def gps_only_estimate(gps):
    """Hold the last GPS fix until the next one arrives."""
    last_fix = np.maximum.accumulate(
        np.where(np.isnan(gps[:, 0]), 0, np.arange(N))
    )
    return gps[last_fix]


def initial_state(first_gps):
    """Position from the first fix; speed and heading are nominal guesses."""
    return np.array([first_gps[0], first_gps[1], 5.0, 0.0, 0.0, 0.0])


def imu_only_estimate(first_gps, imu_accel, imu_gyro):
    """Dead reckoning from the first fix, with no bias correction."""
    estimate = np.zeros((N, 2))
    state = initial_state(first_gps)
    estimate[0] = state[:2]
    for k in range(N - 1):
        state = rk4_predict(state, imu_accel[k], imu_gyro[k], DT)
        estimate[k + 1] = state[:2]
    return estimate


# -------------------- FILTER --------------------

def run_ekf(imu_accel, imu_gyro, gps, qc=QC_DYNAMIC_BIAS, gate=None, outage=None):
    """
    gate: a Gate, or None to accept every fix.
    outage: (start, end) in seconds; fixes in [start, end) are ignored.
    Returns a dict of per-step histories.
    """
    noise_block = process_noise_block(qc, DT)
    available = ~np.isnan(gps[:, 0])
    if outage is not None:
        available &= ~((TIME >= outage[0]) & (TIME < outage[1]))
    available[0] = False  # The first fix initialises the filter.

    state = initial_state(gps[0])
    P = np.diag([4.0, 4.0, 2.0, 0.5, 0.2, 0.05])

    estimates = np.zeros((N, 6))
    covariances = np.zeros((N, 6, 6))
    nis = np.full(N, np.nan)
    innovation_norms = np.full(N, np.nan)
    innovation_traces = np.full(N, np.nan)
    accepted = np.zeros(N, dtype=bool)
    inflation = np.ones(N)
    estimates[0], covariances[0] = state, P

    for k in range(1, N):
        # Predict with the IMU sample that covers [k - 1, k].
        Phi, Qd = discretise(state[2], state[3], DT, noise_block)
        P = Phi @ P @ Phi.T + Qd
        P = 0.5 * (P + P.T)
        state = rk4_predict(
            state, imu_accel[k - 1] - state[4], imu_gyro[k - 1] - state[5], DT
        )

        if available[k]:
            innovation, S, nis[k] = innovation_statistics(state, P, gps[k], R)
            innovation_norms[k] = np.linalg.norm(innovation)
            innovation_traces[k] = np.trace(S)

            if gate is not None and nis[k] > gate.soft:
                accepted[k] = nis[k] < gate.hard
                if accepted[k]:
                    inflation[k] = min(gate.max_inflation, nis[k] / gate.soft)
            else:
                accepted[k] = True

            # A rejected fix leaves the prediction unchanged.
            if accepted[k]:
                state, P = gps_correction(state, P, gps[k], R * inflation[k])

        estimates[k], covariances[k] = state, P

    if not np.all(np.isfinite(covariances)):
        raise ValueError("Non-finite covariance")

    return {
        "estimates": estimates,
        "covariances": covariances,
        "uncertainty": np.sqrt(covariances[:, 0, 0] + covariances[:, 1, 1]),
        # Health checks: P must stay symmetric with no negative eigenvalues.
        "min_eigenvalues": np.linalg.eigvalsh(covariances)[:, 0],
        "symmetry_errors": np.abs(
            covariances - covariances.transpose(0, 2, 1)
        ).max(axis=(1, 2)),
        "available": available,
        "accepted": accepted,
        "nis": nis,
        "innovation_norms": innovation_norms,
        "innovation_traces": innovation_traces,
        "inflation": inflation,
    }


# -------------------- OUTLIER DETECTION METRICS --------------------

def detection_scores(tp, fp, fn, tn):
    """Precision, recall and accuracy, with 0 when undefined."""
    total = tp + fp + fn + tn
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "accuracy": (tp + tn) / total if total else 0.0,
    }


def detection_metrics(result, outlier_mask):
    """Positive = "rejected", so FP counts good fixes that were thrown away."""
    available, accepted = result["available"], result["accepted"]
    rejected = available & ~accepted
    counts = {
        "TP": int(np.sum(rejected & outlier_mask)),
        "FP": int(np.sum(rejected & ~outlier_mask)),
        "FN": int(np.sum(accepted & outlier_mask)),
        "TN": int(np.sum(accepted & ~outlier_mask)),
    }
    return {**counts, **detection_scores(*counts.values())}


def longest_rejection_streak(result, outlier_mask):
    """Most valid fixes rejected in a row; a long streak means filter lockout."""
    wrongly_rejected = (~result["accepted"] & ~outlier_mask)[result["available"]]
    longest = current = 0
    for rejected in wrongly_rejected:
        current = current + 1 if rejected else 0
        longest = max(longest, current)
    return longest
