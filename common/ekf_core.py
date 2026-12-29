"""Simulation and Euler-discretised EKF used by stages 1 to 3 (10 Hz IMU, 1 Hz GPS)."""

import numpy as np

from ekf_math import (
    IDENTITY, discretise, gps_correction, process_noise_block, wrap_angle,
)

DT = 0.1
DURATION = 40.0
N = int(DURATION / DT)
TIME = np.arange(N) * DT
GPS_INTERVAL = 10  # IMU samples per GPS fix

TRUE_ACCEL_BIAS = 0.15
TRUE_GYRO_BIAS = 0.015

GPS_STD = 2.0
ACCEL_STD = 0.15
GYRO_STD = 0.01

# Hand-tuned process noise, the "before" case in Stage 2.
Q_MANUAL = np.diag([0.01, 0.01, 0.1, 0.01, 0.0001, 0.00001])

# Per-sample noise variance times DT approximates the spectral density.
# Biases are constant in this simulation, hence the zeros. For a real IMU,
# derive these from the datasheet noise densities instead.
NOISE_BLOCK = process_noise_block(
    [ACCEL_STD**2 * DT, GYRO_STD**2 * DT, 0.0, 0.0], DT
)

R = np.diag([GPS_STD**2, GPS_STD**2])


def true_inputs(t):
    """Accelerate, turn at constant speed, then brake."""
    accel = 0.5 if t < 8 else (-0.2 if t > 28 else 0.0)
    yaw_rate = 0.05 if 8 < t < 28 else 0.0
    return accel, yaw_rate


def generate_simulation(seed):
    """Ground truth plus reproducible IMU and GPS measurements (NaN = no fix)."""
    rng = np.random.default_rng(seed)
    inputs = [true_inputs(k * DT) for k in range(N)]

    truth = np.zeros((N, 6))
    truth[0] = [0.0, 0.0, 5.0, 0.0, TRUE_ACCEL_BIAS, TRUE_GYRO_BIAS]
    for k in range(1, N):
        accel, yaw_rate = inputs[k]
        x, y, v, theta = truth[k - 1, :4]
        truth[k] = [
            x + v * np.cos(theta) * DT,
            y + v * np.sin(theta) * DT,
            v + accel * DT,
            theta + yaw_rate * DT,
            TRUE_ACCEL_BIAS,
            TRUE_GYRO_BIAS,
        ]

    imu_accel = np.zeros(N)
    imu_gyro = np.zeros(N)
    gps = np.full((N, 2), np.nan)
    # Drawn sample by sample: the draw order defines what each seed means.
    for k, (accel, yaw_rate) in enumerate(inputs):
        imu_accel[k] = accel + TRUE_ACCEL_BIAS + rng.normal(0, ACCEL_STD)
        imu_gyro[k] = yaw_rate + TRUE_GYRO_BIAS + rng.normal(0, GYRO_STD)
        if k % GPS_INTERVAL == 0:
            gps[k] = truth[k, :2] + rng.normal(0, GPS_STD, 2)

    return truth, imu_accel, imu_gyro, gps


def euler_jacobian(v, theta):
    """Jacobian of the Euler motion model."""
    F = IDENTITY.copy()
    F[0, 2], F[0, 3] = np.cos(theta) * DT, -v * np.sin(theta) * DT
    F[1, 2], F[1, 3] = np.sin(theta) * DT, v * np.cos(theta) * DT
    F[2, 4] = F[3, 5] = -DT
    return F


def run_ekf(truth, imu_accel, imu_gyro, gps, model="van_loan", outage=None):
    """
    Returns RMSE, states, position error and predicted position uncertainty.

    model: "van_loan" (physically derived noise) or "manual" (Q_MANUAL).
    outage: (start, end) in seconds; fixes in [start, end) are ignored.
    """
    if model not in ("manual", "van_loan"):
        raise ValueError("model must be 'manual' or 'van_loan'")

    use_gps = ~np.isnan(gps[:, 0])
    if outage is not None:
        use_gps &= ~((TIME >= outage[0]) & (TIME < outage[1]))

    # Position from the first fix; speed and heading are nominal guesses.
    state = np.array([gps[0, 0], gps[0, 1], 5.0, 0.0, 0.0, 0.0])
    P = np.diag([4.0, 4.0, 2.0, 0.5, 0.2, 0.05])

    estimated = np.zeros((N, 6))
    position_variance = np.zeros(N)
    estimated[0] = state
    position_variance[0] = P[0, 0] + P[1, 1]

    for k in range(1, N):
        x, y, v, theta, ba, bg = state

        # Linearise at the state before the prediction moves it.
        if model == "manual":
            F, Q = euler_jacobian(v, theta), Q_MANUAL
        else:
            F, Q = discretise(v, theta, DT, NOISE_BLOCK)
        P = F @ P @ F.T + Q

        state = np.array([
            x + v * np.cos(theta) * DT,
            y + v * np.sin(theta) * DT,
            v + (imu_accel[k] - ba) * DT,
            wrap_angle(theta + (imu_gyro[k] - bg) * DT),
            ba,
            bg,
        ])

        if use_gps[k]:
            state, P = gps_correction(state, P, gps[k], R)

        estimated[k] = state
        position_variance[k] = P[0, 0] + P[1, 1]

    position_error = np.linalg.norm(estimated[:, :2] - truth[:, :2], axis=1)
    rmse = np.sqrt(np.mean(position_error**2))
    return rmse, estimated, position_error, np.sqrt(position_variance)


def calculate_gps_only(gps):
    """Hold the last GPS fix until the next one arrives."""
    last_fix = np.maximum.accumulate(
        np.where(np.isnan(gps[:, 0]), 0, np.arange(len(gps)))
    )
    return gps[last_fix]


def calculate_imu_only(imu_accel, imu_gyro, gps):
    """Dead reckoning from the first fix, with no bias correction."""
    imu_only = np.zeros((N, 2))
    x, y = gps[0]
    v, theta = 5.0, 0.0
    imu_only[0] = x, y
    for k in range(1, N):
        x += v * np.cos(theta) * DT
        y += v * np.sin(theta) * DT
        v += imu_accel[k] * DT
        theta = wrap_angle(theta + imu_gyro[k] * DT)
        imu_only[k] = x, y
    return imu_only
