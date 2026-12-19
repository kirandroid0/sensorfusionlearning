import numpy as np
from scipy.linalg import expm

DT = 0.1
DURATION = 40.0
N = int(DURATION / DT)
GPS_INTERVAL = 10

TRUE_ACCEL_BIAS = 0.15
TRUE_GYRO_BIAS = 0.015

GPS_STD = 2.0
ACCEL_STD = 0.15
GYRO_STD = 0.01

ACCEL_BIAS_RW_PSD = 0.0
GYRO_BIAS_RW_PSD = 0.0

Q_MANUAL = np.diag([
    0.01, 0.01, 0.1,
    0.01, 0.0001, 0.00001
])

R = np.diag([GPS_STD**2, GPS_STD**2])
H = np.array([
    [1, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0]
])


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def generate_simulation(seed):
    """Generate ground truth and a reproducible set of GPS/IMU measurements."""
    rng = np.random.default_rng(seed)

    truth = np.zeros((N, 6))
    truth[0] = [
        0.0, 0.0, 5.0, 0.0,
        TRUE_ACCEL_BIAS, TRUE_GYRO_BIAS
    ]

    for k in range(1, N):
        t = k * DT
        accel = 0.5 if t < 8 else (-0.2 if t > 28 else 0.0)
        yaw_rate = 0.05 if 8 < t < 28 else 0.0

        x, y, v, theta = truth[k - 1, :4]
        truth[k] = [
            x + v * np.cos(theta) * DT,
            y + v * np.sin(theta) * DT,
            v + accel * DT,
            theta + yaw_rate * DT,
            TRUE_ACCEL_BIAS,
            TRUE_GYRO_BIAS
        ]

    imu_accel = np.zeros(N)
    imu_gyro = np.zeros(N)
    gps = np.full((N, 2), np.nan)

    for k in range(N):
        t = k * DT
        accel = 0.5 if t < 8 else (-0.2 if t > 28 else 0.0)
        yaw_rate = 0.05 if 8 < t < 28 else 0.0

        imu_accel[k] = accel + TRUE_ACCEL_BIAS + rng.normal(0, ACCEL_STD)
        imu_gyro[k] = yaw_rate + TRUE_GYRO_BIAS + rng.normal(0, GYRO_STD)

        if k % GPS_INTERVAL == 0:
            gps[k] = truth[k, :2] + rng.normal(0, GPS_STD, 2)

    return truth, imu_accel, imu_gyro, gps


def calculate_van_loan_Qd(state):
    """Continuous-time linearized covariance discretization using Van Loan."""
    _, _, v, theta, _, _ = state

    A = np.zeros((6, 6))
    A[0, 2] = np.cos(theta)
    A[0, 3] = -v * np.sin(theta)
    A[1, 2] = np.sin(theta)
    A[1, 3] = v * np.cos(theta)
    A[2, 4] = -1.0
    A[3, 5] = -1.0

    L = np.zeros((6, 4))
    L[2, 0] = 1.0
    L[3, 1] = 1.0
    L[4, 2] = 1.0
    L[5, 3] = 1.0

    # This reproduces the approximate PSD conversion used in the supplied code.
    # For physical IMU data, use manufacturer noise-density specifications and
    # derive the discrete noise model from the actual sampling convention.
    Qc = np.diag([
        ACCEL_STD**2 * DT,
        GYRO_STD**2 * DT,
        ACCEL_BIAS_RW_PSD,
        GYRO_BIAS_RW_PSD
    ])
    W = L @ Qc @ L.T

    n = 6
    M = np.zeros((2 * n, 2 * n))
    M[:n, :n] = A
    M[:n, n:] = W
    M[n:, n:] = -A.T

    E = expm(M * DT)
    Phi = E[:n, :n]
    V = E[:n, n:]
    Qd = V @ Phi.T
    Qd = 0.5 * (Qd + Qd.T)

    return Phi, Qd


def calculate_F(state):
    """Jacobian of the Euler-style discrete motion model."""
    _, _, v, theta, _, _ = state

    F = np.eye(6)
    F[0, 2] = np.cos(theta) * DT
    F[0, 3] = -v * np.sin(theta) * DT
    F[1, 2] = np.sin(theta) * DT
    F[1, 3] = v * np.cos(theta) * DT
    F[2, 4] = -DT
    F[3, 5] = -DT
    return F


def run_ekf(truth, imu_accel, imu_gyro, gps, model="van_loan",
            outage_start_s=None, outage_end_s=None):
    """Run EKF and return RMSE, states, position error, and position uncertainty."""
    state = np.array([gps[0, 0], gps[0, 1], 5.0, 0.0, 0.0, 0.0])

    P = np.diag([4.0, 4.0, 2.0, 0.5, 0.2, 0.05])
    estimated = np.zeros((N, 6))
    position_uncertainty = np.zeros(N)
    estimated[0] = state
    position_uncertainty[0] = np.sqrt(P[0, 0] + P[1, 1])

    for k in range(1, N):
        x, y, v, theta, ba, bg = state
        a = imu_accel[k]
        omega = imu_gyro[k]

        predicted_state = np.array([
            x + v * np.cos(theta) * DT,
            y + v * np.sin(theta) * DT,
            v + (a - ba) * DT,
            wrap_angle(theta + (omega - bg) * DT),
            ba,
            bg
        ])

        if model == "manual":
            F = calculate_F(state)
            P = F @ P @ F.T + Q_MANUAL
        elif model == "van_loan":
            Phi, Qd = calculate_van_loan_Qd(state)
            P = Phi @ P @ Phi.T + Qd
        else:
            raise ValueError("model must be 'manual' or 'van_loan'")

        state = predicted_state

        gps_available = not np.isnan(gps[k, 0])

        if outage_start_s is not None and outage_end_s is not None:
            t = k * DT
            if outage_start_s <= t < outage_end_s:
                gps_available = False

        if gps_available:
            innovation = gps[k] - H @ state
            S = H @ P @ H.T + R

            # Solve S K^T = (P H^T)^T instead of explicitly inverting S.
            K = np.linalg.solve(S.T, (P @ H.T).T).T

            state = state + K @ innovation
            state[3] = wrap_angle(state[3])

            I = np.eye(6)
            P = (
                (I - K @ H) @ P @ (I - K @ H).T
                + K @ R @ K.T
            )

        estimated[k] = state
        position_uncertainty[k] = np.sqrt(max(0.0, P[0, 0] + P[1, 1]))

    position_error = np.sqrt(
        np.sum((estimated[:, :2] - truth[:, :2])**2, axis=1)
    )
    rmse = np.sqrt(np.mean(position_error**2))

    return rmse, estimated, position_error, position_uncertainty


def calculate_gps_only(gps):
    """Zero-order-hold GPS trajectory, matching the original evaluation."""
    gps_only = np.zeros((N, 2))
    for k in range(N):
        if not np.isnan(gps[k, 0]):
            gps_only[k] = gps[k]
        elif k > 0:
            gps_only[k] = gps_only[k - 1]
    return gps_only


def calculate_imu_only(imu_accel, imu_gyro, gps):
    """Dead reckoning initialized from first GPS position and nominal v/heading."""
    imu_only = np.zeros((N, 2))
    x, y = gps[0]
    v = 5.0
    theta = 0.0
    ba = 0.0
    bg = 0.0

    for k in range(N):
        if k > 0:
            x += v * np.cos(theta) * DT
            y += v * np.sin(theta) * DT
            v += (imu_accel[k] - ba) * DT
            theta = wrap_angle(theta + (imu_gyro[k] - bg) * DT)
        imu_only[k] = [x, y]

    return imu_only


def position_rmse(estimate_xy, truth):
    errors = np.sqrt(np.sum((estimate_xy - truth[:, :2])**2, axis=1))
    return np.sqrt(np.mean(errors**2))
