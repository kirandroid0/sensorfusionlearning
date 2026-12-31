"""
Math shared by every stage.

State vector: [x, y, v, heading, accel_bias, gyro_bias]
"""

import numpy as np

STATE_SIZE = 6
IDENTITY = np.eye(STATE_SIZE)

# GPS measures x and y directly.
H = np.array([
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
])


def wrap_angle(angle):
    """Wrap to [-pi, pi) so heading differences stay small."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def position_rmse(estimate, truth):
    """RMSE of the first two columns (x, y)."""
    error = estimate[:, :2] - truth[:, :2]
    return np.sqrt(np.mean(np.sum(error**2, axis=1)))


# -------------------- GPS CORRECTION --------------------

def innovation_statistics(state, P, measurement, R):
    """Innovation, its covariance S, and the squared Mahalanobis distance (NIS)."""
    innovation = measurement - state[:2]
    S = P[:2, :2] + R  # H P H^T is the position block of P.
    nis = float(innovation @ np.linalg.solve(S, innovation))
    return innovation, S, nis


def gps_correction(state, P, measurement, R):
    """Kalman update with a GPS position."""
    innovation = measurement - state[:2]
    # Solving S K^T = H P is cheaper and better conditioned than inverting S.
    K = np.linalg.solve(P[:2, :2] + R, P[:2]).T

    state = state + K @ innovation
    state[3] = wrap_angle(state[3])

    # Joseph form: stays symmetric and positive semi-definite under rounding.
    A = IDENTITY - K @ H
    P = A @ P @ A.T + K @ R @ K.T
    return state, 0.5 * (P + P.T)


# -------------------- CONTINUOUS-TIME DISCRETISATION --------------------
#
# Linearised error dynamics: dx/dt = Fc x + L w, with
#   d(position)/dt = a * v_error + b * heading_error
#   dv/dt = -accel_bias,  dheading/dt = -gyro_bias
#   a = [cos, sin],  b = v * [-sin, cos]
#
# Fc is nilpotent (Fc^3 = 0), so exp(Fc dt) = I + Fc dt + Fc^2 dt^2 / 2 exactly
# and the noise integral is a polynomial in dt. That gives the Van Loan result
# in closed form, without a 12x12 matrix exponential at every step.

def process_noise_block(qc, dt):
    """
    The constant part C of Qd = T C T^T.

    C is written with position error split along a and b, which removes the
    dependence on speed and heading, so it is computed once per run.
    qc: spectral densities [accel noise, gyro noise, accel bias, gyro bias].
    """
    C = np.zeros((STATE_SIZE, STATE_SIZE))
    # (position, rate, bias) indices for the two decoupled integrator chains.
    for chain, q_noise, q_bias in (((0, 2, 4), qc[0], qc[2]),
                                   ((1, 3, 5), qc[1], qc[3])):
        C[np.ix_(chain, chain)] = (
            q_noise * np.array([
                [dt**3 / 3, dt**2 / 2, 0.0],
                [dt**2 / 2, dt, 0.0],
                [0.0, 0.0, 0.0],
            ])
            + q_bias * np.array([
                [dt**5 / 20, dt**4 / 8, -dt**3 / 6],
                [dt**4 / 8, dt**3 / 3, -dt**2 / 2],
                [-dt**3 / 6, -dt**2 / 2, dt],
            ])
        )
    return C


def discretise(v, heading, dt, noise_block):
    """Exact transition matrix Phi and process noise Qd over one step."""
    c, s = np.cos(heading), np.sin(heading)
    ax, ay, bx, by = c, s, -v * s, v * c

    T = IDENTITY.copy()
    T[0, 0], T[0, 1] = ax, bx
    T[1, 0], T[1, 1] = ay, by

    Phi = IDENTITY.copy()
    Phi[0, 2], Phi[0, 3] = ax * dt, bx * dt
    Phi[1, 2], Phi[1, 3] = ay * dt, by * dt
    half = 0.5 * dt**2
    Phi[0, 4], Phi[0, 5] = -ax * half, -bx * half
    Phi[1, 4], Phi[1, 5] = -ay * half, -by * half
    Phi[2, 4] = Phi[3, 5] = -dt
    return Phi, T @ noise_block @ T.T


def van_loan_reference(v, heading, dt, qc):
    """
    Van Loan's general method. Slow, kept to explain and test discretise():
    exp([[Fc, W], [0, -Fc^T]] dt) = [[Phi, Qd Phi^-T], [0, Phi^-T]].
    """
    # Only this check needs SciPy, so the ROS 2 node (Stage 9) runs without it.
    from scipy.linalg import expm

    c, s = np.cos(heading), np.sin(heading)
    Fc = np.zeros((6, 6))
    Fc[0, 2], Fc[0, 3] = c, -v * s
    Fc[1, 2], Fc[1, 3] = s, v * c
    Fc[2, 4] = Fc[3, 5] = -1.0

    M = np.zeros((12, 12))
    M[:6, :6] = Fc
    M[:6, 6:] = np.diag([0.0, 0.0, *qc])
    M[6:, 6:] = -Fc.T
    E = expm(M * dt)
    Phi = E[:6, :6]
    return Phi, E[:6, 6:] @ Phi.T
