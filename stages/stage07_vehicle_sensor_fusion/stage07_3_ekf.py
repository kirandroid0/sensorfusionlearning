"""
SENSOR FUSION LEARNING
STAGE 7.3: ASYNCHRONOUS IMU-GPS EKF

State: [x, y, v, heading, accel_bias, gyro_bias]
The IMU drives a prediction at 100 Hz; GPS corrects it at 1 Hz.

Three modes, differing only in how they treat a GPS fix. NIS is the squared
innovation normalised by its predicted covariance (chi-square, 2 DOF):

- standard: accept everything.
- adaptive: accept if NIS <= 11.83, reject if NIS >= 25, and in between accept
  with inflated measurement noise. Gates come from Stage 6.
- robust: adaptive, plus two protections found necessary in Stage 7.3.3.
  1. Fix confirmation. After an outage the predicted uncertainty is so large
     that even a 39 m outlier can pass the NIS gate. While one fix alone could
     move the filter that far, a fix must agree with the one before it.
  2. Lockout reset. A filter that is confidently wrong rejects every good fix.
     After several rejections in a row it restarts from the recent GPS track.

Running this file compares the modes on the Stage 7.2 example datasets and
writes results/stage07/ekf/.
"""

import sys
from math import cos, sin
from pathlib import Path
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

from ekf_math import (
    IDENTITY, STATE_SIZE, gps_correction, innovation_statistics, wrap_angle,
)
from paths import RESULTS, STAGE07_DATA

# -------------------- CONFIGURATION --------------------

MODES = ("standard", "adaptive", "robust")
MANOEUVRES = ("straight", "constant_turn", "s_curve", "lane_change")
OUTPUT_DIR = RESULTS / "stage07" / "ekf"

DT = 0.01
GPS_STD = 2.0
ACCEL_NOISE_STD = 0.15
GYRO_NOISE_STD = 0.01
ACCEL_BIAS_RW_STD = 0.025
GYRO_BIAS_RW_STD = 0.0025
R_GPS = np.diag([GPS_STD**2, GPS_STD**2])

# Car reported as parked (Stage 8.4).
PARKED_SPEED_STD = 0.05                 # m/s; how still it really is
PARKED_POSITION_VAR = GPS_STD**2 / 2.0  # m^2; never claim to know more than this

INITIAL_SPEED = 5.0
INITIAL_VARIANCES = (4.0, 4.0, 4.0, 0.5, 0.2, 0.05)

# GPS gates, validated on held-out seeds in Stage 6.2.
ADAPTIVE_GATE = 11.83
HARD_REJECTION_GATE = 25.0
MAX_COVARIANCE_INFLATION = 5.0

# Robust mode.
MAX_SINGLE_FIX_JUMP = 10.0 * GPS_STD  # m; larger possible jumps need confirming
MAX_CONFIRMATION_AGE = 3.0            # s; older fixes prove nothing
LOCKOUT_REJECTIONS = 5                # consecutive rejections before a restart


class ImuNoise(NamedTuple):
    """IMU noise the filter assumes. The defaults are those of the simulation."""

    accel: float = ACCEL_NOISE_STD              # m/s^2, per 100 Hz sample
    gyro: float = GYRO_NOISE_STD                # rad/s, per 100 Hz sample
    accel_bias_walk: float = ACCEL_BIAS_RW_STD  # m/s^2 per sqrt(s)
    gyro_bias_walk: float = GYRO_BIAS_RW_STD    # rad/s per sqrt(s)

    def constant_part(self):
        """Process noise of one step that does not depend on the state."""
        return np.diag([
            0.0, 0.0, 0.0,
            (self.gyro * DT) ** 2,
            self.accel_bias_walk**2 * DT,  # Random walks grow with time, hence
            self.gyro_bias_walk**2 * DT,   # DT and not DT^2.
        ])


SIMULATED_NOISE = ImuNoise()


# -------------------- PREDICTION --------------------

def predict(state, covariance, accel_measurement, gyro_measurement,
            accel_noise=ACCEL_NOISE_STD, Q_constant=SIMULATED_NOISE.constant_part()):
    """One 100 Hz prediction. Runs 6000 times per run, so it avoids small arrays."""
    x, y, v, heading, accel_bias, gyro_bias = state.tolist()
    accel = accel_measurement - accel_bias
    c, s = cos(heading), sin(heading)
    half_dt2 = 0.5 * DT**2
    distance = v * DT + accel * half_dt2

    predicted = np.array([
        x + distance * c,
        y + distance * s,
        v + accel * DT,
        wrap_angle(heading + (gyro_measurement - gyro_bias) * DT),
        accel_bias,
        gyro_bias,
    ])

    # Jacobian of the motion above.
    F = IDENTITY.copy()
    F[0, 2], F[0, 3], F[0, 4] = c * DT, -distance * s, -c * half_dt2
    F[1, 2], F[1, 3], F[1, 4] = s * DT, distance * c, -s * half_dt2
    F[2, 4] = F[3, 5] = -DT

    P = F @ covariance @ F.T + Q_constant

    # Accelerometer noise enters x, y and v together: Q += g g^T.
    gx = accel_noise * half_dt2 * c
    gy = accel_noise * half_dt2 * s
    gv = accel_noise * DT
    P[0, 0] += gx * gx
    P[1, 1] += gy * gy
    P[2, 2] += gv * gv
    P[0, 1] += gx * gy
    P[1, 0] += gx * gy
    P[0, 2] += gx * gv
    P[2, 0] += gx * gv
    P[1, 2] += gy * gv
    P[2, 1] += gy * gv
    return predicted, 0.5 * (P + P.T)


# -------------------- PARKED CAR (STAGE 8.4) --------------------

def hold_still(state, covariance, Q_constant):
    """
    One 100 Hz step for a parked car: speed is zero, nothing else moves.

    The gyro is ignored, so heading neither drifts nor becomes less certain.
    Only the biases keep wandering.
    """
    state = state.copy()
    state[2] = 0.0
    P = covariance.copy()
    P[2, :] = P[:, 2] = 0.0
    P[2, 2] = PARKED_SPEED_STD**2
    P[4, 4] += Q_constant[4, 4]
    P[5, 5] += Q_constant[5, 5]
    return state, P


def position_correction(state, P, measurement, R, inflation=1.0):
    """
    GPS update that moves only x and y, leaving speed and heading held.

    Successive fixes of a parked car share most of their error, so averaging
    them helps far less than the filter believes. The variance floor stops a
    long stop from making it so sure that it rejects good fixes afterwards.
    """
    K = np.zeros((STATE_SIZE, 2))
    K[:2] = np.linalg.solve(P[:2, :2] + R * inflation, P[:2, :2]).T
    state = state + K @ (measurement - state[:2])
    A = IDENTITY.copy()
    A[:, :2] -= K
    # Joseph form, which is valid for any gain and not just the optimal one.
    # A poor fix has a higher floor, but must not undo what was known before.
    # Inflation is a reaction to one surprising fix, so it does not count here.
    floors = [max(PARKED_POSITION_VAR, min(P[i, i], R[i, i] / 2.0)) for i in (0, 1)]
    P = A @ P @ A.T + K @ (R * inflation) @ K.T
    for i in (0, 1):
        P[i, i] = max(P[i, i], floors[i])
    return state, 0.5 * (P + P.T)


# -------------------- GPS HANDLING --------------------

def adaptive_inflation(nis):
    """Measurement noise multiplier for a fix below the rejection gate."""
    if nis <= ADAPTIVE_GATE:
        return 1.0
    return min(MAX_COVARIANCE_INFLATION, nis / ADAPTIVE_GATE)


class RobustGate:
    """Per-run memory for the two protections of robust mode."""

    def __init__(self, R):
        # Previous fix as (time, offset from the filter's position, noise). The
        # filter starts exactly on the first fix, so that offset is zero.
        self.previous = (0.0, np.zeros(2), R)
        self.rejected = []  # Consecutive rejects as (time, position, noise).

    def assess(self, time, measurement, innovation, R, nis, state, covariance):
        """Return "accept", "hold" (not trusted yet), "reject" or "restart"."""
        if nis >= HARD_REJECTION_GATE:
            self.rejected.append((time, measurement, R))
            self.previous = (time, innovation, R)
            locked_out = len(self.rejected) >= LOCKOUT_REJECTIONS
            return "restart" if locked_out else "reject"

        self.rejected = []
        # Largest innovation that could still pass the gate, over all directions.
        # It uses the nominal GPS noise: the danger is an unsure filter, while
        # a fix known to be poor has little pull anyway.
        S = covariance[:2, :2] + R_GPS
        largest_jump = np.sqrt(HARD_REJECTION_GATE * np.linalg.eigvalsh(S)[-1])
        if (largest_jump <= MAX_SINGLE_FIX_JUMP
                or self.is_confirmed(time, innovation, R, state, covariance)):
            return "accept"
        self.previous = (time, innovation, R)
        return "hold"

    def note_accepted(self, time, offset, R):
        """An accepted fix supports the next one; offset is after correction."""
        self.previous = (time, offset, R)

    def is_confirmed(self, time, innovation, R, state, covariance):
        """
        Does this fix agree with the previous one?

        No correction happened in between, so the filter's position error is
        in both offsets and cancels in their difference. What remains is GPS
        noise plus the drift gained since, from speed and heading errors.
        """
        previous_time, previous_offset, previous_R = self.previous
        age = time - previous_time
        if age > MAX_CONFIRMATION_AGE:
            return False
        v, heading = state[2], state[3]
        c, s = cos(heading), sin(heading)
        J = age * np.array([[c, -v * s], [s, v * c]])
        spread = previous_R + R + J @ covariance[2:4, 2:4] @ J.T
        change = innovation - previous_offset
        return change @ np.linalg.solve(spread, change) <= ADAPTIVE_GATE

    def restart(self):
        """
        New state and covariance from the rejected fixes.

        The old speed, heading and biases led to the lockout, so they are
        dropped. A straight line through the fixes gives speed and heading.
        """
        times = np.array([t for t, _, _ in self.rejected])
        positions = np.array([p for _, p, _ in self.rejected])
        velocity = np.polyfit(times - times[-1], positions, 1)[0]
        R = self.rejected[-1][2]
        self.rejected = []
        self.previous = (times[-1], np.zeros(2), R)
        state = np.array([
            *positions[-1], np.hypot(*velocity),
            np.arctan2(velocity[1], velocity[0]), 0.0, 0.0,
        ])
        return state, initial_covariance(R)


def initial_covariance(R):
    """Starting uncertainty when the position comes from one fix with noise R."""
    covariance = np.diag(INITIAL_VARIANCES)
    covariance[:2, :2] = R
    return covariance


# -------------------- FILTER --------------------

class Filter:
    """
    The filter one step at a time, for recorded drives and for live use alike.

    It starts on a GPS fix with noise R. initial_motion is speed and heading.
    """

    def __init__(self, fix, R, mode, initial_motion, imu_noise):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        self.accel_noise = imu_noise.accel
        self.Q_constant = imu_noise.constant_part()
        self.state = np.array([*fix, *initial_motion, 0.0, 0.0])
        self.covariance = initial_covariance(R)
        self.gate = RobustGate(R)

    def advance(self, accel, gyro, still):
        """Move one step on, with the IMU sample that covers it."""
        if still:
            self.state, self.covariance = hold_still(
                self.state, self.covariance, self.Q_constant)
        else:
            self.state, self.covariance = predict(
                self.state, self.covariance, accel, gyro,
                self.accel_noise, self.Q_constant)

    def use_fix(self, time, fix, R, still):
        """
        Treat one GPS fix; time counts from the start of the filter.

        Returns what was done with it, its NIS and the noise multiplier.
        """
        state, covariance = self.state, self.covariance
        innovation, _, nis = innovation_statistics(state, covariance, fix, R)
        if self.mode == "standard":
            action = "accept"
        elif self.mode == "adaptive":
            action = "accept" if nis < HARD_REJECTION_GATE else "reject"
        else:
            action = self.gate.assess(
                time, fix, innovation, R, nis, state, covariance)

        inflation = 1.0
        if action == "accept":
            if self.mode != "standard":
                inflation = adaptive_inflation(nis)
            if still:
                state, covariance = position_correction(
                    state, covariance, fix, R, inflation)
            else:
                state, covariance = gps_correction(
                    state, covariance, fix, R * inflation)
            self.gate.note_accepted(time, fix - state[:2], R)
        elif action == "restart":
            state, covariance = self.gate.restart()
            if still:
                # GPS jitter says nothing about heading: only move the car.
                state[2:] = self.state[2:]
                covariance[2:, 2:] = self.covariance[2:, 2:]
        self.state, self.covariance = state, covariance
        return action, nis, inflation


def run_filter(truth, imu, gps, mode, initial_motion=(INITIAL_SPEED, 0.0),
               parked=None, gps_std=None, imu_noise=SIMULATED_NOISE):
    """
    Run one mode over a dataset and return per-step histories.

    initial_motion is the assumed starting speed and heading. The default suits
    the simulated drives; real ones start differently (Stage 8.3).

    parked optionally marks the IMU samples at which the car is known to stand
    still. Heading and speed are then held (Stage 8.4).

    gps_std optionally gives each fix its own error size in metres, in place of
    GPS_STD for all of them (Stage 8.5).

    imu_noise is the noise to expect from the IMU; a real one has its own
    values (Stage 8.6).
    """
    n = len(imu["time"])
    states = np.zeros((n, STATE_SIZE))
    covariances = np.zeros((n, STATE_SIZE, STATE_SIZE))
    nis_values = np.full(n, np.nan)
    accepted = np.zeros(n, dtype=bool)
    held = np.zeros(n, dtype=bool)
    restarted = np.zeros(n, dtype=bool)
    inflation = np.full(n, np.nan)

    # Plain floats index faster than NumPy scalars in the loop.
    accel = np.asarray(imu["accel_x"]).tolist()
    gyro = np.asarray(imu["gyro_z"]).tolist()
    parked = [False] * n if parked is None else np.asarray(parked).tolist()
    fixes = np.column_stack((gps["x"], gps["y"]))
    noises = ([R_GPS] * len(fixes) if gps_std is None
              else [np.diag([s**2, s**2]) for s in np.asarray(gps_std).tolist()])
    fix_at = {int(k): i for i, k in enumerate(np.rint(gps["time"] / DT))}

    # Position from the first fix; speed and heading are nominal guesses.
    ekf = Filter(fixes[0], noises[0], mode, initial_motion, imu_noise)
    states[0], covariances[0] = ekf.state, ekf.covariance

    for k in range(1, n):
        # IMU sample k - 1 covers the interval from k - 1 to k.
        still = parked[k - 1]
        ekf.advance(accel[k - 1], gyro[k - 1], still)

        if k in fix_at:
            i = fix_at[k]
            action, nis_values[k], inflation[k] = ekf.use_fix(
                k * DT, fixes[i], noises[i], still)
            accepted[k] = action in ("accept", "restart")
            held[k] = action == "hold"
            restarted[k] = action == "restart"

        states[k], covariances[k] = ekf.state, ekf.covariance

    position_error = states[:, :2] - np.column_stack((truth["x"], truth["y"]))
    return {
        "states": states,
        "covariances": covariances,
        "nis": nis_values,
        "gps_accepted": accepted,
        "gps_held": held,
        "gps_restart": restarted,
        "gps_inflation": inflation,
        "position_error": position_error,
        "position_rmse": float(np.sqrt(np.mean(np.sum(position_error**2, axis=1)))),
    }


def classify_fixes(result, gps):
    """
    Compare decisions with the injected-outlier labels; positive = not used.

    Good fixes held for confirmation are counted separately from good fixes
    that were rejected (FP), because holding only delays recovery.
    """
    k = np.rint(gps["time"] / DT).astype(int)[1:]  # The first fix is the start.
    outlier = np.asarray(gps["outlier"], dtype=bool)[1:]
    accepted, held = result["gps_accepted"][k], result["gps_held"][k]
    return {
        "tp": int(np.sum(~accepted & outlier)),
        "fp": int(np.sum(~accepted & ~held & ~outlier)),
        "fn": int(np.sum(accepted & outlier)),
        "tn": int(np.sum(accepted & ~outlier)),
        "held": int(np.sum(held & ~outlier)),
    }


# -------------------- EXAMPLE DATASETS --------------------

def load_dataset(manoeuvre):
    paths = [STAGE07_DATA / f"{manoeuvre}_{part}.csv"
             for part in ("ground_truth", "imu", "gps")]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run stage07_2_sensor_simulation.py first."
            )
    truth, imu, gps = (
        np.genfromtxt(path, delimiter=",", names=True) for path in paths
    )

    if not np.allclose(truth["time"], imu["time"], atol=1e-9):
        raise ValueError("Ground-truth and IMU timestamps do not align.")
    if not np.allclose(np.diff(imu["time"]), DT, atol=1e-8):
        raise ValueError("IMU data is not sampled at 100 Hz.")
    if not np.allclose(np.diff(gps["time"]), 1.0, atol=1e-8):
        raise ValueError("GPS data is not sampled at 1 Hz.")
    return truth, imu, gps


def save_estimates(manoeuvre, time, results):
    names = ["time"]
    columns = [time]
    for mode, result in results.items():
        names += [f"{mode}_{name}" for name in (
            "x", "y", "v", "heading", "accel_bias", "gyro_bias",
            "error_x", "error_y",
        )]
        columns += [result["states"], result["position_error"]]
    # Micrometre precision keeps the files a third of their full-precision size.
    np.savetxt(OUTPUT_DIR / f"{manoeuvre}_ekf_estimates.csv",
               np.column_stack(columns), delimiter=",", fmt="%.6f",
               header=",".join(names), comments="")


def plot_results(manoeuvre, truth, gps, results):
    import matplotlib.pyplot as plt
    from plotting import finish

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
    fig.suptitle(f"Stage 7.3: {manoeuvre.replace('_', ' ').title()}")
    trajectory, error, speed, consistency = axes.flat
    outlier = gps["outlier"].astype(bool)
    k = np.rint(gps["time"] / DT).astype(int)[1:]

    trajectory.plot(truth["x"], truth["y"], "k", label="Ground truth")
    trajectory.scatter(gps["x"], gps["y"], s=12, alpha=0.5, label="GPS")
    trajectory.scatter(gps["x"][outlier], gps["y"][outlier], marker="x", s=65,
                       label="Injected outlier")
    speed.plot(truth["time"], truth["velocity"], "k", label="True speed")
    # Robust usually coincides with adaptive, so draw it dashed on top.
    styles = {"standard": "-", "adaptive": "-", "robust": "--"}
    for mode, result in results.items():
        label, style = f"{mode.title()} EKF", styles[mode]
        states = result["states"]
        trajectory.plot(states[:, 0], states[:, 1], style, label=label)
        error.plot(truth["time"], np.hypot(*result["position_error"].T), style,
                   label=label)
        speed.plot(truth["time"], states[:, 2], style, label=label)
        consistency.semilogy(gps["time"][1:], result["nis"][k], style, marker=".",
                             label=label)
    consistency.axhline(ADAPTIVE_GATE, color="gray", linestyle=":",
                        label="Adaptive gate")

    finish(trajectory, "Trajectory", "X (m)", "Y (m)")
    trajectory.axis("equal")
    finish(error, "Position error", "Time (s)", "Error (m)")
    finish(speed, "Speed", "Time (s)", "m/s")
    finish(consistency, "GPS innovation consistency", "Time (s)", "NIS (log scale)")
    fig.savefig(OUTPUT_DIR / f"{manoeuvre}_ekf_comparison.png", dpi=160)


def main():
    import matplotlib.pyplot as plt

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["manoeuvre,mode,position_rmse,fixes_accepted,fixes_held,fixes_rejected"]
    for manoeuvre in MANOEUVRES:
        truth, imu, gps = load_dataset(manoeuvre)
        results = {mode: run_filter(truth, imu, gps, mode) for mode in MODES}

        print(f"\n========== {manoeuvre.upper()} ==========")
        for mode, result in results.items():
            used = int(np.sum(result["gps_accepted"]))
            held = int(np.sum(result["gps_held"]))
            unused = len(gps) - 1 - used - held
            counts = classify_fixes(result, gps)
            print(f"{mode:<9} RMSE {result['position_rmse']:.3f} m | "
                  f"accepted {used}, held {held}, rejected {unused} | "
                  f"TP={counts['tp']} FP={counts['fp']} "
                  f"FN={counts['fn']} TN={counts['tn']}")
            lines.append(f"{manoeuvre},{mode},{result['position_rmse']:.6f},"
                         f"{used},{held},{unused}")
        save_estimates(manoeuvre, truth["time"], results)
        plot_results(manoeuvre, truth, gps, results)

    (OUTPUT_DIR / "summary.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nResults saved in: {OUTPUT_DIR}")
    plt.show()


if __name__ == "__main__":
    main()
