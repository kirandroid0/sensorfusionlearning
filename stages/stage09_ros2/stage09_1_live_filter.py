"""
SENSOR FUSION LEARNING
STAGE 9.1: THE FILTER ON LIVE DATA

The stages before this one had a whole recording at hand. A car has not: samples
arrive one by one, GPS fixes come late, and nobody says which way the car points.
LiveFilter handles that around the unchanged Stage 8 filter with its best set of
fixes (Stage 8.8). The ROS 2 node in ros2/ is a thin layer on top of it.

- Late fixes: the last second is remembered. A fix is applied at the time it was
  measured, and the IMU samples since then are run again.
- Missing or uneven samples: each sample is put on a 100 Hz grid. Short gaps are
  filled with the sample before; after a long one everything starts again.
- Start: the filter waits until five GPS fixes in a row form a straight line at
  driving speed, which gives position, speed and heading. The best set relies on
  one stop before that, for the slope.

Running this file feeds the six drives in one sample at a time, with GPS 0.2 s
late, and checks:
1. With the same start as in Stage 8, are the results the same?
2. What does it cost to find the start alone, without the reference?

Outputs in results/stage09/live_filter/: summary.csv
"""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np

STAGES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGES / "stage08_real_vehicle_data"))

import stage08_1_data_check as drives
import stage08_2_gps_positions as gps_stage
import stage08_3_baseline_filter as baseline
import stage08_4_parked_heading as parked_stage
import stage08_5_gps_quality as quality_stage
import stage08_6_datasheet_noise as noise_stage
import stage08_7_slope as slope_stage
import stage08_8_separate_causes as causes_stage
import stage08_9_frozen_settings as frozen_stage
from paths import RESULTS
import stage07_3_ekf as ekf

# -------------------- CONFIGURATION --------------------

DT = ekf.DT
MEMORY = 100          # Steps (1 s) kept for late fixes; older fixes are dropped
MAX_AHEAD = 1000      # Steps (10 s) a fix may wait for delayed IMU samples
MAX_GAP = 100         # Steps without IMU data after which everything starts again

# Finding the start.
START_FIXES = 5       # As many as a restart of the robust mode uses
START_SPEED = drives.MOVING_SPEED         # m/s; slower, GPS noise hides the heading
START_OFF_LINE = 2.0 * ekf.GPS_STD        # m; a fix further off the line spoils it
START_MAX_AGE = 10.0                      # s, from the first fix to the last

GPS_DELAY = 0.2       # s, in the check below
WORKERS = 8
OUTPUT_DIR = RESULTS / "stage09" / "live_filter"


# -------------------- LIVE FILTER --------------------

class StopDetector:
    """detect_parked() of Stage 8.4, one sample at a time."""

    def __init__(self, gyro_limit):
        self.limits = parked_stage.ACCEL_LIMIT, gyro_limit
        self.raw = np.zeros((parked_stage.SMOOTHING, 6))
        self.smooth = np.zeros((parked_stage.WINDOW, 6))
        self.count = 0

    def step(self, accel, gyro):
        n = self.count
        self.count += 1
        self.raw[n % len(self.raw)] = (*accel, *gyro)
        n -= len(self.raw) - 1  # Number of smoothed values before this one.
        if n < 0:
            return False
        self.smooth[n % len(self.smooth)] = self.raw.sum(axis=0) / len(self.raw)
        if n < len(self.smooth) - 1:
            return False
        centred = self.smooth - self.smooth.sum(axis=0) / len(self.smooth)
        variance = np.einsum("ij,ij->j", centred, centred) / len(self.smooth)
        return bool(variance[:3].sum() < self.limits[0] ** 2
                    and variance[3:].sum() < self.limits[1] ** 2)


class Estimate(NamedTuple):
    time: float
    state: np.ndarray        # x, y, speed, heading, and the two IMU biases
    covariance: np.ndarray
    yaw_rate: float          # rad/s, bias removed


class FixReport(NamedTuple):
    """
    What became of a fix: "accept", "hold", "reject" or "restart" by the filter,
    "waiting" or "start" before it runs, "late" if too old, or "clock" if stamped
    more than 10 s ahead of the IMU, which no delay explains.
    """
    time: float
    action: str
    nis: float = float("nan")


class LiveFilter:
    """
    Position from IMU samples and GPS fixes as they arrive.

    Times are in seconds on one clock. The IMU axes are forward, left and up, in
    m/s^2 with gravity and rad/s. Positions are metres east and north.
    initial_motion is (speed, heading) if known; otherwise GPS has to show it.
    """

    def __init__(self, mode, imu_noise, gyro_limit=parked_stage.GYRO_LIMIT,
                 initial_motion=None):
        self.mode = mode
        self.imu_noise = imu_noise
        self.gyro_limit = gyro_limit
        self.initial_motion = initial_motion
        self.filled = self.dropped = self.resets = 0
        self.reset()

    def reset(self):
        self.origin = None      # Time of step 0
        self.step = -1          # Latest step with an IMU sample
        self.filter = None
        self.filter_start = self.last_fix = -1
        self.inputs = {}        # step -> (forward acceleration, yaw rate, parked)
        self.history = {}       # step -> (state, covariance)
        self.pending = []       # Fixes ahead of the IMU
        self.start_fixes = deque(maxlen=START_FIXES)

    def add_imu(self, time, accel, gyro):
        """Returns the reports of any fixes that waited for this sample."""
        accel, gyro = tuple(map(float, accel)), tuple(map(float, gyro))
        if self.origin is not None and time - self.time() > MAX_GAP * DT:
            self.reset()
            self.resets += 1
        if self.origin is None:
            self.origin = time
            self.detector = StopDetector(self.gyro_limit)
            self.tracker = slope_stage.GravityTracker(accel)
            self.sample = accel, gyro
        target = round((time - self.origin) / DT)
        if target <= self.step:
            self.dropped += 1
            return []
        reports = []
        while self.step < target - 1:  # Fill a gap with the sample before it.
            self.filled += 1
            reports += self._step(*self.sample)
        self.sample = accel, gyro
        return reports + self._step(accel, gyro)

    def add_fix(self, time, position, std):
        """std is the size of the fix's error in metres. Returns reports."""
        if self.origin is None:
            return [FixReport(time, "waiting")]
        step = round((time - self.origin) / DT)
        fix = step, np.array(position, dtype=float), np.diag([std**2, std**2])
        if step > self.step + MAX_AHEAD:
            return [FixReport(time, "clock")]
        if step > self.step:
            self.pending.append(fix)
            return []
        return [self._use(*fix)]

    def time(self):
        return self.origin + self.step * DT

    def estimate(self):
        """The latest estimate, or None before the start."""
        if self.filter is None:
            return None
        gyro = self.inputs[self.step][1]
        parked = self.inputs[self.step][2]
        return Estimate(self.time(), self.filter.state, self.filter.covariance,
                        0.0 if parked else gyro - self.filter.state[5])

    # ---------- internals ----------

    def _step(self, accel, gyro):
        """Take in the sample of the next step."""
        self.step += 1
        parked = self.detector.step(accel, gyro)
        gravity = self.tracker.step(accel, gyro, parked)
        self.inputs[self.step] = accel[0] - gravity[0], gyro[2], parked
        self.inputs.pop(self.step - MEMORY - 2, None)
        self.history.pop(self.step - MEMORY - 1, None)
        if self.filter is not None:
            self._advance(self.step)
        ready = [fix for fix in self.pending if fix[0] <= self.step]
        self.pending = [fix for fix in self.pending if fix[0] > self.step]
        return [self._use(*fix) for fix in ready]

    def _advance(self, step):
        # The sample of one step covers the time up to the next.
        self.filter.advance(*self.inputs[step - 1])
        self.history[step] = self.filter.state, self.filter.covariance

    def _use(self, step, position, R):
        """Apply a fix at its own step, then catch up with the present."""
        time = self.origin + step * DT
        if step <= max(self.last_fix, self.step - MEMORY - 1):
            return FixReport(time, "late")
        self.last_fix = step
        if self.filter is None:
            motion = self.initial_motion or self._find_motion(step, position, R)
            if motion is None:
                return FixReport(time, "waiting")
            self.filter = ekf.Filter(position, R, self.mode, motion, self.imu_noise)
            self.filter_start = step
            report = FixReport(time, "start")
        else:
            self.filter.state, self.filter.covariance = self.history[step]
            action, nis, _ = self.filter.use_fix(
                (step - self.filter_start) * DT, position, R,
                self.inputs[step - 1][2])
            report = FixReport(time, action, nis)
        self.history[step] = self.filter.state, self.filter.covariance
        for later in range(step + 1, self.step + 1):
            self._advance(later)
        return report

    def _find_motion(self, step, position, R):
        """Speed and heading if the last fixes show the car driving straight."""
        if self.inputs[step][2]:  # Parked
            self.start_fixes.clear()
            return None
        self.start_fixes.append((step * DT, position, R))
        times = np.array([t for t, _, _ in self.start_fixes])
        if len(times) < START_FIXES or times[-1] - times[0] > START_MAX_AGE:
            return None
        positions = np.array([p for _, p, _ in self.start_fixes])
        line = np.polyfit(times - times[-1], positions, 1)
        off = positions - (np.outer(times - times[-1], line[0]) + line[1])
        speed = np.hypot(*line[0])
        if speed < START_SPEED or np.hypot(*off.T).max() > START_OFF_LINE:
            return None
        return speed, np.arctan2(line[0][1], line[0][0])


def gyro_settings(noise_density, bias_stability):
    """
    Filter noise and stop detector limit for a gyroscope, from its datasheet.

    Units: rad/s/sqrt(Hz) and rad/s. The recipes are those of Stages 8.6 and 8.9.
    The accelerometer keeps the simulated values: its datasheet noise made every
    drive worse on average (Stage 8.8).
    """
    noise = ekf.SIMULATED_NOISE._replace(
        gyro=noise_stage.sample_std(noise_density),
        gyro_bias_walk=noise_stage.bias_walk(bias_stability))
    limit = (parked_stage.GYRO_LIMIT + frozen_stage.noise_spread(noise.gyro)
             - frozen_stage.noise_spread(noise_stage.DATASHEET.gyro))
    return noise, float(limit)


# -------------------- CHECK ON THE SIX DRIVES --------------------

def feed(drive, live, delay=GPS_DELAY):
    """
    Play a drive into a LiveFilter; every fix arrives `delay` seconds late.

    Returns, by step, the estimates as given out live, and as they stood once all
    fixes for that moment were in.
    """
    imu, _ = drives.load_drive(drive)
    fixes = gps_stage.load_fixes(drive)
    sizes = quality_stage.predicted_std(fixes, frozen_stage.GPS_ERROR_MODEL)
    arrival = np.rint((fixes["time_s"] + delay) / DT).astype(int).tolist()
    n = len(imu["time"])
    given = np.full((n, ekf.STATE_SIZE), np.nan)
    settled = given.copy()
    started = None
    i = 0
    for k, sample in enumerate(zip(
            imu["time"].tolist(), imu["accel"].tolist(), imu["gyro"].tolist())):
        live.add_imu(*sample)
        while i < len(arrival) and arrival[i] <= k:
            for report in live.add_fix(
                    float(fixes["time_s"][i]), (fixes["x_m"][i], fixes["y_m"][i]),
                    float(sizes[i])):
                if report.action == "start":
                    started = report.time
            i += 1
        if live.filter is not None:
            given[k] = live.filter.state
            if k - MEMORY in live.history:
                settled[k - MEMORY] = live.history[k - MEMORY][0]
    return given, settled, started


def offline(drive):
    """The best set of Stage 8.8 in robust mode, and its start step."""
    truth, imu, gps, _, parked, gravity = causes_stage.prepare(drive)
    result = ekf.run_filter(
        truth, {**imu, "accel_x": imu["accel_x"] - gravity}, gps, "robust",
        (truth["velocity"][0], truth["heading"][0]), parked,
        quality_stage.predicted_std(
            gps_stage.load_fixes(drive), frozen_stage.GPS_ERROR_MODEL),
        causes_stage.imu_noise(1, 0))
    return truth, result["states"]


def check_drive(task):
    drive, known_start = task
    truth, states = offline(drive)
    first = len(drives.load_drive(drive)[0]["time"]) - len(states)
    motion = (truth["velocity"][0], truth["heading"][0]) if known_start else None
    noise, limit = gyro_settings(
        noise_stage.GYRO_DENSITY, noise_stage.GYRO_BIAS_STABILITY)
    given, settled, started = feed(drive, LiveFilter("robust", noise, limit, motion))
    given, settled = given[first:], settled[first:]
    row = {"drive": drive, "start": "known" if known_start else "found alone",
           "started_after_s": started - first * DT}

    # Judged where Stage 8 judges, from the moment this run has a position.
    k = np.arange(len(states))
    judged = ((k + first) % drives.STEPS == 0) & np.isfinite(given[:, 0])
    position = np.column_stack((truth["x"], truth["y"]))
    for name, values in (("live", given), ("offline", states)):
        error = np.hypot(*(values[:, :2] - position)[judged].T)
        row[f"{name}_median_m"] = float(np.median(error))
        row[f"{name}_95_m"] = float(np.percentile(error, 95))
    both = np.isfinite(settled[:, 0])
    row["largest_difference_m"] = float(np.hypot(
        *(settled - states)[both, :2].T).max())
    return row


def main():
    print("STAGE 9.1: THE FILTER ON LIVE DATA")
    # Longest drives first, so that no worker is left with one at the end.
    tasks = [(drive, known) for drive in reversed(drives.DRIVES)
             for known in (True, False)]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        rows = sorted(pool.map(check_drive, tasks), key=lambda r: (
            r["start"] != "known", drives.DRIVES.index(r["drive"])))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    baseline.write_csv(OUTPUT_DIR / "summary.csv", rows)
    print(f"\n{'':<26}{'started':>9}{'median (m)':>18}{'95% (m)':>18}{'largest':>13}")
    print(f"{'drive':<13}{'start':<13}{'after':>9}{'offline   live':>18}"
          f"{'offline   live':>18}{'difference':>13}")
    for r in rows:
        print(f"{r['drive']:<13}{r['start']:<13}{r['started_after_s']:7.0f} s"
              f"{r['offline_median_m']:10.2f}{r['live_median_m']:8.2f}"
              f"{r['offline_95_m']:10.1f}{r['live_95_m']:8.1f}"
              f"{r['largest_difference_m']:11.1e} m")
    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
