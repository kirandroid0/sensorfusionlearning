"""
SENSOR FUSION LEARNING
STAGE 8.1: REAL VEHICLE DATA, LOADED AND CHECKED

Loads the PPC dataset (a car in Nagoya and Tokyo) and measures, against its
reference trajectory, everything the filter will assume about the IMU: axis
directions, units, gravity, clock alignment and noise. Nothing is filtered yet.

What it showed:
- The IMU axes are x forward, y left, z up. The dataset's README says y right and
  z down, but every sign disagrees with that. No sign flips are needed here.
- Units, scale and clocks are right: slopes near 1 and no time offset.
- Gravity is the main problem for the planar filter. On slopes, and when the car
  pitches, it adds up to 1.45 m/s^2 to the forward axis.

Data: https://github.com/taroz/PPC-Dataset (MIT licence). Unpack it so that
data/raw/ppc/nagoya/run1/imu.csv exists. The folder is ignored by Git.

Frames. The reference uses compass heading, clockwise from north. The filter
uses x east, y north and heading anticlockwise from east, so
    heading = 90 deg - compass,    yaw rate = -(compass rate).

Outputs in results/stage08/data_check/: checks.csv, data_check.png
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

from ekf_math import wrap_angle
from gnss import WEEK, enu_rotation
from paths import RESULTS, ROOT

# -------------------- CONFIGURATION --------------------

DATA_DIR = ROOT / "data" / "raw" / "ppc"
DRIVES = tuple(f"{city}/run{i}" for city in ("nagoya", "tokyo") for i in (1, 2, 3))
OUTPUT_DIR = RESULTS / "stage08" / "data_check"

IMU_DT = 0.01
REFERENCE_DT = 0.2
STEPS = 20                 # IMU samples per reference sample
WINDOW = 5                 # Reference steps (1 s) per comparison; shorter
                           # windows let vibration and rounding bias the slopes.
GRAVITY = 9.80             # m/s^2, close enough for both cities
MOVING_SPEED = 3.0         # m/s; heading and slip are only judged above this
STOPPED_SPEED = 0.03       # m/s
MIN_STOP = 5.0             # s; shorter stops are not used for noise
MAX_LAG = 0.5              # s; range searched for a clock offset


# -------------------- LOADING --------------------

def read_table(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. See the header of this file.")
    return np.loadtxt(path, delimiter=",", skiprows=1)


def load_drive(drive):
    """
    One drive as (imu, reference), in SI units and raw sensor axes.

    Times start at zero. Reference positions are metres east and north of the
    first point, on a plane touching the Earth there. "origin" and "rotation"
    convert other Earth-centred positions to that plane, and "start" is the GPS
    time of the first sample.
    """
    imu = read_table(DATA_DIR / drive / "imu.csv")
    ref = read_table(DATA_DIR / drive / "reference.csv")
    start = ref[0, 0]

    # Origin and east-north-up directions of the local plane.
    origin = ref[0, 5:8]
    rotation = enu_rotation(*np.radians(ref[0, 2:4]))
    east, north, up = rotation @ (ref[:, 5:8] - origin).T
    roll, pitch, compass = np.radians(ref[:, 8:11]).T
    return (
        {"time": imu[:, 0] - start, "accel": imu[:, 2:5],
         "gyro": np.radians(imu[:, 5:8])},
        {"time": ref[:, 0] - start, "x": east, "y": north, "up": up,
         "vx": ref[:, 11], "vy": ref[:, 12],
         "heading": wrap_angle(np.pi / 2 - compass),
         "roll": roll, "pitch": pitch, "origin": origin, "rotation": rotation,
         "start": ref[0, 1] * WEEK + start},
    )


# -------------------- CHECKS --------------------

def fit(columns, target):
    """Least squares. Returns coefficients and the correlation of the fit."""
    A = np.column_stack(columns)
    coefficients = np.linalg.lstsq(A, target, rcond=None)[0]
    return coefficients, np.corrcoef(A @ coefficients, target)[0, 1]


def window_mean(signal, starts, length):
    """Mean of `length` samples of a signal from each start index."""
    total = np.concatenate(([0.0], np.cumsum(signal)))
    return (total[starts + length] - total[starts]) / length


def stops(speed, dt=REFERENCE_DT):
    """Index ranges of the reference where the car stands still long enough."""
    still = np.concatenate(([0], (speed < STOPPED_SPEED).astype(int), [0]))
    edges = np.flatnonzero(np.diff(still))
    margin = round(1.0 / dt)  # Drop 1 s at each end, while the suspension settles.
    return [(a + margin, b - margin) for a, b in zip(edges[::2], edges[1::2])
            if (b - a - 2 * margin) * dt >= MIN_STOP]


def check_drive(drive):
    return check_signals(drive, *load_drive(drive))


def check_signals(drive, imu, ref, dt=REFERENCE_DT):
    """Compare an IMU with a reference sampled every `dt` seconds."""
    steps = round(dt / IMU_DT)
    window = round(WINDOW * REFERENCE_DT / dt)
    if not (np.allclose(np.diff(imu["time"]), IMU_DT, atol=1e-6)
            and np.allclose(np.diff(ref["time"]), dt, atol=1e-6)
            and abs(imu["time"][0]) < 1e-6):
        raise ValueError(f"{drive}: unexpected gaps or clock offset.")

    c, s = np.cos(ref["heading"]), np.sin(ref["heading"])
    forward = ref["vx"] * c + ref["vy"] * s
    left = -ref["vx"] * s + ref["vy"] * c
    speed = np.hypot(ref["vx"], ref["vy"])
    moving = speed > MOVING_SPEED

    # Over a window, the mean of a rate equals the change of its integral, so
    # IMU means can be compared with reference differences directly. The window
    # starts leave room to slide the IMU by MAX_LAG at both ends.
    first = np.arange(window, len(speed) - 2 * window)
    span = window * dt
    change = lambda signal: (signal[first + window] - signal[first]) / span
    middle = lambda signal: 0.5 * (signal[1:] + signal[:-1])
    average = lambda signal: window_mean(middle(signal), first, window)
    imu_mean = lambda signal, shift=0: window_mean(
        signal, first * steps + shift, window * steps)

    heading = np.unwrap(ref["heading"])
    yaw_rate = change(heading)
    accel_forward = change(forward)
    accel_left = window_mean(
        middle(forward) * np.diff(heading) / dt, first, window)
    ones = np.ones(len(first))

    # Clock offset: slide the gyro against the reference yaw rate.
    max_shift = round(MAX_LAG / IMU_DT)
    shifts = np.arange(-max_shift, max_shift + 1)
    scores = [abs(np.corrcoef(imu_mean(imu["gyro"][:, 2], shift), yaw_rate)[0, 1])
              for shift in shifts]

    gyro_fit, gyro_r = fit([yaw_rate, ones], imu_mean(imu["gyro"][:, 2]))
    # Tilt lets gravity into the horizontal axes, so it is fitted as well.
    ax_fit, ax_r = fit(
        [accel_forward, GRAVITY * average(np.sin(ref["pitch"])), ones],
        imu_mean(imu["accel"][:, 0]))
    ay_fit, ay_r = fit(
        [accel_left, GRAVITY * average(np.sin(ref["roll"])), ones],
        imu_mean(imu["accel"][:, 1]))

    # Noise and slow bias change, from the stops.
    windows = [slice(a * steps, b * steps) for a, b in stops(speed, dt)]
    noise = lambda signal: float(np.sqrt(np.mean(
        [np.var(np.diff(signal[w])) / 2 for w in windows])))
    gyro_at_stops = [np.mean(imu["gyro"][w, 2]) for w in windows]

    return {
        "drive": drive,
        "duration_min": ref["time"][-1] / 60,
        "distance_km": float(np.sum(speed) * dt / 1000),
        "max_speed_mps": float(speed.max()),
        "stopped_fraction": float(np.mean(speed < STOPPED_SPEED)),
        "long_stops": len(windows),
        "clock_offset_s": float(shifts[int(np.argmax(scores))] * IMU_DT),
        "gyro_z_per_yaw_rate": gyro_fit[0],
        "gyro_z_offset_deg_s": float(np.degrees(gyro_fit[1])),
        "gyro_z_correlation": gyro_r,
        "accel_x_per_forward": ax_fit[0],
        "accel_x_per_pitch": ax_fit[1],
        "accel_x_offset": ax_fit[2],
        "accel_x_correlation": ax_r,
        "accel_y_per_left": ay_fit[0],
        "accel_y_per_roll": ay_fit[1],
        "accel_y_offset": ay_fit[2],
        "accel_y_correlation": ay_r,
        "accel_z_at_rest": float(np.mean(
            np.concatenate([imu["accel"][w, 2] for w in windows]))),
        "accel_x_noise": noise(imu["accel"][:, 0]),
        "gyro_z_noise_deg_s": float(np.degrees(noise(imu["gyro"][:, 2]))),
        "gyro_z_stop_spread_deg_s": float(np.degrees(np.std(gyro_at_stops))),
        "max_pitch_effect_mps2": float(
            GRAVITY * np.max(np.abs(np.sin(ref["pitch"])))),
        "slip_velocity_rms_mps": float(np.sqrt(np.mean(left[moving] ** 2))),
        "velocity_vs_position_rms_m": float(np.sqrt(np.mean(
            (np.diff(ref["x"]) - middle(ref["vx"]) * dt) ** 2
            + (np.diff(ref["y"]) - middle(ref["vy"]) * dt) ** 2))),
    }


def plot(drive, path):
    """Forward accelerometer against the reference, around the steepest pitch."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    imu, ref = load_drive(drive)
    speed = np.hypot(ref["vx"], ref["vy"])
    steepest = int(np.argmax(np.abs(ref["pitch"]) * (speed > MOVING_SPEED)))
    first = np.arange(max(0, steepest - 150),
                      min(len(speed) - WINDOW, steepest + 150))
    motion = (speed[first + WINDOW] - speed[first]) / (WINDOW * REFERENCE_DT)
    gravity = GRAVITY * window_mean(np.sin(ref["pitch"]), first, WINDOW)
    measured = window_mean(imu["accel"][:, 0], first * STEPS, WINDOW * STEPS)
    time = ref["time"][first] + 0.5 * WINDOW * REFERENCE_DT

    ink, muted = "#0b0b0b", "#52514e"
    fig, ax = plt.subplots(figsize=(11, 4.8), layout="constrained",
                           facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.plot(time, measured, color="#2a78d6", linewidth=2.5,
            label="IMU forward axis")
    ax.plot(time, motion, color="#eb6834", linewidth=2,
            label="True forward acceleration")
    ax.plot(time, motion + gravity, color=ink, linewidth=1.2,
            linestyle=(0, (4, 3)), label="True acceleration + gravity from pitch")
    ax.set_title(f"The IMU feels gravity as well as motion ({drive})",
                 loc="left", color=ink)
    ax.set_xlabel("Time (s)", color=muted)
    ax.set_ylabel("m/s², 1 s average", color=muted)
    ax.margins(x=0)
    ax.grid(True, axis="y", color="#e1e0d9", linewidth=0.8)
    ax.tick_params(colors=muted, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    fig.legend(loc="outside lower center", ncols=3, frameon=False, labelcolor=ink)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    print("STAGE 8.1: REAL VEHICLE DATA CHECK")
    rows = [check_drive(drive) for drive in DRIVES]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / "checks.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{'':<28}" + "".join(f"{row['drive']:>13}" for row in rows))
    for key in list(rows[0])[1:]:
        print(f"{key:<28}" + "".join(
            f"{row[key]:>13d}" if isinstance(row[key], int)
            else f"{row[key]:>13.4f}" for row in rows))
    plot("tokyo/run2", OUTPUT_DIR / "data_check.png")
    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
