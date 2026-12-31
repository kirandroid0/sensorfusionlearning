"""
SENSOR FUSION LEARNING
STAGE 8.4: HOLD HEADING AND SPEED WHILE PARKED

Stage 8.3 showed that GPS jitter turns the heading estimate of a parked car.
Here a detector finds the stops from the IMU alone, and the filter then holds
heading and speed until the car moves. GPS still corrects the position, with the
same noise and gates as before.

The detector measures how much acceleration and turn rate varied over the last
second. Two details make it work:
- readings are first averaged over 0.3 s, which removes the engine's vibration
  but keeps the slower motion of driving;
- only the variation counts, so sensor bias and road slope do not matter.
It uses past samples only, so it would run the same way in a live system.

The two limits were chosen on the first drive of each city. The other four
drives are the fair test of the detector.

What it showed:
- Robust mode sets off again within 1 to 10 degrees of the true heading, instead
  of 8 to 68, and its 95% position error falls on five of the six drives.
- Standard and adaptive mode do not gain reliably. Bad GPS while driving can turn
  their estimate around, and a wrong heading is then held just as firmly.

With --ideal the script repeats the adaptive runs with ideal GPS and level roads
(see Stage 8.3), to test whether parked heading caused its lockouts.

Outputs in results/stage08/parked_heading/: detector.csv, summary.csv,
parked_heading.png, and ideal.csv
"""

from concurrent.futures import ProcessPoolExecutor
import sys

import numpy as np

import stage08_1_data_check as drives
import stage08_3_baseline_filter as baseline
from paths import RESULTS
import stage07_3_ekf as ekf

# -------------------- CONFIGURATION --------------------

SMOOTHING = 30         # IMU samples (0.3 s)
WINDOW = 100           # IMU samples (1 s)
ACCEL_LIMIT = 0.015    # m/s^2, spread over the three axes
GYRO_LIMIT = np.radians(0.04)  # rad/s, likewise

TUNING_DRIVES = ("nagoya/run1", "tokyo/run1")
VARIANTS = ("unchanged", "hold when parked")
WORKERS = 8
OUTPUT_DIR = RESULTS / "stage08" / "parked_heading"


# -------------------- STOP DETECTOR --------------------

def moving_mean(values, n):
    """Mean of the last n rows; the first n - 1 rows of the output are dropped."""
    total = np.cumsum(np.vstack((np.zeros(values.shape[1]), values)), axis=0)
    return (total[n:] - total[:-n]) / n


def spread(values):
    """Variation of the smoothed signal over the window, all axes together."""
    smooth = moving_mean(values - values.mean(axis=0), SMOOTHING)
    variance = moving_mean(smooth**2, WINDOW) - moving_mean(smooth, WINDOW) ** 2
    return np.sqrt(np.maximum(variance, 0.0).sum(axis=1))


def detect_parked(accel, gyro, gyro_limit=GYRO_LIMIT):
    """
    True for each IMU sample at which the car has been still for a while.

    An IMU with a noisier gyroscope needs a higher gyro_limit (Stage 8.9).
    """
    still = (spread(accel) < ACCEL_LIMIT) & (spread(gyro) < gyro_limit)
    # Too little history at the start to decide: assume the car is moving.
    return np.concatenate((np.zeros(len(accel) - len(still), dtype=bool), still))


def check_detector(drive):
    """Compare the detector with the reference speed, which it never sees."""
    imu, ref = drives.load_drive(drive)
    parked = detect_parked(imu["accel"], imu["gyro"])
    speed = np.interp(imu["time"], ref["time"], np.hypot(ref["vx"], ref["vy"]))
    moving = speed > 0.5
    wrong = parked & moving
    return {
        "drive": drive,
        "used_for_tuning": drive in TUNING_DRIVES,
        "parked_time_found": float(np.mean(parked[speed < drives.STOPPED_SPEED])),
        "moving_time_called_parked": float(np.mean(parked[moving])),
        "fastest_wrong_call_m_s": float(speed[wrong].max()) if wrong.any() else 0.0,
    }


# -------------------- FILTER RUNS --------------------

def run_task(task):
    drive, mode, variant, cause = task
    truth, imu, gps, start = baseline.filter_inputs(drive)
    imu, gps = baseline.replace_effects(cause, drive, truth, imu, gps)
    parked = None
    if variant != "unchanged":
        full, _ = drives.load_drive(drive)
        # The filter starts at the first GPS fix, later than the recording.
        parked = detect_parked(full["accel"], full["gyro"])[-len(imu["time"]):]
    motion = (truth["velocity"][0], truth["heading"][0])
    result = ekf.run_filter(truth, imu, gps, mode, motion, parked)
    row, history = baseline.evaluate(truth, imu, gps, start, result)
    return {"drive": drive, "mode": mode, "variant": variant, **row}, history


# -------------------- OUTPUT --------------------

def plot(rows, histories, path):
    """Heading error on driving off per drive, and during one long stop."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#0b0b0b", "#52514e"
    styles = {"unchanged": ("#8a8984", "o", "Unchanged"),
              "hold when parked": ("#eb6834", "D", "Heading held when parked")}
    fig, (leaving, stop) = plt.subplots(
        1, 2, figsize=(14, 5.6), layout="constrained", facecolor="#fcfcfb")

    y = np.arange(len(drives.DRIVES))
    values = {variant: [next(
        r["heading_error_leaving_deg"] for r in rows if r["drive"] == drive
        and r["mode"] == "robust" and r["variant"] == variant)
        for drive in drives.DRIVES] for variant in VARIANTS}
    leaving.hlines(y, *values.values(), color="#c3c2b7", linewidth=2, zorder=1)
    for variant, (color, marker, label) in styles.items():
        leaving.plot(values[variant], y, linestyle="none", marker=marker,
                     markersize=9, color=color, label=label)
    leaving.set_yticks(y, [d.replace("/run", " ").title() for d in drives.DRIVES])
    leaving.invert_yaxis()
    leaving.set_xlim(left=0)
    leaving.set_xlabel("Typical heading error when driving off (degrees)",
                       color=muted)
    leaving.set_title("Heading survives a stop (robust EKF)", loc="left", color=ink)
    fig.legend(loc="outside lower left", ncols=2, frameon=False, labelcolor=ink)

    # The longest stop of Nagoya 1, the same one as in the Stage 8.3 figure.
    _, _, speed = histories["unchanged"]
    a, b = max(((a, b) for a, b in drives.stops(speed)
                if np.any(speed[:a] > drives.MOVING_SPEED)), key=lambda s: s[1] - s[0])
    shown = slice(max(0, a - 150), b + 150)
    for variant, (color, _, _) in styles.items():
        time, heading_error, _ = histories[variant]
        stop.plot(time[shown], heading_error[shown], color=color, linewidth=2)
    stop.axvspan(time[a], time[b], color="#e9e8e2", linewidth=0, zorder=0)
    stop.annotate("Car parked", (0.5 * (time[a] + time[b]), 172), ha="center",
                  va="top", color=ink, fontsize=10)
    stop.set_ylim(0, 180)
    stop.set_yticks(range(0, 181, 45))
    stop.margins(x=0)
    stop.set_xlabel("Time (s)", color=muted)
    stop.set_ylabel("Heading error (degrees)", color=muted)
    stop.set_title("During one long stop (Nagoya 1, robust EKF)", loc="left",
                   color=ink)
    for ax, axis in ((leaving, "x"), (stop, "y")):
        ax.set_facecolor("#fcfcfb")
        ax.set_axisbelow(True)
        ax.grid(True, axis=axis, color="#d9d8d1", linewidth=0.8)
        ax.tick_params(colors=muted, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def test_ideal():
    """Did the parked heading cause adaptive mode's lockouts?"""
    print("STAGE 8.4: ADAPTIVE MODE WITH IDEAL GPS AND LEVEL ROADS")
    tasks = [(drive, "adaptive", variant, "both") for drive in drives.DRIVES
             for variant in VARIANTS]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        rows = [row for row, _ in pool.map(run_task, tasks)]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    baseline.write_csv(OUTPUT_DIR / "ideal.csv", rows)
    for r in rows:
        print(f"{r['drive']:<13}{r['variant']:<18}median {r['error_median_m']:7.2f} m"
              f"   95% {r['error_95_m']:7.1f} m"
              f"   good fixes unused {r['good_fixes_unused']:4.0%}")


def main():
    if "--ideal" in sys.argv[1:]:
        test_ideal()
        return
    print("STAGE 8.4: HOLD HEADING AND SPEED WHILE PARKED")
    tasks = [(drive, mode, variant, "as recorded")
             for drive in reversed(drives.DRIVES)
             for mode in ekf.MODES for variant in VARIANTS]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        detector = list(pool.map(check_detector, drives.DRIVES))
        output = dict(zip(tasks, pool.map(run_task, tasks)))
    rows = [output[drive, mode, variant, "as recorded"][0] for drive in drives.DRIVES
            for mode in ekf.MODES for variant in VARIANTS]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    baseline.write_csv(OUTPUT_DIR / "detector.csv", detector)
    baseline.write_csv(OUTPUT_DIR / "summary.csv", rows)
    plot(rows, {variant: output["nagoya/run1", "robust", variant, "as recorded"][1]
                for variant in VARIANTS}, OUTPUT_DIR / "parked_heading.png")

    print("\nDetector      Parked time found   Moving called parked   Fastest wrong")
    for r in detector:
        print(f"{r['drive']:<14}{r['parked_time_found']:>17.1%}"
              f"{r['moving_time_called_parked']:>23.3%}"
              f"{r['fastest_wrong_call_m_s']:>12.2f} m/s")
    print(f"\n{'Drive':<13}{'Mode':<10}{'Variant':<18}{'Median':>8}{'95%':>8}"
          f"{'Max':>7}{'Head':>7}{'Stop':>7}{'Leave':>7}{'BadUse':>8}{'GoodUn':>8}"
          f"{'Rst':>5}{'Own95':>7}")
    for r in rows:
        print(f"{r['drive']:<13}{r['mode']:<10}{r['variant']:<18}"
              f"{r['error_median_m']:8.2f}{r['error_95_m']:8.1f}"
              f"{r['error_max_m']:7.0f}{r['heading_error_median_deg']:7.1f}"
              f"{r['heading_error_stopping_deg']:7.1f}"
              f"{r['heading_error_leaving_deg']:7.1f}{r['bad_fixes_used']:8.0%}"
              f"{r['good_fixes_unused']:8.0%}{r['restarts']:5d}"
              f"{r['inside_own_95']:7.0%}")
    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
