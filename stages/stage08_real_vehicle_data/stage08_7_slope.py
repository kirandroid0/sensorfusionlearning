"""
SENSOR FUSION LEARNING
STAGE 8.7: CORRECT FOR HILLS USING THE IMU ITSELF

On a slope part of gravity points along the car, and the filter reads it as
acceleration. Stage 8.6 showed that this is what stops the datasheet noise
values from working. Here the gravity part is estimated and subtracted before
the filter sees the accelerometer.

- Parked (Stage 8.4 detector): the accelerometer feels gravity and its own bias
  only, and the gyroscopes read nothing but their biases. Both are averaged.
- Driving: gravity is fixed in space, so in the car's frame it turns opposite to
  the car. The three gyroscopes, with their biases removed, give that rotation.

Turning the whole gravity vector handles pitch, roll and bends on a slope
together. No GPS and no reference are used, and only past samples. The estimate
needs one stop before it is trustworthy; all six drives begin with one.

Three filter variants use it, the first two with the full datasheet noise:
- slope from IMU: nothing else changed;
- slope from IMU, own noise: the filter's accelerometer bias may also wander as
  fast as gyroscope noise makes the slope estimate drift. This rate follows from
  the datasheet: gravity times the angular random walk.
- slope from IMU, gyro only: a control. The accelerometer keeps its large
  simulated noise, which was the best practical choice in Stage 8.6.

What it showed:
- The slope estimate is good: 95% of the acceleration errors while driving are
  below 0.10 to 0.15 m/s^2, as with the reference slope, against 0.41 to 0.86.
- It helps with every choice of noise, on average over the drives.
- The full datasheet noise is still too optimistic for the accelerometer. The
  errors left over last for many seconds, and the filter takes them for motion.
  The lowest median errors come from the third variant.

Outputs in results/stage08/slope/: slope_error.csv, summary.csv, slope.png
"""

from concurrent.futures import ProcessPoolExecutor
import csv

import numpy as np

import stage08_1_data_check as drives
import stage08_2_gps_positions as gps_stage
import stage08_3_baseline_filter as baseline
import stage08_4_parked_heading as parked_stage
import stage08_5_gps_quality as quality_stage
import stage08_6_datasheet_noise as noise_stage
from paths import RESULTS
import stage07_3_ekf as ekf

# -------------------- CONFIGURATION --------------------

GRAVITY_PRIOR = 100      # Samples (1 s) of trust in the old value at each stop
BIAS_MEMORY = 3000       # Samples (30 s) of parked time the gyro bias spans
# Pitch comes from the y gyroscope: 0.15 deg/sqrt(h) in the datasheet.
PITCH_RANDOM_WALK = np.radians(0.15) / 60.0  # rad/sqrt(s)
SLOPE_WALK = drives.GRAVITY * PITCH_RANDOM_WALK  # m/s^2/sqrt(s)

NOISES = {
    "slope from IMU": noise_stage.DATASHEET,
    "slope from IMU, own noise": noise_stage.DATASHEET._replace(
        accel_bias_walk=float(np.hypot(
            noise_stage.DATASHEET.accel_bias_walk, SLOPE_WALK))),
    "slope from IMU, gyro only": noise_stage.VARIANTS["datasheet gyro only"],
}
WORKERS = 8
OUTPUT_DIR = RESULTS / "stage08" / "slope"


# -------------------- SLOPE ESTIMATE --------------------

class GravityTracker:
    """
    What the accelerometer would read if the car did not move, sample by sample.

    Plain floats throughout: this runs up to 300 000 times per drive.
    """

    def __init__(self, first_accel):
        self.gravity = tuple(first_accel)
        self.gyro_bias = (0.0, 0.0, 0.0)
        self.seen = self.still = 0  # Parked samples: in memory, and in this stop.

    def step(self, accel, gyro, stopped):
        fx, fy, fz = self.gravity
        bx, by, bz = self.gyro_bias
        wx, wy, wz = gyro
        if stopped:
            ax, ay, az = accel
            self.seen, self.still = min(self.seen + 1, BIAS_MEMORY), self.still + 1
            gain = 1.0 / self.seen
            self.gyro_bias = (bx + gain * (wx - bx), by + gain * (wy - by),
                              bz + gain * (wz - bz))
            gain = 1.0 / (GRAVITY_PRIOR + self.still)
            self.gravity = (fx + gain * (ax - fx), fy + gain * (ay - fy),
                            fz + gain * (az - fz))
        else:
            self.still = 0
            if self.seen:  # Without a known bias, integrating would only add drift.
                dt = drives.IMU_DT
                px, py, pz = (wx - bx) * dt, (wy - by) * dt, (wz - bz) * dt
                # f turns by minus the car's rotation: f -= rotation x f.
                self.gravity = (fx - (py * fz - pz * fy), fy - (pz * fx - px * fz),
                                fz - (px * fy - py * fx))
        return self.gravity


def gravity_in_car(accel, gyro, parked):
    """GravityTracker over a whole recording."""
    tracker = GravityTracker(accel[0].tolist())
    return np.array([tracker.step(*sample) for sample in zip(
        accel.tolist(), gyro.tolist(), parked.tolist())])


def check_slope(drive):
    """
    Error of the forward acceleration over 1 s while moving, before and after.

    The true value comes from the change of reference speed.
    """
    imu, ref = drives.load_drive(drive)
    parked = parked_stage.detect_parked(imu["accel"], imu["gyro"])
    forward_gravity = gravity_in_car(imu["accel"], imu["gyro"], parked)[:, 0]
    speed = (ref["vx"] * np.cos(ref["heading"]) + ref["vy"] * np.sin(ref["heading"]))[::5]
    seconds = len(speed) - 1

    def per_second(values):
        return values[:seconds * 100].reshape(-1, 100).mean(axis=1)

    moving = np.minimum(speed[:-1], speed[1:]) > drives.MOVING_SPEED
    raw = (per_second(imu["accel"][:, 0]) - np.diff(speed))[moving]
    corrected = raw - per_second(forward_gravity)[moving]
    level = raw - (drives.GRAVITY * np.sin(ref["pitch"][::5]))[:-1][moving]
    row = {"drive": drive}
    for name, error in (("uncorrected", raw), ("slope_from_imu", corrected),
                        ("slope_from_reference", level)):
        row[f"{name}_mean"] = float(error.mean())
        row[f"{name}_std"] = float(error.std())
        row[f"{name}_95"] = float(np.percentile(np.abs(error), 95))
    trace = (np.arange(seconds), raw, corrected, moving)
    return row, trace


# -------------------- FILTER RUNS --------------------

def run_task(task):
    drive, mode, variant, model = task
    truth, imu, gps, start = baseline.filter_inputs(drive)
    full, _ = drives.load_drive(drive)
    parked = parked_stage.detect_parked(full["accel"], full["gyro"])
    # The slope uses the whole recording; the filter starts at the first fix.
    gravity = gravity_in_car(full["accel"], full["gyro"], parked)[:, 0]
    imu["accel_x"] = imu["accel_x"] - gravity[-len(imu["time"]):]
    sizes = quality_stage.predicted_std(gps_stage.load_fixes(drive), model)
    result = ekf.run_filter(
        truth, imu, gps, mode, (truth["velocity"][0], truth["heading"][0]),
        parked[-len(imu["time"]):], sizes, NOISES[variant])
    row, _ = baseline.evaluate(truth, imu, gps, start, result)
    return {"drive": drive, "mode": mode, "variant": variant, **row}


def earlier_results():
    """Stage 8.6 rows to compare with: without and with the reference slope."""
    names = {("summary.csv", "datasheet gyro only"): "gyro only, no slope",
             ("summary.csv", "datasheet"): "no slope",
             ("level_road.csv", "datasheet"): "slope from reference"}
    rows = []
    for (file_name, variant), label in names.items():
        with (noise_stage.OUTPUT_DIR / file_name).open(
                newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                if row.pop("variant") == variant:
                    row.pop("road")
                    rows.append({key: value if key in ("drive", "mode") else
                                 float(value) for key, value in row.items()}
                                | {"variant": label})
    return rows


# -------------------- OUTPUT --------------------

ORDER = ("gyro only, no slope", "no slope", *NOISES, "slope from reference")


def plot(rows, trace, path):
    """Forward acceleration error on one drive, and the filter's large errors."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#0b0b0b", "#52514e"
    gray, orange, green = "#8a8984", "#eb6834", "#1baf7a"
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(14, 5.8), layout="constrained", facecolor="#fcfcfb")
    second, raw, corrected, moving = trace
    second = second[moving] / 60.0
    left.scatter(second, raw, s=9, color=gray, label="As measured")
    left.scatter(second, corrected, s=9, color=orange, label="Slope from IMU removed")
    left.axhline(0.0, color=ink, linewidth=1)
    left.set_xlabel("Time (minutes)", color=muted)
    left.set_ylabel("Error, 1 s averages (m/s²)", color=muted)
    left.set_title("Forward acceleration while driving (Tokyo 2)", loc="left",
                   color=ink)

    labels = {
        "gyro only, no slope": "None, gyro only",
        "no slope": "None, full datasheet",
        "slope from IMU": "IMU, full datasheet",
        "slope from IMU, own noise": "IMU, full datasheet + own noise",
        "slope from IMU, gyro only": "IMU, gyro only",
        "slope from reference": "Reference, full datasheet",
    }
    y = np.arange(len(ORDER))
    for mode, color, marker in (("standard", green, "s"), ("robust", orange, "D")):
        right.plot([np.mean([r["error_95_m"] for r in rows if r["mode"] == mode
                             and r["variant"] == variant]) for variant in ORDER], y,
                   linestyle="none", marker=marker, markersize=9, color=color,
                   label=f"{mode.title()} EKF")
    right.set_yticks(y, [labels[variant] for variant in ORDER])
    right.set_ylim(len(y) - 0.5, -0.5)
    right.set_xlim(0, 65)
    right.set_xlabel("95% of position errors are below (m, mean of six drives)",
                     color=muted)
    right.set_title("Slope source and datasheet noise used", loc="left", color=ink)
    for ax, axis in ((left, "y"), (right, "x")):
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2,
                  frameon=False, labelcolor=ink, markerscale=1.0)
        ax.set_facecolor("#fcfcfb")
        ax.set_axisbelow(True)
        ax.grid(True, axis=axis, color="#d9d8d1", linewidth=0.8)
        ax.tick_params(colors=muted, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    print("STAGE 8.7: CORRECT FOR HILLS USING THE IMU ITSELF")
    model = quality_stage.fit_error_model()
    tasks = [(drive, mode, variant, model) for drive in reversed(drives.DRIVES)
             for mode in ekf.MODES for variant in NOISES]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        checks, traces = zip(*pool.map(check_slope, drives.DRIVES))
        rows = list(pool.map(run_task, tasks)) + earlier_results()
    rows.sort(key=lambda r: (drives.DRIVES.index(r["drive"]),
                             ekf.MODES.index(r["mode"]), ORDER.index(r["variant"])))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    baseline.write_csv(OUTPUT_DIR / "slope_error.csv", checks)
    baseline.write_csv(OUTPUT_DIR / "summary.csv", rows)
    plot(rows, traces[drives.DRIVES.index("tokyo/run2")], OUTPUT_DIR / "slope.png")

    print("\nError of forward acceleration while moving, m/s^2 (mean, std, 95%)")
    for r in checks:
        print(f"{r['drive']:<13}" + "   ".join(
            f"{name}: {r[key + '_mean']:+.3f} {r[key + '_std']:.3f} {r[key + '_95']:.3f}"
            for name, key in (("uncorrected", "uncorrected"),
                              ("IMU", "slope_from_imu"),
                              ("reference", "slope_from_reference"))))
    columns = ("error_median_m", "error_95_m", "error_rmse_m", "error_max_m",
               "inside_own_95", "good_fixes_unused", "restarts")
    header = "".join(f"{name:>9}" for name in (
        "Median", "95%", "RMSE", "Max", "Own95", "GoodUn", "Restarts"))
    print(f"\n{'Mean over drives':<37}{header}")
    for mode in ekf.MODES:
        for variant in ORDER:
            chosen = [r for r in rows if r["mode"] == mode and r["variant"] == variant]
            print(f"{mode:<10}{variant:<27}" + "".join(
                f"{np.mean([r[c] for r in chosen]):9.2f}" for c in columns))
    print("\nPer drive, median / 95% error (m)")
    for r in rows:
        if r["variant"] in NOISES:
            print(f"{r['drive']:<13}{r['mode']:<10}{r['variant']:<27}"
                  f"{r['error_median_m']:8.2f} / {r['error_95_m']:.1f}")
    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
