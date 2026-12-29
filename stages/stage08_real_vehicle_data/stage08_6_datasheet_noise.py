"""
SENSOR FUSION LEARNING
STAGE 8.6: IMU NOISE FROM THE DATASHEET

Until now the filter expected the noise of the simulated IMU. This stage uses
the values of the real one, an Analog Devices ADIS16505-2 (datasheet Rev. C,
Table 1, pages 3 and 4):

                          Gyroscope, z axis        Accelerometer, x axis
    Noise density         4.6e-3 deg/s/sqrt(Hz)    167e-6 m/s^2/sqrt(Hz)
    In-run bias stability 1.6 deg/h                26.5e-6 m/s^2

Reading the gyroscope row needs care. The printed noise densities are shifted
down by one line: the heading line carries a value and the first model has none.
The value beside "ADIS16505-2, z-axis" is 3.4, but moved back into place it is
4.6. The random walk in the same table, 0.2 deg/sqrt(h), confirms this: it
corresponds to a density of 4.7.

From datasheet to filter:
- White noise. A density covers positive frequencies only, so the variance per
  second is density^2 / 2. One 100 Hz sample then has std density * sqrt(100 / 2).
- Bias walk. The datasheet gives no rate for it. The usual estimate spreads the
  bias stability over an averaging time, here 100 s. For the gyroscope this
  predicts a drift of 0.0018 deg/s over a typical drive; the bias measured
  between stops varied by 0.0014 to 0.0023 deg/s.

Three variants are compared: all simulated values, all datasheet values, and
datasheet values for the gyroscope only. Everything else is as in Stage 8.5.

What it showed:
- The gyroscope values help: with them alone, standard and robust mode have
  smaller typical and large errors on average. Adaptive mode varies by drive.
- The accelerometer values hurt. They describe the sensor, not the car: on a
  hill gravity adds far more to the forward axis than the sensor's own noise.
- With gravity removed the full datasheet set beats the simulated values in every
  mode. The large simulated noise had been hiding the effect of hills.
- The filter becomes overconfident with real GPS, whose errors last for many
  seconds. Large IMU noise had partly made up for that.

With --level the datasheet runs are repeated with gravity removed using the
reference pitch, to see whether hills explain the difference.

Outputs in results/stage08/datasheet_noise/: summary.csv, level_road.csv,
datasheet_noise.png
"""

from concurrent.futures import ProcessPoolExecutor
import csv
import sys

import numpy as np

import stage08_1_data_check as drives
import stage08_2_gps_positions as gps_stage
import stage08_3_baseline_filter as baseline
import stage08_4_parked_heading as parked_stage
import stage08_5_gps_quality as quality_stage
from paths import RESULTS
import stage07_3_ekf as ekf

# -------------------- CONFIGURATION --------------------

GYRO_DENSITY = np.radians(4.6e-3)            # rad/s/sqrt(Hz)
ACCEL_DENSITY = 167e-6                       # m/s^2/sqrt(Hz)
GYRO_BIAS_STABILITY = np.radians(1.6) / 3600  # rad/s
ACCEL_BIAS_STABILITY = 26.5e-6               # m/s^2
BIAS_AVERAGING_TIME = 100.0                  # s; an assumption, see above

WORKERS = 8
OUTPUT_DIR = RESULTS / "stage08" / "datasheet_noise"


def sample_std(density):
    return float(density * np.sqrt(0.5 / ekf.DT))


def bias_walk(stability):
    return float(stability / np.sqrt(BIAS_AVERAGING_TIME))


DATASHEET = ekf.ImuNoise(
    accel=sample_std(ACCEL_DENSITY), gyro=sample_std(GYRO_DENSITY),
    accel_bias_walk=bias_walk(ACCEL_BIAS_STABILITY),
    gyro_bias_walk=bias_walk(GYRO_BIAS_STABILITY))

VARIANTS = {
    "simulated": ekf.SIMULATED_NOISE,
    "datasheet": DATASHEET,
    "datasheet gyro only": ekf.SIMULATED_NOISE._replace(
        gyro=DATASHEET.gyro, gyro_bias_walk=DATASHEET.gyro_bias_walk),
}


# -------------------- FILTER RUNS --------------------

def run_task(task):
    drive, mode, variant, cause, model = task
    truth, imu, gps, start = baseline.filter_inputs(drive)
    imu, gps = baseline.replace_effects(cause, drive, truth, imu, gps)
    full, _ = drives.load_drive(drive)
    parked = parked_stage.detect_parked(full["accel"], full["gyro"])
    sizes = quality_stage.predicted_std(gps_stage.load_fixes(drive), model)
    result = ekf.run_filter(
        truth, imu, gps, mode, (truth["velocity"][0], truth["heading"][0]),
        parked[-len(imu["time"]):], sizes, VARIANTS[variant])
    row, _ = baseline.evaluate(truth, imu, gps, start, result)
    return {"drive": drive, "mode": mode, "variant": variant, "road": cause, **row}


def run_all(variants, cause):
    model = quality_stage.fit_error_model()
    tasks = [(drive, mode, variant, cause, model)
             for drive in reversed(drives.DRIVES) for mode in ekf.MODES
             for variant in variants]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        output = {t[:3]: row for t, row in zip(tasks, pool.map(run_task, tasks))}
    return [output[drive, mode, variant] for drive in drives.DRIVES
            for mode in ekf.MODES for variant in variants]


# -------------------- OUTPUT --------------------

def plot():
    """Both saved tables: IMU noise per drive, and the effect of hills."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tables = []
    for name in ("summary.csv", "level_road.csv"):
        with (OUTPUT_DIR / name).open(newline="", encoding="utf-8") as file:
            tables.append(list(csv.DictReader(file)))
    recorded, level = tables

    def values(rows, mode, variant):
        return [float(r["error_95_m"]) for r in rows
                if r["mode"] == mode and r["variant"] == variant]

    ink, muted = "#0b0b0b", "#52514e"
    gray, orange, blue = "#8a8984", "#eb6834", "#2a78d6"
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(14, 5.8), layout="constrained", facecolor="#fcfcfb")
    y = np.arange(len(drives.DRIVES))
    for variant, color, marker, label in (
            ("simulated", gray, "o", "Simulated"),
            ("datasheet gyro only", orange, "D", "Datasheet, gyroscope only"),
            ("datasheet", blue, "s", "Datasheet, both sensors")):
        left.plot(values(recorded, "standard", variant), y, linestyle="none",
                  marker=marker, markersize=9, color=color, label=label)
    left.set_yticks(y, [d.replace("/run", " ").title() for d in drives.DRIVES])
    left.set_ylim(len(y) - 0.5, -0.5)
    left.set_xlim(0, 80)
    left.set_title("IMU noise values (standard EKF)", loc="left", color=ink)

    y = np.arange(len(ekf.MODES))
    before, after = ([np.mean(values(rows, mode, "datasheet")) for mode in ekf.MODES]
                     for rows in (recorded, level))
    right.hlines(y, before, after, color="#c3c2b7", linewidth=2, zorder=1)
    right.plot(before, y, linestyle="none", marker="s", markersize=9, color=blue,
               label="Hills as recorded")
    right.plot(after, y, linestyle="none", marker="D", markersize=9, color="#1baf7a",
               label="Gravity removed using the reference")
    right.set_yticks(y, [f"{mode.title()} EKF" for mode in ekf.MODES])
    right.set_ylim(len(y) - 0.5, -0.5)
    right.set_xscale("log")
    right.set_xlim(5, 5000)
    right.set_xticks([10, 100, 1000], ["10", "100", "1000"])
    right.minorticks_off()
    right.set_title("Datasheet values with and without hills (mean of six drives)",
                    loc="left", color=ink)
    for ax, scale in ((left, ""), (right, ", log scale")):
        ax.set_xlabel(f"95% of position errors are below (m{scale})", color=muted)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3,
                  frameon=False, labelcolor=ink)
        ax.set_facecolor("#fcfcfb")
        ax.set_axisbelow(True)
        ax.grid(True, axis="x", color="#d9d8d1", linewidth=0.8)
        ax.tick_params(colors=muted, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
    fig.savefig(OUTPUT_DIR / "datasheet_noise.png", dpi=160)
    plt.close(fig)


def main():
    level = "--level" in sys.argv[1:]
    print("STAGE 8.6: IMU NOISE FROM THE DATASHEET" + (" (LEVEL ROAD)" * level))
    for name, noise in VARIANTS.items():
        print(f"{name:<21}accel {noise.accel:.5f} m/s^2   "
              f"gyro {np.degrees(noise.gyro):.4f} deg/s   bias walks "
              f"{noise.accel_bias_walk:.2e} m/s^2, "
              f"{np.degrees(noise.gyro_bias_walk):.2e} deg/s per sqrt(s)")
    rows = run_all(("simulated", "datasheet") if level else VARIANTS,
                   "level road" if level else "as recorded")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    baseline.write_csv(
        OUTPUT_DIR / ("level_road.csv" if level else "summary.csv"), rows)
    # The figure needs both tables, so it follows the second of the two runs.
    if all((OUTPUT_DIR / name).exists() for name in ("summary.csv", "level_road.csv")):
        plot()

    print(f"\n{'Drive':<13}{'Mode':<10}{'IMU noise':<21}{'Median':>8}{'95%':>8}"
          f"{'RMSE':>8}{'Max':>7}{'Head':>7}{'GoodUn':>8}{'Rst':>5}{'Own95':>7}")
    for r in rows:
        print(f"{r['drive']:<13}{r['mode']:<10}{r['variant']:<21}"
              f"{r['error_median_m']:8.2f}{r['error_95_m']:8.1f}"
              f"{r['error_rmse_m']:8.1f}{r['error_max_m']:7.0f}"
              f"{r['heading_error_median_deg']:7.1f}{r['good_fixes_unused']:8.0%}"
              f"{r['restarts']:5d}{r['inside_own_95']:7.0%}")
    print("\nMean over drives      Median     95%    RMSE   Own95")
    for mode in ekf.MODES:
        for variant in dict.fromkeys(r["variant"] for r in rows):
            chosen = [r for r in rows if r["mode"] == mode and r["variant"] == variant]
            print(f"{mode:<10}{variant:<21}" + "".join(
                f"{np.mean([r[key] for r in chosen]):9.2f}" for key in (
                    "error_median_m", "error_95_m", "error_rmse_m", "inside_own_95")))
    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
