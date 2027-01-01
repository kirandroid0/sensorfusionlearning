"""
SENSOR FUSION LEARNING
STAGE 8.8: SEPARATE THE CAUSES

Stages 8.4 to 8.7 added their fixes one after another, so each gain depended on
what was already there. Here every fix is switched on and off in every
combination: 5 fixes, 32 combinations, 3 modes, 6 drives, 576 runs.

    parked_hold  hold heading and speed at stops                    (Stage 8.4)
    gps_quality  size each fix by its satellites, not 2 m for all   (Stage 8.5)
    gyro_noise   datasheet noise for the gyroscope                  (Stage 8.6)
    accel_noise  datasheet noise for the accelerometer              (Stage 8.6)
    slope        remove gravity, with the slope from the IMU        (Stage 8.7)

Nothing is new or retuned. The slope estimate always uses the stop detector,
also where the parked hold is off.

How effects are measured:
- An effect is the ratio of errors with the fix on and off, everything else
  equal. 0.8 means 20% smaller errors. Ratios keep one lost drive from drowning
  the others, so averages are geometric means.
- A fix has 16 such pairs per drive, one for each setting of the other four.
- Two fixes interact when the effect of one depends on the other.
- The drives are the independent samples, not the 576 runs. There are only six,
  so the number of drives that agree is given and no significance is claimed.

What it showed (95% error; the best set is all fixes but accel_noise):
- That set has the lowest error of all 32 in every mode. It was picked on the
  same six drives, so it still needs a test on new data.
- accel_noise raises the error in all 16 settings of the rest, in every mode.
- In standard mode the large simulated accelerometer noise does hide the hills:
  the slope fix changes nothing with it and removes a third of the error without
  it, on five of six drives. Robust mode shows no such link, and adaptive mode
  varies too much between drives to tell.
- In standard and adaptive mode the order matters. Tried alone, the parked hold
  or the slope fix looks useless or harmful; in the best set both help on average.
- In robust mode the fixes act nearly independently, each worth 10 to 19%.

Running this file does the runs (about 8 minutes) and then the analysis.
With --analyse it only repeats the analysis of the saved runs.

Outputs in results/stage08/separate_causes/: runs.csv, effects.csv, pairs.csv,
separate_causes.png
"""

from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
from itertools import combinations, product
import sys

import numpy as np

import stage08_1_data_check as drives
import stage08_2_gps_positions as gps_stage
import stage08_3_baseline_filter as baseline
import stage08_4_parked_heading as parked_stage
import stage08_5_gps_quality as quality_stage
import stage08_6_datasheet_noise as noise_stage
import stage08_7_slope as slope_stage
from paths import RESULTS
import stage07_3_ekf as ekf

# -------------------- CONFIGURATION --------------------

FIXES = ("parked_hold", "gps_quality", "gyro_noise", "accel_noise", "slope")
COMBINATIONS = tuple(product((0, 1), repeat=len(FIXES)))
METRICS = ("error_median_m", "error_95_m")
LOST_M = 100.0  # A run is called lost if its 95% error is beyond this
WORKERS = 8
OUTPUT_DIR = RESULTS / "stage08" / "separate_causes"


# -------------------- FILTER RUNS --------------------

@lru_cache(maxsize=2)
def prepare(drive):
    """Everything about a drive that does not depend on the combination."""
    truth, imu, gps, start = baseline.filter_inputs(drive)
    full, _ = drives.load_drive(drive)
    n = len(imu["time"])
    parked = parked_stage.detect_parked(full["accel"], full["gyro"])
    gravity = slope_stage.gravity_in_car(full["accel"], full["gyro"], parked)[-n:, 0]
    return truth, imu, gps, start, parked[-n:], gravity


def imu_noise(gyro, accel, datasheet=noise_stage.DATASHEET):
    """Datasheet values for the chosen sensors, simulated ones for the rest."""
    fields = [name for name, on in (
        ("gyro", gyro), ("gyro_bias_walk", gyro),
        ("accel", accel), ("accel_bias_walk", accel)) if on]
    return ekf.SIMULATED_NOISE._replace(
        **{name: getattr(datasheet, name) for name in fields})


def run_task(task):
    drive, mode, combination, model = task
    on = dict(zip(FIXES, combination))
    truth, imu, gps, start, parked, gravity = prepare(drive)
    if on["slope"]:
        imu = {**imu, "accel_x": imu["accel_x"] - gravity}
    sizes = (quality_stage.predicted_std(gps_stage.load_fixes(drive), model)
             if on["gps_quality"] else None)
    result = ekf.run_filter(
        truth, imu, gps, mode, (truth["velocity"][0], truth["heading"][0]),
        parked if on["parked_hold"] else None, sizes,
        imu_noise(on["gyro_noise"], on["accel_noise"]))
    row, _ = baseline.evaluate(truth, imu, gps, start, result)
    return {"drive": drive, "mode": mode, **on, **row}


def run_all():
    model = quality_stage.fit_error_model()
    tasks = [(drive, mode, combination, model) for drive in reversed(drives.DRIVES)
             for mode in ekf.MODES for combination in COMBINATIONS]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        rows = list(pool.map(run_task, tasks))
    rows.sort(key=lambda r: (drives.DRIVES.index(r["drive"]),
                             ekf.MODES.index(r["mode"])))
    return rows


def load_runs():
    text = ("drive", "mode")
    with (OUTPUT_DIR / "runs.csv").open(newline="", encoding="utf-8") as file:
        return [{key: value if key in text else int(value) if key in FIXES
                 else float(value) for key, value in row.items()}
                for row in csv.DictReader(file)]


# -------------------- EFFECTS --------------------

def log_errors(rows, mode, metric, names=drives.DRIVES):
    """Log error as an array [drive, fix 1 off/on, ..., fix 5 off/on]."""
    table = np.full((len(names),) + (2,) * len(FIXES), np.nan)
    for r in rows:
        if r["mode"] == mode:
            table[(names.index(r["drive"]),
                   *(r[fix] for fix in FIXES))] = np.log(r[metric])
    return table


def effect(table, fix, **others):
    """
    Log error ratio on/off per drive, averaged over the settings of the rest.

    others fixes the setting of some of them, for example slope=1.
    """
    index = [slice(None)] * table.ndim
    for name, value in others.items():
        index[1 + FIXES.index(name)] = slice(value, value + 1)
    chosen = table[tuple(index)]
    axis = 1 + FIXES.index(fix)
    change = np.take(chosen, 1, axis) - np.take(chosen, 0, axis)
    return change.reshape(len(change), -1).mean(axis=1)


def summarise(change):
    """Geometric mean ratio over drives, its range, and how many improved."""
    return {"ratio": float(np.exp(change.mean())),
            "best_drive": float(np.exp(change.min())),
            "worst_drive": float(np.exp(change.max())),
            "drives_better": int(np.sum(change < 0))}


def analyse(rows):
    """Tables of single effects and of every ordered pair of fixes."""
    singles, pairs = [], []
    for mode in ekf.MODES:
        for metric in METRICS:
            table = log_errors(rows, mode, metric)
            for fix in FIXES:
                rest = [name for name in FIXES if name != fix]
                for context, others in (("average", {}),
                                        ("added first", dict.fromkeys(rest, 0)),
                                        ("added last", dict.fromkeys(rest, 1)),
                                        ("in best set", {name: int(name != "accel_noise")
                                                         for name in rest})):
                    singles.append({"mode": mode, "metric": metric, "fix": fix,
                                    "context": context,
                                    **summarise(effect(table, fix, **others))})
            for a, b in combinations(FIXES, 2):
                for fix, other in ((a, b), (b, a)):
                    off, on = (effect(table, fix, **{other: s}) for s in (0, 1))
                    pairs.append({
                        "mode": mode, "metric": metric, "fix": fix, "other": other,
                        "ratio_other_off": float(np.exp(off.mean())),
                        "ratio_other_on": float(np.exp(on.mean())),
                        "drives_better_other_off": int(np.sum(off < 0)),
                        "drives_better_other_on": int(np.sum(on < 0)),
                        # Below 1: the two help more together than apart.
                        "interaction": float(np.exp((on - off).mean())),
                        "drives_helping_each_other": int(np.sum(on < off))})
    return singles, pairs


def plot(rows, singles, path):
    """Each fix alone and in the best set, and the slope against accel noise."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#0b0b0b", "#52514e"
    gray, orange, blue = "#8a8984", "#eb6834", "#2a78d6"
    labels = ("Parked hold", "GPS quality", "Gyro noise", "Accel. noise", "Slope")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), layout="constrained",
                             facecolor="#fcfcfb")

    def pairs_of_dots(ax, names, left, right, colors, legend):
        y = np.arange(len(names))
        ax.hlines(y, left, right, color="#c3c2b7", linewidth=2, zorder=1)
        for values, color, marker, label in zip((left, right), colors, "oD", legend):
            ax.plot(values, y, linestyle="none", marker=marker, markersize=9,
                    color=color, label=label)
        ax.axvline(1.0, color=ink, linewidth=1)
        ax.set_yticks(y, names)
        ax.set_ylim(len(y) - 0.5, -0.5)
        ax.set_xscale("log")
        ax.set_xticks([0.25, 0.5, 1, 2, 4], ["÷4", "÷2", "same", "×2", "×4"])
        ax.minorticks_off()
        ax.set_xlim(0.2, 5)
        ax.set_xlabel("Change of the 95% error (left is better)", color=muted)

    for ax, mode in zip(axes, ("standard", "robust")):
        found = {(r["fix"], r["context"]): r["ratio"] for r in singles
                 if r["mode"] == mode and r["metric"] == "error_95_m"}
        pairs_of_dots(ax, labels, *([found[fix, context] for fix in FIXES]
                                    for context in ("added first", "in best set")),
                      (gray, orange), ("As the only fix", "Added to the best set"))
        ax.set_title(f"{mode.title()} EKF", loc="left", color=ink)
    table = log_errors(rows, "standard", "error_95_m")
    pairs_of_dots(axes[2], [d.replace("/run", " ").title() for d in drives.DRIVES],
                  *(np.exp(effect(table, "slope", accel_noise=s)) for s in (0, 1)),
                  (gray, blue), ("Simulated accel. noise", "Datasheet accel. noise"))
    axes[2].set_title("Slope fix by drive (standard EKF)", loc="left", color=ink)
    for ax in axes:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2,
                  frameon=False, labelcolor=ink)
        ax.set_facecolor("#fcfcfb")
        ax.set_axisbelow(True)
        ax.grid(True, axis="x", color="#d9d8d1", linewidth=0.8)
        ax.tick_params(colors=muted, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    print("STAGE 8.8: SEPARATE THE CAUSES")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if "--analyse" not in sys.argv:
        baseline.write_csv(OUTPUT_DIR / "runs.csv", run_all())
    rows = load_runs()
    singles, pairs = analyse(rows)
    baseline.write_csv(OUTPUT_DIR / "effects.csv", singles)
    baseline.write_csv(OUTPUT_DIR / "pairs.csv", pairs)
    plot(rows, singles, OUTPUT_DIR / "separate_causes.png")

    print("\nError ratio with the fix on / off (drives better out of 6)")
    for mode in ekf.MODES:
        for metric in METRICS:
            print(f"\n{mode}, {metric}")
            for fix in FIXES:
                cells = [r for r in singles if (r["mode"], r["metric"], r["fix"])
                         == (mode, metric, fix)]
                print(f"  {fix:<12}" + "".join(
                    f"{r['context']:>13} {r['ratio']:5.2f} ({r['drives_better']})"
                    for r in cells))
    print("\nInteractions on the 95% error, strongest first (below 1: help each other)")
    for mode in ekf.MODES:
        chosen = [r for r in pairs if r["mode"] == mode and r["metric"] == "error_95_m"]
        chosen.sort(key=lambda r: -abs(np.log(r["interaction"])))
        print(mode)
        for r in chosen[:8]:
            print(f"  {r['fix']:<12} with {r['other']:<12} off {r['ratio_other_off']:5.2f}"
                  f" ({r['drives_better_other_off']})  on {r['ratio_other_on']:5.2f}"
                  f" ({r['drives_better_other_on']})  interaction {r['interaction']:5.2f}"
                  f" ({r['drives_helping_each_other']})")

    print("\nCombinations by geometric mean of the 95% error over drives")
    for mode in ekf.MODES:
        table = []
        for combination in COMBINATIONS:
            chosen = [r for r in rows if r["mode"] == mode
                      and tuple(r[f] for f in FIXES) == combination]
            table.append((*(float(np.exp(np.mean([np.log(r[m]) for r in chosen])))
                            for m in ("error_95_m", "error_median_m")),
                          sum(r["error_95_m"] > LOST_M for r in chosen),
                          np.mean([r["inside_own_95"] for r in chosen]), combination))
        table.sort()
        print(mode)
        for e95, median, lost, own, combination in (*table[:4], *table[-3:]):
            names = " + ".join(f for f, on in zip(FIXES, combination) if on) or "none"
            print(f"  95% {e95:7.1f}  median {median:7.2f}  lost {lost}"
                  f"  own95 {own:.2f}  {names}")
    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
