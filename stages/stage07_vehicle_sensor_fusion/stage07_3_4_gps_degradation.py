"""
SENSOR FUSION LEARNING
STAGE 7.3.4: GRADUAL AND SUBTLE GPS DEGRADATION

Earlier stages used 32 to 39 m outliers, which are easy to spot. This stage
asks whether the three EKF modes notice faults that look more like real GPS:

- drift: the error grows steadily from 20 s to 40 s, then vanishes.
- drift and return: it grows until 30 s and shrinks back to zero by 40 s.
- offset: a constant 15 m error from 20 s to 30 s, as in multipath.
- small outliers: single fixes at 12, 30 and 45 s are 5 to 20 m off.
- noise: GPS noise is 2 or 4 times larger from 20 s to 40 s, while the filters
  still assume 2 m.

Each fault is added to the same clean dataset, in one random direction per
seed, so scenarios and modes are compared pairwise. The seeds are not used in
any other stage. No filter setting was tuned on these results.

Usage:
    python stage07_3_4_gps_degradation.py                  (about 4 minutes)
    python stage07_3_4_gps_degradation.py --summarise-only (reuse saved runs)

Outputs in results/stage07/gps_degradation/:
    per_run_results.csv, summary.csv, error_history.csv, gps_degradation.png
"""

from concurrent.futures import ProcessPoolExecutor
import csv
import os
import sys

import numpy as np

import stage07_2_sensor_simulation as sensor_sim
import stage07_3_2_gps_outage as outage_test
import stage07_3_3_outage_duration as outage_study
import stage07_3_ekf as ekf
from paths import RESULTS

# -------------------- CONFIGURATION --------------------

SEEDS_PER_MANOEUVRE = 25
FIRST_SEED = 10_000
WORKERS = max(1, (os.cpu_count() or 2) // 2)
DIVERGED_RMSE_M = 10.0
NEES_2D_95 = 5.991
AFTER_FAULT = 10.0  # s; window used to judge recovery
OUTPUT_DIR = RESULTS / "stage07" / "gps_degradation"


# -------------------- FAULTS --------------------
# Each returns the position error in metres at every fix time.

def drift(rate):
    return lambda t: np.where((t >= 20) & (t < 40), rate * (t - 20), 0.0)


def drift_and_return(rate):
    return lambda t: rate * np.clip(10 - np.abs(t - 30), 0.0, None)


def offset(size):
    return lambda t: np.where((t >= 20) & (t < 30), size, 0.0)


def small_outliers(size):
    return lambda t: np.where(np.isin(np.rint(t), (12, 30, 45)), size, 0.0)


# name -> (kind, fault, start s, end s). For "noise" the fault is a multiplier.
SCENARIOS = {
    "No fault": ("shift", offset(0.0), 20, 40),
    "Drift 0.25 m/s": ("shift", drift(0.25), 20, 40),
    "Drift 0.5 m/s": ("shift", drift(0.5), 20, 40),
    "Drift 1 m/s": ("shift", drift(1.0), 20, 40),
    "Drift 2 m/s": ("shift", drift(2.0), 20, 40),
    "Drift 1 m/s and return": ("shift", drift_and_return(1.0), 20, 40),
    "Offset 15 m": ("shift", offset(15.0), 20, 30),
    "Outliers 5 m": ("shift", small_outliers(5.0), 12, 46),
    "Outliers 10 m": ("shift", small_outliers(10.0), 12, 46),
    "Outliers 20 m": ("shift", small_outliers(20.0), 12, 46),
    "Noise x2": ("noise", 2.0, 20, 40),
    "Noise x4": ("noise", 4.0, 20, 40),
}


def degrade(gps, scenario, seed):
    """Copy of a clean GPS dataset with one fault. "outlier" marks bad fixes."""
    kind, fault, start, end = SCENARIOS[scenario]
    gps = {key: values.copy() for key, values in gps.items()}
    time = gps["time"]
    if kind == "noise":
        # Stretch the existing noise, so the random draws stay the same.
        factor = np.where((time >= start) & (time < end), fault, 1.0)
        for axis in ("x", "y"):
            gps[axis] = gps[f"{axis}_true"] + factor * (
                gps[axis] - gps[f"{axis}_true"]
            )
        gps["outlier"] = factor > 1.0
    else:
        size = fault(time)
        angle = np.random.default_rng([seed, 1]).uniform(0.0, 2.0 * np.pi)
        gps["x"] += size * np.cos(angle)
        gps["y"] += size * np.sin(angle)
        gps["outlier"] = size > 0.0
    return gps


# -------------------- EVALUATION --------------------

def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def evaluate(truth, gps, result, scenario):
    *_, start, end = SCENARIOS[scenario]
    error = outage_test.get_position_errors(result, truth)
    i0, i1 = round(start / ekf.DT), round(end / ekf.DT)
    i2 = i1 + round(AFTER_FAULT / ekf.DT)

    fix = np.rint(gps["time"] / ekf.DT).astype(int)
    bad = gps["outlier"]
    unused = ~result["gps_accepted"][fix]
    unused[0] = False  # The first fix starts the filter.
    caught = np.flatnonzero(bad & unused)

    # Position NEES once per second: does the filter know how wrong it is?
    k = fix[(fix >= i0) & (fix < i1)]
    offset_xy = result["position_error"][k]
    P = result["covariances"][k][:, :2, :2]
    nees = np.sum(offset_xy * np.linalg.solve(P, offset_xy[:, :, None])[:, :, 0], axis=1)

    return {
        "overall_rmse_m": rms(error),
        "fault_rmse_m": rms(error[i0:i1]),
        "after_fault_rmse_m": rms(error[i1:i2]),
        "max_error_m": float(np.max(error[i0:i2])),
        "bad_fixes": int(np.sum(bad)),
        "bad_fixes_unused": len(caught),
        "good_fixes": int(np.sum(~bad)) - 1,
        "good_fixes_unused": int(np.sum(~bad & unused)),
        "first_caught_s": float(gps["time"][caught[0]]) if len(caught) else None,
        "restarts": int(np.sum(result["gps_restart"])),
        "nees_inside_95": float(np.mean(nees <= NEES_2D_95)),
    }, error[fix]


def run_dataset(task):
    """All scenarios and modes for one noise realization."""
    manoeuvre, seed = task
    data = sensor_sim.build_sensor_dataset(manoeuvre, seed)
    clean = outage_study.remove_outliers(data["gps"])
    output = []
    for scenario in SCENARIOS:
        gps = degrade(clean, scenario, seed)
        for mode in ekf.MODES:
            result = ekf.run_filter(data["truth"], data["imu"], gps, mode)
            row, history = evaluate(data["truth"], gps, result, scenario)
            key = {"scenario": scenario, "mode": mode,
                   "manoeuvre": manoeuvre, "seed": seed}
            output.append(({**key, **row}, history))
    return output


def aggregate(rows, scenario, mode):
    def column(key):
        return np.array([r[key] for r in rows if r[key] is not None], dtype=float)

    bad, good = column("bad_fixes").sum(), column("good_fixes").sum()
    first = column("first_caught_s")
    return {
        "scenario": scenario,
        "mode": mode,
        "runs": len(rows),
        "overall_rmse_mean_m": np.mean(column("overall_rmse_m")),
        "fault_rmse_mean_m": np.mean(column("fault_rmse_m")),
        "after_fault_rmse_mean_m": np.mean(column("after_fault_rmse_m")),
        "max_error_mean_m": np.mean(column("max_error_m")),
        "max_error_worst_m": np.max(column("max_error_m")),
        "diverged_runs": int(np.sum(column("overall_rmse_m") > DIVERGED_RMSE_M)),
        "bad_fixes_unused_fraction": (
            column("bad_fixes_unused").sum() / bad if bad else None
        ),
        "good_fixes_unused_fraction": column("good_fixes_unused").sum() / good,
        "runs_that_caught_any": len(first),
        "first_caught_median_s": np.median(first) if len(first) else None,
        "restarts": int(column("restarts").sum()),
        "nees_inside_95_mean": np.mean(column("nees_inside_95")),
    }


# -------------------- OUTPUT --------------------

def read_csv(path):
    """Read a CSV back, turning numbers into floats and blanks into None."""
    def convert(value):
        try:
            return float(value) if value else None
        except ValueError:
            return value

    with path.open(newline="", encoding="utf-8") as file:
        return [{k: convert(v) for k, v in row.items()}
                for row in csv.DictReader(file)]


def plot(summary, history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#0b0b0b", "#52514e", "#e1e0d9"
    colors = {"standard": "#1baf7a", "adaptive": "#2a78d6", "robust": "#eb6834"}
    markers = {"standard": "s", "adaptive": "o", "robust": "D"}
    names = list(SCENARIOS)
    lookup = {(s["scenario"], s["mode"]): s for s in summary}

    fig, (bars, detail) = plt.subplots(
        1, 2, figsize=(14, 6), layout="constrained", facecolor="#fcfcfb"
    )
    for shift, mode in zip((-0.2, 0.0, 0.2), ekf.MODES):
        y = np.arange(len(names)) + shift
        bars.scatter([lookup[n, mode]["overall_rmse_mean_m"] for n in names], y,
                     s=42, color=colors[mode], marker=markers[mode],
                     label=f"{mode.title()} EKF", zorder=3)
    bars.set_yticks(range(len(names)), names)
    bars.invert_yaxis()
    bars.set_xlim(left=0)
    bars.set_xlabel("Mean position RMSE over the whole run (m)", color=muted)
    bars.set_title("How much each fault hurts", loc="left", color=ink)
    bars.legend(frameon=False, labelcolor=ink, loc="best")

    name = "Drift 1 m/s"
    time = np.arange(len(history[name, ekf.MODES[0]]))
    detail.plot(time, SCENARIOS[name][1](time), color=muted, linewidth=1.5,
                linestyle=(0, (4, 3)), label="Injected GPS error")
    for mode in ekf.MODES:
        detail.plot(time, history[name, mode], color=colors[mode], linewidth=2,
                    label=f"{mode.title()} EKF")
    detail.set_xlim(10, 60)
    detail.set_ylim(bottom=0)
    detail.set_xlabel("Time (s)", color=muted)
    detail.set_ylabel("RMS position error (m)", color=muted)
    detail.set_title(f"{name}: does the filter follow the GPS?", loc="left", color=ink)
    detail.legend(frameon=False, labelcolor=ink, loc="best")

    for ax, axis in ((bars, "x"), (detail, "y")):
        ax.set_facecolor("#fcfcfb")
        ax.set_axisbelow(True)
        ax.grid(True, axis=axis, color=grid, linewidth=0.8)
        ax.tick_params(colors=muted, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    print("STAGE 7.3.4: GPS DEGRADATION")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    runs_path = OUTPUT_DIR / "per_run_results.csv"
    history_path = OUTPUT_DIR / "error_history.csv"
    keys = [(scenario, mode) for scenario in SCENARIOS for mode in ekf.MODES]

    if "--summarise-only" in sys.argv[1:]:
        rows = read_csv(runs_path)
    else:
        tasks = [(m, FIRST_SEED + i * SEEDS_PER_MANOEUVRE + s)
                 for i, m in enumerate(ekf.MANOEUVRES)
                 for s in range(SEEDS_PER_MANOEUVRE)]
        print(f"Datasets: {len(tasks)}, EKF runs: {len(tasks) * len(keys)}, "
              f"workers: {WORKERS}")
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            output = [item for part in pool.map(run_dataset, tasks) for item in part]
        rows = [row for row, _ in output]
        outage_study.write_csv(runs_path, rows)
        # RMS over runs at each fix time, one column per scenario and mode.
        squared = {key: [] for key in keys}
        for row, errors in output:
            squared[row["scenario"], row["mode"]].append(errors**2)
        curves = {f"{s} | {m}": np.sqrt(np.mean(squared[s, m], axis=0))
                  for s, m in keys}
        outage_study.write_csv(history_path, [
            {"time_s": t, **{name: round(float(c[t]), 4) for name, c in curves.items()}}
            for t in range(len(next(iter(curves.values()))))
        ])

    summary = [
        aggregate([r for r in rows if r["scenario"] == s and r["mode"] == m], s, m)
        for s, m in keys
    ]
    outage_study.write_csv(OUTPUT_DIR / "summary.csv", summary)
    saved = read_csv(history_path)
    history = {(s, m): np.array([row[f"{s} | {m}"] for row in saved])
               for s, m in keys}
    plot(summary, history, OUTPUT_DIR / "gps_degradation.png")

    def percent(value):
        return "    -" if value is None else f"{100 * value:4.0f}%"

    print(f"\n{'Scenario':<24}{'Mode':<10}{'RMSE':>6}{'Fault':>7}{'After':>7}"
          f"{'Worst':>8}{'Div':>5}{'Bad unused':>12}{'Good unused':>13}"
          f"{'First':>7}{'Restarts':>10}{'NEES ok':>9}")
    for s in summary:
        first = s["first_caught_median_s"]
        print(f"{s['scenario']:<24}{s['mode']:<10}{s['overall_rmse_mean_m']:6.2f}"
              f"{s['fault_rmse_mean_m']:7.2f}{s['after_fault_rmse_mean_m']:7.2f}"
              f"{s['max_error_worst_m']:8.1f}{s['diverged_runs']:5d}"
              f"{percent(s['bad_fixes_unused_fraction']):>12}"
              f"{percent(s['good_fixes_unused_fraction']):>13}"
              f"{'-' if first is None else format(first, '.0f'):>7}"
              f"{s['restarts']:10d}{percent(s['nees_inside_95_mean']):>9}")
    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
