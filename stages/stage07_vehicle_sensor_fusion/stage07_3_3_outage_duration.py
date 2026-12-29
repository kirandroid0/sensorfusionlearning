"""
SENSOR FUSION LEARNING
STAGE 7.3.3: GPS OUTAGE DURATION ROBUSTNESS

Adaptive and robust EKF with GPS outages of 0, 2, 5 and 10 s from t = 20 s.
50 seeds for each of four manoeuvres. Every (manoeuvre, seed) pair has its own
noise realization, so the 200 datasets are independent. The same dataset is
reused across durations, so durations are compared pairwise.

What it showed: the adaptive filter diverges in 40 of 200 runs when the first
fix after a 10 s outage is an outlier. Robust mode was added in response, so
its results on these seeds are not an independent test.

Two GPS conditions:
- "clean": injected outliers removed, which isolates the effect of the outage.
- "outliers": the Stage 7.2 outliers at 12, 30 and 45 s are kept. The 10 s
  outage ends at t = 30 s, so its first fix back is an outlier.

Recovery metrics (definitions in stage07_3_2_gps_outage.py):
- covariance recovery (primary): time until the position covariance trace stays
  within 10% of the same run without an outage.
- error recovery: time until error stays <= 3 m for 1 s. 0 means the first fix
  was enough, so errors just before and after that fix are reported as well.

Usage:
    python stage07_3_3_outage_duration.py                  (2 to 7 minutes)
    python stage07_3_3_outage_duration.py --summarise-only (reuse per-run CSV)

Outputs in results/stage07/outage_duration/:
    per_run_results.csv, summary.csv, summary_by_manoeuvre.csv,
    outage_duration.png
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import csv
import os
import sys

import numpy as np

import stage07_2_sensor_simulation as sensor_sim
import stage07_3_ekf as ekf
import stage07_3_2_gps_outage as outage_test
from paths import RESULTS

# -------------------- EXPERIMENT CONFIGURATION --------------------

DURATIONS = (0.0, 2.0, 5.0, 10.0)
CONDITIONS = ("clean", "outliers")
MODES = ("adaptive", "robust")
MANOEUVRES = ekf.MANOEUVRES
SEEDS_PER_MANOEUVRE = 50
OUTAGE_START = 20.0
RECOVERY_WINDOW = 10.0
NEES_2D_95 = 5.991
DIVERGED_RMSE_M = 10.0  # Same limit as the catastrophic runs in Stage 7.3.1.
WORKERS = max(1, (os.cpu_count() or 2) // 2)

DT = float(ekf.DT)
OUTPUT_DIR = RESULTS / "stage07" / "outage_duration"


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def remove_outliers(gps):
    """Undo the injected offsets; the Gaussian noise is left untouched."""
    clean = {key: values.copy() for key, values in gps.items()}
    for time, offset in sensor_sim.OUTLIER_OFFSETS.items():
        hit = np.isclose(clean["time"], time)
        clean["x"][hit] -= offset[0]
        clean["y"][hit] -= offset[1]
    clean["outlier"][:] = False
    return clean


def position_nees(result, truth, index):
    error = result["states"][index, :2] - np.array(
        [truth["x"][index], truth["y"][index]]
    )
    covariance = result["covariances"][index, :2, :2]
    return float(error @ np.linalg.solve(covariance, error))


def evaluate(truth, gps, result, reference, duration):
    times = truth["time"]
    errors = outage_test.get_position_errors(result, truth)
    reference_errors = outage_test.get_position_errors(reference, truth)
    trace = outage_test.get_covariance_position_trace(result)
    reference_trace = outage_test.get_covariance_position_trace(reference)

    end = OUTAGE_START + duration
    window_end = end + RECOVERY_WINDOW
    i0, i1, i2 = (int(round(t / DT)) for t in (OUTAGE_START, end, window_end))

    fixes = np.rint(gps["time"] / DT).astype(int)
    after = fixes >= i1
    accepted = result["gps_accepted"][fixes[after]]
    held = result["gps_held"][fixes[after]]
    outlier = np.asarray(gps["outlier"], dtype=bool)[after]

    row = {
        "overall_rmse_m": rms(errors),
        "max_error_after_20s_m": float(np.max(errors[i0:])),
        "outage_rmse_m": rms(errors[i0:i1]) if duration else None,
        "no_outage_rmse_same_window_m": (
            rms(reference_errors[i0:i1]) if duration else None
        ),
        "error_before_first_fix_m": float(errors[i1 - 1]),
        "error_after_first_fix_m": float(errors[i1]),
        "post_outage_rmse_m": rms(errors[i1:i2]),
        "cov_trace_before_first_fix": float(trace[i1 - 1]),
        "position_nees_before_first_fix": position_nees(result, truth, i1 - 1),
        "covariance_recovery_time_s": None,
        "error_recovery_time_s": None,
        "first_fix_is_outlier": int(outlier[0]),
        "first_fix_nis": float(result["nis"][i1]),
        "first_fix_accepted": int(accepted[0]),
        "first_fix_inflation": float(result["gps_inflation"][i1]),
        "valid_fixes_after": int(np.sum(~outlier)),
        "valid_fixes_rejected": int(np.sum(~outlier & ~accepted & ~held)),
        "valid_fixes_held": int(np.sum(~outlier & held)),
        "outliers_after": int(np.sum(outlier)),
        "outliers_accepted": int(np.sum(outlier & accepted)),
    }
    if duration:
        row["covariance_recovery_time_s"] = (
            outage_test.find_covariance_recovery_time(
                times, trace, reference_trace, end, window_end
            )
        )
        row["error_recovery_time_s"] = outage_test.find_recovery_time(
            times, errors, end, window_end
        )
    return row


def run_dataset(task):
    """All durations and GPS conditions for one noise realization."""
    manoeuvre, seed = task
    dataset = sensor_sim.build_sensor_dataset(manoeuvre, seed)
    truth, imu = dataset["truth"], dataset["imu"]

    rows = []
    for condition in CONDITIONS:
        full_gps = dataset["gps"]
        if condition == "clean":
            full_gps = remove_outliers(full_gps)

        for mode in MODES:
            reference = ekf.run_filter(truth, imu, full_gps, mode)
            for duration in DURATIONS:
                gps, result = full_gps, reference
                if duration:
                    gps, _ = outage_test.filter_gps_outage(
                        full_gps, OUTAGE_START, OUTAGE_START + duration
                    )
                    result = ekf.run_filter(truth, imu, gps, mode)
                rows.append({
                    "mode": mode, "condition": condition, "duration_s": duration,
                    "manoeuvre": manoeuvre, "seed": seed,
                    **evaluate(truth, gps, result, reference, duration),
                })
    return rows


def column(rows, key):
    return np.array([r[key] for r in rows if r[key] is not None], dtype=float)


def aggregate(rows, **group):
    def mean(key):
        values = column(rows, key)
        return float(np.mean(values)) if len(values) else None

    def percentile(key, q):
        values = column(rows, key)
        return float(np.percentile(values, q)) if len(values) else None

    has_outage = group["duration_s"] > 0
    nees = column(rows, "position_nees_before_first_fix")
    return {
        **group,
        "runs": len(rows),
        "overall_rmse_mean_m": mean("overall_rmse_m"),
        "overall_rmse_std_m": float(np.std(column(rows, "overall_rmse_m"), ddof=1)),
        "overall_rmse_median_m": percentile("overall_rmse_m", 50),
        "diverged_runs": int(np.sum(column(rows, "overall_rmse_m") > DIVERGED_RMSE_M)),
        "outage_rmse_mean_m": mean("outage_rmse_m"),
        "no_outage_rmse_same_window_mean_m": mean("no_outage_rmse_same_window_m"),
        "max_error_mean_m": mean("max_error_after_20s_m"),
        "max_error_p95_m": percentile("max_error_after_20s_m", 95),
        "max_error_worst_m": percentile("max_error_after_20s_m", 100),
        "error_before_first_fix_mean_m": mean("error_before_first_fix_m"),
        "error_before_first_fix_p95_m": percentile("error_before_first_fix_m", 95),
        "error_after_first_fix_mean_m": mean("error_after_first_fix_m"),
        "post_outage_rmse_mean_m": mean("post_outage_rmse_m"),
        "cov_trace_before_first_fix_mean": mean("cov_trace_before_first_fix"),
        "position_nees_before_first_fix_mean": float(np.mean(nees)),
        "position_nees_below_95_fraction": float(np.mean(nees <= NEES_2D_95)),
        "covariance_recovery_median_s": percentile("covariance_recovery_time_s", 50),
        "covariance_recovery_max_s": percentile("covariance_recovery_time_s", 100),
        "covariance_not_recovered": (
            sum(r["covariance_recovery_time_s"] is None for r in rows)
            if has_outage else None
        ),
        "error_recovery_median_s": percentile("error_recovery_time_s", 50),
        "error_recovery_p95_s": percentile("error_recovery_time_s", 95),
        "error_not_recovered": (
            sum(r["error_recovery_time_s"] is None for r in rows)
            if has_outage else None
        ),
        "first_fix_accepted": sum(r["first_fix_accepted"] for r in rows),
        "valid_fixes_after": sum(r["valid_fixes_after"] for r in rows),
        "valid_fixes_rejected": sum(r["valid_fixes_rejected"] for r in rows),
        "valid_fixes_held": sum(r["valid_fixes_held"] for r in rows),
        "outliers_after": sum(r["outliers_after"] for r in rows),
        "outliers_accepted": sum(r["outliers_accepted"] for r in rows),
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    """Read per_run_results.csv back with the types evaluate() produced."""
    text = {"mode", "condition", "manoeuvre"}
    integer = {
        "seed", "first_fix_is_outlier", "first_fix_accepted",
        "valid_fixes_after", "valid_fixes_rejected", "valid_fixes_held",
        "outliers_after", "outliers_accepted",
    }

    def convert(key, value):
        if key in text:
            return value
        if value == "":
            return None
        return int(value) if key in integer else float(value)

    with path.open(newline="", encoding="utf-8") as file:
        return [{k: convert(k, v) for k, v in row.items()}
                for row in csv.DictReader(file)]


def plot(rows, path):
    """RMSE of every run, one dot each, so rare failures stay visible."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#0b0b0b", "#52514e", "#e1e0d9"
    colors = {"adaptive": "#2a78d6", "robust": "#eb6834"}
    titles = {"clean": "Outage only",
              "outliers": "With outliers (one lands as the 10 s outage ends)"}
    jitter = np.random.default_rng(0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True)
    fig.patch.set_facecolor("#fcfcfb")
    for ax, condition in zip(axes, CONDITIONS):
        ax.set_facecolor("#fcfcfb")
        for i, duration in enumerate(DURATIONS):
            for mode, side in zip(MODES, (-0.2, 0.2)):
                x = i + side
                values = column([
                    r for r in rows if r["mode"] == mode
                    and r["condition"] == condition and r["duration_s"] == duration
                ], "overall_rmse_m")
                ax.scatter(x + jitter.uniform(-0.12, 0.12, len(values)), values,
                           s=12, color=colors[mode], alpha=0.45, linewidths=0,
                           label=f"{mode.title()} EKF" if i == 0 else None)
                median = np.median(values)
                ax.hlines(median, x - 0.16, x + 0.16, color=ink, linewidth=2)
                ax.annotate(f"{median:.1f}", (x, np.min(values)), color=ink,
                            xytext=(0, -5), textcoords="offset points",
                            fontsize=9, ha="center", va="top")
                diverged = values[values > DIVERGED_RMSE_M]
                if len(diverged):
                    ax.text(x - 0.18, np.median(diverged),
                            f"{len(diverged)} of {len(values)} runs diverge",
                            color=ink, fontsize=9, ha="right", va="center")
        ax.set_title(titles[condition], color=ink, loc="left", fontsize=11)
        ax.set_xticks(range(len(DURATIONS)),
                      [f"{d:.0f} s" if d else "No outage" for d in DURATIONS])
        ax.set_xlabel("GPS outage duration", color=muted)
        ax.set_yscale("log")
        ax.set_yticks([1, 2, 5, 10, 20, 50, 100],
                      ["1", "2", "5", "10", "20", "50", "100"])
        ax.minorticks_off()
        ax.set_ylim(1, 200)
        ax.set_axisbelow(True)
        ax.grid(True, axis="y", color=grid, linewidth=0.8)
        ax.tick_params(which="both", colors=muted, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
    axes[0].set_ylabel("Position RMSE over the run (m, log scale)", color=muted)
    legend = axes[0].legend(frameon=False, labelcolor=ink, loc="upper left")
    for handle in legend.legend_handles:
        handle.set_alpha(1.0)
    fig.suptitle("GPS outages: one dot per run, black line and number = median",
                 color=ink, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def show(value, spec=".2f"):
    return "-" if value is None else format(value, spec)


def run_all():
    # IMU noise uses seeds 0-199 and GPS noise seed + 1000, so none overlap.
    tasks = [
        (manoeuvre, SEEDS_PER_MANOEUVRE * m + s)
        for m, manoeuvre in enumerate(MANOEUVRES)
        for s in range(SEEDS_PER_MANOEUVRE)
    ]
    print(f"Datasets: {len(tasks)}, durations: {DURATIONS}, workers: {WORKERS}")
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        parts = pool.map(run_dataset, tasks, chunksize=2)
        return [row for part in parts for row in part]


def main():
    print("STAGE 7.3.3: GPS OUTAGE DURATION ROBUSTNESS")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    per_run_path = OUTPUT_DIR / "per_run_results.csv"
    if "--summarise-only" in sys.argv[1:]:
        rows = read_csv(per_run_path)
    else:
        rows = run_all()
        write_csv(per_run_path, rows)

    summary, by_manoeuvre = [], []
    for mode, condition, duration in product(MODES, CONDITIONS, DURATIONS):
        key = {"mode": mode, "condition": condition, "duration_s": duration}
        group = [r for r in rows if all(r[k] == v for k, v in key.items())]
        summary.append(aggregate(group, **key))
        by_manoeuvre += [
            aggregate([r for r in group if r["manoeuvre"] == m], **key, manoeuvre=m)
            for m in MANOEUVRES
        ]

    write_csv(OUTPUT_DIR / "summary.csv", summary)
    write_csv(OUTPUT_DIR / "summary_by_manoeuvre.csv", by_manoeuvre)
    plot(rows, OUTPUT_DIR / "outage_duration.png")

    for r in summary:
        print(f"\n===== {r['mode'].upper()}, {r['condition']}, "
              f"{r['duration_s']:.0f} s =====")
        print(f"Overall RMSE: mean {show(r['overall_rmse_mean_m'])}, "
              f"median {show(r['overall_rmse_median_m'])} m; "
              f"diverged (> {DIVERGED_RMSE_M:.0f} m): "
              f"{r['diverged_runs']}/{r['runs']}")
        print(f"Outage RMSE: {show(r['outage_rmse_mean_m'])} m "
              f"(no outage, same window: "
              f"{show(r['no_outage_rmse_same_window_mean_m'])} m)")
        print(f"Max error after 20 s: mean {show(r['max_error_mean_m'])}, "
              f"P95 {show(r['max_error_p95_m'])}, "
              f"worst {show(r['max_error_worst_m'])} m")
        print(f"Error before / after first fix: "
              f"{show(r['error_before_first_fix_mean_m'])} / "
              f"{show(r['error_after_first_fix_mean_m'])} m")
        print(f"Covariance trace before first fix: "
              f"{show(r['cov_trace_before_first_fix_mean'])}")
        print(f"Position NEES before first fix: "
              f"{show(r['position_nees_before_first_fix_mean'])} (expected 2), "
              f"{100 * r['position_nees_below_95_fraction']:.1f}% inside 95% bound")
        print(f"Post-outage RMSE (10 s): {show(r['post_outage_rmse_mean_m'])} m")
        print(f"Covariance recovery: median {show(r['covariance_recovery_median_s'])}, "
              f"max {show(r['covariance_recovery_max_s'])} s, "
              f"not recovered {show(r['covariance_not_recovered'], 'd')}")
        print(f"Error recovery: median {show(r['error_recovery_median_s'])}, "
              f"P95 {show(r['error_recovery_p95_s'])} s, "
              f"not recovered {show(r['error_not_recovered'], 'd')}")
        print(f"First fix accepted: {r['first_fix_accepted']}/{r['runs']}; "
              f"valid fixes rejected {r['valid_fixes_rejected']}/"
              f"{r['valid_fixes_after']}, held {r['valid_fixes_held']}; "
              f"outliers accepted "
              f"{r['outliers_accepted']}/{r['outliers_after']}")
    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
