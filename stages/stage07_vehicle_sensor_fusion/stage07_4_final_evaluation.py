"""
SENSOR FUSION LEARNING
STAGE 7.4: FINAL EVALUATION

One comparison of the three EKF modes over every kind of GPS problem studied in
Stages 7.3.1 to 7.3.4, on seeds no earlier stage has used. The filters are
frozen: nothing was tuned on these results.

Two baselines show what fusion adds:
- raw GPS: the fixes themselves, compared at the fix times.
- IMU only: the standard EKF given just the first fix.

A run counts as "not recovered" if its RMSE over the last 5 s, at least 10 s
after every fault has ended, is above 10 m. This separates a filter that is
misled for a while from one that stays lost.

Usage:
    python stage07_4_final_evaluation.py                  (2 to 5 minutes)
    python stage07_4_final_evaluation.py --summarise-only (reuse saved runs)

Outputs in results/stage07/final_evaluation/. The written report is
docs/stage07_report.md.
"""

from concurrent.futures import ProcessPoolExecutor
import os
import sys

import numpy as np

import stage07_2_sensor_simulation as sensor_sim
import stage07_3_1_monte_carlo as monte_carlo
import stage07_3_2_gps_outage as outage_test
import stage07_3_3_outage_duration as outage_study
import stage07_3_4_gps_degradation as degradation
import stage07_3_ekf as ekf
from paths import RESULTS

# -------------------- CONFIGURATION --------------------

SEEDS_PER_MANOEUVRE = 25
FIRST_SEED = 20_000
WORKERS = max(1, (os.cpu_count() or 2) // 2)
NOT_RECOVERED_RMSE_M = 10.0
FINAL_WINDOW = 5.0  # s
OUTPUT_DIR = RESULTS / "stage07" / "final_evaluation"


# -------------------- SCENARIOS --------------------
# Each takes (GPS with the three large outliers, GPS without them, seed).

def outage(gps, duration):
    return outage_test.filter_gps_outage(gps, 20.0, 20.0 + duration)[0]


SCENARIOS = {
    "Normal GPS": lambda full, clean, seed: clean,
    "Large outliers": lambda full, clean, seed: full,
    "5 s outage": lambda full, clean, seed: outage(clean, 5.0),
    "10 s outage": lambda full, clean, seed: outage(clean, 10.0),
    "10 s outage + outliers": lambda full, clean, seed: outage(full, 10.0),
    "Drift 1 m/s": lambda full, clean, seed:
        degradation.degrade(clean, "Drift 1 m/s", seed),
    "Offset 15 m": lambda full, clean, seed:
        degradation.degrade(clean, "Offset 15 m", seed),
    "Noise x4": lambda full, clean, seed:
        degradation.degrade(clean, "Noise x4", seed),
}


# -------------------- EVALUATION --------------------

def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def evaluate(truth, imu, gps, result):
    error = outage_test.get_position_errors(result, truth)
    fix = np.rint(gps["time"] / ekf.DT).astype(int)
    heading_error = ekf.wrap_angle(result["states"][:, 3] - truth["heading"])
    counts = ekf.classify_fixes(result, gps)
    consistency = monte_carlo.consistency_metrics(result, truth, imu, gps)
    return {
        "rmse_m": rms(error),
        "rmse_at_fixes_m": rms(error[fix]),
        "max_error_m": float(np.max(error)),
        "final_rmse_m": rms(error[-round(FINAL_WINDOW / ekf.DT):]),
        "speed_rmse_mps": rms(result["states"][:, 2] - truth["velocity"]),
        "heading_rmse_deg": float(np.degrees(rms(heading_error))),
        "bad_fixes": counts["tp"] + counts["fn"],
        "bad_fixes_unused": counts["tp"],
        "good_fixes": counts["fp"] + counts["held"] + counts["tn"],
        "good_fixes_rejected": counts["fp"],
        "good_fixes_held": counts["held"],
        "restarts": int(np.sum(result["gps_restart"])),
        "nis_mean": consistency["nis_mean_valid_inliers"],
        "nis_inside_95": consistency["nis_inlier_fraction_below_95"],
        "nees_mean": consistency["nees_mean"],
        "nees_inside_95": consistency["nees_fraction_below_95"],
    }


def run_dataset(task):
    """All scenarios and modes for one noise realization."""
    manoeuvre, seed = task
    data = sensor_sim.build_sensor_dataset(manoeuvre, seed)
    truth, imu, full = data["truth"], data["imu"], data["gps"]
    clean = outage_study.remove_outliers(full)

    rows = []
    for scenario, make_gps in SCENARIOS.items():
        gps = make_gps(full, clean, seed)
        for mode in ekf.MODES:
            result = ekf.run_filter(truth, imu, gps, mode)
            rows.append({"scenario": scenario, "mode": mode,
                         "manoeuvre": manoeuvre, "seed": seed,
                         **evaluate(truth, imu, gps, result)})

    first_fix = {key: values[:1] for key, values in clean.items()}
    imu_only = ekf.run_filter(truth, imu, first_fix, "standard")
    baseline = {
        "manoeuvre": manoeuvre, "seed": seed,
        "raw_gps_rmse_m": rms(np.hypot(clean["x"] - clean["x_true"],
                                       clean["y"] - clean["y_true"])),
        "imu_only_rmse_m": imu_only["position_rmse"],
    }
    return rows, baseline


# -------------------- SUMMARY --------------------

def bootstrap_mean(values):
    """95% confidence interval of a mean, resampling whole runs."""
    rng = np.random.default_rng(0)
    values = np.asarray(values)
    picks = rng.integers(0, len(values), (5000, len(values)))
    return np.percentile(values[picks].mean(axis=1), [2.5, 97.5])


def aggregate(rows, scenario, mode):
    def column(key):
        return np.array([row[key] for row in rows], dtype=float)

    rmse = column("rmse_m")
    low, high = bootstrap_mean(rmse)
    bad = column("bad_fixes").sum()
    return {
        "scenario": scenario, "mode": mode, "runs": len(rows),
        "rmse_mean_m": np.mean(rmse),
        "rmse_mean_ci_low_m": low,
        "rmse_mean_ci_high_m": high,
        "rmse_median_m": np.median(rmse),
        "rmse_p95_m": np.percentile(rmse, 95),
        "rmse_at_fixes_mean_m": np.mean(column("rmse_at_fixes_m")),
        "max_error_worst_m": np.max(column("max_error_m")),
        "not_recovered_runs": int(np.sum(
            column("final_rmse_m") > NOT_RECOVERED_RMSE_M)),
        "speed_rmse_mean_mps": np.mean(column("speed_rmse_mps")),
        "heading_rmse_mean_deg": np.mean(column("heading_rmse_deg")),
        "bad_fixes_unused_fraction": (
            column("bad_fixes_unused").sum() / bad if bad else None),
        "good_fixes_rejected_fraction": (
            column("good_fixes_rejected").sum() / column("good_fixes").sum()),
        "good_fixes_held": int(column("good_fixes_held").sum()),
        "restarts": int(column("restarts").sum()),
        "nis_mean": np.mean(column("nis_mean")),
        "nis_inside_95": np.mean(column("nis_inside_95")),
        "nees_mean": np.mean(column("nees_mean")),
        "nees_inside_95": np.mean(column("nees_inside_95")),
    }


def compare(rows):
    """Paired RMSE differences: both modes saw exactly the same data."""
    output = []
    for scenario in SCENARIOS:
        rmse = {mode: {(r["manoeuvre"], r["seed"]): r["rmse_m"] for r in rows
                       if r["scenario"] == scenario and r["mode"] == mode}
                for mode in ekf.MODES}
        for first, second in (("adaptive", "standard"), ("robust", "standard"),
                              ("robust", "adaptive")):
            difference = [rmse[first][key] - rmse[second][key]
                          for key in rmse[first]]
            low, high = bootstrap_mean(difference)
            output.append({
                "scenario": scenario, "comparison": f"{first} minus {second}",
                "mean_difference_m": np.mean(difference),
                "ci_low_m": low, "ci_high_m": high,
            })
    return output


# -------------------- OUTPUT --------------------

def plot(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#0b0b0b", "#52514e", "#e1e0d9"
    colors = {"standard": "#1baf7a", "adaptive": "#2a78d6", "robust": "#eb6834"}
    markers = {"standard": "s", "adaptive": "o", "robust": "D"}
    names = list(SCENARIOS)
    lookup = {(s["scenario"], s["mode"]): s for s in summary}

    fig, (accuracy, consistency) = plt.subplots(
        1, 2, figsize=(14, 6.4), sharey=True, layout="constrained",
        facecolor="#fcfcfb",
    )
    for shift, mode in zip((-0.22, 0.0, 0.22), ekf.MODES):
        y = np.arange(len(names)) + shift
        s = [lookup[name, mode] for name in names]
        mean = np.array([r["rmse_mean_m"] for r in s])
        low = np.array([r["rmse_mean_ci_low_m"] for r in s])
        high = np.array([r["rmse_mean_ci_high_m"] for r in s])
        style = {"color": colors[mode], "marker": markers[mode], "markersize": 7,
                 "linestyle": "none", "label": f"{mode.title()} EKF"}
        accuracy.errorbar(mean, y, xerr=(mean - low, high - mean),
                          elinewidth=1.5, **style)
        for row, value, height in zip(s, high, y):
            if row["not_recovered_runs"]:
                accuracy.annotate(
                    f"{row['not_recovered_runs']} not recovered", (value, height),
                    xytext=(7, 0), textcoords="offset points",
                    va="center", fontsize=9, color=ink)
        consistency.plot([100 * r["nees_inside_95"] for r in s], y, **style)
    accuracy.set_yticks(range(len(names)), names)
    accuracy.invert_yaxis()
    # Room on the right for the "not recovered" labels.
    accuracy.set_xlim(0, 1.25 * max(r["rmse_mean_ci_high_m"] for r in summary))
    accuracy.set_xlabel("Mean position RMSE (m), with 95% interval", color=muted)
    accuracy.set_title("Accuracy", loc="left", color=ink)
    consistency.axvline(95, color=muted, linestyle=(0, (4, 3)), linewidth=1.2)
    consistency.annotate("Ideal: 95%", (95, 1.0), xycoords=("data", "axes fraction"),
                         xytext=(-4, 4), textcoords="offset points", ha="right",
                         fontsize=9, color=muted)
    consistency.set_xlim(0, 102)
    consistency.set_xlabel("Time the true state is inside the filter's 95% bound (%)",
                           color=muted)
    consistency.set_title("Honesty about its own error", loc="left", color=ink)
    for ax in (accuracy, consistency):
        ax.set_facecolor("#fcfcfb")
        ax.set_axisbelow(True)
        ax.grid(True, axis="x", color=grid, linewidth=0.8)
        ax.tick_params(colors=muted, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
    handles, labels = consistency.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", ncols=3,
               frameon=False, labelcolor=ink)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    print("STAGE 7.4: FINAL EVALUATION")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    runs_path = OUTPUT_DIR / "per_run_results.csv"
    baseline_path = OUTPUT_DIR / "baselines.csv"

    if "--summarise-only" in sys.argv[1:]:
        rows = degradation.read_csv(runs_path)
        baselines = degradation.read_csv(baseline_path)
    else:
        tasks = [(m, FIRST_SEED + i * SEEDS_PER_MANOEUVRE + s)
                 for i, m in enumerate(ekf.MANOEUVRES)
                 for s in range(SEEDS_PER_MANOEUVRE)]
        print(f"Datasets: {len(tasks)}, scenarios: {len(SCENARIOS)}, "
              f"modes: {len(ekf.MODES)}, workers: {WORKERS}")
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            output = list(pool.map(run_dataset, tasks))
        rows = [row for part, _ in output for row in part]
        baselines = [baseline for _, baseline in output]
        outage_study.write_csv(runs_path, rows)
        outage_study.write_csv(baseline_path, baselines)

    summary = [
        aggregate([r for r in rows if r["scenario"] == s and r["mode"] == m], s, m)
        for s in SCENARIOS for m in ekf.MODES
    ]
    comparisons = compare(rows)
    outage_study.write_csv(OUTPUT_DIR / "summary.csv", summary)
    outage_study.write_csv(OUTPUT_DIR / "paired_differences.csv", comparisons)
    plot(summary, OUTPUT_DIR / "final_evaluation.png")

    print("\nBaselines (mean RMSE): raw GPS "
          f"{np.mean([b['raw_gps_rmse_m'] for b in baselines]):.2f} m, IMU only "
          f"{np.mean([b['imu_only_rmse_m'] for b in baselines]):.1f} m")
    print(f"\n{'Scenario':<24}{'Mode':<10}{'RMSE':>6}{'95% interval':>15}{'P95':>7}"
          f"{'AtFix':>7}{'Lost':>6}{'Speed':>7}{'Head':>6}{'NIS':>6}{'in95':>6}"
          f"{'NEES':>8}{'in95':>6}{'BadUn':>7}{'GoodRej':>8}{'Rst':>5}")
    for s in summary:
        bad = s["bad_fixes_unused_fraction"]
        interval = f"{s['rmse_mean_ci_low_m']:.2f}-{s['rmse_mean_ci_high_m']:.2f}"
        print(f"{s['scenario']:<24}{s['mode']:<10}{s['rmse_mean_m']:6.2f}"
              f"{interval:>15}{s['rmse_p95_m']:7.2f}{s['rmse_at_fixes_mean_m']:7.2f}"
              f"{s['not_recovered_runs']:6d}{s['speed_rmse_mean_mps']:7.2f}"
              f"{s['heading_rmse_mean_deg']:6.1f}{s['nis_mean']:6.2f}"
              f"{s['nis_inside_95']:6.0%}{s['nees_mean']:8.1f}"
              f"{s['nees_inside_95']:6.0%}"
              f"{'-' if bad is None else format(bad, '.0%'):>7}"
              f"{s['good_fixes_rejected_fraction']:8.1%}{s['restarts']:5d}")
    print("\nPaired RMSE differences (m), negative = first mode is better")
    for c in comparisons:
        print(f"{c['scenario']:<24}{c['comparison']:<26}"
              f"{c['mean_difference_m']:7.2f}  "
              f"[{c['ci_low_m']:.2f}, {c['ci_high_m']:.2f}]")
    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
