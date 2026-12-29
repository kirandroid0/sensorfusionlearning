"""
SENSOR FUSION LEARNING
STAGE 7.3.1: MONTE CARLO VALIDATION

50 seeds on each of four manoeuvres, comparing the three EKF modes on accuracy,
outlier classification and statistical consistency (NIS and NEES).

The same 50 noise seeds are used for every manoeuvre, so the 200 runs are not
fully independent; straight and lane change give almost the same errors.

Outputs in results/stage07/monte_carlo/:
    per_run_results.csv, summary_by_manoeuvre.csv, overall_summary.csv
Columns named gps_* describe the adaptive filter, robust_gps_* the robust one.
"""

from concurrent.futures import ProcessPoolExecutor
import csv
import os

import numpy as np

import stage07_2_sensor_simulation as sensor_sim
import stage07_3_ekf as ekf
from paths import RESULTS

# -------------------- CONFIGURATION --------------------

SEEDS = range(50)
OUTPUT_DIR = RESULTS / "stage07" / "monte_carlo"
WORKERS = max(1, (os.cpu_count() or 2) // 2)
CATASTROPHIC_RMSE_M = 10.0

# 95th percentiles of chi-square with 2 (GPS) and 6 (state) degrees of freedom.
NIS_95 = 5.991
NEES_95 = 12.592


# -------------------- METRICS --------------------

def classification_metrics(result, gps, prefix):
    counts = ekf.classify_fixes(result, gps)
    tp, fp, fn, tn = (counts[key] for key in ("tp", "fp", "fn", "tn"))
    return {
        **{f"{prefix}_{key}": value for key, value in counts.items()},
        f"{prefix}_precision": tp / (tp + fp) if tp + fp else float("nan"),
        f"{prefix}_recall": tp / (tp + fn) if tp + fn else float("nan"),
        f"{prefix}_specificity": tn / (tn + fp) if tn + fp else float("nan"),
    }


def consistency_metrics(result, truth, imu, gps):
    """
    Does the filter's covariance match its real errors?

    NIS checks it against GPS, NEES against the true state. If the filter is
    consistent their means are 2 and 6, and 95% lie below the bounds.
    """
    k = np.rint(gps["time"] / ekf.DT).astype(int)[1:]
    inlier = ~np.asarray(gps["outlier"], dtype=bool)[1:]
    # Accepted fixes only; the standard filter accepts everything.
    nis = result["nis"][k][inlier & result["gps_accepted"][k]]

    true_state = np.column_stack([
        truth["x"], truth["y"], truth["velocity"], truth["heading"],
        imu["bias_accel_x"], imu["bias_gyro_z"],
    ])
    error = result["states"] - true_state
    error[:, 3] = ekf.wrap_angle(error[:, 3])
    # One batched solve replaces 6001 separate ones.
    weighted = np.linalg.solve(result["covariances"], error[:, :, None])[:, :, 0]
    nees = np.sum(error * weighted, axis=1)

    return {
        "nis_mean_all": float(np.nanmean(result["nis"])),
        "nis_mean_valid_inliers": float(np.mean(nis)),
        "nis_inlier_fraction_below_95": float(np.mean(nis <= NIS_95)),
        "nees_mean": float(np.mean(nees)),
        "nees_fraction_below_95": float(np.mean(nees <= NEES_95)),
    }


def evaluate_one(task):
    """All modes on one dataset."""
    manoeuvre, seed = task
    dataset = sensor_sim.build_sensor_dataset(manoeuvre, seed)
    truth, imu, gps = dataset["truth"], dataset["imu"], dataset["gps"]
    results = {mode: ekf.run_filter(truth, imu, gps, mode) for mode in ekf.MODES}

    row = {"seed": seed, "manoeuvre": manoeuvre}
    for mode, result in results.items():
        rmse = result["position_rmse"]
        row[f"{mode}_rmse_m"] = rmse
        row[f"{mode}_catastrophic"] = int(rmse > CATASTROPHIC_RMSE_M)
    row |= classification_metrics(results["adaptive"], gps, "gps")
    row |= classification_metrics(results["robust"], gps, "robust_gps")
    for mode, result in results.items():
        consistency = consistency_metrics(result, truth, imu, gps)
        row |= {f"{mode}_{key}": value for key, value in consistency.items()}
    return row


def aggregate(rows, group):
    def column(key):
        return np.array([row[key] for row in rows], dtype=float)

    summary = {"group": group, "simulations": len(rows)}
    for mode in ekf.MODES:
        rmse = column(f"{mode}_rmse_m")
        summary |= {
            f"{mode}_rmse_mean_m": np.mean(rmse),
            f"{mode}_rmse_std_m": np.std(rmse, ddof=1),
            f"{mode}_rmse_median_m": np.median(rmse),
            f"{mode}_rmse_p95_m": np.percentile(rmse, 95),
            f"{mode}_catastrophic_runs": int(column(f"{mode}_catastrophic").sum()),
        }
    for prefix in ("gps", "robust_gps"):
        # Pool the counts first; averaging per-run ratios would bias them.
        tp, fp, fn, tn, held = (
            int(column(f"{prefix}_{key}").sum())
            for key in ("tp", "fp", "fn", "tn", "held")
        )
        summary |= {
            f"{prefix}_tp": tp, f"{prefix}_fp": fp,
            f"{prefix}_fn": fn, f"{prefix}_tn": tn, f"{prefix}_held": held,
            f"{prefix}_precision": tp / (tp + fp) if tp + fp else float("nan"),
            f"{prefix}_recall": tp / (tp + fn) if tp + fn else float("nan"),
            f"{prefix}_specificity": tn / (tn + fp) if tn + fp else float("nan"),
        }
    for key in ("nis_mean_valid_inliers", "nis_inlier_fraction_below_95",
                "nees_mean", "nees_fraction_below_95"):
        for mode in ekf.MODES:
            summary[f"{mode}_{key}"] = np.mean(column(f"{mode}_{key}"))
    return summary


# -------------------- OUTPUT --------------------

def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(s):
    print(f"\n========== {s['group'].upper()} ({s['simulations']} runs) ==========")
    for mode in ekf.MODES:
        print(f"{mode:<9} RMSE mean {s[f'{mode}_rmse_mean_m']:.3f}, "
              f"std {s[f'{mode}_rmse_std_m']:.3f}, "
              f"P95 {s[f'{mode}_rmse_p95_m']:.3f} m | "
              f"catastrophic {s[f'{mode}_catastrophic_runs']} | "
              f"NIS {s[f'{mode}_nis_mean_valid_inliers']:.2f} (expect 2) | "
              f"NEES {s[f'{mode}_nees_mean']:.2f} (expect 6)")
    for name, prefix in (("adaptive", "gps"), ("robust", "robust_gps")):
        print(f"{name:<9} " + ", ".join(
            f"{key.upper()}={s[f'{prefix}_{key}']}"
            for key in ("tp", "fp", "fn", "tn", "held")))


def main():
    print("STAGE 7.3.1: MONTE CARLO VALIDATION")
    tasks = [(m, seed) for m in ekf.MANOEUVRES for seed in SEEDS]
    print(f"Datasets: {len(tasks)}, EKF runs: {len(tasks) * len(ekf.MODES)}, "
          f"workers: {WORKERS}")
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        rows = list(pool.map(evaluate_one, tasks, chunksize=5))

    by_manoeuvre = [
        aggregate([row for row in rows if row["manoeuvre"] == m], m)
        for m in ekf.MANOEUVRES
    ]
    overall = aggregate(rows, "overall")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT_DIR / "per_run_results.csv", rows)
    write_csv(OUTPUT_DIR / "summary_by_manoeuvre.csv", by_manoeuvre)
    write_csv(OUTPUT_DIR / "overall_summary.csv", [overall])
    for summary in (*by_manoeuvre, overall):
        print_summary(summary)
    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
