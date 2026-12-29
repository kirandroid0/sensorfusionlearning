"""
Stage 6.1: GPS outlier detection and recovery.

Compares three ways of using GPS when three large outliers are injected:
- standard: accept every fix.
- hard: reject any fix beyond the 99% gate. If the filter itself drifts, it can
  reject good fixes too and lock GPS out.
- adaptive: accept borderline fixes with inflated R, which lets a drifting
  filter pull itself back.

These gates are the initial values. Stage 6.2 validates the tuned ones.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

import ekf_van_loan as ekf
from ekf_math import position_rmse
from plotting import box_figure, grouped_bar_figure, line_figure

SEED = 75
NUMBER_OF_SEEDS = 50
GATES = {
    "standard": None,
    "hard": ekf.HARD_GATE,
    "adaptive": ekf.Gate(soft=9.21, hard=36.0, max_inflation=10.0),
}
# Seeds on which hard gating locks out good GPS fixes for several seconds.
INSPECTED_SEEDS = (46, 14)


def load_seed(seed):
    truth, imu_accel, imu_gyro, original_gps = ekf.generate_sensor_data(seed)
    gps, outlier_mask = ekf.inject_gps_outliers(original_gps)
    return truth, imu_accel, imu_gyro, original_gps, gps, outlier_mask


def position_error(result, truth):
    return np.linalg.norm(result["estimates"][:, :2] - truth[:, :2], axis=1)


def print_metrics(metrics):
    print(" ".join(f"{key}={metrics[key]}" for key in ("TP", "FP", "FN", "TN")))
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")


def run_experiment(seed):
    truth, imu_accel, imu_gyro, original_gps, gps, outliers = load_seed(seed)
    results = {
        mode: ekf.run_ekf(imu_accel, imu_gyro, gps, gate=gate)
        for mode, gate in GATES.items()
    }

    print("\n========== STAGE 6 RECOVERY EXPERIMENT ==========")
    print(f"Seed: {seed}")
    print(f"GPS-only RMSE: "
          f"{position_rmse(ekf.gps_only_estimate(gps), truth):.4f} m")
    print(f"IMU-only RMSE: "
          f"{position_rmse(ekf.imu_only_estimate(gps[0], imu_accel, imu_gyro), truth):.4f} m")
    for mode, result in results.items():
        print(f"\n{mode.title()} EKF")
        print(f"RMSE: {position_rmse(result['estimates'], truth):.4f} m")
        print_metrics(ekf.detection_metrics(result, outliers))
        print(f"Minimum eigenvalue: {np.min(result['min_eigenvalues']):.10e}")
        print(f"Maximum symmetry error: {np.max(result['symmetry_errors']):.10e}")
    inflation = results["adaptive"]["inflation"]
    print("\nNumber of adaptive updates:", int(np.sum(inflation > 1.0)))
    print("Maximum R inflation:", np.max(inflation))
    return truth, original_gps, gps, outliers, results


def monte_carlo_evaluation():
    rows = {mode: [] for mode in GATES}
    for seed in range(NUMBER_OF_SEEDS):
        truth, imu_accel, imu_gyro, _, gps, outliers = load_seed(seed)
        for mode, gate in GATES.items():
            result = ekf.run_ekf(imu_accel, imu_gyro, gps, gate=gate)
            rows[mode].append({
                "seed": seed,
                "rmse": position_rmse(result["estimates"], truth),
                "streak": ekf.longest_rejection_streak(result, outliers),
                **ekf.detection_metrics(result, outliers),
            })

    print("\n========== STAGE 6 RECOVERY MONTE CARLO ==========")
    print(f"Number of seeds: {NUMBER_OF_SEEDS}")
    totals = {}
    for mode, records in rows.items():
        rmse = [r["rmse"] for r in records]
        totals[mode] = {
            key: sum(r[key] for r in records) for key in ("TP", "FP", "FN", "TN")
        }
        print(f"\n{mode.upper()} EKF")
        print(f"Mean: {np.mean(rmse):.6f}")
        print(f"Std: {np.std(rmse):.6f}")
        print(f"Min: {np.min(rmse):.6f}")
        print(f"Max: {np.max(rmse):.6f}")
        print(f"Median: {np.median(rmse):.6f}")
        print(f"95th percentile: {np.percentile(rmse, 95):.6f}")
        print_metrics({**totals[mode], **ekf.detection_scores(*totals[mode].values())})
        print("Worst seeds:")
        for r in sorted(records, key=lambda r: r["rmse"], reverse=True)[:5]:
            print(f"Seed: {r['seed']} | RMSE: {r['rmse']:.4f} m | "
                  f"False positives: {r['FP']} | "
                  f"Longest rejection streak: {r['streak']}")
    return {mode: [r["rmse"] for r in records] for mode, records in rows.items()}, totals


def inspect_seed(seed, mode):
    """Fix-by-fix log of the gate's decisions."""
    truth, imu_accel, imu_gyro, _, gps, outliers = load_seed(seed)
    result = ekf.run_ekf(imu_accel, imu_gyro, gps, gate=GATES[mode])
    accepted = result["accepted"]
    fixes = np.flatnonzero(result["available"])

    print(f"\n========== SEED {seed}, MODE {mode.upper()} ==========")
    print(f"{'Time':>7} | {'Distance^2':>11} | {'Innov norm':>11} | "
          f"{'Trace(S)':>11} | {'Type':>8} | {'Decision':>9} | {'R scale':>8}")
    for k in fixes:
        print(f"{ekf.TIME[k]:7.1f} | {result['nis'][k]:11.3f} | "
              f"{result['innovation_norms'][k]:11.3f} | "
              f"{result['innovation_traces'][k]:11.3f} | "
              f"{'OUTLIER' if outliers[k] else 'VALID':>8} | "
              f"{'ACCEPTED' if accepted[k] else 'REJECTED':>9} | "
              f"{result['inflation'][k]:8.2f}")
    print(f"Position RMSE: {position_rmse(result['estimates'], truth):.4f} m")
    print("Longest valid GPS rejection streak:",
          ekf.longest_rejection_streak(result, outliers))

    error = position_error(result, truth)
    rejected = fixes[~accepted[fixes]]
    ax = line_figure(f"Seed {seed}: Position Error, {mode.title()} EKF",
                     "Time (s)", "Position error (m)",
                     [(ekf.TIME, error, "Position error")], size=(11, 5))
    ax.scatter(ekf.TIME[rejected], error[rejected], marker="x", s=70,
               label="Rejected GPS")
    ax.legend()

    ax = line_figure(f"Seed {seed}: GPS Gating Statistic, {mode.title()} EKF",
                     "Time (s)", "Squared Mahalanobis distance",
                     [(ekf.TIME[fixes], result["nis"][fixes], "Distance")],
                     size=(11, 5))
    ax.scatter(ekf.TIME[outliers], result["nis"][outliers], marker="x", s=100,
               label="Injected outliers")
    ax.axhline(GATES[mode].soft, linestyle="--", label="Soft gate")
    ax.axhline(GATES[mode].hard, linestyle=":", label="Hard gate")
    ax.legend()


def plot_single_experiment(truth, original_gps, gps, outliers, results):
    ax = line_figure(
        "Stage 6: GPS Outlier Detection and Recovery",
        "X position (m)", "Y position (m)",
        [(truth[:, 0], truth[:, 1], "Ground truth"),
         *((r["estimates"][:, 0], r["estimates"][:, 1], f"{mode.title()} EKF")
           for mode, r in results.items())],
        size=(11, 7), equal=True,
    )
    ax.scatter(original_gps[:, 0], original_gps[:, 1], s=20, label="Original GPS")
    ax.scatter(gps[outliers, 0], gps[outliers, 1], marker="x", s=100,
               label="Injected GPS outliers")
    ax.legend()

    line_figure("Stage 6: Position Error Comparison", "Time (s)",
                "Position error (m)",
                [(ekf.TIME, position_error(r, truth), f"{mode.title()} EKF")
                 for mode, r in results.items()], size=(11, 5))
    line_figure("Adaptive GPS Measurement Covariance", "Time (s)",
                "R inflation factor",
                [(ekf.TIME, results["adaptive"]["inflation"], None)], size=(11, 5))


def main():
    plot_single_experiment(*run_experiment(SEED))

    rmse, totals = monte_carlo_evaluation()
    box_figure("Stage 6 Monte Carlo Position Performance", "Position RMSE (m)",
               {f"{mode.title()} EKF": values for mode, values in rmse.items()})
    grouped_bar_figure(
        "GPS Outlier Detection Performance", "Measurement count",
        [mode.title() for mode in GATES],
        {label: [totals[mode][key] for mode in GATES] for key, label in (
            ("TP", "True positives"), ("FP", "False positives"),
            ("FN", "False negatives"),
        )},
    )

    for seed in INSPECTED_SEEDS:
        for mode in ("hard", "adaptive"):
            inspect_seed(seed, mode)
    print("\nStage 6 GPS outlier detection and recovery completed.")
    plt.show()


if __name__ == "__main__":
    main()
