"""
Stage 6.2: held-out validation of the tuned adaptive gate.

The adaptive settings come from an earlier sensitivity study, so they are
judged here on separate seeds (50-149). Stage 7 reuses the same settings.

Outputs in results/stage06/: per-seed and aggregate CSVs, and two figures.
"""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

import ekf_van_loan as ekf
from ekf_math import position_rmse
from paths import RESULTS
from plotting import box_figure, grouped_bar_figure

SEEDS = range(50, 150)
GATES = {
    "standard": None,
    "hard": ekf.HARD_GATE,
    "adaptive": ekf.Gate(soft=11.83, hard=25.0, max_inflation=5.0),
}
LABELS = ("Standard EKF", "Hard-gating EKF", "Adaptive EKF")
CATASTROPHIC_RMSE = 10.0  # Analysis criterion, not a physical limit.
OUTPUT_DIR = RESULTS / "stage06"


def evaluate_seed(seed):
    truth, imu_accel, imu_gyro, gps = ekf.generate_sensor_data(seed)
    gps, outliers = ekf.inject_gps_outliers(gps)
    rows = []
    for mode, gate in GATES.items():
        result = ekf.run_ekf(imu_accel, imu_gyro, gps, gate=gate)
        detection = ekf.detection_metrics(result, outliers)
        rmse = position_rmse(result["estimates"], truth)
        rows.append({
            "seed": seed,
            "mode": mode,
            "rmse": rmse,
            **detection,
            "longest_rejection_streak": ekf.longest_rejection_streak(result, outliers),
            "valid_gps_rejected": detection["FP"],
            "recovery_updates": int(np.sum(result["inflation"] > 1.0)),
            "max_inflation": float(np.max(result["inflation"])),
            "catastrophic": rmse > CATASTROPHIC_RMSE,
        })
    return rows


def aggregate(mode, records):
    rmse = np.array([r["rmse"] for r in records])
    streaks = [r["longest_rejection_streak"] for r in records]
    counts = {key: sum(r[key] for r in records) for key in ("TP", "FP", "FN", "TN")}
    return {
        "mode": mode,
        "number_of_seeds": len(records),
        "mean_rmse": np.mean(rmse),
        "std_rmse": np.std(rmse),
        "min_rmse": np.min(rmse),
        "median_rmse": np.median(rmse),
        "p95_rmse": np.percentile(rmse, 95),
        "max_rmse": np.max(rmse),
        "catastrophic_runs": sum(r["catastrophic"] for r in records),
        **counts,
        **ekf.detection_scores(*counts.values()),
        "mean_rejection_streak": np.mean(streaks),
        "max_rejection_streak": max(streaks),
        "total_recovery_updates": sum(r["recovery_updates"] for r in records),
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {path}")


def main():
    print("STAGE 6.2: HELD-OUT VALIDATION")
    print(f"Seeds: {SEEDS.start} to {SEEDS.stop - 1}")
    print(f"Adaptive gate: {GATES['adaptive']}")

    rows = [row for seed in SEEDS for row in evaluate_seed(seed)]
    by_mode = {mode: [r for r in rows if r["mode"] == mode] for mode in GATES}
    summary = [aggregate(mode, records) for mode, records in by_mode.items()]

    for s in summary:
        print(f"\n{s['mode'].upper()} EKF")
        print(f"RMSE: mean {s['mean_rmse']:.4f}, std {s['std_rmse']:.4f}, "
              f"median {s['median_rmse']:.4f}, P95 {s['p95_rmse']:.4f}, "
              f"max {s['max_rmse']:.4f} m")
        print(f"Catastrophic runs: {s['catastrophic_runs']}")
        print(f"TP={s['TP']}, FP={s['FP']}, FN={s['FN']}, TN={s['TN']}")
        print(f"Precision {s['precision']:.4f}, recall {s['recall']:.4f}, "
              f"accuracy {s['accuracy']:.4f}")
        print(f"Inflated updates: {s['total_recovery_updates']}")
        print("Worst seeds:")
        worst = sorted(by_mode[s["mode"]], key=lambda r: r["rmse"], reverse=True)
        for r in worst[:10]:
            print(f"Seed {r['seed']:3d} | RMSE {r['rmse']:.4f} m | FP {r['FP']} | "
                  f"FN {r['FN']} | Rejection streak {r['longest_rejection_streak']}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT_DIR / "held_out_seed_results.csv",
              [r for records in by_mode.values() for r in records])
    write_csv(OUTPUT_DIR / "held_out_aggregate_results.csv", summary)

    ax = box_figure("Stage 6.2: Held-Out RMSE Comparison", "Position RMSE (m)",
                    {label: [r["rmse"] for r in records]
                     for label, records in zip(LABELS, by_mode.values())})
    ax.figure.savefig(OUTPUT_DIR / "held_out_rmse_comparison.png", dpi=160)
    ax = grouped_bar_figure("Stage 6.2: Outlier Detection Performance",
                            "Measurement count", LABELS,
                            {key: [s[key] for s in summary]
                             for key in ("TP", "FP", "FN")})
    ax.figure.savefig(OUTPUT_DIR / "held_out_detection_comparison.png", dpi=160)
    plt.show()


if __name__ == "__main__":
    main()
