
import csv
from pathlib import Path
import matplotlib.pyplot as plt

import numpy as np
import stage06_gps_recovery as stage6


# ============================================================
# SENSOR FUSION LEARNING
# Stage 6.2: Held-Out Validation
# ============================================================

# ------------------------------------------------------------
# 1. EXPERIMENT CONFIGURATION
# ------------------------------------------------------------

SEEDS = range(50, 150)

# Previously selected using Stage 6.1 sensitivity analysis.
ADAPTIVE_GATE_THRESHOLD = 11.83
ADAPTIVE_HARD_THRESHOLD = 25.0
ADAPTIVE_MAX_INFLATION = 5.0

# Original hard-gating configuration.
HARD_GATE_THRESHOLD = 9.21

# Analysis criterion, not a universal physical threshold.
CATASTROPHIC_RMSE_THRESHOLD = 10.0

OUTPUT_DIR = Path("stage06_2_results")
OUTPUT_DIR.mkdir(exist_ok=True)

MODES = ["standard", "hard", "adaptive"]

# Preserve original module settings.
ORIGINAL_SETTINGS = {
    "GPS_GATE_THRESHOLD": stage6.GPS_GATE_THRESHOLD,
    "HARD_REJECTION_THRESHOLD": stage6.HARD_REJECTION_THRESHOLD,
    "MAX_R_INFLATION": stage6.MAX_R_INFLATION
}


# ============================================================
# 2. RUN ONE SEED
# ============================================================

def evaluate_seed(seed):

    (
        truth,
        imu_accel,
        imu_gyro,
        original_gps,
        true_ba,
        true_bg
    ) = stage6.generate_sensor_data(seed)

    corrupted_gps, outlier_mask = (
        stage6.inject_gps_outliers(original_gps)
    )

    seed_results = {}

    for mode in MODES:

        # Configure each algorithm independently.
        if mode == "standard":

            stage6.GPS_GATE_THRESHOLD = HARD_GATE_THRESHOLD

        elif mode == "hard":

            stage6.GPS_GATE_THRESHOLD = HARD_GATE_THRESHOLD

        elif mode == "adaptive":

            stage6.GPS_GATE_THRESHOLD = (
                ADAPTIVE_GATE_THRESHOLD
            )

            stage6.HARD_REJECTION_THRESHOLD = (
                ADAPTIVE_HARD_THRESHOLD
            )

            stage6.MAX_R_INFLATION = (
                ADAPTIVE_MAX_INFLATION
            )

        result = stage6.run_ekf(
            corrupted_gps[0],
            imu_accel,
            imu_gyro,
            corrupted_gps,
            stage6.QC_DYNAMIC_BIAS,
            mode=mode,
            truth=truth
        )

        estimates = result[0]
        diagnostics = result[5]

        rmse = stage6.calculate_rmse(
            estimates,
            truth
        )

        detection = stage6.calculate_detection_metrics(
            diagnostics,
            outlier_mask
        )

        rejection_streak = (
            stage6.calculate_longest_rejection_streak(
                diagnostics,
                outlier_mask
            )
        )

        recovery_updates = int(
            np.sum(diagnostics["recovery_updates"])
        )

        max_inflation = float(
            np.max(diagnostics["adaptive_scales"])
        )

        valid_gps_rejected = detection["FP"]

        seed_results[mode] = {
            "seed": seed,
            "mode": mode,
            "rmse": rmse,
            "TP": detection["TP"],
            "FP": detection["FP"],
            "FN": detection["FN"],
            "TN": detection["TN"],
            "precision": detection["precision"],
            "recall": detection["recall"],
            "accuracy": detection["accuracy"],
            "longest_rejection_streak": rejection_streak,
            "valid_gps_rejected": valid_gps_rejected,
            "recovery_updates": recovery_updates,
            "max_inflation": max_inflation,
            "catastrophic": (
                rmse > CATASTROPHIC_RMSE_THRESHOLD
            )
        }

    return seed_results


# ============================================================
# 3. RUN HELD-OUT VALIDATION
# ============================================================

def run_validation():

    all_results = {
        mode: [] for mode in MODES
    }

    print("\n==============================================")
    print("STAGE 6.2: HELD-OUT VALIDATION")
    print("==============================================")

    print(f"Seeds: {SEEDS.start} to {SEEDS.stop - 1}")
    print(f"Total seeds: {len(SEEDS)}")

    print("\nAdaptive configuration:")
    print(f"Gate threshold: {ADAPTIVE_GATE_THRESHOLD}")
    print(f"Hard threshold: {ADAPTIVE_HARD_THRESHOLD}")
    print(f"Maximum inflation: {ADAPTIVE_MAX_INFLATION}")

    print("\nRunning simulations...\n")

    try:

        for seed in SEEDS:

            results = evaluate_seed(seed)

            for mode in MODES:

                all_results[mode].append(
                    results[mode]
                )

            if (seed - SEEDS.start + 1) % 10 == 0:

                completed = seed - SEEDS.start + 1

                print(
                    f"Completed {completed}/{len(SEEDS)} seeds"
                )

    finally:

        # Restore module settings.
        for key, value in ORIGINAL_SETTINGS.items():

            setattr(stage6, key, value)

    return all_results


# ============================================================
# 4. CALCULATE AGGREGATE STATISTICS
# ============================================================

def calculate_statistics(all_results):

    aggregate_results = []

    print("\n==============================================")
    print("RMSE PERFORMANCE")
    print("==============================================")

    for mode in MODES:

        records = all_results[mode]

        rmse_values = np.array([
            item["rmse"] for item in records
        ])

        statistics = {
            "mode": mode,
            "number_of_seeds": len(records),
            "mean_rmse": np.mean(rmse_values),
            "std_rmse": np.std(rmse_values),
            "min_rmse": np.min(rmse_values),
            "median_rmse": np.median(rmse_values),
            "p95_rmse": np.percentile(rmse_values, 95),
            "max_rmse": np.max(rmse_values),
            "catastrophic_runs": sum(
                item["catastrophic"] for item in records
            )
        }

        # Aggregate detection counts.
        for metric in ["TP", "FP", "FN", "TN"]:

            statistics[metric] = sum(
                item[metric] for item in records
            )

        tp = statistics["TP"]
        fp = statistics["FP"]
        fn = statistics["FN"]
        tn = statistics["TN"]

        statistics["precision"] = (
            tp / (tp + fp)
            if tp + fp > 0 else 0.0
        )

        statistics["recall"] = (
            tp / (tp + fn)
            if tp + fn > 0 else 0.0
        )

        statistics["accuracy"] = (
            (tp + tn) / (tp + fp + fn + tn)
            if tp + fp + fn + tn > 0 else 0.0
        )

        statistics["mean_rejection_streak"] = np.mean([
            item["longest_rejection_streak"]
            for item in records
        ])

        statistics["max_rejection_streak"] = max([
            item["longest_rejection_streak"]
            for item in records
        ])

        statistics["total_recovery_updates"] = sum([
            item["recovery_updates"]
            for item in records
        ])

        aggregate_results.append(statistics)

        print(f"\n{mode.upper()} EKF")

        print(f"Mean RMSE: {statistics['mean_rmse']:.6f} m")
        print(f"Std RMSE: {statistics['std_rmse']:.6f} m")
        print(f"Median RMSE: {statistics['median_rmse']:.6f} m")
        print(f"95th percentile: {statistics['p95_rmse']:.6f} m")
        print(f"Maximum RMSE: {statistics['max_rmse']:.6f} m")

        print(
            f"Catastrophic runs: "
            f"{statistics['catastrophic_runs']}"
        )

        print(
            f"TP={tp}, FP={fp}, FN={fn}, TN={tn}"
        )

        print(
            f"Precision: {statistics['precision']:.4f}"
        )

        print(
            f"Recall: {statistics['recall']:.4f}"
        )

        print(
            f"Accuracy: {statistics['accuracy']:.4f}"
        )

        print(
            f"Total adaptive recovery updates: "
            f"{statistics['total_recovery_updates']}"
        )

    return aggregate_results


# ============================================================
# 5. SAVE PER-SEED RESULTS
# ============================================================

def save_seed_results(all_results):

    filepath = OUTPUT_DIR / "held_out_seed_results.csv"

    rows = []

    for mode in MODES:

        rows.extend(all_results[mode])

    if not rows:
        return

    with open(
        filepath,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"\nPer-seed results saved: {filepath}")


# ============================================================
# 6. SAVE AGGREGATE RESULTS
# ============================================================

def save_aggregate_results(aggregate_results):

    filepath = OUTPUT_DIR / "held_out_aggregate_results.csv"

    if not aggregate_results:
        return

    with open(
        filepath,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(aggregate_results[0].keys())
        )

        writer.writeheader()
        writer.writerows(aggregate_results)

    print(f"Aggregate results saved: {filepath}")


# ============================================================
# 7. WORST-PERFORMING SEEDS
# ============================================================

def inspect_worst_seeds(all_results):

    print("\n==============================================")
    print("WORST-PERFORMING HELD-OUT SEEDS")
    print("==============================================")

    for mode in MODES:

        worst = sorted(
            all_results[mode],
            key=lambda item: item["rmse"],
            reverse=True
        )[:10]

        print(f"\n{mode.upper()} EKF")

        for item in worst:

            print(
                f"Seed {item['seed']:3d} | "
                f"RMSE {item['rmse']:.4f} m | "
                f"FP {item['FP']} | "
                f"FN {item['FN']} | "
                f"Rejection streak "
                f"{item['longest_rejection_streak']}"
            )


# ============================================================
# 8. PLOT RMSE DISTRIBUTIONS
# ============================================================

def plot_rmse_distributions(all_results):

    plt.figure(figsize=(10, 6))

    values = [
        [
            item["rmse"]
            for item in all_results[mode]
        ]
        for mode in MODES
    ]

    plt.boxplot(
        values,
        tick_labels=[
            "Standard EKF",
            "Hard-gating EKF",
            "Adaptive EKF"
        ]
    )

    plt.ylabel("Position RMSE (m)")
    plt.title("Stage 6.2: Held-Out RMSE Comparison")

    plt.grid(axis="y")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "held_out_rmse_comparison.png",
        dpi=300
    )

    plt.show()


# ============================================================
# 9. PLOT DETECTION PERFORMANCE
# ============================================================

def plot_detection_performance(aggregate_results):

    metrics = ["TP", "FP", "FN"]

    x = np.arange(len(MODES))
    width = 0.25

    plt.figure(figsize=(10, 6))

    for i, metric in enumerate(metrics):

        values = [
            item[metric]
            for item in aggregate_results
        ]

        plt.bar(
            x + (i - 1) * width,
            values,
            width,
            label=metric
        )

    plt.xticks(
        x,
        ["Standard", "Hard-gating", "Adaptive"]
    )

    plt.ylabel("Measurement count")
    plt.title("Stage 6.2: Outlier Detection Performance")

    plt.legend()
    plt.grid(axis="y")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "held_out_detection_comparison.png",
        dpi=300
    )

    plt.show()


# ============================================================
# 10. MAIN
# ============================================================

if __name__ == "__main__":

    try:

        results = run_validation()

        aggregate = calculate_statistics(results)

        save_seed_results(results)

        save_aggregate_results(aggregate)

        inspect_worst_seeds(results)

        plot_rmse_distributions(results)

        plot_detection_performance(aggregate)

        print("\n==============================================")
        print("STAGE 6.2 VALIDATION COMPLETED")
        print("==============================================")

        print(f"\nResults directory: {OUTPUT_DIR.resolve()}")

    finally:

        for key, value in ORIGINAL_SETTINGS.items():

            setattr(stage6, key, value)
