"""
Stage 5: tracking sensor biases that drift.

The simulated biases follow a random walk. One filter wrongly assumes they are
constant (no bias process noise); the other models the drift. Without that
noise the bias estimate freezes as its covariance shrinks.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

import ekf_van_loan as ekf
from ekf_math import position_rmse
from plotting import box_figure, line_figure

SEED = 75
NUMBER_OF_SEEDS = 50
FILTERS = {
    "Constant-bias EKF": ekf.QC_CONSTANT_BIAS,
    "Dynamic-bias EKF": ekf.QC_DYNAMIC_BIAS,
}
# Bias name -> (state column, unit)
BIASES = {
    "Accelerometer bias": (4, "m/s^2"),
    "Gyroscope bias": (5, "rad/s"),
}


def evaluate(seed):
    """Run both filters and baselines on one seed."""
    truth, imu_accel, imu_gyro, gps = ekf.generate_sensor_data(seed)
    results = {
        name: ekf.run_ekf(imu_accel, imu_gyro, gps, qc)
        for name, qc in FILTERS.items()
    }
    paths = {
        "GPS-only": ekf.gps_only_estimate(gps),
        "IMU-only": ekf.imu_only_estimate(gps[0], imu_accel, imu_gyro),
        **{name: result["estimates"] for name, result in results.items()},
    }
    position = {name: position_rmse(path, truth) for name, path in paths.items()}
    bias = {
        (bias_name, name): np.sqrt(np.mean(
            (results[name]["estimates"][:, column] - truth[:, column])**2
        ))
        for bias_name, (column, _) in BIASES.items()
        for name in FILTERS
    }
    return truth, gps, results, paths, position, bias


def run_experiment(seed):
    truth, gps, results, paths, position, bias = evaluate(seed)

    print("\n========== STAGE 5 SINGLE EXPERIMENT ==========")
    print(f"Seed: {seed}")
    for name, rmse in position.items():
        print(f"{name} position RMSE: {rmse:.4f} m")
    print("\nBias estimation RMSE:")
    for (bias_name, name), rmse in bias.items():
        print(f"{name}, {bias_name.lower()}: {rmse:.6f} {BIASES[bias_name][1]}")

    dynamic = results["Dynamic-bias EKF"]
    print("\nCovariance checks for dynamic-bias EKF:")
    print(f"Minimum covariance eigenvalue: "
          f"{np.min(dynamic['min_eigenvalues']):.10e}")
    print(f"Maximum covariance symmetry error: "
          f"{np.max(dynamic['symmetry_errors']):.10e}")
    return truth, gps, results, paths


def monte_carlo_evaluation():
    position_errors = {name: [] for name in ("GPS-only", "IMU-only", *FILTERS)}
    bias_errors = {(b, f): [] for b in BIASES for f in FILTERS}
    for seed in range(NUMBER_OF_SEEDS):
        *_, position, bias = evaluate(seed)
        for name, value in position.items():
            position_errors[name].append(value)
        for key, value in bias.items():
            bias_errors[key].append(value)

    print("\n========== STAGE 5 MONTE CARLO RESULTS ==========")
    named = {**position_errors,
             **{f"{f}, {b.lower()} RMSE": v for (b, f), v in bias_errors.items()}}
    for name, values in named.items():
        print(f"\n{name}")
        print(f"Mean: {np.mean(values):.6f}")
        print(f"Std:  {np.std(values):.6f}")
        print(f"Min:  {np.min(values):.6f}")
        print(f"Max:  {np.max(values):.6f}")
    return position_errors, bias_errors


def plot_single_experiment(truth, gps, results, paths):
    ax = line_figure(
        "Stage 5: Trajectory Comparison", "X position (m)", "Y position (m)",
        [(path[:, 0], path[:, 1], name)
         for name, path in {"Ground truth": truth, **paths}.items()],
        size=(10, 7), equal=True,
    )
    ax.scatter(gps[:, 0], gps[:, 1], s=18, label="GPS")
    ax.legend()

    for bias_name, (column, unit) in BIASES.items():
        line_figure(f"{bias_name} tracking", "Time (s)", f"{bias_name} ({unit})", [
            (ekf.TIME, truth[:, column], "True bias"),
            *((ekf.TIME, result["estimates"][:, column], name)
              for name, result in results.items()),
        ])

    line_figure("Position Error Comparison", "Time (s)", "Position error (m)", [
        (ekf.TIME,
         np.linalg.norm(result["estimates"][:, :2] - truth[:, :2], axis=1), name)
        for name, result in results.items()
    ])


def main():
    plot_single_experiment(*run_experiment(SEED))

    position_errors, bias_errors = monte_carlo_evaluation()
    box_figure("Stage 5 Monte Carlo Position Performance", "Position RMSE (m)",
               position_errors)
    for bias_name, (_, unit) in BIASES.items():
        box_figure(f"{bias_name} estimation", f"{bias_name} RMSE ({unit})",
                   {name: bias_errors[bias_name, name] for name in FILTERS})
    print("\nStage 5 dynamic sensor bias experiment completed.")
    plt.show()


if __name__ == "__main__":
    main()
