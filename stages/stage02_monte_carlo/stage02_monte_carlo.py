"""
Stage 2: does physically derived process noise beat hand-tuned values?

Both filters see the same data for each seed, so the per-seed RMSE difference
measures the noise model rather than the luck of the draw.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

from ekf_core import generate_simulation, run_ekf
from plotting import finish

NUMBER_OF_SEEDS = 50


def print_statistics(name, results):
    print(f"\n{name}")
    print(f"Mean RMSE: {np.mean(results):.4f} m")
    print(f"Std RMSE:  {np.std(results):.4f} m")
    print(f"Minimum:   {np.min(results):.4f} m")
    print(f"Maximum:   {np.max(results):.4f} m")


def main():
    manual, van_loan = np.zeros((2, NUMBER_OF_SEEDS))
    for seed in range(NUMBER_OF_SEEDS):
        data = generate_simulation(seed)
        manual[seed] = run_ekf(*data, model="manual")[0]
        van_loan[seed] = run_ekf(*data, model="van_loan")[0]
        print(f"Seed {seed:02d} | Original Q: {manual[seed]:.4f} m | "
              f"Van Loan Qd: {van_loan[seed]:.4f} m")

    print("\n========== MONTE CARLO RESULTS ==========")
    print_statistics("ORIGINAL MANUAL Q", manual)
    print_statistics("VAN LOAN Qd", van_loan)

    difference = manual - van_loan
    print("\n========== PAIRED COMPARISON ==========")
    print(f"Mean RMSE difference: {np.mean(difference):.4f} m")
    print(f"Mean percentage improvement: "
          f"{np.mean(difference) / np.mean(manual) * 100:.2f}%")
    print("Seeds where Van Loan performed better:",
          int(np.sum(difference > 0)), "/", NUMBER_OF_SEEDS)

    fig, (box, paired) = plt.subplots(
        1, 2, figsize=(13, 5), layout="constrained"
    )
    box.boxplot([manual, van_loan], tick_labels=["Original Q", "Van Loan Qd"])
    box.set_title("RMSE distribution across seeds")
    box.set_ylabel("Position RMSE (m)")
    box.grid(axis="y")
    paired.plot(manual, label="Original Q")
    paired.plot(van_loan, label="Van Loan Qd")
    finish(paired, "Paired RMSE results", "Seed index", "Position RMSE (m)")
    plt.show()


if __name__ == "__main__":
    main()
