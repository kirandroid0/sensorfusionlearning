import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

from ekf_core import generate_simulation, run_ekf

NUMBER_OF_SEEDS = 50

manual_results = []
van_loan_results = []

for seed in range(NUMBER_OF_SEEDS):
    truth, imu_accel, imu_gyro, gps = generate_simulation(seed)

    # Both filters receive the exact same truth and sensor measurements.
    manual_rmse, *_ = run_ekf(
        truth, imu_accel, imu_gyro, gps, model="manual"
    )
    van_loan_rmse, *_ = run_ekf(
        truth, imu_accel, imu_gyro, gps, model="van_loan"
    )

    manual_results.append(manual_rmse)
    van_loan_results.append(van_loan_rmse)

    print(
        f"Seed {seed:02d} | Original Q: {manual_rmse:.4f} m | "
        f"Van Loan Qd: {van_loan_rmse:.4f} m"
    )

manual_results = np.asarray(manual_results)
van_loan_results = np.asarray(van_loan_results)

def print_statistics(name, results):
    print(f"\n{name}")
    print(f"Mean RMSE: {np.mean(results):.4f} m")
    print(f"Std RMSE:  {np.std(results):.4f} m")
    print(f"Minimum:   {np.min(results):.4f} m")
    print(f"Maximum:   {np.max(results):.4f} m")

print("\n========== MONTE CARLO RESULTS ==========")
print_statistics("ORIGINAL MANUAL Q", manual_results)
print_statistics("VAN LOAN Qd", van_loan_results)

differences = manual_results - van_loan_results
mean_improvement = np.mean(differences)
percentage_improvement = mean_improvement / np.mean(manual_results) * 100

print("\n========== PAIRED COMPARISON ==========")
print(f"Mean RMSE difference: {mean_improvement:.4f} m")
print(f"Mean percentage improvement: {percentage_improvement:.2f}%")
print(
    "Seeds where Van Loan performed better:",
    int(np.sum(differences > 0)), "/", NUMBER_OF_SEEDS
)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].boxplot(
    [manual_results, van_loan_results],
    tick_labels=["Original Q", "Van Loan Qd"]
)
axes[0].set_title("RMSE distribution across seeds")
axes[0].set_ylabel("Position RMSE (m)")
axes[0].grid(axis="y")

axes[1].plot(manual_results, label="Original Q")
axes[1].plot(van_loan_results, label="Van Loan Qd")
axes[1].set_title("Paired RMSE results")
axes[1].set_xlabel("Seed index")
axes[1].set_ylabel("Position RMSE (m)")
axes[1].legend()
axes[1].grid()

plt.tight_layout()
plt.show()
