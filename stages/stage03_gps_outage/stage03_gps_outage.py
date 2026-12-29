"""
Stage 3: what happens when GPS disappears for 10 seconds?

The filter coasts on the IMU, so both the true error and the filter's own
uncertainty should grow until GPS returns.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

from ekf_core import TIME, generate_simulation, run_ekf
from plotting import finish

SEED = 75
OUTAGE = (15.0, 25.0)  # seconds


def main():
    data = generate_simulation(SEED)
    normal_rmse, _, normal_error, normal_uncertainty = run_ekf(*data)
    outage_rmse, _, outage_error, outage_uncertainty = run_ekf(
        *data, outage=OUTAGE
    )

    print("========== STAGE 3: GPS OUTAGE ==========")
    print(f"Seed: {SEED}")
    print(f"GPS outage: {OUTAGE[0]:.1f} to {OUTAGE[1]:.1f} seconds")
    print(f"Normal GPS RMSE: {normal_rmse:.4f} m")
    print(f"GPS outage RMSE: {outage_rmse:.4f} m")
    print(f"Maximum normal position uncertainty: {np.max(normal_uncertainty):.4f} m")
    print(f"Maximum outage position uncertainty: {np.max(outage_uncertainty):.4f} m")

    fig, axes = plt.subplots(2, 1, figsize=(12, 9), layout="constrained")
    for ax, normal, outage, title, ylabel in (
        (axes[0], normal_error, outage_error,
         "Actual position estimation error", "Position error (m)"),
        (axes[1], normal_uncertainty, outage_uncertainty,
         "EKF estimated position uncertainty", "sqrt(Pxx + Pyy) (m)"),
    ):
        ax.plot(TIME, normal, label="Normal GPS")
        ax.plot(TIME, outage, label="GPS outage")
        ax.axvspan(*OUTAGE, alpha=0.2, label="GPS outage interval")
        finish(ax, title, "Time (s)", ylabel)
    plt.show()


if __name__ == "__main__":
    main()
