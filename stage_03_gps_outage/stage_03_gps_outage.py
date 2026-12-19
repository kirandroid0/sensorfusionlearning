import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

from ekf_core import generate_simulation, run_ekf, DT, N

SEED = 75
OUTAGE_START_S = 15.0
OUTAGE_END_S = 25.0

truth, imu_accel, imu_gyro, gps = generate_simulation(SEED)

normal_rmse, normal_est, normal_error, normal_uncertainty = run_ekf(
    truth, imu_accel, imu_gyro, gps, model="van_loan"
)

outage_rmse, outage_est, outage_error, outage_uncertainty = run_ekf(
    truth, imu_accel, imu_gyro, gps,
    model="van_loan",
    outage_start_s=OUTAGE_START_S,
    outage_end_s=OUTAGE_END_S
)

print("========== STAGE 3: GPS OUTAGE ==========")
print(f"Seed: {SEED}")
print(f"GPS outage: {OUTAGE_START_S:.1f} to {OUTAGE_END_S:.1f} seconds")
print(f"Normal GPS RMSE: {normal_rmse:.4f} m")
print(f"GPS outage RMSE: {outage_rmse:.4f} m")
print(f"Maximum normal position uncertainty: {np.max(normal_uncertainty):.4f} m")
print(f"Maximum outage position uncertainty: {np.max(outage_uncertainty):.4f} m")

time = np.arange(N) * DT

fig, axes = plt.subplots(2, 1, figsize=(12, 9))

axes[0].plot(time, normal_error, label="Normal GPS")
axes[0].plot(time, outage_error, label="GPS outage")
axes[0].axvspan(OUTAGE_START_S, OUTAGE_END_S, alpha=0.2,
                label="GPS outage interval")
axes[0].set_title("Actual position estimation error")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("Position error (m)")
axes[0].legend()
axes[0].grid()

axes[1].plot(time, normal_uncertainty, label="Normal GPS")
axes[1].plot(time, outage_uncertainty, label="GPS outage")
axes[1].axvspan(OUTAGE_START_S, OUTAGE_END_S, alpha=0.2,
                label="GPS outage interval")
axes[1].set_title("EKF estimated position uncertainty")
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("sqrt(Pxx + Pyy) (m)")
axes[1].legend()
axes[1].grid()

plt.tight_layout()
plt.show()
