"""
SENSOR FUSION LEARNING
STAGE 7.2: UNIFIED VEHICLE + IMU + GPS SENSOR SIMULATION

Integrates:
- stage07_1_vehiclesim.py: vehicle ground truth at 100 Hz
- stage07_2_1_imu_model.py: planar IMU at 100 Hz
- GPS model: position at 1 Hz, with Gaussian noise and injected outliers

Running this file writes one example dataset per manoeuvre to
data/generated/stage07/. The Monte Carlo stages call build_sensor_dataset()
directly and never touch those files.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

from paths import STAGE07_DATA
import stage07_1_vehiclesim as vehicle
from stage07_2_1_imu_model import generate_imu_data, validate_imu_data

# -------------------- CONFIGURATION --------------------

GPS_RATE = 1.0
GPS_POSITION_STD = 2.0  # metres

# Injected position errors in metres, keyed by time in seconds.
OUTLIER_OFFSETS = {
    12.0: np.array([25.0, -20.0]),
    30.0: np.array([-30.0, 25.0]),
    45.0: np.array([20.0, 30.0]),
}

BASE_SEED = 75
MANOEUVRES = vehicle.MANOEUVRES
OUTPUT_DIR = STAGE07_DATA


def generate_gps_data(time, x_true, y_true, seed=42):
    """Sample position at 1 Hz and add independent Gaussian noise/outliers."""
    time = np.asarray(time, dtype=float)
    x_true = np.asarray(x_true, dtype=float)
    y_true = np.asarray(y_true, dtype=float)

    if not (len(time) == len(x_true) == len(y_true)):
        raise ValueError("GPS source arrays must have equal lengths.")

    dt = np.diff(time)
    if len(dt) == 0 or not np.allclose(dt, dt[0], atol=1e-8):
        raise ValueError("Vehicle ground-truth timestamps must be uniformly spaced.")

    vehicle_dt = float(dt[0])
    gps_step_float = (1.0 / GPS_RATE) / vehicle_dt
    gps_step = int(round(gps_step_float))
    if not np.isclose(gps_step_float, gps_step, atol=1e-8):
        raise ValueError("Vehicle rate must align exactly with the requested GPS rate.")

    indices = np.arange(0, len(time), gps_step, dtype=int)
    gps_time = time[indices]
    true_position = np.column_stack((x_true[indices], y_true[indices]))

    rng = np.random.default_rng(seed)
    measured_position = true_position + rng.normal(
        0.0, GPS_POSITION_STD, size=true_position.shape
    )

    outlier_flags = np.zeros(len(gps_time), dtype=bool)
    for outlier_time, offset in OUTLIER_OFFSETS.items():
        matches = np.isclose(gps_time, outlier_time, atol=1e-8)
        measured_position[matches] += offset
        outlier_flags[matches] = True

    return {
        "time": gps_time,
        "x_true": true_position[:, 0],
        "y_true": true_position[:, 1],
        "x": measured_position[:, 0],
        "y": measured_position[:, 1],
        "outlier": outlier_flags,
    }


def validate_vehicle_data(data):
    """Check the vehicle simulator output and require a native 100 Hz time base."""
    required = (
        "time", "x", "y", "velocity", "heading",
        "acceleration", "yaw_rate", "lateral_acceleration",
    )
    for key in required:
        if key not in data:
            raise KeyError(f"Vehicle simulator output is missing '{key}'.")

    time = np.asarray(data["time"], dtype=float)
    if len(time) < 2:
        raise ValueError("Vehicle simulator returned fewer than two samples.")
    if not np.allclose(np.diff(time), 0.01, atol=1e-8):
        measured_dt = float(np.mean(np.diff(time)))
        raise ValueError(
            f"Expected native 100 Hz vehicle truth (dt=0.01 s), "
            f"but received dt approximately {measured_dt:.5f} s. "
            "Use the 100 Hz simulator from Stage 7.1."
        )
    for key in required[1:]:
        values = np.asarray(data[key], dtype=float)
        if len(values) != len(time) or not np.all(np.isfinite(values)):
            raise ValueError(f"Vehicle signal '{key}' has invalid length or values.")

    if not np.isclose(time[0], 0.0, atol=1e-9):
        raise ValueError("Vehicle time must start at 0 seconds.")
    if not np.isclose(time[-1], 60.0, atol=1e-8):
        raise ValueError("Expected a 60-second vehicle simulation.")


def build_sensor_dataset(manoeuvre, seed):
    """Run one manoeuvre and assemble synchronized truth, IMU, and GPS."""
    truth = vehicle.simulate_vehicle(manoeuvre)
    validate_vehicle_data(truth)

    imu = generate_imu_data(
        time=truth["time"],
        longitudinal_acceleration=truth["acceleration"],
        lateral_acceleration=truth["lateral_acceleration"],
        yaw_rate=truth["yaw_rate"],
        seed=seed,
    )
    validate_imu_data(imu)

    gps = generate_gps_data(
        time=truth["time"],
        x_true=truth["x"],
        y_true=truth["y"],
        seed=seed + 1000,  # Keeps GPS noise independent of IMU noise.
    )

    return {"truth": truth, "imu": imu, "gps": gps}


def save_dataset(manoeuvre, dataset):
    """Save a complete dataset and convenient channel-specific CSV files."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    truth = dataset["truth"]
    imu = dataset["imu"]
    gps = dataset["gps"]

    np.savez_compressed(
        OUTPUT_DIR / f"{manoeuvre}.npz",
        **{f"truth_{k}": v for k, v in truth.items()},
        **{f"imu_{k}": v for k, v in imu.items()},
        **{f"gps_{k}": v for k, v in gps.items()},
    )

    truth_matrix = np.column_stack([
        truth["time"], truth["x"], truth["y"], truth["velocity"],
        truth["heading"], truth["acceleration"], truth["yaw_rate"],
        truth["lateral_acceleration"],
    ])
    np.savetxt(
        OUTPUT_DIR / f"{manoeuvre}_ground_truth.csv",
        truth_matrix, delimiter=",",
        header="time,x,y,velocity,heading,acceleration,yaw_rate,lateral_acceleration",
        comments="",
    )

    imu_matrix = np.column_stack([
        imu["time"], imu["accel_x"], imu["accel_y"], imu["gyro_z"],
        imu["bias_accel_x"], imu["bias_accel_y"], imu["bias_gyro_z"],
    ])
    np.savetxt(
        OUTPUT_DIR / f"{manoeuvre}_imu.csv",
        imu_matrix, delimiter=",",
        header="time,accel_x,accel_y,gyro_z,bias_accel_x,bias_accel_y,bias_gyro_z",
        comments="",
    )

    gps_matrix = np.column_stack([
        gps["time"], gps["x"], gps["y"],
        gps["x_true"], gps["y_true"], gps["outlier"].astype(int),
    ])
    np.savetxt(
        OUTPUT_DIR / f"{manoeuvre}_gps.csv",
        gps_matrix, delimiter=",",
        header="time,x,y,x_true,y_true,outlier",
        comments="",
    )


def validate_dataset(manoeuvre, dataset):
    truth, imu, gps = dataset["truth"], dataset["imu"], dataset["gps"]

    assert len(truth["time"]) == 6001
    assert len(imu["time"]) == 6001
    assert np.allclose(truth["time"], imu["time"], atol=1e-10)
    assert len(gps["time"]) == 61
    assert np.allclose(np.diff(gps["time"]), 1.0, atol=1e-8)
    assert np.all(np.isfinite(gps["x"]))
    assert np.all(np.isfinite(gps["y"]))
    assert int(np.sum(gps["outlier"])) == len(OUTLIER_OFFSETS)
    assert np.allclose(
        gps["time"][gps["outlier"]],
        list(OUTLIER_OFFSETS),
        atol=1e-8,
    )

    print(f"\n========== {manoeuvre.upper()} ==========")
    print(f"Vehicle truth: {len(truth['time'])} samples at 100 Hz")
    print(f"IMU:           {len(imu['time'])} samples at 100 Hz")
    print(f"GPS:           {len(gps['time'])} samples at 1 Hz")
    print(f"GPS outliers:  {int(np.sum(gps['outlier']))}")
    print(f"GPS time span: {gps['time'][0]:.1f} to {gps['time'][-1]:.1f} s")
    print("Validation: PASSED")


def plot_dataset(manoeuvre, dataset):
    """Plot trajectory and sensor measurements for a quick visual check."""
    # Imported here so that filter runs do not pay for loading matplotlib.
    import matplotlib.pyplot as plt

    truth, imu, gps = dataset["truth"], dataset["imu"], dataset["gps"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(f"Stage 7.2: Sensor simulation, {manoeuvre.replace('_', ' ').title()}")

    axes[0, 0].plot(truth["x"], truth["y"], label="Ground truth")
    axes[0, 0].scatter(gps["x"], gps["y"], s=12, label="GPS")
    if np.any(gps["outlier"]):
        axes[0, 0].scatter(
            gps["x"][gps["outlier"]], gps["y"][gps["outlier"]],
            marker="x", s=70, label="Injected outlier",
        )
    axes[0, 0].set_title("Trajectory")
    axes[0, 0].set_xlabel("X (m)")
    axes[0, 0].set_ylabel("Y (m)")
    axes[0, 0].axis("equal")
    axes[0, 0].grid(True)
    axes[0, 0].legend()

    axes[0, 1].plot(imu["time"], imu["accel_x"], label="Measured accel X", alpha=0.8)
    axes[0, 1].plot(imu["time"], imu["accel_x_true"], label="True accel X", alpha=0.8)
    axes[0, 1].set_title("Longitudinal acceleration")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("m/s²")
    axes[0, 1].grid(True)
    axes[0, 1].legend()

    axes[1, 0].plot(imu["time"], imu["accel_y"], label="Measured accel Y", alpha=0.8)
    axes[1, 0].plot(imu["time"], imu["accel_y_true"], label="True accel Y", alpha=0.8)
    axes[1, 0].set_title("Lateral acceleration")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("m/s²")
    axes[1, 0].grid(True)
    axes[1, 0].legend()

    axes[1, 1].plot(imu["time"], imu["gyro_z"], label="Measured gyro Z", alpha=0.8)
    axes[1, 1].plot(imu["time"], imu["gyro_z_true"], label="True yaw rate", alpha=0.8)
    axes[1, 1].set_title("Yaw rate")
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_ylabel("rad/s")
    axes[1, 1].grid(True)
    axes[1, 1].legend()

    plt.tight_layout()


def main():
    import matplotlib.pyplot as plt

    for index, manoeuvre in enumerate(MANOEUVRES):
        seed = BASE_SEED + index
        dataset = build_sensor_dataset(manoeuvre, seed)
        validate_dataset(manoeuvre, dataset)
        save_dataset(manoeuvre, dataset)
        plot_dataset(manoeuvre, dataset)

    print(f"\nAll manoeuvres completed. Files saved in: {OUTPUT_DIR}")
    plt.show()


if __name__ == "__main__":
    main()
