"""
SENSOR FUSION LEARNING
STAGE 7.2.1: PLANAR IMU SENSOR MODEL

Generates 100 Hz body-frame accelerometer and gyroscope measurements
from the vehicle simulator's ground-truth signals.

Model assumptions:
- Planar motion on level ground.
- Sensor axes are aligned with vehicle body axes.
- accel_x measures longitudinal acceleration.
- accel_y measures lateral acceleration.
- gyro_z measures yaw rate.
- Biases follow independent random walks.
"""

import numpy as np

# -------------------- SENSOR PARAMETERS --------------------

IMU_RATE = 100.0
IMU_DT = 1.0 / IMU_RATE

ACCEL_NOISE_STD = 0.15       # m/s^2
GYRO_NOISE_STD = 0.01        # rad/s

ACCEL_BIAS_RW_STD = 0.025    # m/s^2 / sqrt(s)
GYRO_BIAS_RW_STD = 0.0025    # rad/s / sqrt(s)

INITIAL_ACCEL_X_BIAS = 0.15  # m/s^2
INITIAL_ACCEL_Y_BIAS = -0.10 # m/s^2
INITIAL_GYRO_BIAS = 0.015    # rad/s


def generate_imu_data(
    time,
    longitudinal_acceleration,
    lateral_acceleration,
    yaw_rate,
    seed=42,
):
    """
    Generate noisy IMU measurements.

    Parameters
    ----------
    time : array_like
        Ground-truth timestamps in seconds.
    longitudinal_acceleration : array_like
        Body-frame longitudinal acceleration, m/s^2.
    lateral_acceleration : array_like
        Body-frame lateral acceleration, m/s^2.
    yaw_rate : array_like
        Ground-truth yaw rate, rad/s.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        Timestamps, true signals, measured signals, biases, and noise.
    """
    time = np.asarray(time, dtype=float)
    ax_true = np.asarray(longitudinal_acceleration, dtype=float)
    ay_true = np.asarray(lateral_acceleration, dtype=float)
    gyro_true = np.asarray(yaw_rate, dtype=float)

    if not (time.ndim == ax_true.ndim == ay_true.ndim == gyro_true.ndim == 1):
        raise ValueError("All inputs must be one-dimensional arrays.")
    if not (len(time) == len(ax_true) == len(ay_true) == len(gyro_true)):
        raise ValueError("All input arrays must have the same length.")
    if len(time) < 2:
        raise ValueError("At least two samples are required.")
    if not all(np.all(np.isfinite(a)) for a in (time, ax_true, ay_true, gyro_true)):
        raise ValueError("Inputs contain non-finite values.")

    dt_values = np.diff(time)
    if np.any(dt_values <= 0):
        raise ValueError("Timestamps must be strictly increasing.")

    rng = np.random.default_rng(seed)
    n = len(time)

    bias_ax = np.empty(n)
    bias_ay = np.empty(n)
    bias_gz = np.empty(n)

    bias_ax[0] = INITIAL_ACCEL_X_BIAS
    bias_ay[0] = INITIAL_ACCEL_Y_BIAS
    bias_gz[0] = INITIAL_GYRO_BIAS

    # Random-walk bias evolution. Each step scales with sqrt(dt).
    for k in range(1, n):
        dt = time[k] - time[k - 1]
        scale = np.sqrt(dt)
        bias_ax[k] = bias_ax[k - 1] + ACCEL_BIAS_RW_STD * scale * rng.standard_normal()
        bias_ay[k] = bias_ay[k - 1] + ACCEL_BIAS_RW_STD * scale * rng.standard_normal()
        bias_gz[k] = bias_gz[k - 1] + GYRO_BIAS_RW_STD * scale * rng.standard_normal()

    noise_ax = rng.normal(0.0, ACCEL_NOISE_STD, n)
    noise_ay = rng.normal(0.0, ACCEL_NOISE_STD, n)
    noise_gz = rng.normal(0.0, GYRO_NOISE_STD, n)

    return {
        "time": time.copy(),
        "accel_x_true": ax_true,
        "accel_y_true": ay_true,
        "gyro_z_true": gyro_true,
        "accel_x": ax_true + bias_ax + noise_ax,
        "accel_y": ay_true + bias_ay + noise_ay,
        "gyro_z": gyro_true + bias_gz + noise_gz,
        "bias_accel_x": bias_ax,
        "bias_accel_y": bias_ay,
        "bias_gyro_z": bias_gz,
        "noise_accel_x": noise_ax,
        "noise_accel_y": noise_ay,
        "noise_gyro_z": noise_gz,
    }


def validate_imu_data(data, expected_rate=IMU_RATE):
    """Check sample timing, finite values, and expected channel lengths."""
    time = data["time"]
    assert len(time) >= 2
    assert np.all(np.diff(time) > 0)
    assert np.allclose(np.diff(time), 1.0 / expected_rate, atol=1e-8)
    for key in (
        "accel_x", "accel_y", "gyro_z",
        "bias_accel_x", "bias_accel_y", "bias_gyro_z",
    ):
        assert len(data[key]) == len(time)
        assert np.all(np.isfinite(data[key]))
    return True


if __name__ == "__main__":
    # Small standalone smoke test.
    test_time = np.arange(0.0, 10.0 + IMU_DT / 2, IMU_DT)
    test_ax = np.full_like(test_time, 0.5)
    test_ay = np.zeros_like(test_time)
    test_gyro = np.where((test_time >= 3.0) & (test_time <= 7.0), 0.1, 0.0)

    test_data = generate_imu_data(
        test_time, test_ax, test_ay, test_gyro, seed=75
    )
    validate_imu_data(test_data)
    print("IMU model validation: PASSED")
    print(f"Samples: {len(test_time)}")
    print(f"Sample interval: {np.mean(np.diff(test_time)):.3f} s")
    print(f"Accel X bias range: {test_data['bias_accel_x'].min():.4f} to "
          f"{test_data['bias_accel_x'].max():.4f} m/s^2")
    print(f"Accel Y bias range: {test_data['bias_accel_y'].min():.4f} to "
          f"{test_data['bias_accel_y'].max():.4f} m/s^2")
    print(f"Gyro Z bias range: {test_data['bias_gyro_z'].min():.4f} to "
          f"{test_data['bias_gyro_z'].max():.4f} rad/s")
