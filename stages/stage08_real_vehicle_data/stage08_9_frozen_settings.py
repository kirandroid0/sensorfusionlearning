"""
SENSOR FUSION LEARNING
STAGE 8.9: FREEZE THE SETTINGS BEFORE THE HONG KONG TEST

The best set of fixes was found on the six drives it was judged on (Stage 8.8).
UrbanNav Hong Kong will test it on new drives. docs/hong_kong_test_rules.md says
how, and was committed before any of that data was downloaded.

This file holds the numbers behind those rules:
- FROZEN lists every setting that must stay as it is. A test compares it with
  the code, so a later change cannot go unnoticed.
- XSENS is the noise of the new IMU, from its datasheet by the Stage 8.6 recipe.
- XSENS_GYRO_LIMIT adapts the stop detector to that IMU. Its limit covers the
  car's motion plus sensor noise, so it rises by the extra sensor noise. The new
  gyroscope is 6.5 times as noisy; at the old limit its noise alone hides stops.

Running this file rehearses the change of IMU on the six old drives: noise is
added until they are as noisy as the new IMU should be. It shows whether the
stop detector and the best set can work with such an IMU at all.

Outputs in results/stage08/rehearsal/: detector.csv, summary.csv
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

import stage08_1_data_check as drives
import stage08_2_gps_positions as gps_stage
import stage08_3_baseline_filter as baseline
import stage08_4_parked_heading as parked_stage
import stage08_5_gps_quality as quality_stage
import stage08_6_datasheet_noise as noise_stage
import stage08_7_slope as slope_stage
import stage08_8_separate_causes as causes_stage
import gnss
from paths import RESULTS
import stage07_3_ekf as ekf

# -------------------- THE NEW IMU --------------------

# Xsens MTi 10-series leaflet, Rev. D (2017), typical values. The table holds for
# the MTi-10, 20 and 30 alike.
STANDARD_GRAVITY = 9.80665
XSENS_GYRO_DENSITY = np.radians(0.03)                 # rad/s/sqrt(Hz)
XSENS_ACCEL_DENSITY = 60e-6 * STANDARD_GRAVITY        # m/s^2/sqrt(Hz)
XSENS_GYRO_BIAS_STABILITY = np.radians(18.0) / 3600   # rad/s
XSENS_ACCEL_BIAS_STABILITY = 15e-6 * STANDARD_GRAVITY  # m/s^2

XSENS = ekf.ImuNoise(
    accel=noise_stage.sample_std(XSENS_ACCEL_DENSITY),
    gyro=noise_stage.sample_std(XSENS_GYRO_DENSITY),
    accel_bias_walk=noise_stage.bias_walk(XSENS_ACCEL_BIAS_STABILITY),
    gyro_bias_walk=noise_stage.bias_walk(XSENS_GYRO_BIAS_STABILITY))


def noise_spread(sample_std):
    """
    What the stop detector's spread() reads, as RMS, from white noise alone.

    A mean of S samples has variance s^2 / S. Subtracting the mean over the window
    of W such overlapping means removes the part they share.
    """
    S, W = parked_stage.SMOOTHING, parked_stage.WINDOW
    lag = np.arange(-(S - 1), S)
    shared = np.sum((1 - np.abs(lag) / S) * (W - np.abs(lag))) / W**2
    return float(sample_std * np.sqrt(3.0 / S * (1.0 - shared)))


XSENS_GYRO_LIMIT = float(
    parked_stage.GYRO_LIMIT + noise_spread(XSENS.gyro)
    - noise_spread(noise_stage.DATASHEET.gyro))

# -------------------- FROZEN SETTINGS --------------------

# Coefficients of the GPS error size, fitted in Stage 8.5 on Nagoya 1 and Tokyo 1.
GPS_ERROR_MODEL = (3.278219467354269, -0.2830916617580257, 0.6188695371390142)

FROZEN = (
    # GPS solver
    (gnss, "SYSTEMS", "GJE"),
    (gnss, "MIN_ELEVATION", np.radians(15.0)),
    (gnss, "MIN_SIGNAL", 30.0),
    (gnss, "MAX_HDOP", 10.0),
    (gnss, "FALSE_ALARM", 1e-3),
    (gnss, "MAX_EPHEMERIS_AGE", {"G": 7200.0, "J": 7200.0, "E": 14400.0}),
    # Filter
    (ekf, "DT", 0.01),
    (ekf, "GPS_STD", 2.0),
    (ekf, "SIMULATED_NOISE", (0.15, 0.01, 0.025, 0.0025)),
    (ekf, "INITIAL_VARIANCES", (4.0, 4.0, 4.0, 0.5, 0.2, 0.05)),
    (ekf, "ADAPTIVE_GATE", 11.83),
    (ekf, "HARD_REJECTION_GATE", 25.0),
    (ekf, "MAX_COVARIANCE_INFLATION", 5.0),
    (ekf, "MAX_SINGLE_FIX_JUMP", 20.0),
    (ekf, "MAX_CONFIRMATION_AGE", 3.0),
    (ekf, "LOCKOUT_REJECTIONS", 5),
    (ekf, "PARKED_SPEED_STD", 0.05),
    (ekf, "PARKED_POSITION_VAR", 2.0),
    # Stop detector
    (parked_stage, "SMOOTHING", 30),
    (parked_stage, "WINDOW", 100),
    (parked_stage, "ACCEL_LIMIT", 0.015),
    (parked_stage, "GYRO_LIMIT", np.radians(0.04)),
    # GPS quality
    (quality_stage, "MOST_SATELLITES", 12),
    (quality_stage, "MOST_EXCLUDED", 3),
    (quality_stage, "STD_RANGE", (1.0, 50.0)),
    # Datasheet recipe and slope
    (noise_stage, "BIAS_AVERAGING_TIME", 100.0),
    (slope_stage, "GRAVITY_PRIOR", 100),
    (slope_stage, "BIAS_MEMORY", 3000),
    # Evaluation
    (causes_stage, "LOST_M", 100.0),
    (baseline, "CHI2_95_2D", 5.991),
    (drives, "MOVING_SPEED", 3.0),
    (drives, "STOPPED_SPEED", 0.03),
)

BEST_SET = (1, 1, 1, 0, 1)  # In the order of causes_stage.FIXES
SETS = {"no fixes": (0, 0, 0, 0, 0), "best set": BEST_SET}

# -------------------- REHEARSAL --------------------

WORKERS = 8
OUTPUT_DIR = RESULTS / "stage08" / "rehearsal"


def noisier_imu(drive):
    """The drive's IMU with noise added up to the level of the Xsens."""
    imu, ref = drives.load_drive(drive)
    rng = np.random.default_rng(drives.DRIVES.index(drive))
    old = noise_stage.DATASHEET
    # The accelerometers are alike; the Xsens is even slightly quieter.
    extra_gyro = np.sqrt(XSENS.gyro**2 - old.gyro**2)
    gyro = imu["gyro"] + rng.normal(0.0, extra_gyro, imu["gyro"].shape)
    return {**imu, "gyro": gyro}, ref


def check_detector(drive):
    """Share of stopped time found, and of moving time called parked."""
    imu, ref = noisier_imu(drive)
    speed = np.interp(imu["time"], ref["time"], np.hypot(ref["vx"], ref["vy"]))
    row = {"drive": drive}
    for name, limit in (("old_limit", parked_stage.GYRO_LIMIT),
                        ("adapted_limit", XSENS_GYRO_LIMIT)):
        parked = parked_stage.detect_parked(imu["accel"], imu["gyro"], limit)
        row[f"found_{name}"] = float(np.mean(parked[speed < drives.STOPPED_SPEED]))
        row[f"false_{name}"] = float(np.mean(parked[speed > 0.5]))
    return row


def run_task(task):
    drive, mode, name = task
    on = dict(zip(causes_stage.FIXES, SETS[name]))
    truth, _, gps, start = baseline.filter_inputs(drive)
    full, _ = noisier_imu(drive)
    n = len(truth["x"])
    parked = parked_stage.detect_parked(full["accel"], full["gyro"], XSENS_GYRO_LIMIT)
    accel = full["accel"][:, 0]
    if on["slope"]:
        accel = accel - slope_stage.gravity_in_car(full["accel"], full["gyro"], parked)[:, 0]
    imu = {"time": np.arange(n) * drives.IMU_DT, "accel_x": accel[-n:],
           "gyro_z": full["gyro"][-n:, 2]}
    sizes = (quality_stage.predicted_std(gps_stage.load_fixes(drive), GPS_ERROR_MODEL)
             if on["gps_quality"] else None)
    result = ekf.run_filter(
        truth, imu, gps, mode, (truth["velocity"][0], truth["heading"][0]),
        parked[-n:] if on["parked_hold"] else None, sizes,
        causes_stage.imu_noise(on["gyro_noise"], on["accel_noise"], XSENS))
    row, _ = baseline.evaluate(truth, imu, gps, start, result)
    return {"drive": drive, "mode": mode, "fixes": name, **row}


def main():
    print("STAGE 8.9: FREEZE THE SETTINGS BEFORE THE HONG KONG TEST")
    print("\nXsens noise in the filter:", XSENS)
    print(f"Stop detector limit: {np.degrees(parked_stage.GYRO_LIMIT):.4f} deg/s"
          f" -> {np.degrees(XSENS_GYRO_LIMIT):.4f} deg/s")
    tasks = [(drive, mode, name) for drive in reversed(drives.DRIVES)
             for mode in ekf.MODES for name in SETS]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        checks = list(pool.map(check_detector, drives.DRIVES))
        rows = list(pool.map(run_task, tasks))
    rows.sort(key=lambda r: (drives.DRIVES.index(r["drive"]), ekf.MODES.index(r["mode"])))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    baseline.write_csv(OUTPUT_DIR / "detector.csv", checks)
    baseline.write_csv(OUTPUT_DIR / "summary.csv", rows)

    print("\nStops with the noisier IMU: found / false, old limit and adapted limit")
    for r in checks:
        print(f"{r['drive']:<13}{r['found_old_limit']:6.0%} /{r['false_old_limit']:7.2%}"
              f"   {r['found_adapted_limit']:6.0%} /{r['false_adapted_limit']:7.2%}")
    print("\n95% error (m) with the noisier IMU, no fixes -> best set")
    for mode in ekf.MODES:
        pairs = [[next(r["error_95_m"] for r in rows if (r["drive"], r["mode"], r["fixes"])
                       == (drive, mode, name)) for name in SETS]
                 for drive in drives.DRIVES]
        print(f"{mode:<10}" + "  ".join(f"{a:.1f}->{b:.1f}" for a, b in pairs)
              + f"   ratio {np.exp(np.mean(np.log([b / a for a, b in pairs]))):.2f}")
    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
