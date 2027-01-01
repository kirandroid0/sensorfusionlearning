"""
SENSOR FUSION LEARNING
STAGE 8.12: WHY THE BEST SET FAILED ON HONG KONG

Analysis after the result was seen. It explains Stage 8.11 and changes none of its
verdicts. Nothing is tuned: every run uses the frozen settings, and parts of the
input are replaced by the truth, one at a time, to see what each one costs.

- true stops: the reference speed says when the car stands, not the detector;
- true slope: gravity along the car comes from the reference pitch;
- ideal GPS: unbiased fixes with the 2 m noise that the filter assumes.
No real car has any of these.

It also measures what keeps the detector from seeing the stops, how good the slope
estimate is, and whether the GPS error sizes fitted in Japan hold.

What it showed:
- The detector is the main cause. At a stop this car shakes sideways by 0.37 to
  0.39 m/s^2, against 0.02 in Nagoya and 0.17 to 0.25 in Tokyo. That lifts the
  accelerometer signal just over its limit.
- Without stops the slope estimate drifts until it is worse than no correction.
- With the true stops and nothing else changed, the best set beats no fixes on all
  three drives in standard and robust mode. Adaptive mode still loses the car.
- Poor GPS causes most of the remaining error.
- Keeping the last GPS fix, with no filter, has a 95% error of 49 m (geometric mean).
  The best set as tested is worse than that, and with the true stops it is better.

Outputs in results/stage08/hong_kong_causes/: runs.csv, detector.csv, inputs.csv
"""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

import stage08_1_data_check as drives
import stage08_3_baseline_filter as baseline
import stage08_4_parked_heading as parked_stage
import stage08_7_slope as slope_stage
import stage08_8_separate_causes as causes_stage
import stage08_9_frozen_settings as frozen_stage
import stage08_10_hong_kong_data as hong_kong
import stage08_11_hong_kong_test as frozen_test
from paths import RESULTS
import stage07_3_ekf as ekf

# -------------------- CONFIGURATION --------------------

NO_FIXES, BEST_SET = frozen_stage.SETS["no fixes"], frozen_stage.BEST_SET
NO_SLOPE = (*BEST_SET[:-1], 0)
VARIANTS = {  # name: (fixes, replaced by the truth)
    "no fixes": (NO_FIXES, ()),
    "best set": (BEST_SET, ()),
    "best set without slope": (NO_SLOPE, ()),
    "best set, true stops": (BEST_SET, ("stops",)),
    "without slope, true stops": (NO_SLOPE, ("stops",)),
    "best set, true stops and slope": (BEST_SET, ("stops", "slope")),
    "no fixes, ideal GPS": (NO_FIXES, ("gps",)),
    "best set, ideal GPS": (BEST_SET, ("gps",)),
    "best set, ideal GPS, true stops": (BEST_SET, ("gps", "stops")),
}
WORKERS = 8
OUTPUT_DIR = RESULTS / "stage08" / "hong_kong_causes"


# -------------------- TRUE INPUTS --------------------

def true_stops(time, ref):
    """IMU samples between two reference points that both stand still."""
    still = np.hypot(ref["vx"], ref["vy"]) < drives.STOPPED_SPEED
    before = np.clip(np.searchsorted(ref["time"], time + 1e-6, side="right") - 1,
                     0, len(still) - 2)
    return still[before] & still[before + 1]


@lru_cache(maxsize=2)
def gravity(drive, with_true_stops):
    """Gravity along the car as Stage 8.7 estimates it, for the whole recording."""
    imu, ref = hong_kong.load_drive(drive)
    parked = (true_stops(imu["time"], ref) if with_true_stops else
              parked_stage.detect_parked(imu["accel"], imu["gyro"],
                                         frozen_stage.XSENS_GYRO_LIMIT))
    return slope_stage.gravity_in_car(imu["accel"], imu["gyro"], parked)[:, 0]


# -------------------- FILTER RUNS --------------------

def run_task(task):
    drive, mode, name = task
    fixes, replaced = VARIANTS[name]
    on = dict(zip(causes_stage.FIXES, fixes))
    truth, imu, gps, start, parked, _, sizes = frozen_test.prepare(
        drive, frozen_stage.XSENS_GYRO_LIMIT, False)
    full, ref = hong_kong.load_drive(drive)
    n = len(imu["time"])
    if "stops" in replaced:
        parked = true_stops(full["time"], ref)[-n:]
    if on["slope"]:
        along = (drives.GRAVITY * np.sin(truth["pitch"]) if "slope" in replaced
                 else gravity(drive, "stops" in replaced)[-n:])
        imu = {**imu, "accel_x": imu["accel_x"] - along}
    if "gps" in replaced:
        fix = np.rint(gps["time"] / ekf.DT).astype(int)
        rng = np.random.default_rng(hong_kong.DRIVES.index(drive))
        noise = rng.normal(0.0, ekf.GPS_STD, (2, len(fix)))
        gps = {**gps, "x": truth["x"][fix] + noise[0], "y": truth["y"][fix] + noise[1]}
        sizes = None  # The nominal size is the right one here.
    result = ekf.run_filter(
        truth, imu, gps, mode, (truth["velocity"][0], truth["heading"][0]),
        parked if on["parked_hold"] else None, sizes if on["gps_quality"] else None,
        causes_stage.imu_noise(on["gyro_noise"], on["accel_noise"], frozen_stage.XSENS))
    row, _ = baseline.evaluate(truth, imu, gps, start, result, hong_kong.REFERENCE_DT)
    return {"drive": drive, "mode": mode, "variant": name, **row}


# -------------------- INPUTS ON THEIR OWN --------------------

def check_detector(drive):
    """Each of the detector's two signals while the car has stood still for 2 s."""
    japan = "/" in drive
    imu, ref = (drives if japan else hong_kong).load_drive(drive)
    limit = parked_stage.GYRO_LIMIT if japan else frozen_stage.XSENS_GYRO_LIMIT
    accel, gyro = parked_stage.spread(imu["accel"]), parked_stage.spread(imu["gyro"])
    skipped = len(imu["time"]) - len(accel)
    stopped = true_stops(imu["time"], ref)
    count = np.cumsum(np.concatenate(([0], stopped)))
    settled = np.zeros(len(stopped), dtype=bool)
    settled[199:] = count[200:] - count[:-200] == 200
    speed = np.interp(imu["time"], ref["time"], np.hypot(ref["vx"], ref["vy"]))
    s, moving = settled[skipped:], speed[skipped:] > 0.5
    row = {"drive": drive, "found": float(np.mean((accel < parked_stage.ACCEL_LIMIT)[s]
                                                  & (gyro < limit)[s])),
           "accel_alone": float(np.mean(accel[s] < parked_stage.ACCEL_LIMIT)),
           "gyro_alone": float(np.mean(gyro[s] < limit)),
           "accel_limit": parked_stage.ACCEL_LIMIT,
           "accel_stopped_median": float(np.median(accel[s])),
           "accel_moving_1st_percentile": float(np.percentile(accel[moving], 1)),
           "gyro_limit_deg_s": float(np.degrees(limit)),
           "gyro_stopped_median_deg_s": float(np.degrees(np.median(gyro[s]))),
           "gyro_moving_1st_percentile_deg_s": float(
               np.degrees(np.percentile(gyro[moving], 1)))}
    # Vibration: what is left of the accelerometer after its mean over 0.3 s.
    smooth = parked_stage.moving_mean(imu["accel"], parked_stage.SMOOTHING)
    fast = imu["accel"][parked_stage.SMOOTHING - 1:] - smooth
    for axis, name in enumerate(("forward", "sideways", "up")):
        row[f"vibration_{name}"] = float(fast[settled[-len(fast):], axis].std())
    return row


def check_inputs(drive):
    """Errors of the slope estimate while moving, and of the GPS error sizes."""
    truth, imu, gps, start, _, _, sizes = frozen_test.prepare(
        drive, frozen_stage.XSENS_GYRO_LIMIT, False)
    _, ref = hong_kong.load_drive(drive)
    true = drives.GRAVITY * np.sin(ref["pitch"])
    moving = np.hypot(ref["vx"], ref["vy"]) > drives.MOVING_SPEED
    row = {"drive": drive, "no_correction_95": float(
        np.percentile(np.abs(true[moving] - np.median(true[moving])), 95))}
    for name, with_true_stops in (("detector", False), ("true_stops", True)):
        estimate = gravity(drive, with_true_stops)[::round(1 / drives.IMU_DT)]
        error = (estimate - true)[moving]
        # A constant part is the accelerometer's bias, which the filter estimates.
        row[f"slope_error_95_{name}"] = float(
            np.percentile(np.abs(error - np.median(error)), 95))
    # The last estimate again, leaving out the drive up to 5 s after the first stop.
    first = ref["time"][np.argmax(np.hypot(ref["vx"], ref["vy"]) < drives.STOPPED_SPEED)]
    error = (estimate - true)[moving & (ref["time"] > first + 5.0)]
    row["slope_error_95_true_after_first"] = float(
        np.percentile(np.abs(error - np.median(error)), 95))
    fix = np.rint(gps["time"] / ekf.DT).astype(int)
    error = np.hypot(gps["x"] - truth["x"][fix], gps["y"] - truth["y"][fix])
    # For a right size, error^2 / size^2 is chi-square with 2 degrees of freedom.
    for name, size in (("nominal", ekf.GPS_STD), ("fitted", sizes)):
        row[f"gps_inside_95_{name}"] = float(
            np.mean((error / size) ** 2 <= baseline.CHI2_95_2D))
    # No filter at all: keep each fix until the next one, judged at the same moments.
    k = baseline.judged_steps(imu["time"], start, hong_kong.REFERENCE_DT)
    last = np.searchsorted(gps["time"], imu["time"][k] + 1e-6, side="right") - 1
    held = np.hypot(gps["x"][last] - truth["x"][k], gps["y"][last] - truth["y"][k])
    row["held_gps_median_m"] = float(np.median(held))
    row["held_gps_95_m"] = float(np.percentile(held, 95))
    return row


def main():
    print("STAGE 8.12: WHY THE BEST SET FAILED ON HONG KONG (after the fact)")
    tasks = [(drive, mode, name) for drive in reversed(hong_kong.DRIVES)
             for mode in ekf.MODES for name in VARIANTS]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        detector = pool.map(check_detector, (*hong_kong.DRIVES, *drives.DRIVES))
        inputs = pool.map(check_inputs, hong_kong.DRIVES)
        rows = list(pool.map(run_task, tasks, chunksize=3))
        detector, inputs = list(detector), list(inputs)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: (hong_kong.DRIVES.index(r["drive"]),
                             ekf.MODES.index(r["mode"])))
    for name, table in (("runs", rows), ("detector", detector), ("inputs", inputs)):
        baseline.write_csv(OUTPUT_DIR / f"{name}.csv", table)

    for table in (detector, inputs):
        print()
        for key in list(table[0])[1:]:
            print(f"{key:<34}" + "".join(f"{r[key]:>9.3f}" for r in table))
        print(f"{'':<34}" + "".join(f"{r['drive'].replace('/run', ''):>9}" for r in table))
    find = {(r["drive"], r["mode"], r["variant"]): r for r in rows}
    for mode in ekf.MODES:
        print(f"\n{mode}: 95% error / median error (m), and heading error (deg)")
        for name in VARIANTS:
            picked = [find[drive, mode, name] for drive in hong_kong.DRIVES]
            mean = np.exp(np.mean(np.log([r["error_95_m"] for r in picked])))
            print(f"{name:<32}{mean:>8.1f} |" + "".join(
                f"{r['error_95_m']:>9.1f} /{r['error_median_m']:>7.2f}"
                f" {r['heading_error_median_deg']:>5.1f}" for r in picked))
    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
