"""
SENSOR FUSION LEARNING
STAGE 8.11: THE FROZEN TEST ON HONG KONG

Runs all 32 combinations of the five fixes in all three modes on three drives that
played no part in any choice, 288 runs. Then it answers the five questions of
docs/hong_kong_test_rules.md with the verdicts defined there, including the changes
listed at its end. This file was written and committed before the first run.

Only what describes the IMU differs from Stage 8.8: its datasheet noise and the
stop detector's limit, both from Stage 8.9. Two sets of extra runs of the best set
get no verdict: with the old limit, and on Harsh-Urban-1 with the 7.5 minutes of IMU
data from before its reference, so that the slope fix has seen stops at the start.

Run stage08_10_hong_kong_data.py first. --analyse repeats only the analysis.

Outputs in results/stage08/hong_kong/: runs.csv, old_limit.csv, lead_in.csv,
detector.csv, verdicts.csv
"""

from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import sys

import numpy as np

import stage08_1_data_check as drives
import stage08_3_baseline_filter as baseline
import stage08_4_parked_heading as parked_stage
import stage08_5_gps_quality as quality_stage
import stage08_7_slope as slope_stage
import stage08_8_separate_causes as causes_stage
import stage08_9_frozen_settings as frozen_stage
import stage08_10_hong_kong_data as hong_kong
import stage07_3_ekf as ekf

# -------------------- CONFIGURATION --------------------

NO_FIXES, BEST_SET = frozen_stage.SETS["no fixes"], frozen_stage.BEST_SET
ALL_FIXES = (1,) * len(causes_stage.FIXES)  # The best set plus accel_noise
SMALLEST_GAIN = 0.90       # Questions 1 and 2: at least 10% lower on average
LARGEST_LINK = 1.25        # Question 4, robust mode
WELL_CALIBRATED = 0.90     # Question 5
JUDGED_MODES = ("standard", "robust")
WORKERS = 8
OUTPUT_DIR = hong_kong.OUTPUT_DIR


# -------------------- FILTER RUNS --------------------

@lru_cache(maxsize=2)
def prepare(drive, gyro_limit, lead_in):
    """Everything about a drive that does not depend on the combination."""
    full, ref = hong_kong.load_drive(drive)
    fixes = hong_kong.load_fixes(drive)
    truth, imu, gps, start = baseline.align(full, ref, fixes)
    n = len(imu["time"])
    if lead_in:  # Only the stop detector and the slope estimate see it.
        full, _ = hong_kong.load_drive(drive, lead_in=True)
    parked = parked_stage.detect_parked(full["accel"], full["gyro"], gyro_limit)
    gravity = slope_stage.gravity_in_car(full["accel"], full["gyro"], parked)[-n:, 0]
    sizes = quality_stage.predicted_std(fixes, frozen_stage.GPS_ERROR_MODEL)
    return truth, imu, gps, start, parked[-n:], gravity, sizes


def run_task(task):
    drive, mode, combination, gyro_limit, *lead_in = task
    on = dict(zip(causes_stage.FIXES, combination))
    truth, imu, gps, start, parked, gravity, sizes = prepare(
        drive, gyro_limit, bool(lead_in))
    if on["slope"]:
        imu = {**imu, "accel_x": imu["accel_x"] - gravity}
    result = ekf.run_filter(
        truth, imu, gps, mode, (truth["velocity"][0], truth["heading"][0]),
        parked if on["parked_hold"] else None, sizes if on["gps_quality"] else None,
        causes_stage.imu_noise(on["gyro_noise"], on["accel_noise"], frozen_stage.XSENS))
    row, _ = baseline.evaluate(truth, imu, gps, start, result, hong_kong.REFERENCE_DT)
    return {"drive": drive, "mode": mode, **on, **row}


def check_detector(drive):
    """Share of stopped time found and of moving time called parked."""
    imu, ref = hong_kong.load_drive(drive)
    true_speed = np.hypot(ref["vx"], ref["vy"])
    speed = np.interp(imu["time"], ref["time"], true_speed)
    row = {"drive": drive, "long_stops": len(drives.stops(true_speed,
                                                          hong_kong.REFERENCE_DT))}
    for name, limit in (("old_limit", parked_stage.GYRO_LIMIT),
                        ("adapted_limit", frozen_stage.XSENS_GYRO_LIMIT)):
        parked = parked_stage.detect_parked(imu["accel"], imu["gyro"], limit)
        row[f"found_{name}"] = float(np.mean(parked[speed < drives.STOPPED_SPEED]))
        row[f"false_{name}"] = float(np.mean(parked[speed > 0.5]))
    return row


def load_runs(path):
    text = ("drive", "mode")
    with path.open(newline="", encoding="utf-8") as file:
        return [{key: value if key in text
                 else int(value) if key in causes_stage.FIXES
                 else float(value or "nan") for key, value in row.items()}
                for row in csv.DictReader(file)]


# -------------------- VERDICTS --------------------

def verdict(change, smallest_gain=1.0):
    """
    The rules' table. `change` is one log ratio per drive, negative as expected.

    With two drives the best possible verdict is "partly confirmed", and with one
    there is none.
    """
    change = np.asarray(change, dtype=float)
    agree, mean = int(np.sum(change < 0)), float(np.exp(change.mean()))
    if len(change) < 2:
        return "no verdict"
    if len(change) == 2:
        return "partly confirmed" if agree == 2 else "not confirmed"
    if agree == len(change):
        return "confirmed" if mean <= smallest_gain else "partly confirmed"
    if agree == len(change) - 1 and mean < 1.0:
        return "partly confirmed"
    return "not confirmed"


def answer(rows, names=hong_kong.DRIVES):
    """One row per question and mode, with the numbers behind each verdict."""
    answers = []

    def add(question, mode, change, result):
        answers.append({
            "question": question, "mode": mode, "verdict": result,
            "average": float(np.exp(np.mean(change))),
            **{name: float(np.exp(c)) for name, c in zip(names, change)}})

    for mode in ("robust", "standard"):
        table = causes_stage.log_errors(rows, mode, "error_95_m", names)
        at = lambda fixes: table[(slice(None), *fixes)]
        gain = at(BEST_SET) - at(NO_FIXES)
        add("1" if mode == "robust" else "2", mode, gain, verdict(gain, SMALLEST_GAIN))
        harm = at(ALL_FIXES) - at(BEST_SET)
        add("3", mode, harm, verdict(-harm))

        # How much the slope fix gains from the accelerometer's datasheet noise,
        # averaged over the other three fixes. Below 1: it helps more with it.
        link = (causes_stage.effect(table, "slope", accel_noise=1)
                - causes_stage.effect(table, "slope", accel_noise=0))
        if mode == "standard":
            result = verdict(link)
        elif len(names) < 2:
            result = "no verdict"
        else:
            small = abs(link.mean()) < np.log(LARGEST_LINK)
            result = "confirmed" if small else "not confirmed"
            if small and len(names) == 2:
                result = "partly confirmed"
        add("4", mode, link, result)

        inside = [next(r["inside_own_95"] for r in rows if r["drive"] == name
                       and r["mode"] == mode and tuple(
                           r[f] for f in causes_stage.FIXES) == BEST_SET)
                  for name in names]
        answers.append({
            "question": "5", "mode": mode,
            "verdict": "no verdict" if len(names) < 2 else
                       "confirmed" if max(inside) < WELL_CALIBRATED else "not confirmed",
            "average": float(np.mean(inside)), **dict(zip(names, inside))})
    return sorted(answers, key=lambda a: a["question"])


# -------------------- OUTPUT --------------------

QUESTIONS = {
    "1": "Best set against no fixes: 95% error ratio",
    "2": "Best set against no fixes: 95% error ratio",
    "3": "Adding the accelerometer's datasheet noise: 95% error ratio",
    "4": "Slope fix, datasheet against simulated accelerometer noise: ratio of ratios",
    "5": "Share of time inside the filter's own 95% bound",
}


def main():
    print("STAGE 8.11: THE FROZEN TEST ON HONG KONG")
    if "--analyse" not in sys.argv:
        tasks = [(drive, mode, combination, frozen_stage.XSENS_GYRO_LIMIT)
                 for drive in reversed(hong_kong.DRIVES) for mode in ekf.MODES
                 for combination in causes_stage.COMBINATIONS]
        old = [(drive, mode, BEST_SET, parked_stage.GYRO_LIMIT)
               for drive in hong_kong.DRIVES for mode in ekf.MODES]
        early = [("harsh", mode, BEST_SET, frozen_stage.XSENS_GYRO_LIMIT, "lead-in")
                 for mode in ekf.MODES]
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            rows = list(pool.map(run_task, tasks, chunksize=8))
            old_rows, early_rows = (list(pool.map(run_task, t)) for t in (old, early))
            checks = list(pool.map(check_detector, hong_kong.DRIVES))
        rows.sort(key=lambda r: (hong_kong.DRIVES.index(r["drive"]),
                                 ekf.MODES.index(r["mode"])))
        for name, table in (("runs", rows), ("old_limit", old_rows),
                            ("lead_in", early_rows), ("detector", checks)):
            baseline.write_csv(OUTPUT_DIR / f"{name}.csv", table)
    rows = load_runs(OUTPUT_DIR / "runs.csv")
    answers = answer(rows)
    baseline.write_csv(OUTPUT_DIR / "verdicts.csv", answers)

    header = "".join(f"{name:>10}" for name in ("average", *hong_kong.DRIVES))
    for number, text in QUESTIONS.items():
        print(f"\n{number}. {text}\n{'':<12}{header}")
        for a in answers:
            if a["question"] == number:
                print(f"   {a['mode']:<9}" + "".join(
                    f"{a[name]:>10.2f}" for name in ("average", *hong_kong.DRIVES))
                    + f"   {a['verdict']}")

    print("\n95% error / median error (m), no fixes -> best set")
    pick = lambda drive, mode, fixes: next(
        r for r in rows if r["drive"] == drive and r["mode"] == mode
        and tuple(r[f] for f in causes_stage.FIXES) == fixes)
    for mode in ekf.MODES:
        print(f"{mode:<10}" + "".join(
            "   {}: {:.1f}/{:.2f} -> {:.1f}/{:.2f}".format(drive, *(
                pick(drive, mode, fixes)[key] for fixes in (NO_FIXES, BEST_SET)
                for key in ("error_95_m", "error_median_m")))
            for drive in hong_kong.DRIVES))
    for name, text in (("old_limit", "the old detector limit"),
                       ("lead_in", "7.5 minutes of earlier IMU data")):
        print(f"\nBest set with {text}, 95% / median error (m), no verdict")
        for r in load_runs(OUTPUT_DIR / f"{name}.csv"):
            print(f"   {r['drive']:<8}{r['mode']:<10}"
                  f"{r['error_95_m']:>8.1f} / {r['error_median_m']:.2f}")
    print("\nBest combination of the 32, by geometric mean of the 95% error")
    for mode in ekf.MODES:
        table = causes_stage.log_errors(rows, mode, "error_95_m", hong_kong.DRIVES)
        mean = table.mean(axis=0)
        order = sorted(causes_stage.COMBINATIONS, key=lambda c: mean[c])
        names = [f for f, on in zip(causes_stage.FIXES, order[0]) if on]
        lost = sum(pick(d, mode, BEST_SET)["error_95_m"] > causes_stage.LOST_M
                   for d in hong_kong.DRIVES)
        print(f"{mode:<10}{np.exp(mean[order[0]]):7.1f} m  {' + '.join(names) or 'none'}"
              f"   (best set: rank {order.index(BEST_SET) + 1},"
              f" {np.exp(mean[BEST_SET]):.1f} m, lost on {lost})")
    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
