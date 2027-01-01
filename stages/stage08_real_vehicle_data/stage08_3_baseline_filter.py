"""
SENSOR FUSION LEARNING
STAGE 8.3: THE STAGE 7 FILTER ON REAL DRIVES, UNCHANGED

Runs the standard, adaptive and robust EKF on all six drives, with every noise
value and gate exactly as in simulation. The aim is an honest baseline: which
assumptions break first on real data?

Each run is done with two starts:
- default: 5 m/s heading east, as the filter has always assumed;
- known: the true starting speed and heading, taken from the reference. A real
  system would need its own way to find these.

What it showed:
- Adaptive mode locks out good GPS on every drive and gets lost.
- Robust mode has the lowest median error on every drive, but only because it
  bridges the time between fixes. At the fix times it is no better than raw GPS.
- Parked cars are a problem the simulation never had. With no motion, heading
  cannot be observed, and the filter turns it to follow GPS jitter.

The comparison is the raw GPS of Stage 8.2. "Held" GPS keeps the last fix until
the next one, which is what a user without a filter would see.

With --causes the script instead replaces one real effect at a time by its
simulated version, to see which one does the damage:
- ideal GPS: independent 2 m noise around the reference, at the same fix times;
- level road: gravity removed from the accelerometer using the reference pitch.
Both use the reference, so they explain the errors; they are not a remedy.

Outputs in results/stage08/baseline_filter/: summary.csv, baseline_filter.png,
and causes.csv
"""

from concurrent.futures import ProcessPoolExecutor
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
sys.path.insert(0, str(HERE.parent / "stage07_vehicle_sensor_fusion"))

from ekf_math import wrap_angle
from paths import RESULTS
import stage07_3_ekf as ekf
import stage08_1_data_check as drives
import stage08_2_gps_positions as gps_stage

# -------------------- CONFIGURATION --------------------

STARTS = ("default", "known")
CAUSES = ("as recorded", "level road", "ideal GPS", "both")
WORKERS = 6
BAD_FIX_M = 10.0    # GPS errors above this count as bad fixes
CHI2_95_2D = 5.991
OUTPUT_DIR = RESULTS / "stage08" / "baseline_filter"


# -------------------- DATA --------------------

def filter_inputs(drive):
    """A drive of Stage 8.1 in the form run_filter expects."""
    imu, ref = drives.load_drive(drive)
    return align(imu, ref, gps_stage.load_fixes(drive))


def align(imu, ref, fixes):
    """
    Recordings in the form run_filter expects, starting at the first GPS fix.

    The reference is interpolated to the IMU's 100 Hz; errors are only ever
    judged at its original points.
    """
    first = round(fixes["time_s"][0] / drives.IMU_DT)
    time = imu["time"][first:]
    start = time[0]
    truth = {key: np.interp(time, ref["time"], ref[key]) for key in ("x", "y")}
    truth["heading"] = wrap_angle(
        np.interp(time, ref["time"], np.unwrap(ref["heading"])))
    truth["pitch"] = np.interp(time, ref["time"], ref["pitch"])
    truth["velocity"] = np.interp(
        time, ref["time"], np.hypot(ref["vx"], ref["vy"]))
    return (
        truth,
        {"time": time - start, "accel_x": imu["accel"][first:, 0],
         "gyro_z": imu["gyro"][first:, 2]},
        {"time": fixes["time_s"] - start, "x": fixes["x_m"], "y": fixes["y_m"]},
        start,
    )


# -------------------- EVALUATION --------------------

def error_summary(error):
    return {
        "error_median_m": float(np.median(error)),
        "error_95_m": float(np.percentile(error, 95)),
        "error_rmse_m": float(np.sqrt(np.mean(error**2))),
        "error_max_m": float(np.max(error)),
        "over_30m_fraction": float(np.mean(error > 30)),
    }


def judged_steps(time, start, dt=drives.REFERENCE_DT):
    """Filter steps that fall on the points of a reference sampled every dt."""
    k = np.rint((time + start) / drives.IMU_DT).astype(int)
    return np.flatnonzero(k % round(dt / drives.IMU_DT) == 0)


def replace_effects(cause, drive, truth, imu, gps):
    """Swap real effects for the idealised ones of the simulation."""
    if cause in ("level road", "both"):
        gravity = drives.GRAVITY * np.sin(truth["pitch"])
        imu = {**imu, "accel_x": imu["accel_x"] - gravity}
    if cause in ("ideal GPS", "both"):
        rng = np.random.default_rng(drives.DRIVES.index(drive))
        fix = np.rint(gps["time"] / ekf.DT).astype(int)
        noise = rng.normal(0.0, ekf.GPS_STD, (2, len(fix)))
        gps = {**gps, "x": truth["x"][fix] + noise[0],
               "y": truth["y"][fix] + noise[1]}
    return imu, gps


def run_task(task):
    drive, mode, start_kind, cause = task
    truth, imu, gps, start = filter_inputs(drive)
    imu, gps = replace_effects(cause, drive, truth, imu, gps)
    if start_kind == "known":
        motion = (truth["velocity"][0], truth["heading"][0])
        result = ekf.run_filter(truth, imu, gps, mode, motion)
    else:
        result = ekf.run_filter(truth, imu, gps, mode)
    row, history = evaluate(truth, imu, gps, start, result)
    return {"drive": drive, "mode": mode, "start": start_kind, **row}, history


def evaluate(truth, imu, gps, start, result, dt=drives.REFERENCE_DT):
    """Error figures of one run, and its (time, heading error, speed)."""
    k = judged_steps(imu["time"], start, dt)
    offset = result["position_error"][k]
    error = np.hypot(offset[:, 0], offset[:, 1])
    P = result["covariances"][k][:, :2, :2]
    nees = np.sum(offset * np.linalg.solve(P, offset[:, :, None])[:, :, 0], axis=1)
    speed = truth["velocity"][k]
    moving = speed > drives.MOVING_SPEED
    heading_error = np.degrees(np.abs(wrap_angle(
        result["states"][k, 3] - truth["heading"][k])))

    # Heading error as the car comes to rest and just before it drives off.
    parked = [(a, b) for a, b in drives.stops(speed, dt)
              if np.any(speed[:a] > drives.MOVING_SPEED)]

    fix = np.rint(gps["time"] / ekf.DT).astype(int)
    gps_error = np.hypot(gps["x"] - truth["x"][fix], gps["y"] - truth["y"][fix])
    bad = gps_error > BAD_FIX_M
    bad[0] = False  # The first fix starts the filter and is never judged.
    good = ~bad
    good[0] = False
    used = result["gps_accepted"][fix]
    row = {
        **error_summary(error),
        "error_at_fixes_median_m": float(np.median(np.hypot(
            *result["position_error"][fix].T))),
        "heading_error_median_deg": float(np.median(heading_error[moving])),
        "heading_error_stopping_deg": float(np.median(
            [heading_error[a] for a, _ in parked])),
        "heading_error_leaving_deg": float(np.median(
            [heading_error[b] for _, b in parked])),
        "bad_fixes_used": float(np.mean(used[bad])) if bad.any() else None,
        "good_fixes_unused": float(np.mean(~used[good])),
        "restarts": int(np.sum(result["gps_restart"])),
        "inside_own_95": float(np.mean(nees <= CHI2_95_2D)),
    }
    return row, (imu["time"][k] + start, heading_error, speed)


def held_gps(drive):
    """Error of simply keeping the last fix, at the same 5 Hz points."""
    truth, imu, gps, start = filter_inputs(drive)
    k = judged_steps(imu["time"], start)
    last = np.searchsorted(gps["time"], imu["time"][k] + 1e-6, side="right") - 1
    error = np.hypot(gps["x"][last] - truth["x"][k], gps["y"][last] - truth["y"][k])
    fix = np.rint(gps["time"] / ekf.DT).astype(int)
    at_fixes = np.hypot(gps["x"] - truth["x"][fix], gps["y"] - truth["y"][fix])
    row = {"drive": drive, "mode": "held GPS", "start": "-", **error_summary(error),
           "error_at_fixes_median_m": float(np.median(at_fixes))}
    return row


def plot(rows, history, path):
    """Error of each mode per drive, and heading during a long stop."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#0b0b0b", "#52514e"
    styles = {"held GPS": ("#8a8984", "|"), "standard": ("#1baf7a", "s"),
              "adaptive": ("#2a78d6", "o"), "robust": ("#eb6834", "D")}
    fig, (errors, heading) = plt.subplots(
        1, 2, figsize=(14, 5.6), layout="constrained", facecolor="#fcfcfb")

    for shift, (mode, (color, marker)) in zip((-0.3, -0.1, 0.1, 0.3), styles.items()):
        values = [next(r["error_median_m"] for r in rows
                       if r["drive"] == drive and r["mode"] == mode
                       and r["start"] in ("-", "known")) for drive in drives.DRIVES]
        label = "Raw GPS, last fix held" if mode == "held GPS" else f"{mode.title()} EKF"
        errors.plot(values, np.arange(len(values)) + shift, linestyle="none",
                    marker=marker, markersize=13 if marker == "|" else 8,
                    markeredgewidth=3 if marker == "|" else 0, color=color,
                    label=label)
    errors.set_yticks(range(len(drives.DRIVES)),
                      [d.replace("/run", " ").title() for d in drives.DRIVES])
    errors.invert_yaxis()
    errors.set_xscale("log")
    errors.set_xlim(1, 300)
    errors.set_xticks([1, 3, 10, 30, 100, 300], ["1", "3", "10", "30", "100", "300"])
    errors.minorticks_off()
    errors.set_xlabel("Median position error (m, log scale)", color=muted)
    errors.set_title("Adaptive mode gets lost on real drives", loc="left", color=ink)
    fig.legend(loc="outside lower left", ncols=4, frameon=False, labelcolor=ink)

    # The longest stop after the car has first moved.
    time, heading_error, speed = history
    a, b = max(((a, b) for a, b in drives.stops(speed)
                if np.any(speed[:a] > drives.MOVING_SPEED)), key=lambda s: s[1] - s[0])
    shown = slice(max(0, a - 150), b + 150)
    heading.axvspan(time[a], time[b], color="#e9e8e2", linewidth=0)
    heading.plot(time[shown], heading_error[shown], color=styles["robust"][0],
                 linewidth=2)
    heading.set_ylim(0, 180)
    heading.set_yticks(range(0, 181, 45))
    heading.margins(x=0)
    heading.annotate("Car parked", (0.5 * (time[a] + time[b]), 172), ha="center",
                     va="top", color=ink, fontsize=10)
    heading.set_xlabel("Time (s)", color=muted)
    heading.set_ylabel("Heading error (degrees)", color=muted)
    heading.set_title("Heading during a long stop (Nagoya 1, robust EKF)",
                      loc="left", color=ink)
    for ax, axis in ((errors, "x"), (heading, "y")):
        ax.set_facecolor("#fcfcfb")
        ax.set_axisbelow(True)
        ax.grid(True, axis=axis, color="#d9d8d1", linewidth=0.8)
        ax.tick_params(colors=muted, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_all(tasks):
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        return dict(zip(tasks, pool.map(run_task, tasks)))


def find_causes():
    print("STAGE 8.3: WHAT CAUSES THE ERRORS?")
    tasks = [(drive, mode, "known", cause) for drive in reversed(drives.DRIVES)
             for cause in CAUSES for mode in ekf.MODES]
    output = run_all(tasks)
    rows = [{"cause": cause, **output[drive, mode, "known", cause][0]}
            for drive in drives.DRIVES for cause in CAUSES for mode in ekf.MODES]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT_DIR / "causes.csv", rows)
    print("Median / 95% error in metres, and time inside the filter's own 95% bound")
    for mode in ekf.MODES:
        print(f"\n{mode.upper():<14}" + "".join(f"{c:>24}" for c in CAUSES))
        for drive in drives.DRIVES:
            cells = [output[drive, mode, "known", cause][0] for cause in CAUSES]
            print(f"{drive:<14}" + "".join(
                f"{c['error_median_m']:>9.2f} /{c['error_95_m']:>7.1f}"
                f"{c['inside_own_95']:>6.0%}" for c in cells))


def write_csv(path, rows):
    fields = max((list(row) for row in rows), key=len)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


def main():
    if "--causes" in sys.argv[1:]:
        find_causes()
        return
    print("STAGE 8.3: UNCHANGED FILTER ON REAL DRIVES")
    tasks = [(drive, mode, start, "as recorded")
             for drive in reversed(drives.DRIVES)
             for start in STARTS for mode in ekf.MODES]
    output = run_all(tasks)
    rows, histories = [], {}
    for drive in drives.DRIVES:
        rows.append(held_gps(drive))
        for start in STARTS:
            for mode in ekf.MODES:
                row, histories[drive, mode, start] = output[
                    drive, mode, start, "as recorded"]
                rows.append(row)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT_DIR / "summary.csv", rows)

    print(f"{'Drive':<13}{'Mode':<10}{'Start':<9}{'Median':>8}{'95%':>8}{'RMSE':>8}"
          f"{'Max':>8}{'>30m':>7}{'AtFix':>7}{'Head':>7}{'Stop':>6}{'Leave':>6}{'BadUse':>8}"
          f"{'GoodUn':>8}{'Rst':>5}{'Own95':>7}")
    for r in rows:
        line = (f"{r['drive']:<13}{r['mode']:<10}{r['start']:<9}"
                f"{r['error_median_m']:8.2f}{r['error_95_m']:8.1f}"
                f"{r['error_rmse_m']:8.1f}{r['error_max_m']:8.0f}"
                f"{r['over_30m_fraction']:7.1%}{r['error_at_fixes_median_m']:7.2f}")
        if "restarts" in r:
            line += (f"{r['heading_error_median_deg']:7.1f}"
                     f"{r['heading_error_stopping_deg']:6.1f}"
                     f"{r['heading_error_leaving_deg']:6.1f}"
                     f"{r['bad_fixes_used']:8.0%}"
                     f"{r['good_fixes_unused']:8.0%}{r['restarts']:5d}"
                     f"{r['inside_own_95']:7.0%}")
        print(line)
    plot(rows, histories["nagoya/run1", "robust", "known"],
         OUTPUT_DIR / "baseline_filter.png")
    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
