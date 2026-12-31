"""
SENSOR FUSION LEARNING
STAGE 8.5: TRUST EACH GPS FIX BY ITS SATELLITE QUALITY

Until now the filter assumed a 2 m error for every fix. Stage 8.2 showed that
real errors range from 1 m to over 200 m, depending on the view of the sky. Here
each fix gets its own error size, predicted from two numbers a receiver knows
without any reference:
- satellites used: more of them average out errors and expose bad signals;
- satellites excluded: bad signals found suggest that others were missed.

The size is an exponential function of the two, fitted so that a chosen share
of the errors falls inside the matching bound. The fit uses the first drive of
each city only. The other four drives are the fair test of it.

Three variants are compared:
- same 2 m: Stage 8.4 as it was;
- same larger size: one size for all fixes, fitted to the same share of errors.
  It shows how much comes from merely trusting GPS less;
- by satellites: the model above.

What it showed on the four test drives:
- On average, large errors shrink in all three modes. One larger size for all
  fixes does not achieve this.
- Robust mode's median error does not improve; on Nagoya 2 and 3 it is worse.
- The model is too sure of itself in Tokyo with many satellites. Errors there
  share an offset of about 2 m, which the number of satellites cannot reveal.
  It is left as it is: correcting it now would mean fitting to the test drives.

The IMU noise, the gates and the parked-car hold of Stage 8.4 are unchanged.

Outputs in results/stage08/gps_quality/: model.csv, calibration.csv,
summary.csv, gps_quality.png
"""

from concurrent.futures import ProcessPoolExecutor
import sys

import numpy as np

import stage08_1_data_check as drives
import stage08_2_gps_positions as gps_stage
import stage08_3_baseline_filter as baseline
import stage08_4_parked_heading as parked_stage
from paths import RESULTS
import stage07_3_ekf as ekf

# -------------------- CONFIGURATION --------------------

TUNING_DRIVES = parked_stage.TUNING_DRIVES
# Share of errors the fitted bound should contain. 68, 80 and 95% were tried on
# the tuning drives; 80% gave robust mode the lowest RMSE there.
COVERAGE = 0.80
MOST_SATELLITES = 12   # More than this no longer reduces the error
MOST_EXCLUDED = 3
STD_RANGE = (1.0, 50.0)  # m
VARIANTS = ("same 2 m", "same larger size", "by satellites")
WORKERS = 8
OUTPUT_DIR = RESULTS / "stage08" / "gps_quality"


# -------------------- ERROR MODEL --------------------

def features(fixes):
    return np.column_stack((
        np.ones(len(fixes["satellites"])),
        np.minimum(fixes["satellites"], MOST_SATELLITES),
        np.minimum(fixes["excluded"], MOST_EXCLUDED),
    ))


def horizontal_errors(drive, fixes):
    table = np.column_stack([fixes[name] for name in gps_stage.FIELDS])
    return np.hypot(*gps_stage.errors(drive, table)[:, :2].T)


def fit_error_model(names=TUNING_DRIVES, coverage=COVERAGE):
    """
    Coefficients of log(error size per axis).

    Quantile regression: unlike least squares, it aims at a bound that holds for
    the chosen share of the fixes, and single huge errors do not dominate it.
    """
    # Imported here, so that the ROS 2 node (Stage 9) runs without SciPy.
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, eye, hstack

    loaded = {name: gps_stage.load_fixes(name) for name in names}
    A = np.vstack([features(fixes) for fixes in loaded.values()])
    # For a 2D Gaussian error, this many sigma contain the chosen share.
    sigmas = np.sqrt(-2.0 * np.log(1.0 - coverage))
    errors = np.concatenate(
        [horizontal_errors(name, fixes) for name, fixes in loaded.items()])
    b = np.log(errors / sigmas)
    n, m = A.shape
    # Minimise coverage * (error above bound) + (1 - coverage) * (below bound).
    cost = np.concatenate((np.zeros(m), np.full(n, coverage),
                           np.full(n, 1.0 - coverage)))
    solution = linprog(
        cost, A_eq=hstack((csr_matrix(A), eye(n), -eye(n))).tocsc(), b_eq=b,
        bounds=[(None, None)] * m + [(0, None)] * (2 * n), method="highs")
    return solution.x[:m]


def predicted_std(fixes, model):
    return np.clip(np.exp(features(fixes) @ model), *STD_RANGE)


def fix_sizes(variant, fixes, model, common_std):
    if variant == "by satellites":
        return predicted_std(fixes, model)
    size = ekf.GPS_STD if variant == "same 2 m" else common_std
    return np.full(len(fixes["satellites"]), size)


def fit_common_std():
    """The single size that covers the same share of the tuning errors."""
    errors = np.concatenate([horizontal_errors(name, gps_stage.load_fixes(name))
                             for name in TUNING_DRIVES])
    return float(np.quantile(errors, COVERAGE) / np.sqrt(-2.0 * np.log(1.0 - COVERAGE)))


def calibration(drive, model, common_std):
    """Share of the errors inside the 80% bound that each variant claims."""
    fixes = gps_stage.load_fixes(drive)
    error = horizontal_errors(drive, fixes)
    bound = np.sqrt(-2.0 * np.log(1.0 - COVERAGE))
    return {"drive": drive, "used_for_tuning": drive in TUNING_DRIVES,
            **{variant: float(np.mean(
                error <= bound * fix_sizes(variant, fixes, model, common_std)))
               for variant in VARIANTS}}


# -------------------- FILTER RUNS --------------------

def run_task(task):
    drive, mode, variant, model, common_std = task
    truth, imu, gps, start = baseline.filter_inputs(drive)
    full, _ = drives.load_drive(drive)
    parked = parked_stage.detect_parked(full["accel"], full["gyro"])
    sizes = fix_sizes(variant, gps_stage.load_fixes(drive), model, common_std)
    result = ekf.run_filter(
        truth, imu, gps, mode, (truth["velocity"][0], truth["heading"][0]),
        parked[-len(imu["time"]):], sizes)
    row, _ = baseline.evaluate(truth, imu, gps, start, result)
    return {"drive": drive, "used_for_tuning": drive in TUNING_DRIVES,
            "mode": mode, "variant": variant, **row}


# -------------------- OUTPUT --------------------

def plot(rows, model, path):
    """The error model against real errors, and the filter's large errors."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#0b0b0b", "#52514e"
    blue, orange, gray = "#2a78d6", "#eb6834", "#8a8984"
    fig, (sizes, tails) = plt.subplots(
        1, 2, figsize=(14, 5.8), layout="constrained", facecolor="#fcfcfb")

    count = np.arange(4, 16)
    bound = np.sqrt(-2.0 * np.log(1.0 - COVERAGE))
    size = predicted_std({"satellites": count, "excluded": 0 * count}, model)
    sizes.plot(count, bound * size, color=ink, linewidth=2,
               label="Predicted from the tuning drives")
    for city, color, marker in (("nagoya", blue, "o"), ("tokyo", orange, "D")):
        names = [d for d in drives.DRIVES
                 if d.startswith(city) and d not in TUNING_DRIVES]
        loaded = [(gps_stage.load_fixes(name), name) for name in names]
        used = np.concatenate([f["satellites"] for f, _ in loaded])
        clean = np.concatenate([f["excluded"] for f, _ in loaded]) == 0
        error = np.concatenate([horizontal_errors(n, f) for f, n in loaded])
        groups = [(n, error[clean & (used == n)]) for n in count]
        points = [(n, np.quantile(e, COVERAGE)) for n, e in groups if len(e) >= 20]
        sizes.plot(*zip(*points), linestyle="none", marker=marker, markersize=8,
                   color=color, label=f"{city.title()} 2 and 3, measured")
    sizes.set_yscale("log")
    sizes.set_yticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    sizes.minorticks_off()
    sizes.set_xlabel("Satellites used (none excluded)", color=muted)
    sizes.set_ylabel("80% of errors are below (m, log scale)", color=muted)
    sizes.set_title("GPS error against satellites", loc="left", color=ink)
    sizes.legend(loc="upper right", frameon=False, labelcolor=ink)

    y = np.arange(len(drives.DRIVES))
    values = {variant: [next(
        r["error_95_m"] for r in rows if r["drive"] == drive
        and r["mode"] == "robust" and r["variant"] == variant)
        for drive in drives.DRIVES] for variant in VARIANTS}
    tails.hlines(y, values["same 2 m"], values["by satellites"], color="#c3c2b7",
                 linewidth=2, zorder=1)
    for variant, color, marker, label in (
            ("same 2 m", gray, "o", "Same 2 m for every fix"),
            ("by satellites", orange, "D", "Size by satellite quality")):
        tails.plot(values[variant], y, linestyle="none", marker=marker,
                   markersize=9, color=color, label=label)
    tails.set_yticks(y, [d.replace("/run", " ").title()
                         + (" (tuning)" if d in TUNING_DRIVES else "")
                         for d in drives.DRIVES])
    tails.set_ylim(len(y) - 0.5, -0.5)
    tails.set_xlim(0, 55)
    tails.set_xlabel("95% of position errors are below (m)", color=muted)
    tails.set_title("Large errors of the robust EKF", loc="left", color=ink)
    tails.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2,
                 frameon=False, labelcolor=ink)
    for ax, axis in ((sizes, "y"), (tails, "x")):
        ax.set_facecolor("#fcfcfb")
        ax.set_axisbelow(True)
        ax.grid(True, axis=axis, color="#d9d8d1", linewidth=0.8)
        ax.tick_params(colors=muted, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    print("STAGE 8.5: TRUST EACH GPS FIX BY ITS SATELLITE QUALITY")
    model, common_std = fit_error_model(), fit_common_std()
    tasks = [(drive, mode, variant, model, common_std)
             for drive in reversed(drives.DRIVES) for mode in ekf.MODES
             for variant in VARIANTS]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        output = {task[:3]: row for task, row in zip(tasks, pool.map(run_task, tasks))}
    rows = [output[drive, mode, variant] for drive in drives.DRIVES
            for mode in ekf.MODES for variant in VARIANTS]
    checks = [calibration(drive, model, common_std) for drive in drives.DRIVES]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    baseline.write_csv(OUTPUT_DIR / "model.csv", [{
        "constant": model[0], "per_satellite": model[1], "per_excluded": model[2],
        "common_std_m": common_std}])
    baseline.write_csv(OUTPUT_DIR / "calibration.csv", checks)
    baseline.write_csv(OUTPUT_DIR / "summary.csv", rows)
    plot(rows, model, OUTPUT_DIR / "gps_quality.png")

    print(f"\nOne size for all: {common_std:.2f} m. By satellites, none excluded: "
          + ", ".join(f"{n}: {np.exp(model @ [1, n, 0]):.1f} m"
                      for n in (4, 6, 8, 10, 12)))
    print(f"\nErrors inside the claimed {COVERAGE:.0%} bound")
    for check in checks:
        print(f"{check['drive']:<13}" + "".join(
            f"{variant}: {check[variant]:.0%}   " for variant in VARIANTS)
            + ("(tuning)" if check["used_for_tuning"] else ""))
    print(f"\n{'Drive':<13}{'Mode':<10}{'GPS error size':<18}{'Median':>8}{'95%':>8}"
          f"{'RMSE':>8}{'Max':>7}{'Head':>7}{'GoodUn':>8}{'Rst':>5}{'Own95':>7}")
    for r in rows:
        print(f"{r['drive']:<13}{r['mode']:<10}{r['variant']:<18}"
              f"{r['error_median_m']:8.2f}{r['error_95_m']:8.1f}"
              f"{r['error_rmse_m']:8.1f}{r['error_max_m']:7.0f}"
              f"{r['heading_error_median_deg']:7.1f}{r['good_fixes_unused']:8.0%}"
              f"{r['restarts']:5d}{r['inside_own_95']:7.0%}")
    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
