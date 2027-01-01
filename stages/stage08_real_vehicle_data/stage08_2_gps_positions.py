"""
SENSOR FUSION LEARNING
STAGE 8.2: GPS POSITIONS FROM RAW SATELLITE DATA

Computes one position per second for every drive with common/gnss.py, then
compares it with the reference trajectory. Nothing is filtered: each fix stands
alone, as it would come out of a basic receiver.

The reference follows the GPS antenna: at the start of every drive it agrees
with the receiver's own logged position to about 0.15 m, while the antenna sits
1.5 m from the IMU. So the two are compared directly.

What the filter needs to know from this stage:
- how large real errors are, against the 2 m assumed in Stages 1 to 7;
- whether one error is independent of the next, which a Kalman filter assumes;
- whether the solver's own uncertainty can be used as the filter's R.

Outputs:
    data/processed/ppc/<drive>_gps.csv        fixes, for the next stage
    results/stage08/gps_positions/            summary.csv, by_satellites.csv,
                                              gps_positions.png
"""

from concurrent.futures import ProcessPoolExecutor
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

import gnss
import stage08_1_data_check as drives
from paths import RESULTS, ROOT

# -------------------- CONFIGURATION --------------------

FIX_DIR = ROOT / "data" / "processed" / "ppc"
OUTPUT_DIR = RESULTS / "stage08" / "gps_positions"
WORKERS = 6
CHI2_95_2D = 5.991
FIELDS = ("time_s", "x_m", "y_m", "up_m", "std_x_m", "std_y_m", "cov_xy_m2",
          "satellites", "excluded", "hdop", "consistent")


# -------------------- SOLVING --------------------

def solve_drive(task):
    """All fixes of one drive, on the local plane of its reference."""
    drive, exclude = task
    _, ref = drives.load_drive(drive)
    folder = drives.DATA_DIR / drive
    return solve_file(folder / "rover.obs", *gnss.read_navigation(folder / "base.nav"),
                      ref, exclude)


def solve_file(path, ephemerides, ionosphere, ref, exclude=True, tolerance=1e-4):
    """Fixes from one observation file, one row per fix, and the epochs read."""
    # A deliberately rough start (10 km steps), so no reference leaks in.
    guess = np.round(ref["origin"], -4)

    fixes, epochs = [], 0
    for time, satellites in gnss.read_observations(path, tolerance=tolerance):
        epochs += 1
        fix = gnss.solve_position(
            time, satellites, ephemerides, ionosphere, guess, exclude)
        if fix is None:
            continue
        x, y, up = ref["rotation"] @ (fix["position"] - ref["origin"])
        P = fix["covariance_enu"]
        fixes.append((time - ref["start"], x, y, up, np.sqrt(P[0, 0]),
                      np.sqrt(P[1, 1]), P[0, 1], fix["satellites"],
                      fix["excluded"], fix["hdop"], fix["consistent"]))
    return np.array(fixes, dtype=float), epochs


def fix_path(drive):
    return FIX_DIR / f"{drive.replace('/', '_')}_gps.csv"


def load_fixes(drive):
    return read_fixes(fix_path(drive))


def read_fixes(path):
    """Saved fixes as a dictionary of columns."""
    return dict(zip(FIELDS, np.loadtxt(path, delimiter=",", skiprows=1).T))


def save_fixes(path, fixes):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, fixes, delimiter=",", comments="", header=",".join(FIELDS),
               fmt=["%.1f"] + ["%.3f"] * 6 + ["%d", "%d", "%.2f", "%d"])


# -------------------- EVALUATION --------------------

def errors(drive, fixes):
    """Fix minus reference (east, north, up) at the fix times."""
    _, ref = drives.load_drive(drive)
    k = np.rint(fixes[:, 0] / drives.REFERENCE_DT).astype(int)
    if not np.allclose(ref["time"][k], fixes[:, 0], atol=1e-3):
        raise ValueError(f"{drive}: GPS and reference times do not line up.")
    truth = np.column_stack((ref["x"], ref["y"], ref["up"]))[k]
    return fixes[:, 1:4] - truth


def similarity(error, time, lag):
    """Rank correlation of the east and north errors with those `lag` s later."""
    # Imported here, so that the ROS 2 node (Stage 9) runs without SciPy.
    from scipy.stats import spearmanr

    index = {round(t): i for i, t in enumerate(time)}
    pairs = [(i, index[round(t) + lag]) for i, t in enumerate(time)
             if round(t) + lag in index]
    a, b = np.array(pairs).T
    return float(np.mean([spearmanr(error[a, i], error[b, i])[0] for i in (0, 1)]))


def summarise(drive, fixes, epochs, plain):
    error = errors(drive, fixes)
    horizontal = np.hypot(error[:, 0], error[:, 1])
    plain_error = errors(drive, plain)
    x, y = error[:, 0], error[:, 1]
    sxx, syy, sxy = fixes[:, 4] ** 2, fixes[:, 5] ** 2, fixes[:, 6]
    # Squared error measured in the solver's own standard deviations.
    normalised = (syy * x**2 - 2 * sxy * x * y + sxx * y**2) / (sxx * syy - sxy**2)
    return {
        "drive": drive,
        "seconds": epochs,
        "fix_fraction": len(fixes) / epochs,
        "longest_gap_s": float(np.max(np.diff(fixes[:, 0]))) - 1.0,
        "satellites_median": float(np.median(fixes[:, 7])),
        "error_median_m": float(np.median(horizontal)),
        "error_68_m": float(np.percentile(horizontal, 68)),
        "error_95_m": float(np.percentile(horizontal, 95)),
        "error_max_m": float(np.max(horizontal)),
        "over_10m_fraction": float(np.mean(horizontal > 10)),
        "over_30m_fraction": float(np.mean(horizontal > 30)),
        "median_east_m": float(np.median(x)),
        "median_north_m": float(np.median(y)),
        "error_95_without_exclusion_m": float(np.percentile(
            np.hypot(plain_error[:, 0], plain_error[:, 1]), 95)),
        "similarity_1s": similarity(error, fixes[:, 0], 1),
        "similarity_10s": similarity(error, fixes[:, 0], 10),
        "similarity_60s": similarity(error, fixes[:, 0], 60),
        "inside_own_95": float(np.mean(normalised <= CHI2_95_2D)),
    }


def by_satellites(solutions):
    """
    Error against the number of satellites used, over all drives.

    This separates the solver from its surroundings: a mistake in the maths
    would spoil open-sky fixes too.
    """
    count = np.concatenate([fixes[:, 7] for fixes in solutions.values()])
    horizontal = np.concatenate([np.hypot(*errors(drive, fixes)[:, :2].T)
                                 for drive, fixes in solutions.items()])
    rows = []
    for low, high in ((4, 5), (6, 7), (8, 9), (10, 12), (13, 99)):
        error = horizontal[(count >= low) & (count <= high)]
        rows.append({
            "satellites": f"{low}+" if high == 99 else f"{low} to {high}",
            "fixes": len(error),
            "error_median_m": float(np.median(error)),
            "error_95_m": float(np.percentile(error, 95)),
            "over_10m_fraction": float(np.mean(error > 10)),
        })
    return rows


# -------------------- OUTPUT --------------------

def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(solutions, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#0b0b0b", "#52514e"
    colors = {"nagoya": "#2a78d6", "tokyo": "#eb6834"}
    styles = {"1": "-", "2": (0, (5, 2)), "3": (0, (1.5, 1.5))}
    fig, (spread, history) = plt.subplots(
        1, 2, figsize=(14, 5.6), layout="constrained", facecolor="#fcfcfb")

    for drive, fixes in solutions.items():
        city, run = drive.split("/run")
        horizontal = np.sort(np.hypot(*errors(drive, fixes)[:, :2].T))
        spread.plot(horizontal, 100 * np.arange(1, len(horizontal) + 1)
                    / len(horizontal), color=colors[city], linestyle=styles[run],
                    linewidth=2, label=f"{city.title()} {run}")
    rayleigh = np.geomspace(0.1, 300, 300)
    spread.plot(rayleigh, 100 * (1 - np.exp(-rayleigh**2 / 8)), color=ink,
                linewidth=1.5, label="Simulated in Stages 1 to 7")
    spread.set_xscale("log")
    spread.set_xlim(0.3, 300)
    spread.set_ylim(0, 100)
    spread.set_xticks([0.3, 1, 3, 10, 30, 100, 300],
                      ["0.3", "1", "3", "10", "30", "100", "300"])
    spread.minorticks_off()
    spread.set_xlabel("Horizontal error (m, log scale)", color=muted)
    spread.set_ylabel("Fixes with a smaller error (%)", color=muted)
    spread.set_title("Error size", loc="left", color=ink)
    fig.legend(loc="outside lower center", ncols=7, frameon=False, labelcolor=ink)

    # The five-minute stretch with the most fixes over 10 m.
    drive = "tokyo/run2"
    fixes = solutions[drive]
    horizontal = np.hypot(*errors(drive, fixes)[:, :2].T)
    time = fixes[:, 0]
    counts = [np.sum((horizontal > 10) & (time >= t) & (time < t + 300))
              for t in time]
    start = time[int(np.argmax(counts))]
    shown = (time >= start) & (time < start + 300)
    history.scatter(time[shown], horizontal[shown], s=14, color=colors["tokyo"])
    history.set_xlim(start, start + 300)
    history.set_ylim(bottom=0)
    history.set_xlabel("Time (s)", color=muted)
    history.set_ylabel("Horizontal error (m)", color=muted)
    history.set_title("Large errors come in runs, not one at a time (Tokyo 2)",
                      loc="left", color=ink)
    for ax in (spread, history):
        ax.set_facecolor("#fcfcfb")
        ax.set_axisbelow(True)
        ax.grid(True, color="#e1e0d9", linewidth=0.8)
        ax.tick_params(colors=muted, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    print("STAGE 8.2: GPS POSITIONS FROM RAW SATELLITE DATA")
    tasks = [(drive, exclude) for exclude in (True, False)
             for drive in drives.DRIVES]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        solved = dict(zip(tasks, pool.map(solve_drive, tasks)))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for drive in drives.DRIVES:
        fixes, epochs = solved[drive, True]
        save_fixes(fix_path(drive), fixes)
        rows.append(summarise(drive, fixes, epochs, solved[drive, False][0]))

    solutions = {drive: solved[drive, True][0] for drive in drives.DRIVES}
    satellite_rows = by_satellites(solutions)
    write_csv(OUTPUT_DIR / "summary.csv", rows)
    write_csv(OUTPUT_DIR / "by_satellites.csv", satellite_rows)
    plot(solutions, OUTPUT_DIR / "gps_positions.png")

    print(f"{'':<30}" + "".join(f"{row['drive']:>13}" for row in rows))
    for key in list(rows[0])[1:]:
        print(f"{key:<30}" + "".join(f"{row[key]:>13.3f}" for row in rows))
    print("\nSatellites    Fixes   Median      95%    Over 10 m")
    for row in satellite_rows:
        print(f"{row['satellites']:<10}{row['fixes']:>9}"
              f"{row['error_median_m']:>8.2f}{row['error_95_m']:>9.1f}"
              f"{row['over_10m_fraction']:>12.1%}")
    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
