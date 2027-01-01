"""
SENSOR FUSION LEARNING
STAGE 8.13: SPEED AND STOPS FROM DOPPLER

Stage 8.12 found that missed stops caused the failure on Hong Kong: the detector
looks for vibration, and another car vibrates differently. The raw GPS files hold
a second way to see a stop. The Doppler shift of each signal tells how fast the
distance to its satellite changes, and so gives the car's velocity directly.

This stage only measures how good that velocity is, on the six drives in Japan.
No filter uses it, and the Hong Kong drives are not touched.

A second counts as a stop if the measured speed is below a limit. The limit is the
speed that covers TARGET of the standing time on the first drive of each city. The
other four drives are the fair test, as in Stage 8.4. The rule was fixed after a
first look at those two drives, and before the other four were solved.

What it showed:
- While moving, the speed is typically off by 0.05 to 0.10 m/s, 6 to 8 times less
  than the speed worked out from two GPS positions.
- On the four test drives it finds 95% of the standing time, against 83% for the
  detector of Stage 8.4. The two together find 98%.
- It fails where satellites are few: 82% of the standing time on Tokyo 1.

Outputs in results/stage08/doppler_velocity/: velocity.csv, stops.csv,
by_satellites.csv, doppler_velocity.png
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

import stage08_1_data_check as drives
import stage08_2_gps_positions as positions
import stage08_4_parked_heading as parking
import gnss
from paths import RESULTS

# -------------------- CONFIGURATION --------------------

TARGET = 0.95
CLEARLY_MOVING = 0.5       # m/s, as in Stage 8.4
WORKERS = 6
OUTPUT_DIR = RESULTS / "stage08" / "doppler_velocity"


# -------------------- MEASURING --------------------

def solve_drive(drive):
    """
    One row per second of GPS data. Velocity columns are NaN without a solution.

    Each velocity needs a rough position: the last fix of Stage 8.2 is used, so
    the reference never helps.
    """
    imu, ref = drives.load_drive(drive)
    folder = drives.DATA_DIR / drive
    ephemerides, _ = gnss.read_navigation(folder / "base.nav")
    fixes = positions.load_fixes(drive)
    parked = parking.detect_parked(imu["accel"], imu["gyro"])

    rows = []
    for time, satellites in gnss.read_observations(folder / "rover.obs", field="D1C"):
        t = time - ref["start"]
        k = round(t / drives.REFERENCE_DT)
        last = np.searchsorted(fixes["time_s"], t + 0.01) - 1
        if last < 0 or k >= len(ref["time"]):
            continue
        local = [fixes[name][last] for name in ("x_m", "y_m", "up_m")]
        solved = gnss.solve_velocity(time, satellites, ephemerides,
                                     ref["origin"] + ref["rotation"].T @ local)
        east = north = var_e = var_n = cov = used = np.nan
        if solved:
            east, north, _ = solved["velocity_enu"]
            P = solved["covariance_enu"]
            var_e, var_n, cov, used = P[0, 0], P[1, 1], P[0, 1], solved["satellites"]
        # Without Doppler: the distance between two fixes one second apart.
        fresh = abs(fixes["time_s"][last] - t) < 0.01
        before = last - 1
        from_fixes = np.nan
        if fresh and before >= 0 and abs(t - fixes["time_s"][before] - 1.0) < 0.01:
            from_fixes = np.hypot(fixes["x_m"][last] - fixes["x_m"][before],
                                  fixes["y_m"][last] - fixes["y_m"][before])
        rows.append((t, east, north, var_e, var_n, cov, used, ref["vx"][k],
                     ref["vy"][k], ref["heading"][k],
                     parked[min(k * drives.STEPS, len(parked) - 1)], from_fixes))
    names = ("time", "east", "north", "var_e", "var_n", "cov", "satellites",
             "true_east", "true_north", "heading", "imu_parked", "from_fixes")
    data = dict(zip(names, np.array(rows, dtype=float).T))
    data["speed"] = np.hypot(data["east"], data["north"])
    data["true_speed"] = np.hypot(data["true_east"], data["true_north"])
    data["error"] = np.hypot(data["east"] - data["true_east"],
                             data["north"] - data["true_north"])
    return data


def choose_limit(solved):
    """Speed below which TARGET of the standing seconds of the tuning drives lie."""
    standing = np.concatenate([
        solved[d]["speed"][solved[d]["true_speed"] < drives.STOPPED_SPEED]
        for d in parking.TUNING_DRIVES])
    return float(np.nanpercentile(standing, 100 * TARGET))


def velocity_row(drive, data):
    ok = np.isfinite(data["speed"])
    get = lambda name: data[name][ok]
    x = get("east") - get("true_east")
    y = get("north") - get("true_north")
    sxx, syy, sxy = get("var_e"), get("var_n"), get("cov")
    normalised = (syy * x**2 - 2 * sxy * x * y + sxx * y**2) / (sxx * syy - sxy**2)
    moving = get("true_speed") > drives.MOVING_SPEED
    course = np.arctan2(get("north"), get("east")) - get("heading")
    course = np.degrees(np.abs(np.angle(np.exp(1j * course))))[moving]
    # Judged while moving: the many seconds at a stop would flatter the numbers.
    under_way = get("true_speed") > CLEARLY_MOVING
    off = get("error")[under_way]
    both = np.isfinite(data["from_fixes"]) & ok & (data["true_speed"] > CLEARLY_MOVING)
    speed_off = lambda name: float(np.median(
        np.abs(data[name] - data["true_speed"])[both]))
    error = np.column_stack((x, y))
    return {
        "drive": drive,
        "seconds": len(ok),
        "solved_fraction": float(ok.mean()),
        "moving_error_median_m_s": float(np.median(off)),
        "moving_error_95_m_s": float(np.percentile(off, 95)),
        "moving_error_max_m_s": float(np.max(off)),
        "moving_speed_error_m_s": speed_off("speed"),
        "moving_speed_from_fixes_m_s": speed_off("from_fixes"),
        "course_error_median_deg": float(np.median(course)),
        "course_error_95_deg": float(np.percentile(course, 95)),
        "moving_inside_own_95": float(np.mean(
            normalised[under_way] <= positions.CHI2_95_2D)),
        "moving_similarity_1s": positions.similarity(
            error[under_way], get("time")[under_way], 1),
        "moving_similarity_10s": positions.similarity(
            error[under_way], get("time")[under_way], 10),
    }


def stop_rows(drive, data, limit):
    standing = data["true_speed"] < drives.STOPPED_SPEED
    moving = data["true_speed"] > CLEARLY_MOVING
    doppler = np.nan_to_num(data["speed"], nan=np.inf) < limit
    imu = data["imu_parked"] > 0
    rows = []
    for name, found in (("Doppler", doppler), ("IMU (Stage 8.4)", imu),
                        ("Either", doppler | imu)):
        wrong = found & moving
        rows.append({
            "drive": drive,
            "used_for_tuning": drive in parking.TUNING_DRIVES,
            "detector": name,
            "standing_s": int(standing.sum()),
            "standing_found": float(np.mean(found[standing])),
            "moving_s": int(moving.sum()),
            "moving_called_standing_s": int(wrong.sum()),
            "fastest_wrong_call_m_s":
                float(data["true_speed"][wrong].max()) if wrong.any() else 0.0,
        })
    return rows


def satellite_rows(solved):
    count = np.concatenate([d["satellites"] for d in solved.values()])
    error = np.concatenate([d["error"] for d in solved.values()])
    rows = []
    for low, high in ((4, 5), (6, 7), (8, 9), (10, 12), (13, 99)):
        part = error[(count >= low) & (count <= high)]
        rows.append({
            "satellites": f"{low}+" if high == 99 else f"{low} to {high}",
            "seconds": len(part),
            "error_median_m_s": float(np.median(part)),
            "error_95_m_s": float(np.percentile(part, 95)),
        })
    return rows


# -------------------- OUTPUT --------------------

def plot(solved, limit, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, blue, orange = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834"
    fig, (trace, hist) = plt.subplots(1, 2, figsize=(14, 5), layout="constrained",
                                      facecolor="#fcfcfb")
    data = solved["tokyo/run2"]
    shown = (data["time"] >= 300) & (data["time"] < 600)
    trace.plot(data["time"][shown], data["true_speed"][shown], color=ink,
               linewidth=1.5, label="Reference")
    trace.scatter(data["time"][shown], data["speed"][shown], s=14, color=blue,
                  zorder=3, label="Doppler, one a second")
    trace.set_xlabel("Time (s)", color=muted)
    trace.set_ylabel("Speed (m/s)", color=muted)
    trace.set_title("Speed from Doppler (Tokyo 2)", loc="left", color=ink)
    trace.legend(frameon=False, labelcolor=ink)

    speed = np.concatenate([d["speed"] for d in solved.values()])
    true = np.concatenate([d["true_speed"] for d in solved.values()])
    bins = np.geomspace(1e-3, 40, 60)
    for mask, color, label in ((true < drives.STOPPED_SPEED, orange, "Car stands"),
                               (true > CLEARLY_MOVING, blue, "Car moves")):
        hist.hist(np.clip(speed[mask & np.isfinite(speed)], 1e-3, 40), bins,
                  color=color, alpha=0.85, label=label)
    hist.axvline(limit, color=ink, linestyle=(0, (4, 3)))
    hist.annotate(f"limit {limit:.2f} m/s", (limit, hist.get_ylim()[1]), (6, -14),
                  textcoords="offset points", color=ink)
    hist.set_xscale("log")
    hist.set_xticks([0.001, 0.01, 0.1, 1, 10], ["0.001", "0.01", "0.1", "1", "10"])
    hist.set_xlabel("Speed from Doppler (m/s, log scale)", color=muted)
    hist.set_ylabel("Seconds, all six drives", color=muted)
    hist.set_title("Standing and moving are far apart", loc="left", color=ink)
    hist.legend(frameon=False, labelcolor=ink, loc="upper left")
    for ax in (trace, hist):
        ax.set_facecolor("#fcfcfb")
        ax.set_axisbelow(True)
        ax.grid(True, color="#e1e0d9", linewidth=0.8)
        ax.tick_params(colors=muted, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def show(rows, skip=1):
    for key in list(rows[0])[skip:]:
        print(f"{key:<30}" + "".join(
            f"{row[key]:>13.3f}" if isinstance(row[key], float)
            else f"{row[key]!s:>13}" for row in rows))


def main():
    print("STAGE 8.13: SPEED AND STOPS FROM DOPPLER")
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        solved = dict(zip(drives.DRIVES, pool.map(solve_drive, drives.DRIVES)))
    limit = choose_limit(solved)
    velocity = [velocity_row(drive, data) for drive, data in solved.items()]
    stops = [row for drive, data in solved.items()
             for row in stop_rows(drive, data, limit)]
    satellites = satellite_rows(solved)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in (("velocity", velocity), ("stops", stops),
                       ("by_satellites", satellites)):
        positions.write_csv(OUTPUT_DIR / f"{name}.csv", rows)
    plot(solved, limit, OUTPUT_DIR / "doppler_velocity.png")

    print(f"{'':<30}" + "".join(f"{row['drive']:>13}" for row in velocity))
    show(velocity)
    for name in ("Doppler", "IMU (Stage 8.4)", "Either"):
        print(f"\nStops, {name}" + (f", limit {limit:.3f} m/s" if name == "Doppler" else ""))
        show([row for row in stops if row["detector"] == name], skip=3)
    print()
    show(satellites, skip=0)
    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
