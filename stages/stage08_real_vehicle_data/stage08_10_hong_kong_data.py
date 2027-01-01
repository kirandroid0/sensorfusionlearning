"""
SENSOR FUSION LEARNING
STAGE 8.10: READ AND CHECK THE HONG KONG DATA

Brings the three UrbanNav drives into the form of the six old ones, so that the
frozen test runs the same code on both. docs/hong_kong_test_rules.md fixes how.
No filter runs here. The checks of Stage 8.1 compare axes, signs, units and clocks
with the reference, and the GPS positions are solved and saved.

What differs from the old data:
- IMU: 400 Hz, axes right, forward, up, stamped in UTC by the recording computer.
- Reference: 1 Hz, latitude and longitude, speeds along the car's own axes.
- Satellites: epochs up to 6 ms off the whole second. A satellite moves 4 km/s, so
  the position is solved at the exact time. Only the finished fix counts as that
  second, which moves the car by less than 0.1 m.
- Harsh-Urban-1: the IMU recorded 7.5 minutes before the reference begins. Only the
  part with a reference is used, so this drive starts while the car is moving.

Data: https://github.com/IPNL-POLYU/UrbanNavDataset (MIT licence), unpacked as
    data/raw/urbannav/<medium, deep, harsh>/imu.csv          Xsens file
                                            reference.txt    "Ground Truth" file
                                            orbits.rnx.gz    see ORBITS
                                            gnss/*.obs       from the GNSS archive
ORBITS: BRDC00WRD_R_2021<day>0000_01D_MN.rnx.gz for days 137, 141 and 138, from
https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2021/

Outputs:
    data/processed/urbannav/<drive>_gps.csv        fixes, for the test
    results/stage08/hong_kong/                     checks.csv, gps.csv
"""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

import stage08_1_data_check as drives
import stage08_2_gps_positions as gps_stage
import stage08_3_baseline_filter as baseline
import gnss
from ekf_math import wrap_angle
from paths import RESULTS, ROOT

# -------------------- CONFIGURATION --------------------

DATA_DIR = ROOT / "data" / "raw" / "urbannav"
FIX_DIR = ROOT / "data" / "processed" / "urbannav"
OUTPUT_DIR = RESULTS / "stage08" / "hong_kong"

DRIVES = ("medium", "deep", "harsh")
REFERENCE_DT = 1.0          # s
LEAP_SECONDS = 18.0         # GPS time minus UTC, in 2021
UNIX_TO_GPS = 315_964_800   # s between the two epochs
SAMPLES_PER_MEAN = 4        # 400 Hz to 100 Hz
EPOCH_TOLERANCE = 0.05      # s, from a whole second
RECEIVERS = ("ublox.f9p.splitter", "novatel.flexpak6")  # In order of preference
WORKERS = 3

# Klobuchar coefficients sent by GPS on each day. The merged orbit files leave them
# out; these are from the headers of BRDM00DLR_S_2021<day>0000_01D_MN.rnx.gz.
IONOSPHERE = {
    "medium": {"A": (7.4506e-09, 2.2352e-08, -5.9605e-08, -1.1921e-07),
               "B": (8.6016e+04, 8.1920e+04, -1.3107e+05, -5.2429e+05)},
    "deep": {"A": (6.5193e-09, 2.2352e-08, -5.9605e-08, -1.1921e-07),
             "B": (8.6016e+04, 9.8304e+04, -6.5536e+04, -5.2429e+05)},
    "harsh": {"A": (7.4506e-09, 2.2352e-08, -5.9605e-08, -1.1921e-07),
              "B": (8.6016e+04, 8.1920e+04, -1.3107e+05, -5.2429e+05)},
}

# Columns of the Xsens file: time stamp, turn rates, accelerations.
IMU_COLUMNS = (2, 17, 18, 19, 29, 30, 31)


# -------------------- READING --------------------

def read_reference(path):
    """Reference in GPS seconds and SI units; the plane starts at its first point."""
    rows = [[float(v) for v in line.split()]
            for line in path.read_text().splitlines()[2:] if line.strip()]
    table = np.array(rows)

    def degrees(columns):
        """Degrees, minutes and seconds; the sign sits on the degrees."""
        d, m, s = columns.T
        return np.copysign(np.abs(d) + m / 60 + s / 3600, d)

    lat, lon = np.radians(degrees(table[:, 3:6])), np.radians(degrees(table[:, 6:9]))
    points = np.array([gnss.earth_centred(*p) for p in zip(lat, lon, table[:, 9])])
    right, forward = table[:, 10], table[:, 11]
    roll, pitch, compass = np.radians(table[:, 16:19]).T
    c, s = np.cos(compass), np.sin(compass)
    return {
        "gps_time": table[:, 1] * gnss.WEEK + table[:, 2], "points": points,
        "lat": lat, "lon": lon,
        "vx": forward * s + right * c, "vy": forward * c - right * s,
        "heading": wrap_angle(np.pi / 2 - compass), "roll": roll, "pitch": pitch}


def to_100_hz(stamps, values, grid):
    """Mean of the four samples around each grid time."""
    first = np.searchsorted(stamps, grid) - SAMPLES_PER_MEAN // 2
    total = np.vstack((np.zeros(values.shape[1]), np.cumsum(values, axis=0)))
    return (total[first + SAMPLES_PER_MEAN] - total[first]) / SAMPLES_PER_MEAN


@lru_cache(maxsize=2)
def load_drive(drive, lead_in=False):
    """
    One drive as (imu, reference), in the form of stage08_1's load_drive.

    With lead_in, the IMU also keeps what it recorded before the reference begins,
    at negative times.
    """
    folder = DATA_DIR / drive
    ref = read_reference(folder / "reference.txt")
    raw = np.loadtxt(folder / "imu.csv", delimiter=",", skiprows=1,
                     usecols=IMU_COLUMNS)
    stamps = raw[:, 0] * 1e-9 - UNIX_TO_GPS + LEAP_SECONDS
    if np.any(np.diff(stamps) <= 0) or np.max(np.diff(stamps)) > 0.05:
        raise ValueError(f"{drive}: the IMU has gaps.")

    # Keep the seconds that both recordings cover, with a sample to spare.
    time = ref["gps_time"]
    keep = (time > stamps[0] + drives.IMU_DT) & (time < stamps[-1] - drives.IMU_DT)
    ref = {key: values[keep] for key, values in ref.items()}
    start = ref["gps_time"][0]
    seconds = ref["gps_time"] - start
    before = int((start - stamps[0]) / drives.IMU_DT) - 1 if lead_in else 0
    grid = np.arange(-before, round(seconds[-1] / drives.IMU_DT) + 1) * drives.IMU_DT
    samples = to_100_hz(stamps - start, raw[:, 1:], grid)
    # Right, forward, up to forward, left, up.
    turn = lambda v: np.column_stack((v[:, 1], -v[:, 0], v[:, 2]))

    origin = ref["points"][0]
    rotation = gnss.enu_rotation(ref["lat"][0], ref["lon"][0])
    east, north, height = rotation @ (ref["points"] - origin).T
    return (
        {"time": grid, "accel": turn(samples[:, 3:]), "gyro": turn(samples[:, :3])},
        {"time": seconds, "x": east, "y": north, "up": height,
         **{key: ref[key] for key in ("vx", "vy", "heading", "roll", "pitch")},
         "origin": origin, "rotation": rotation, "start": start})


# -------------------- GPS --------------------

def receiver_file(drive):
    """
    The observation file to use, and the share of its seconds with L1 ranges.

    The first receiver is replaced only if that share is below one half.
    """
    for receiver in RECEIVERS:
        path = next((DATA_DIR / drive / "gnss").glob(f"*.{receiver}.obs"))
        _, ref = load_drive(drive)
        heard = {round(time - ref["start"]) for time, satellites
                 in gnss.read_observations(path, tolerance=EPOCH_TOLERANCE) if satellites}
        share = np.mean([round(t) in heard for t in ref["time"]])
        if share >= 0.5:
            return receiver, path, float(share)
    raise ValueError(f"{drive}: no receiver has enough L1 ranges.")


def solve_drive(drive):
    """Fixes at the whole seconds that have a reference point."""
    _, ref = load_drive(drive)
    receiver, path, share = receiver_file(drive)
    ephemerides, _ = gnss.read_navigation(DATA_DIR / drive / "orbits.rnx.gz")
    fixes, _ = gps_stage.solve_file(
        path, ephemerides, IONOSPHERE[drive], ref, tolerance=EPOCH_TOLERANCE)
    fixes[:, 0] = np.rint(fixes[:, 0])
    fixes = fixes[np.isin(fixes[:, 0], np.rint(ref["time"]))]
    return fixes, receiver, share


def fix_path(drive):
    return FIX_DIR / f"{drive}_gps.csv"


def load_fixes(drive):
    return gps_stage.read_fixes(fix_path(drive))


# -------------------- CHECKS --------------------

def check_drive(drive):
    """The checks of Stage 8.1, and the solved GPS positions of one drive."""
    imu, ref = load_drive(drive)
    checks = drives.check_signals(drive, imu, ref, REFERENCE_DT)
    fixes, receiver, share = solve_drive(drive)
    gps_stage.save_fixes(fix_path(drive), fixes)
    truth = np.column_stack((ref["x"], ref["y"]))[fixes[:, 0].astype(int)]
    error = fixes[:, 1:3] - truth
    horizontal = np.hypot(*error.T)
    return checks, {
        "drive": drive, "receiver": receiver, "seconds_with_ranges": share,
        "seconds": len(ref["time"]), "fix_fraction": len(fixes) / len(ref["time"]),
        "first_fix_s": float(fixes[0, 0]),
        "longest_gap_s": float(np.max(np.diff(fixes[:, 0]))) - 1.0,
        "satellites_median": float(np.median(fixes[:, 7])),
        "error_median_m": float(np.median(horizontal)),
        "error_95_m": float(np.percentile(horizontal, 95)),
        "error_max_m": float(horizontal.max()),
        "median_east_m": float(np.median(error[:, 0])),
        "median_north_m": float(np.median(error[:, 1]))}


def main():
    print("STAGE 8.10: READ AND CHECK THE HONG KONG DATA")
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        checks, gps = zip(*pool.map(check_drive, DRIVES))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in (("checks", checks), ("gps", gps)):
        baseline.write_csv(OUTPUT_DIR / f"{name}.csv", rows)
        print(f"\n{'':<28}" + "".join(f"{row['drive']:>20}" for row in rows))
        for key in list(rows[0])[1:]:
            print(f"{key:<28}" + "".join(
                f"{row[key]:>20.4f}" if isinstance(row[key], float)
                else f"{row[key]:>20}" for row in rows))
    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
