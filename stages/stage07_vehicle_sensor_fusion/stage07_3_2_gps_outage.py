"""
SENSOR FUSION LEARNING
STAGE 7.3.2: SINGLE GPS OUTAGE CASE STUDY

One lane-change run with and without a 5 s GPS outage (20 s to 25 s), for the
adaptive and robust modes. Stage 7.3.3 repeats this over many seeds and
durations and reuses the recovery metrics defined here.

Output: results/stage07/gps_outage/gps_outage_summary.csv
"""

import csv

import numpy as np

import stage07_2_sensor_simulation as sensor_sim
import stage07_3_ekf as ekf
from paths import RESULTS

MANOEUVRE = "lane_change"
SEED = 75

OUTAGE_START = 20.0
OUTAGE_END = 25.0
RECOVERY_WINDOW_END = 35.0

POSITION_RECOVERY_LIMIT_M = 3.0
RECOVERY_HOLD_SECONDS = 1.0
COVARIANCE_RECOVERY_TOLERANCE = 0.10
MODES = ("adaptive", "robust")

DT = float(ekf.DT)
OUTPUT_DIR = RESULTS / "stage07" / "gps_outage"


def filter_gps_outage(gps, start_time, end_time):
    """
    Remove fixes in [start_time, end_time). Returns (gps, removed times).

    The fix at t = 0 is always kept because it initialises the filter.
    """
    times = gps["time"]
    keep = (times < start_time) | (times >= end_time) | (times == 0.0)
    return {key: values[keep] for key, values in gps.items()}, times[~keep]


def get_position_errors(result, truth):
    """Distance between estimated and true position at every step."""
    return np.hypot(result["states"][:, 0] - truth["x"],
                    result["states"][:, 1] - truth["y"])


def get_covariance_position_trace(result):
    """Predicted position variance, x plus y, at every step."""
    return result["covariances"][:, 0, 0] + result["covariances"][:, 1, 1]


def find_recovery_time(times, errors, recovery_start, recovery_end):
    """
    First time position error stays at or below the selected limit for
    RECOVERY_HOLD_SECONDS continuously.

    The first GPS fix is applied in the same time step that recovery_start
    refers to, so 0.0 means "recovered on the first fix" (or the error was
    already below the limit). Read it with the errors just before and after
    that fix. find_covariance_recovery_time is the primary recovery metric.
    """
    dt = float(np.median(np.diff(times)))
    hold_samples = max(1, int(round(RECOVERY_HOLD_SECONDS / dt)))

    start_idx = int(np.searchsorted(times, recovery_start, side="left"))
    end_idx = int(np.searchsorted(times, recovery_end, side="left"))
    end_idx = min(end_idx, len(times))

    eligible = errors[start_idx:end_idx] <= POSITION_RECOVERY_LIMIT_M
    if len(eligible) < hold_samples:
        return None

    # Find the first run of consecutive qualifying samples.
    run = 0
    for offset, good in enumerate(eligible):
        run = run + 1 if good else 0
        if run >= hold_samples:
            idx = start_idx + offset - hold_samples + 1
            return float(times[idx] - recovery_start)

    return None


def find_covariance_recovery_time(
    times, cov_trace, reference_trace, recovery_start, recovery_end
):
    """
    Time after recovery_start from which the position covariance trace stays
    within COVARIANCE_RECOVERY_TOLERANCE of the same run without an outage,
    through recovery_end. None if it is still outside at the end.
    """
    start_idx = int(np.searchsorted(times, recovery_start - DT / 2))
    end_idx = int(np.searchsorted(times, recovery_end - DT / 2))
    limit = (1.0 + COVARIANCE_RECOVERY_TOLERANCE) * reference_trace
    outside = np.flatnonzero(
        cov_trace[start_idx:end_idx] > limit[start_idx:end_idx]
    )
    if len(outside) == 0:
        return 0.0
    first_inside = start_idx + int(outside[-1]) + 1
    if first_inside >= end_idx:
        return None
    return float(times[first_inside] - recovery_start)


def evaluate_case(truth, imu, gps, mode, label, reference_result=None):
    """reference_result: same run without an outage, for covariance recovery."""
    result = ekf.run_filter(truth, imu, gps, mode)
    times = np.asarray(imu["time"], dtype=float)
    errors = get_position_errors(result, truth)
    pos_cov_trace = get_covariance_position_trace(result)

    outage_mask = (times >= OUTAGE_START) & (times < OUTAGE_END)
    post_mask = (times >= OUTAGE_END) & (times < RECOVERY_WINDOW_END)

    fixes_after = np.rint(gps["time"][gps["time"] >= OUTAGE_END] / DT).astype(int)
    accepted = int(np.sum(result["gps_accepted"][fixes_after]))
    held = int(np.sum(result["gps_held"][fixes_after]))

    recovery_time = find_recovery_time(
        times, errors, OUTAGE_END, RECOVERY_WINDOW_END
    )
    covariance_recovery_time = None
    if reference_result is not None:
        covariance_recovery_time = find_covariance_recovery_time(
            times, pos_cov_trace, get_covariance_position_trace(reference_result),
            OUTAGE_END, RECOVERY_WINDOW_END,
        )
    return_idx = int(np.rint(OUTAGE_END / DT))

    row = {
        "mode": mode,
        "case": label,
        "overall_rmse_m": float(np.sqrt(np.mean(errors**2))),
        "outage_rmse_m": float(np.sqrt(np.mean(errors[outage_mask] ** 2))),
        "outage_max_error_m": float(np.max(errors[outage_mask])),
        "post_outage_rmse_m": float(np.sqrt(np.mean(errors[post_mask] ** 2))),
        "max_position_error_m": float(np.max(errors)),
        "position_cov_trace_at_outage_start": float(
            pos_cov_trace[np.argmin(np.abs(times - OUTAGE_START))]
        ),
        "position_cov_trace_at_outage_end": float(
            pos_cov_trace[np.argmin(np.abs(times - OUTAGE_END))]
        ),
        "position_cov_trace_max_during_outage": float(
            np.max(pos_cov_trace[outage_mask])
        ),
        "error_before_first_fix_m": float(errors[return_idx - 1]),
        "error_after_first_fix_m": float(errors[return_idx]),
        "error_recovery_time_s": recovery_time,
        "covariance_recovery_time_s": covariance_recovery_time,
        "post_recovery_gps_fixes": len(fixes_after),
        "post_recovery_gps_accepted": accepted,
        "post_recovery_gps_held": held,
        "post_recovery_gps_rejected": len(fixes_after) - accepted - held,
    }
    return row, result


def save_results(rows):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "gps_outage_summary.csv"

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return output_path


def main():
    print("STAGE 7.3.2: GPS OUTAGE CASE STUDY")
    print(f"{MANOEUVRE}, seed {SEED}, outage {OUTAGE_START:.0f} to "
          f"{OUTAGE_END:.0f} s")

    dataset = sensor_sim.build_sensor_dataset(MANOEUVRE, SEED)
    truth, imu, gps = dataset["truth"], dataset["imu"], dataset["gps"]
    gps_outage, removed_times = filter_gps_outage(gps, OUTAGE_START, OUTAGE_END)
    print(f"Removed GPS fixes at: {removed_times.tolist()}")

    rows = []
    for mode in MODES:
        normal, normal_result = evaluate_case(truth, imu, gps, mode, "normal_gps")
        outage, _ = evaluate_case(
            truth, imu, gps_outage, mode, "5s_gps_outage",
            reference_result=normal_result,
        )
        rows += [normal, outage]

    # One line per metric, one column per run.
    print(f"\n{'':<40}" + "".join(f"{row['mode']:>16}" for row in rows))
    for key in list(rows[0])[1:]:
        cells = ("-" if row[key] is None
                 else f"{row[key]:.3f}" if isinstance(row[key], float)
                 else str(row[key]) for row in rows)
        print(f"{key:<40}" + "".join(f"{cell:>16}" for cell in cells))
    print(f"\nResults saved to: {save_results(rows)}")


if __name__ == "__main__":
    main()
