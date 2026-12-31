"""
Fast checks of the math and the filter. Run from the repository root:
    python -m unittest discover tests
"""

import csv
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
sys.path.insert(0, str(ROOT / "stages" / "stage07_vehicle_sensor_fusion"))
sys.path.insert(0, str(ROOT / "stages" / "stage08_real_vehicle_data"))

import ekf_math
import ekf_van_loan
import gnss
import stage07_2_sensor_simulation as sensor_sim
import stage07_3_2_gps_outage as outage_test
import stage07_3_4_gps_degradation as degradation
import stage07_3_ekf as ekf
import stage07_4_final_evaluation as final
import stage08_1_data_check as real_data
import stage08_2_gps_positions as real_gps
import stage08_3_baseline_filter as real_filter
import stage08_4_parked_heading as parked_stage
import stage08_5_gps_quality as quality_stage
import stage08_6_datasheet_noise as noise_stage
import stage08_7_slope as slope_stage
import stage08_8_separate_causes as causes_stage
import stage08_9_frozen_settings as frozen_stage


class SharedMath(unittest.TestCase):
    def test_closed_form_matches_van_loan(self):
        qc = ekf_van_loan.QC_DYNAMIC_BIAS
        for v, heading, dt in ((5.0, 0.0, 0.1), (14.0, 2.5, 0.1), (9.0, -1.2, 1.0)):
            Phi, Qd = ekf_math.discretise(
                v, heading, dt, ekf_math.process_noise_block(qc, dt)
            )
            Phi_ref, Qd_ref = ekf_math.van_loan_reference(v, heading, dt, qc)
            np.testing.assert_allclose(Phi, Phi_ref, atol=1e-12)
            np.testing.assert_allclose(Qd, Qd_ref, atol=1e-12)


class Stage7Filter(unittest.TestCase):
    def test_prediction_jacobian(self):
        """With P = e e^T, F P F^T exposes F; compare with finite differences."""
        state = np.array([3.0, -2.0, 9.0, 0.7, 0.1, 0.01])
        base, Q = ekf.predict(state, np.zeros((6, 6)), 0.5, 0.05)
        eps = 1e-6
        for i in range(6):
            step = np.zeros(6)
            step[i] = eps
            column = (ekf.predict(state + step, np.zeros((6, 6)), 0.5, 0.05)[0]
                      - base) / eps
            unit = np.outer(step, step) / eps**2
            _, P = ekf.predict(state, unit, 0.5, 0.05)
            np.testing.assert_allclose(P - Q, np.outer(column, column), atol=1e-6)

    def test_known_results(self):
        """Guards refactoring: values recorded before the code was optimised."""
        truth, imu, gps = ekf.load_dataset("lane_change")
        for mode, expected in (("standard", 5.639423569643481),
                               ("adaptive", 2.345826533445825)):
            rmse = ekf.run_filter(truth, imu, gps, mode)["position_rmse"]
            self.assertAlmostEqual(rmse, expected, places=8)

    def test_covariance_stays_valid(self):
        data = sensor_sim.build_sensor_dataset("s_curve", 1)
        P = ekf.run_filter(
            data["truth"], data["imu"], data["gps"], "robust"
        )["covariances"]
        np.testing.assert_allclose(P, P.transpose(0, 2, 1), atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(P).min(), 0.0)


class RobustMode(unittest.TestCase):
    def test_outlier_after_outage(self):
        """A seed on which the adaptive filter accepts the outlier and diverges."""
        for seed in range(50):
            data = sensor_sim.build_sensor_dataset("straight", seed)
            gps, _ = outage_test.filter_gps_outage(data["gps"], 20.0, 30.0)
            adaptive = ekf.run_filter(data["truth"], data["imu"], gps, "adaptive")
            if adaptive["position_rmse"] > 10.0:
                break
        else:
            self.fail("No diverging seed found")
        robust = ekf.run_filter(data["truth"], data["imu"], gps, "robust")
        self.assertLess(robust["position_rmse"], 10.0)
        self.assertFalse(robust["gps_accepted"][3000])

    def test_restart_after_lockout(self):
        """Fixes that jump by 200 m for good must end in a restart, not lockout."""
        data = sensor_sim.build_sensor_dataset("straight", 0)
        gps = {key: values.copy() for key, values in data["gps"].items()}
        gps["x"][25:] += 200.0
        result = ekf.run_filter(data["truth"], data["imu"], gps, "robust")
        self.assertEqual(result["gps_restart"].sum(), 1)
        offset = result["position_error"][-1, 0]
        self.assertAlmostEqual(offset, 200.0, delta=10.0)


class GpsFaults(unittest.TestCase):
    def test_injected_error_sizes(self):
        """Faults must have the stated size and leave all other fixes alone."""
        gps = sensor_sim.build_sensor_dataset("straight", 3)["gps"]
        cases = {"No fault": {25: 0.0}, "Drift 1 m/s": {19: 0, 25: 5, 39: 19, 40: 0},
                 "Drift 1 m/s and return": {25: 5, 30: 10, 35: 5, 40: 0},
                 "Offset 15 m": {19: 0, 20: 15, 29: 15, 30: 0},
                 "Outliers 10 m": {12: 10, 13: 0, 30: 10, 45: 10}}
        for name, expected in cases.items():
            bad = degradation.degrade(gps, name, 3)
            size = np.hypot(bad["x"] - gps["x"], bad["y"] - gps["y"])
            for time, value in expected.items():
                self.assertAlmostEqual(size[time], value, places=9, msg=name)
            np.testing.assert_array_equal(bad["outlier"], size > 1e-9)

    def test_noise_scaling(self):
        gps = sensor_sim.build_sensor_dataset("straight", 3)["gps"]
        bad = degradation.degrade(gps, "Noise x4", 3)
        ratio = (bad["x"] - gps["x_true"]) / (gps["x"] - gps["x_true"])
        np.testing.assert_allclose(ratio[20:40], 4.0)
        np.testing.assert_allclose(np.delete(ratio, range(20, 40)), 1.0)


class FinalEvaluation(unittest.TestCase):
    def test_reproduces_saved_run(self):
        """One dataset, rerun from scratch, must match the committed results."""
        rows, _ = final.run_dataset(("straight", final.FIRST_SEED))
        saved = {
            (r["scenario"], r["mode"]): r["rmse_m"]
            for r in degradation.read_csv(final.OUTPUT_DIR / "per_run_results.csv")
            if r["seed"] == final.FIRST_SEED
        }
        self.assertEqual(len(rows), len(saved))
        for row in rows:
            self.assertAlmostEqual(
                row["rmse_m"], saved[row["scenario"], row["mode"]], places=6)


class DatasheetNoise(unittest.TestCase):
    def test_conversion_matches_random_walk(self):
        """
        The datasheet states the white noise twice, as density and as random
        walk. Integrating the filter's noise for an hour must give the latter.
        """
        noise = noise_stage.DATASHEET
        per_root_hour = np.sqrt(ekf.DT * 3600.0)
        self.assertAlmostEqual(np.degrees(noise.gyro) * per_root_hour, 0.2, delta=0.01)
        self.assertAlmostEqual(noise.accel * per_root_hour, 0.009, delta=0.002)

    def test_noise_reaches_the_covariance(self):
        state = np.array([0.0, 0.0, 10.0, 0.3, 0.0, 0.0])
        for noise in (ekf.SIMULATED_NOISE, noise_stage.DATASHEET):
            _, P = ekf.predict(state, np.zeros((6, 6)), 0.0, 0.0, noise.accel,
                               noise.constant_part())
            self.assertAlmostEqual(np.sqrt(P[2, 2]) / (noise.accel * ekf.DT), 1.0)
            self.assertAlmostEqual(np.sqrt(P[3, 3]) / (noise.gyro * ekf.DT), 1.0)
            self.assertAlmostEqual(
                np.sqrt(P[5, 5] / ekf.DT) / noise.gyro_bias_walk, 1.0)


class SlopeFromImu(unittest.TestCase):
    """Ten seconds parked, then a climb or a bend, with biased gyroscopes."""

    BIAS = np.radians([0.3, -1.2, 0.15])

    def drive(self, rates, accel_at_rest, acceleration=0.0):
        """Gravity estimate for 10 s parked and 10 s at the given turn rates."""
        accel = np.tile(np.asarray(accel_at_rest, dtype=float), (2000, 1))
        accel[1000:, 0] += acceleration
        gyro = np.tile(self.BIAS, (2000, 1))
        gyro[1000:] += rates
        parked = np.arange(2000) < 1000
        return slope_stage.gravity_in_car(accel, gyro, parked)

    def test_climb(self):
        # Axes are forward, left, up, so the nose rises about minus y.
        gravity = self.drive([0.0, -np.radians(0.5), 0.0], [0.0, 0.0, 9.8],
                             acceleration=2.0)
        angle = np.radians(5.0)
        np.testing.assert_allclose(
            gravity[-1], [9.8 * np.sin(angle), 0.0, 9.8 * np.cos(angle)], atol=1e-3)

    def test_turning_round_on_a_slope(self):
        """Facing uphill and turning 180 degrees must end facing downhill."""
        tilt = np.radians(4.0)
        up = np.array([np.sin(tilt), 0.0, np.cos(tilt)])
        gravity = self.drive([0.0, 0.0, np.radians(18.0)], 9.8 * up)
        # The turn is about the car's own up axis, so only x and y change.
        np.testing.assert_allclose(
            gravity[-1], [-9.8 * up[0], 0.0, 9.8 * up[2]], atol=5e-3)

    def test_uses_past_samples_only(self):
        rng = np.random.default_rng(2)
        accel = rng.normal([0.2, 0.0, 9.8], 0.05, (600, 3))
        gyro = rng.normal(0.0, 0.01, (600, 3))
        parked = np.arange(600) < 300
        np.testing.assert_array_equal(
            slope_stage.gravity_in_car(accel, gyro, parked)[:400],
            slope_stage.gravity_in_car(accel[:400], gyro[:400], parked[:400]))


class SeparateCauses(unittest.TestCase):
    """The effect calculation, and the saved runs it is applied to."""

    def test_known_effects_are_recovered(self):
        """
        Made-up errors: the hold always halves them, accelerometer noise doubles
        them, but only without the slope. Drives differ in overall size.
        """
        rows = []
        for number, drive in enumerate(real_data.DRIVES):
            for combination in causes_stage.COMBINATIONS:
                on = dict(zip(causes_stage.FIXES, combination))
                error = (number + 1.0) * 0.5 ** on["parked_hold"]
                if on["accel_noise"] and not on["slope"]:
                    error *= 2.0
                rows.append({"drive": drive, "mode": "robust", "e": error, **on})
        table = causes_stage.log_errors(rows, "robust", "e")

        def ratio(fix, **others):
            return np.exp(causes_stage.effect(table, fix, **others))

        np.testing.assert_allclose(ratio("parked_hold"), 0.5)
        np.testing.assert_allclose(ratio("gps_quality"), 1.0)
        np.testing.assert_allclose(ratio("accel_noise", slope=0), 2.0)
        np.testing.assert_allclose(ratio("accel_noise", slope=1), 1.0)
        np.testing.assert_allclose(ratio("slope", accel_noise=1), 0.5)
        np.testing.assert_allclose(ratio("slope", accel_noise=0), 1.0)

    def test_noise_switches(self):
        noise = causes_stage.imu_noise
        self.assertEqual(noise(0, 0), ekf.SIMULATED_NOISE)
        self.assertEqual(noise(1, 0), noise_stage.VARIANTS["datasheet gyro only"])
        self.assertEqual(noise(1, 1), noise_stage.DATASHEET)

    def test_saved_runs_match_earlier_stages(self):
        """
        Every combination ran once, and those that Stages 8.3 to 8.7 had tried
        give the same errors as they did then.
        """
        fixes = causes_stage.FIXES
        runs = {(r["drive"], r["mode"], *(r[f] for f in fixes)): r
                for r in causes_stage.load_runs()}
        self.assertEqual(len(runs), 6 * 3 * 2 ** len(fixes))
        earlier = (  # Folder, column and value, then the five switches.
            ("baseline_filter", "start", "known", (0, 0, 0, 0, 0)),
            ("parked_heading", "variant", "hold when parked", (1, 0, 0, 0, 0)),
            ("gps_quality", "variant", "by satellites", (1, 1, 0, 0, 0)),
            ("datasheet_noise", "variant", "datasheet gyro only", (1, 1, 1, 0, 0)),
            ("datasheet_noise", "variant", "datasheet", (1, 1, 1, 1, 0)),
            ("slope", "variant", "slope from IMU, gyro only", (1, 1, 1, 0, 1)),
            ("slope", "variant", "slope from IMU", (1, 1, 1, 1, 1)),
        )
        for folder, column, value, switches in earlier:
            path = causes_stage.RESULTS / "stage08" / folder / "summary.csv"
            with path.open(newline="", encoding="utf-8") as file:
                rows = [r for r in csv.DictReader(file) if r[column] == value]
            self.assertEqual(len(rows), 18, folder)
            for row in rows:
                run = runs[(row["drive"], row["mode"], *switches)]
                for name in ("error_median_m", "error_95_m", "error_max_m"):
                    self.assertAlmostEqual(run[name], float(row[name]), places=6)


class FrozenSettings(unittest.TestCase):
    """The settings of the Hong Kong test; see docs/hong_kong_test_rules.md."""

    def test_settings_are_unchanged(self):
        for module, name, value in frozen_stage.FROZEN:
            actual = getattr(module, name)
            if isinstance(value, (str, dict)):
                self.assertEqual(actual, value, name)
            else:
                np.testing.assert_allclose(actual, value, rtol=1e-12, err_msg=name)
        saved = np.loadtxt(quality_stage.OUTPUT_DIR / "model.csv", delimiter=",",
                           skiprows=1)
        np.testing.assert_allclose(saved[:3], frozen_stage.GPS_ERROR_MODEL, rtol=1e-9)
        best = [f for f, on in zip(causes_stage.FIXES, frozen_stage.BEST_SET) if on]
        self.assertEqual(best, ["parked_hold", "gps_quality", "gyro_noise", "slope"])

    def test_values_stated_in_the_rules(self):
        """These numbers are printed in the document."""
        self.assertAlmostEqual(np.degrees(frozen_stage.XSENS_GYRO_LIMIT), 0.0885, 4)
        self.assertAlmostEqual(np.degrees(frozen_stage.XSENS.gyro), 0.03 * 50**0.5, 9)
        self.assertAlmostEqual(frozen_stage.XSENS.accel, 588.4e-6 * 50**0.5, 6)

    def test_noise_spread_formula(self):
        noise = np.random.default_rng(4).normal(0.0, 0.2, (100_000, 3))
        measured = np.sqrt(np.mean(parked_stage.spread(noise) ** 2))
        self.assertAlmostEqual(
            frozen_stage.noise_spread(0.2) / measured, 1.0, delta=0.03)


class ParkedCar(unittest.TestCase):
    """A parked car with GPS jitter, which used to turn the heading estimate."""

    N = 6000

    def setUp(self):
        rng = np.random.default_rng(0)
        time = np.arange(self.N) * ekf.DT
        zeros = np.zeros(self.N)
        self.truth = {"x": zeros, "y": zeros}
        self.imu = {"time": time, "accel_x": rng.normal(0.0, 0.05, self.N),
                    "gyro_z": rng.normal(0.0, 0.002, self.N)}
        jitter = rng.normal(0.0, 2.0, (2, self.N // 100))
        self.gps = {"time": time[::100], "x": jitter[0], "y": jitter[1]}

    def run_mode(self, mode, parked):
        return ekf.run_filter(self.truth, self.imu, self.gps, mode, (0.0, 1.0),
                              parked)

    def test_heading_and_speed_are_held(self):
        for mode in ekf.MODES:
            with self.subTest(mode=mode):
                result = self.run_mode(mode, np.ones(self.N, dtype=bool))
                np.testing.assert_allclose(result["states"][1:, 2], 0.0)
                np.testing.assert_allclose(result["states"][:, 3], 1.0)
                # Position still follows GPS, without becoming overconfident.
                self.assertLess(np.hypot(*result["states"][-1, :2]), 4.0)
                P = result["covariances"][-1]
                self.assertGreaterEqual(P[0, 0], ekf.PARKED_POSITION_VAR)
                self.assertGreater(np.linalg.eigvalsh(P).min(), 0.0)

    def test_never_parked_changes_nothing(self):
        a = self.run_mode("robust", None)["states"]
        b = self.run_mode("robust", np.zeros(self.N, dtype=bool))["states"]
        np.testing.assert_array_equal(a, b)
        self.assertGreater(np.abs(a[:, 3] - 1.0).max(), 0.2)  # The old problem.

    def test_error_size_per_fix(self):
        """Nominal sizes change nothing, and a poor fix pulls less."""
        parked = np.arange(self.N) > 3000
        count = len(self.gps["x"])
        for mode in ekf.MODES:
            with self.subTest(mode=mode):
                default = self.run_mode(mode, parked)["states"]
                same = ekf.run_filter(
                    self.truth, self.imu, self.gps, mode, (0.0, 1.0), parked,
                    np.full(count, ekf.GPS_STD))["states"]
                np.testing.assert_array_equal(default, same)
        self.gps["x"][30] += 20.0
        sizes = np.full(count, ekf.GPS_STD)
        shifts = []
        for size in (ekf.GPS_STD, 20.0):
            sizes[30] = size
            states = ekf.run_filter(
                self.truth, self.imu, self.gps, "standard", (0.0, 1.0), None,
                sizes)["states"]
            shifts.append(abs(states[3000, 0] - states[2999, 0]))
        self.assertLess(shifts[1], 0.2 * shifts[0])

    def test_detector_is_causal(self):
        """Later samples must not change an earlier decision."""
        rng = np.random.default_rng(1)
        accel = rng.normal(0.0, 0.005, (1000, 3)) + [0.3, 0.0, 9.8]
        gyro = rng.normal(0.0, 1e-4, (1000, 3))
        accel[600:, 0] += np.sin(np.arange(400) * 0.05)
        parked = parked_stage.detect_parked(accel, gyro)
        self.assertTrue(parked[200:600].all())
        self.assertFalse(parked[660:].any())
        np.testing.assert_array_equal(
            parked[:500], parked_stage.detect_parked(accel[:500], gyro[:500]))


class GnssSolver(unittest.TestCase):
    """Made-up satellites and exact ranges, so the right answer is known."""

    TIME = 2325 * gnss.WEEK + 550_800.0
    TRUTH = np.array([-3810241.849, 3567866.707, 3652891.021])
    IONOSPHERE = {"A": [2.049e-08, 1.49e-08, -1.192e-07, -5.96e-08],
                  "B": [1.311e+05, 1.311e+05, -1.966e+05, 0.0]}

    def setUp(self):
        self.ephemerides, self.observations = {}, {}
        lat, lon, height = gnss.geodetic(self.TRUTH)
        rotation = gnss.enu_rotation(lat, lon)
        for number in range(48):
            system = "GE"[number % 2]
            name = f"{system}{number // 2 + 1:02d}"
            eph = {"toc": self.TIME, "af": [1e-5 * number, 1e-11, 0.0],
                   "crs": 10.0, "delta_n": 4e-9, "m0": 2.4 * number,
                   "cuc": 1e-6, "e": 0.01, "cus": 1e-6, "sqrt_a": 5153.6,
                   "toe": self.TIME - 600.0, "toe_week_s": 550_200.0,
                   "cic": 1e-8, "omega0": 1.05 * (number % 6), "cis": 1e-8,
                   "i0": 0.96, "crc": 200.0, "omega": 0.5, "omega_dot": -8e-9,
                   "i_dot": 1e-10, "group_delay": 5e-9, "mu": gnss.MU[system]}
            # Solve for the travel time, then add every modelled error.
            travel = 0.07
            for _ in range(6):
                position, clock = gnss.satellite_state(eph, self.TIME - travel)
                angle = gnss.EARTH_ROTATION * travel
                x, y, z = position
                seen = np.array([np.cos(angle) * x + np.sin(angle) * y,
                                 -np.sin(angle) * x + np.cos(angle) * y, z])
                distance = np.linalg.norm(seen - self.TRUTH)
                travel = distance / gnss.LIGHT_SPEED
            east, north, up = rotation @ (seen - self.TRUTH) / distance
            if up < 0.3:
                continue
            delay = gnss.ionosphere_delay(
                self.IONOSPHERE, lat, lon, np.arcsin(up), np.arctan2(east, north),
                self.TIME) + gnss.troposphere_delay(lat, height, np.arcsin(up))
            receiver_clock = 100.0 + 5.0 * (system == "E")
            self.ephemerides[name] = [eph]
            self.observations[name] = (
                distance + delay + receiver_clock - gnss.LIGHT_SPEED * clock, 45.0)

    def solve(self, **options):
        return gnss.solve_position(
            self.TIME, self.observations, self.ephemerides, self.IONOSPHERE,
            self.TRUTH + [20_000.0, -15_000.0, 9_000.0], **options)

    def test_recovers_known_position(self):
        self.assertGreater(len(self.observations), 7)
        fix = self.solve()
        self.assertLess(np.linalg.norm(fix["position"] - self.TRUTH), 0.01)

    def test_drops_reflected_signal(self):
        name = next(iter(self.observations))
        pseudorange, signal = self.observations[name]
        self.observations[name] = (pseudorange + 80.0, signal)
        kept = self.solve(exclude=False)
        fix = self.solve()
        self.assertGreater(np.linalg.norm(kept["position"] - self.TRUTH), 5.0)
        self.assertEqual(fix["excluded"], 1)
        self.assertLess(np.linalg.norm(fix["position"] - self.TRUTH), 0.01)


@unittest.skipUnless((real_data.DATA_DIR / "nagoya").exists(),
                     "PPC dataset not downloaded")
class RealData(unittest.TestCase):
    def test_imu_axes(self):
        """Forward, left and up are positive, in SI units, with aligned clocks."""
        row = real_data.check_drive("nagoya/run3")
        for key in ("gyro_z_per_yaw_rate", "accel_x_per_forward",
                    "accel_x_per_pitch", "accel_y_per_left", "accel_y_per_roll"):
            self.assertAlmostEqual(row[key], 1.0, delta=0.03, msg=key)
        self.assertAlmostEqual(row["accel_z_at_rest"], 9.8, delta=0.05)
        self.assertEqual(row["clock_offset_s"], 0.0)

    def test_gps_positions(self):
        """Fixes with a good view of the sky must be close to the reference."""
        fixes, epochs = real_gps.solve_drive(("nagoya/run3", True))
        error = np.hypot(*real_gps.errors("nagoya/run3", fixes)[:, :2].T)
        many = fixes[:, 7] >= 10
        self.assertGreater(len(fixes) / epochs, 0.95)
        self.assertGreater(many.sum(), 100)
        self.assertLess(np.median(error[many]), 2.0)

    def test_gps_error_model(self):
        """More satellites mean less error; more exclusions mean more."""
        model = quality_stage.fit_error_model()
        self.assertLess(model[1], 0.0)
        self.assertGreater(model[2], 0.0)
        check = quality_stage.calibration("nagoya/run1", model, 2.0)
        other = quality_stage.calibration("tokyo/run1", model, 2.0)
        share = 0.5 * (check["by satellites"] + other["by satellites"])
        self.assertAlmostEqual(share, quality_stage.COVERAGE, delta=0.08)

    def test_stop_detector(self):
        """On a drive that was not used to choose the limits."""
        row = parked_stage.check_detector("nagoya/run3")
        self.assertGreater(row["parked_time_found"], 0.8)
        self.assertLess(row["moving_time_called_parked"], 0.002)

    def test_slope_estimate(self):
        """It must remove most of the gravity from the forward axis."""
        row, _ = slope_stage.check_slope("nagoya/run3")
        self.assertLess(row["slope_from_imu_95"], 0.4 * row["uncorrected_95"])

    def test_filter_inputs_line_up(self):
        """Motion integrated from the IMU must follow the reference."""
        truth, imu, gps, _ = real_filter.filter_inputs("nagoya/run3")
        self.assertEqual(gps["time"][0], 0.0)
        self.assertEqual(len(truth["x"]), len(imu["time"]))
        # Heading over the first minute, after removing the gyro bias.
        turned = np.cumsum(imu["gyro_z"][:6000] + np.radians(0.152)) * ekf.DT
        actual = np.unwrap(truth["heading"][:6001])
        self.assertLess(np.degrees(np.abs(
            turned - (actual[1:] - actual[0]))).max(), 1.0)


if __name__ == "__main__":
    unittest.main()
